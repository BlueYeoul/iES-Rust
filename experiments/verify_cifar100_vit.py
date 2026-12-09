"""Verify integrity of the complete CIFAR-100 ViT-Tiny supervised + Deep Supervision study results."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
EXPECTED_SHA256 = "85cd44d02ba6437773c5bbd22e183051d648de2e7d6b014e1ef29b855ba677a7"


def main() -> int:
    res_path = RESULTS_DIR / "cifar100_vit.json"
    cal_path = RESULTS_DIR / "cifar100_vit_cal.json"
    ds_path = RESULTS_DIR / "cifar100_ds.json"
    ds_cal_path = RESULTS_DIR / "cifar100_ds_cal.json"
    svg_path = RESULTS_DIR / "cifar100_vit.svg"

    for p in (res_path, cal_path, ds_path, ds_cal_path, svg_path):
        assert p.exists(), f"Missing {p}"
    assert svg_path.stat().st_size > 2000

    data = json.loads(res_path.read_text(encoding="utf-8"))
    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    ds = json.loads(ds_path.read_text(encoding="utf-8"))

    assert data["dataset_sha256"] == EXPECTED_SHA256
    assert ds["dataset_sha256"] == EXPECTED_SHA256
    assert cal["selected"]["adamw"]["lr"] == 0.001
    assert cal["selected"]["el_metal"]["lr"] == 0.005

    runs = data["runs"]
    adamw = [r for r in runs if r["optimizer"] == "adamw"]
    el = [r for r in runs if r["optimizer"] == "el_metal"]
    frz = [r for r in runs if r["optimizer"] == "frozen_lh"]
    eq = data.get("matched_wallclock")
    assert len(adamw) == 2 and len(el) == 2 and len(frz) == 1 and eq is not None

    for r_ad, r_el in zip(adamw, el, strict=True):
        assert r_ad["seed"] == r_el["seed"]
        assert r_ad["init_hash"] == r_el["init_hash"]
        assert r_el["backprop_steps"] == 0 and r_el["zero_grad_verified"] is True
        assert r_el["train_wall_sec"] < r_ad["train_wall_sec"] / 1.5

    # Verify Deep Supervision + Anti-Overfitting runs
    ds_boost = [r for r in ds["runs"] if r["optimizer"] == "ds_boost"]
    ds_reg_100 = next(r for r in ds["runs"] if r["label"] == "ds_boost_reg_s101")
    ds_reg_170 = next(r for r in ds["runs"] if r["label"] == "ds_boost_reg_170ep_s101")
    adamw_reg_50 = ds["adamw_reg_partial"]
    assert len(ds_boost) == 2
    for r in ds_boost + [ds_reg_100, ds_reg_170]:
        assert r["inter_layer_backprop_steps"] == 0 and r["zero_grad_verified"] is True
        assert math.isfinite(r["final_val_ce"]) and math.isfinite(r["final_val_top1"])
        for pt in r["curve"]:
            assert math.isfinite(pt["val_ce"]) and math.isfinite(pt["train_ce"])

    # Strict init_hash parity across seed 101 runs
    h101 = adamw[0]["init_hash"]
    assert frz[0]["init_hash"] == h101 == eq["init_hash"]
    assert ds_reg_100["init_hash"] == h101 == ds_reg_170["init_hash"] == adamw_reg_50["init_hash"]

    # Sanity assertions on verified progression
    frz_top1 = frz[0]["final_val_top1"]
    el_mean = sum(r["final_val_top1"] for r in el) / len(el)
    ds_mean = sum(r["final_val_top1"] for r in ds_boost) / len(ds_boost)
    ad_mean = sum(r["final_val_top1"] for r in adamw) / len(adamw)
    assert el_mean > frz_top1 + 15.0
    assert ds_mean > el_mean + 15.0
    assert ds_reg_100["final_gen_gap"] < ds_boost[0]["final_gen_gap"] / 3.0

    print(
        f"OK verify_cifar100_vit: frozen={frz_top1:.2f}%, eL={el_mean:.2f}%, "
        f"ds_boost={ds_mean:.2f}%, ds_boost_reg(100/170ep)={ds_reg_100['final_val_top1']:.2f}%/{ds_reg_170['final_val_top1']:.2f}%, "
        f"AdamW={ad_mean:.2f}%, AdamW_reg(ep50)={adamw_reg_50['final_val_top1']:.2f}%, 0 NaN."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
