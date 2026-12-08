"""Verify integrity of the long-horizon CIFAR-100 ViT-Tiny supervised study results."""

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
    svg_path = RESULTS_DIR / "cifar100_vit.svg"

    assert res_path.exists(), f"Missing {res_path}"
    assert cal_path.exists(), f"Missing {cal_path}"
    assert svg_path.exists() and svg_path.stat().st_size > 2000, f"Missing or tiny {svg_path}"

    data = json.loads(res_path.read_text(encoding="utf-8"))
    cal = json.loads(cal_path.read_text(encoding="utf-8"))

    assert data["dataset_sha256"] == EXPECTED_SHA256, "CIFAR-100 SHA-256 mismatch"
    assert cal["selected"]["adamw"]["lr"] == 0.001
    assert cal["selected"]["el_metal"]["lr"] == 0.005

    runs = data["runs"]
    adamw = [r for r in runs if r["optimizer"] == "adamw"]
    el = [r for r in runs if r["optimizer"] == "el_metal"]
    frz = [r for r in runs if r["optimizer"] == "frozen_lh"]
    eq = data.get("matched_wallclock")

    assert len(adamw) == 2 and len(el) == 2 and len(frz) == 1 and eq is not None

    # Strictly paired initialization hashes per seed
    for r_ad, r_el in zip(adamw, el, strict=True):
        assert r_ad["seed"] == r_el["seed"]
        assert r_ad["init_hash"] == r_el["init_hash"], f"Init hash mismatch on seed {r_ad['seed']}"
        assert r_el["backprop_steps"] == 0 and r_el["zero_grad_verified"] is True
        assert r_ad["backprop_steps"] == 39000
        assert r_el["train_wall_sec"] < r_ad["train_wall_sec"] / 1.5, "eL must be >1.5x faster than AdamW"

    assert frz[0]["init_hash"] == adamw[0]["init_hash"] == eq["init_hash"]
    assert eq["backprop_steps"] == 0 and eq["zero_grad_verified"] is True

    # No NaN or Inf in any main run curve
    for r in runs + [eq]:
        assert math.isfinite(r["final_val_ce"]) and math.isfinite(r["final_val_top1"])
        for pt in r["curve"]:
            assert math.isfinite(pt["val_ce"]) and math.isfinite(pt["train_ce"])
            if "tr_accept_rate" in pt:
                assert pt["tr_accept_rate"] == 1.0, f"Unexpected rollback in {r['label']} ep={pt['epoch']}"

    # Non-trivial trunk learning vs frozen control
    frz_top1 = frz[0]["final_val_top1"]
    el_mean = sum(r["final_val_top1"] for r in el) / len(el)
    ad_mean = sum(r["final_val_top1"] for r in adamw) / len(adamw)
    speedup = sum(r["ms_per_step"] for r in adamw) / sum(r["ms_per_step"] for r in el)
    assert el_mean > frz_top1 + 15.0, f"eL ({el_mean:.2f}%) must clearly beat frozen trunk ({frz_top1:.2f}%)"

    print(
        f"OK verify_cifar100_vit: frozen={frz_top1:.2f}%, eL={el_mean:.2f}% (0 BP, {speedup:.2f}x faster), "
        f"eL_eqtime({eq['epochs']}ep)={eq['final_val_top1']:.2f}%, AdamW={ad_mean:.2f}%, 0 NaN."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
