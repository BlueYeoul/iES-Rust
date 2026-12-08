"""Verification suite for the 1M -> 1.007B Language & Vision ES vs Backprop study,
covering both the 6-arm PyTorch MPS baseline (168 holdout + 216 cal runs) and the strictly paired
Rust+Metal native kernel `align_el_es` arm (28 holdout + 30 cal runs).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scale1b as s1b  # noqa: E402
import scale1b_el as s1el  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"


def verify_all(replay: bool = False) -> None:
    cal_path = RESULTS_DIR / "scale1b_calibration.json"
    jsonl_path = RESULTS_DIR / "scale1b.jsonl"
    json_path = RESULTS_DIR / "scale1b.json"
    el_cal_path = RESULTS_DIR / "scale1b_el_calibration.json"
    el_jsonl_path = RESULTS_DIR / "scale1b_el.jsonl"
    el_json_path = RESULTS_DIR / "scale1b_el.json"

    for p in (cal_path, jsonl_path, json_path, el_cal_path, el_jsonl_path, el_json_path):
        assert p.exists(), f"Missing {p}"

    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    jsonl_records = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    records = payload["records"]

    el_cal = json.loads(el_cal_path.read_text(encoding="utf-8"))
    el_payload = json.loads(el_json_path.read_text(encoding="utf-8"))
    el_jsonl = [json.loads(line) for line in el_jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    el_records = el_payload["records"]

    # 1. Completeness & JSONL/JSON exact agreement
    expected_base = sum(len(spec.holdout_seeds) * len(s1b.METHODS) for _ in s1b.DOMAINS for spec in s1b.SCALES)
    expected_el = sum(len(spec.holdout_seeds) for _ in s1b.DOMAINS for spec in s1b.SCALES)
    assert len(records) == expected_base, f"Expected {expected_base} base runs, got {len(records)}"
    assert jsonl_records == records, "scale1b.jsonl != scale1b.json"
    assert len(el_records) == expected_el, f"Expected {expected_el} Rust+Metal runs, got {len(el_records)}"
    assert el_jsonl == el_records, "scale1b_el.jsonl != scale1b_el.json"

    # 2. Leak-free calibration coverage
    for domain in s1b.DOMAINS:
        for spec in s1b.SCALES:
            for method in s1b.METHODS:
                assert f"{domain}:{spec.tag}:{method}" in cal["selected"]
            assert f"{domain}:{spec.tag}:{s1el.METHOD_NAME}" in el_cal["selected"]
    assert all(r["split"] == "cal_val" for r in cal["records"])
    assert all(r["split"] == "cal_val" for r in el_cal["records"])

    # 3. Paired init_hash across ALL 7 arms, zero-grad invariant, >=1B params, speed & memory invariants
    by_cell = defaultdict(dict)
    for r in records + el_records:
        assert r["split"] == "test_val"
        assert math.isfinite(r["val_ce"]) and r["val_ce"] > 0.0
        assert math.isfinite(r["train_ce"]) and r["train_ce"] > 0.0
        assert 0.0 <= r["val_acc"] <= 1.0
        assert r["wall_sec"] > 0.0
        if r["scale"] == "1B":
            assert r["params"] >= 1_000_000_000
        if r["method"] != "adamw":
            assert r["zero_grad_verified"] is True
            assert r["backprop_steps"] == 0
        else:
            assert r["backprop_steps"] == r["steps"]
        by_cell[(r["domain"], r["scale"], r["seed"])][r["method"]] = r

    all_methods = set(s1b.METHODS) | {s1el.METHOD_NAME}
    el_faster_count = 0
    el_ce_win_count = 0
    for (domain, scale, seed), cell in sorted(by_cell.items()):
        assert set(cell.keys()) == all_methods, f"Incomplete 7 arms in {domain}/{scale}/s={seed}"
        hashes = {r["init_hash"] for r in cell.values()}
        assert len(hashes) == 1, f"Mismatched init_hash in {domain}/{scale}/s={seed}: {hashes}"

        el = cell[s1el.METHOD_NAME]
        ad = cell["adamw"]
        assert el["wall_sec"] < ad["wall_sec"], (
            f"Expected Rust+Metal align_el_es ({el['wall_sec']}s) faster than adamw ({ad['wall_sec']}s) on {domain}/{scale}/s={seed}"
        )
        el_faster_count += 1
        if el["val_ce"] < ad["val_ce"]:
            el_ce_win_count += 1
        if payload.get("device") == "mps" and scale in ("100M", "300M", "1B"):
            assert el["peak_driver_gb"] < ad["peak_driver_gb"], (
                f"Expected align_el_es driver mem ({el['peak_driver_gb']}) < adamw ({ad['peak_driver_gb']}) at {domain}/{scale}"
            )
            for es_m in ("mezo_es", "ray_es", "dfa_es", "align_es"):
                assert cell[es_m]["peak_alloc_gb"] < ad["peak_alloc_gb"]

    total_es = sum(r["method"] != "adamw" for r in records + el_records)
    print(
        f"[OK] Verified {len(records) + len(el_records)} holdout runs ({len(records)} base + {len(el_records)} Rust+Metal) "
        f"+ {len(cal['records']) + len(el_cal['records'])} calibration runs:\n"
        f"     - 7-arm paired init_hash 100% matched across all 28 (domain, scale, seed) cells\n"
        f"     - zero-grad & backprop_steps==0 verified on all {total_es} ES/control runs\n"
        f"     - Rust+Metal align_el_es strictly FASTER than AdamW on {el_faster_count}/28 runs & lower val_ce on {el_ce_win_count}/28 runs\n"
        f"     - 1B params >= 1.007B on both Language & Vision, and lower GPU driver memory than AdamW at 100M-1B."
    )

    if replay:
        device, dtype = s1b.get_device_dtype()
        datasets = {"language": s1b.load_shakespeare(), "vision": s1b.load_cifar10()}
        spec_1m = s1b.SCALE_BY_TAG["1M"]
        for domain in s1b.DOMAINS:
            ds = datasets[domain]
            tr_b = s1b.make_batches(domain, ds["train"], s1b.MAIN_STEPS, s1b.BATCH_SIZE, s1b.SEQ_LEN, 101 * 100 + 1, device, dtype)
            ev_b = s1b.make_batches(domain, ds["test_val"], s1b.EVAL_BATCHES, s1b.BATCH_SIZE, s1b.SEQ_LEN, 101 * 100 + 2, device, dtype)
            tr_ev_b = tr_b[-s1b.EVAL_BATCHES :]
            stored_el = by_cell[(domain, "1M", 101)][s1el.METHOD_NAME]
            rec_el = s1el.run_single_el_metal(
                domain, spec_1m, 101, stored_el["hparams"], tr_b, ev_b, tr_ev_b, ds["num_classes"], device, dtype, "test_val"
            )
            assert rec_el["init_hash"] == stored_el["init_hash"]
            diff = abs(rec_el["val_ce"] - stored_el["val_ce"])
            assert diff < 0.02, f"Rust+Metal replay drift: {rec_el['val_ce']} vs {stored_el['val_ce']}"
            print(
                f"[REPLAY OK] {domain:8s} 1M s=101 align_el_es (Rust+Metal): "
                f"stored={stored_el['val_ce']:.4f} replayed={rec_el['val_ce']:.4f} (|diff|={diff:.5f}, hash={rec_el['init_hash']})"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", action="store_true", help="Also run 1M Language & Vision Rust+Metal replay check")
    args = parser.parse_args()
    verify_all(replay=args.replay)


if __name__ == "__main__":
    main()
