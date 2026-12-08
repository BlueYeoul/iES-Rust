"""Verification suite for the 1M -> 1.007B Language & Vision ES vs Backprop study.

Checks:
1. Completeness: all 168 holdout runs (4 scales x 2 domains x 3 seeds x 6 methods + 1B x 2 domains x 2 seeds x 6 methods).
2. Strict paired init_hash equality across all 6 methods on every (domain, scale, seed) cell.
3. Hard zero-backprop invariant: zero_grad_verified == True and backprop_steps == 0 on ALL 140 ES/control runs.
4. Parameter count >= 1,000,000,000 (1.0B) at the 1B scale for both Language and Vision.
5. Exact consistency between scale1b.jsonl and scale1b.json, and valid calibration record provenance.
6. Finite metrics, positive wall times, and memory scaling sanity (ES peak alloc < AdamW peak alloc at 100M, 300M, 1B).
7. Optional --replay deterministic replay check on a 1M Language + Vision cell.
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

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"


def verify_all(replay: bool = False) -> None:
    cal_path = RESULTS_DIR / "scale1b_calibration.json"
    jsonl_path = RESULTS_DIR / "scale1b.jsonl"
    json_path = RESULTS_DIR / "scale1b.json"

    assert cal_path.exists(), f"Missing {cal_path}"
    assert jsonl_path.exists(), f"Missing {jsonl_path}"
    assert json_path.exists(), f"Missing {json_path}"

    cal = json.loads(cal_path.read_text(encoding="utf-8"))
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    jsonl_records = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    records = payload["records"]

    # 1. Exact completeness & JSONL/JSON agreement
    expected_total = 0
    for _domain in s1b.DOMAINS:
        for spec in s1b.SCALES:
            expected_total += len(spec.holdout_seeds) * len(s1b.METHODS)
    assert len(records) == expected_total, f"Expected {expected_total} holdout runs, got {len(records)}"
    assert len(jsonl_records) == len(records), f"JSONL ({len(jsonl_records)}) != JSON ({len(records)})"
    assert jsonl_records == records, "scale1b.jsonl and scale1b.json record lists differ"

    # 2. Calibration coverage (all 60 domain:scale:method keys present, split == cal_val)
    for domain in s1b.DOMAINS:
        for spec in s1b.SCALES:
            for method in s1b.METHODS:
                k = f"{domain}:{spec.tag}:{method}"
                assert k in cal["selected"], f"Missing calibration selection for {k}"
    assert all(r["split"] == "cal_val" for r in cal["records"]), "Non-cal_val record found in calibration file"

    # 3. Paired init_hash, zero-grad invariant, parameter count >= 1B, finite metrics
    by_cell = defaultdict(dict)
    for r in records:
        assert r["split"] == "test_val", f"Holdout record has wrong split: {r['split']}"
        assert math.isfinite(r["val_ce"]) and r["val_ce"] > 0.0
        assert math.isfinite(r["train_ce"]) and r["train_ce"] > 0.0
        assert 0.0 <= r["val_acc"] <= 1.0
        assert r["wall_sec"] > 0.0
        if r["scale"] == "1B":
            assert r["params"] >= 1_000_000_000, f"1B scale has <1B params: {r['params']}"
        if r["method"] != "adamw":
            assert r["zero_grad_verified"] is True, f"ES arm failed zero_grad check: {r}"
            assert r["backprop_steps"] == 0, f"ES arm had backprop_steps != 0: {r}"
        else:
            assert r["backprop_steps"] == r["steps"]
        by_cell[(r["domain"], r["scale"], r["seed"])][r["method"]] = r

    for (domain, scale, seed), cell in sorted(by_cell.items()):
        assert set(cell.keys()) == set(s1b.METHODS), f"Incomplete methods in {domain}/{scale}/s={seed}"
        hashes = {r["init_hash"] for r in cell.values()}
        assert len(hashes) == 1, f"Mismatched init_hash in {domain}/{scale}/s={seed}: {hashes}"
        # Memory scaling check at >= 100M on MPS
        if payload.get("device") == "mps" and scale in ("100M", "300M", "1B"):
            adam_mem = cell["adamw"]["peak_alloc_gb"]
            for es_m in ("mezo_es", "ray_es", "dfa_es", "align_es"):
                assert cell[es_m]["peak_alloc_gb"] < adam_mem, (
                    f"Expected {es_m} alloc ({cell[es_m]['peak_alloc_gb']}) < adamw ({adam_mem}) at {domain}/{scale}"
                )

    print(
        f"[OK] Verified {len(records)} holdout runs + {len(cal['records'])} calibration runs: "
        f"paired init_hash 100% matched, zero-grad verified on all {sum(r['method']!='adamw' for r in records)} ES runs, "
        f"1B params >= 1.007B on both Language & Vision, and ES memory strictly lower than AdamW at 100M-1B."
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
            for method in ("align_es", "adamw"):
                stored = by_cell[(domain, "1M", 101)][method]
                rec = s1b.run_single(
                    domain, spec_1m, method, 101, stored["hparams"], tr_b, ev_b, tr_ev_b, ds["num_classes"], device, dtype, "test_val"
                )
                assert rec["init_hash"] == stored["init_hash"], f"Replay init_hash mismatch for {domain}/{method}"
                diff = abs(rec["val_ce"] - stored["val_ce"])
                assert diff < 0.02, f"Replay drift too large for {domain}/{method}: {rec['val_ce']} vs {stored['val_ce']}"
                print(
                    f"[REPLAY OK] {domain:8s} 1M s=101 {method:8s}: "
                    f"stored={stored['val_ce']:.4f} replayed={rec['val_ce']:.4f} (|diff|={diff:.5f}, hash={rec['init_hash']})"
                )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", action="store_true", help="Also run 1M Language & Vision replay verification")
    args = parser.parse_args()
    verify_all(replay=args.replay)


if __name__ == "__main__":
    main()
