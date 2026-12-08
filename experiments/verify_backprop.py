"""Check backprop calibration and main aggregates, figure, and optional deterministic replay."""

import argparse
import json
from pathlib import Path

from backprop_figure import svg
from backprop_summary import read, summarize_calibration, summarize_main

ROOT = Path(__file__).resolve().parents[1] / "results"


def stable_map(rows, key_fields):
    return {
        tuple(r[k] for k in key_fields): {k: v for k, v in r.items() if k != "train_s"}
        for r in rows
    }


def verify(replay_cal=None, replay_main=None):
    cal_rows = read(ROOT / "backprop_calibration.jsonl")
    main_rows = read(ROOT / "backprop.jsonl")
    selected, cal_summary = summarize_calibration(cal_rows)
    main_summary = summarize_main(main_rows, selected)

    saved_cal = json.loads((ROOT / "backprop_calibration.json").read_text())
    saved_main = json.loads((ROOT / "backprop.json").read_text())
    assert cal_summary == saved_cal, "backprop_calibration.json aggregate changed"
    assert main_summary == saved_main, "backprop.json aggregate changed"

    if replay_cal is not None:
        fresh_cal = read(replay_cal)
        summarize_calibration(fresh_cal)
        before = stable_map(cal_rows, ("task", "model", "seed", "arm", "radius", "lr"))
        after = stable_map(fresh_cal, ("task", "model", "seed", "arm", "radius", "lr"))
        assert before == after, "calibration replay mismatch"
        print("backprop_calibration replay matched", len(fresh_cal), "runs")

    if replay_main is not None:
        fresh_main = read(replay_main)
        summarize_main(fresh_main, selected)
        before = stable_map(main_rows, ("task", "model", "seed", "arm"))
        after = stable_map(fresh_main, ("task", "model", "seed", "arm"))
        assert before == after, "main replay mismatch"
        print("backprop main replay matched", len(fresh_main), "runs")

    assert (ROOT / "backprop.svg").read_text() == svg(), "backprop.svg mismatch"
    print(
        f"backprop validated: {len(cal_rows)} calibration runs, {len(main_rows)} main runs, figure matched."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-cal", type=Path)
    parser.add_argument("--replay-main", type=Path)
    args = parser.parse_args()
    verify(args.replay_cal, args.replay_main)
