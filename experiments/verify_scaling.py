"""Verify scaling calibration, main aggregates, figure, and optional deterministic replay."""

import argparse
import json
from pathlib import Path

from scaling_figure import svg
from scaling_summary import read, summarize_calibration, summarize_main

ROOT = Path(__file__).resolve().parents[1] / "results"


def stable_map(rows, key_fields):
    return {
        tuple(r[k] for k in key_fields): {k: v for k, v in r.items() if k != "train_s"}
        for r in rows
    }


def verify(replay_cal=None, replay_main=None):
    cal_rows = read(ROOT / "scaling_calibration.jsonl")
    main_rows = read(ROOT / "scaling.jsonl")
    selected, cal_summary = summarize_calibration(cal_rows)
    main_summary = summarize_main(main_rows, selected)

    assert cal_summary == json.loads((ROOT / "scaling_calibration.json").read_text())
    assert main_summary == json.loads((ROOT / "scaling.json").read_text())

    if replay_cal is not None:
        fresh_cal = read(replay_cal)
        summarize_calibration(fresh_cal)
        keys = ("dataset", "d", "depth", "budget", "n_train", "seed", "arm", "lr", "rho")
        assert stable_map(cal_rows, keys) == stable_map(fresh_cal, keys)
        print("scaling_calibration replay matched", len(fresh_cal), "runs")

    if replay_main is not None:
        fresh_main = read(replay_main)
        summarize_main(fresh_main, selected)
        keys = ("dataset", "d", "depth", "budget", "n_train", "seed", "arm")
        assert stable_map(main_rows, keys) == stable_map(fresh_main, keys)
        print("scaling main replay matched", len(fresh_main), "runs")

    assert (ROOT / "scaling.svg").read_text() == svg(), "scaling.svg mismatch"
    print(
        f"scaling validated: {len(cal_rows)} calibration runs, {len(main_rows)} main runs, figure matched."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-cal", type=Path)
    parser.add_argument("--replay-main", type=Path)
    args = parser.parse_args()
    verify(args.replay_cal, args.replay_main)
