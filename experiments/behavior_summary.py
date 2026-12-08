"""Validate the full paired design, assemble rows and compute seed-level contrasts."""

import argparse
import json
import math
import random
from itertools import product
from pathlib import Path
from statistics import fmean

from behavior import NAMES, TASKS


def contrast(diffs):
    n = len(diffs)
    rng = random.Random(3701)
    means = sorted(fmean(rng.choices(diffs, k=n)) for _ in range(10000))
    threshold = abs(sum(diffs)) - 1e-12
    p = (
        sum(
            abs(sum(s * d for s, d in zip(signs, diffs, strict=True))) >= threshold
            for signs in product((-1, 1), repeat=n)
        )
        / 2**n
    )
    return {
        "gain": fmean(diffs),
        "ci95": [means[249], means[9749]],
        "flip_p": p,
        "by_seed": diffs,
    }


def read(path):
    if path.is_dir():
        return [
            r
            for file in sorted(path.glob("*.json"))
            for r in json.loads(file.read_text())
        ]
    return [json.loads(line) for line in path.read_text().splitlines()]


def summarize(rows, followup=False, transfer=False):
    dataset = "fashion" if transfer else "mnist"
    seeds = range(7201, 7211) if followup else range(6201, 6211)
    target = "ray" if followup else "output"
    controls = ("pair", "output") if followup else ("pair", "additive")
    common = ["pair", "additive", "output", "trace"]
    if followup:
        common = ["pair", "output", "ray", "ray_trace", "ray_add"]
    tasks = ["mnist", "marked"]
    specs = list(product(["mnist"], NAMES, [0, 3, 1], seeds)) + list(
        product(["marked"], TASKS, [0], seeds)
    )

    if transfer:
        seeds = range(8201, 8211)
        tasks = ["fashion"]
        specs = list(product(tasks, NAMES, [0, 3, 1], seeds))
        target = "ray"
        controls = ("pair", "pair_wide")
        common = ["pair", "pair_wide", "pair_extra", "ray_add", "ray"]

    def arms(levels):
        return common + ([] if levels or transfer else ["original"])

    mapping = {
        (r["task"], r["model"], r["levels"], r["seed"], r["arm"]): r for r in rows
    }
    assert len(mapping) == len(rows)
    assert set(mapping) == {(*spec, arm) for spec in specs for arm in arms(spec[2])}
    for spec in specs:
        group = [mapping[(*spec, arm)] for arm in arms(spec[2])]
        assert (
            len(
                {
                    (
                        r["init_hash"],
                        r["initial_ce"],
                        r["initial_hits"],
                        r["weights"],
                        r["edits"] / (2 if r["arm"] == "pair_wide" else 1),
                    )
                    for r in group
                }
            )
            == 1
        )
        for r in group:
            assert (
                r["calls"] == (1216 if r["arm"] == "pair_extra" else 960)
                and 0 <= r["hits"] <= 1000
                and math.isfinite(r["final_ce"])
            )
            assert r["train_s"] > 0 and sum(r["merge_wins"]) <= 64

    def metrics(group):
        n = len(group)
        return {
            "n": n,
            "ce": fmean(r["final_ce"] for r in group),
            "accuracy_pct": fmean(r["hits"] / 10 for r in group),
            "seconds": fmean(r["train_s"] for r in group),
            "second_wins": sum(r["merge_wins"][1] for r in group),
            "merge_win_rate": sum(sum(r["merge_wins"]) for r in group) / (64 * n),
            "mae": fmean(r["prediction_mae"] for r in group)
            if group[0]["prediction_mae"] is not None
            else None,
        }

    def delta(task, ctrl):
        return [
            fmean(
                mapping[(*s, ctrl)]["final_ce"] - mapping[(*s, target)]["final_ce"]
                for s in specs
                if s[0] == task and s[3] == seed
            )
            for seed in seeds
        ]

    tests = {c: contrast(delta(dataset, c)) for c in controls}
    low, high = sorted(controls, key=lambda k: tests[k]["flip_p"])
    tests[low]["holm_p"] = min(1, 2 * tests[low]["flip_p"])
    tests[high]["holm_p"] = max(tests[low]["holm_p"], tests[high]["flip_p"])
    detail = []
    for task in tasks:
        for levels in [0, 3, 1] if task == dataset else [0]:
            for model in [None, *(NAMES if task == dataset else TASKS)]:
                group = [
                    r
                    for r in rows
                    if r["task"] == task
                    and r["levels"] == levels
                    and (not model or r["model"] == model)
                ]
                detail.append(
                    {
                        "task": task,
                        "levels": levels,
                        "model": model,
                        "arms": {
                            arm: metrics([r for r in group if r["arm"] == arm])
                            for arm in arms(levels)
                        },
                    }
                )
    return {
        "runs": len(rows),
        "train_forwards": sum(r["calls"] for r in rows),
        "target": target,
        "primary_ce_gain": tests,
        "marked_ce_gain": {}
        if transfer
        else {c: contrast(delta("marked", c)) for c in controls},
        dataset: {
            arm: metrics([r for r in rows if r["task"] == dataset and r["arm"] == arm])
            for arm in common
        },
        "panels": detail,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--followup", action="store_true")
    modes.add_argument("--transfer", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    rows = read(args.data)
    summary = summarize(rows, args.followup, args.transfer)
    args.out.with_suffix(".json").write_text(
        json.dumps(summary, allow_nan=False, indent=2) + "\n"
    )
    if args.data.is_dir():
        args.out.with_suffix(".jsonl").write_text(
            "".join(
                json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n"
                for r in rows
            )
        )
    for k in (
        "primary_ce_gain",
        "fashion" if args.transfer else "mnist",
        "marked_ce_gain",
    ):
        print(k, summary[k])
