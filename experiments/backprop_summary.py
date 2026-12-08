"""Validate calibration and paired main runs, assemble JSONL/JSON, and compute contrasts."""

import argparse
import json
import math
import random
from itertools import product
from pathlib import Path
from statistics import fmean

from backprop import (
    CAL_SEEDS,
    LRS,
    MAIN_SEEDS,
    RADII,
    all_cells,
    select_hparams,
)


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
        "mean": fmean(diffs),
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


def validate_row(r, expected_eval_n):
    arm = r["arm"]
    if arm == "ray":
        assert (
            r["updates"] == 64
            and r["forwards"] == 960
            and r["backwards"] == 0
            and r["nominal_units"] == 960
            and r["radius"] in RADII
            and r["lr"] is None
            and sum(r["merge_wins"]) <= 64
        )
    elif arm == "adamw_64":
        assert (
            r["updates"] == 64
            and r["forwards"] == 64
            and r["backwards"] == 64
            and r["nominal_units"] == 192
            and r["lr"] in LRS
            and r["radius"] is None
        )
    elif arm == "adamw_320":
        assert (
            r["updates"] == 320
            and r["forwards"] == 320
            and r["backwards"] == 320
            and r["nominal_units"] == 960
            and r["lr"] in LRS
            and r["radius"] is None
        )
    else:
        raise AssertionError(f"unexpected arm {arm}")
    assert r["eval_n"] == expected_eval_n
    assert 0 <= r["hits"] <= expected_eval_n
    assert math.isfinite(r["initial_ce"]) and math.isfinite(r["final_ce"])
    assert r["train_s"] > 0


def summarize_calibration(cal_rows):
    cells = all_cells()
    mapping = {}
    for r in cal_rows:
        hp = r["radius"] if r["arm"] == "ray" else r["lr"]
        key = (r["task"], r["model"], r["seed"], r["arm"], hp)
        assert key not in mapping
        mapping[key] = r
    expected_keys = {
        (task, model, seed, arm, hp)
        for task, model in cells
        for seed in CAL_SEEDS
        for arm, grid in (("ray", RADII), ("adamw_64", LRS), ("adamw_320", LRS))
        for hp in grid
    }
    assert set(mapping) == expected_keys
    for task, model in cells:
        ev_n = 1000 if task == "marked" else 500
        for seed in CAL_SEEDS:
            group = [
                mapping[(task, model, seed, arm, hp)]
                for arm, grid in (("ray", RADII), ("adamw_64", LRS), ("adamw_320", LRS))
                for hp in grid
            ]
            assert (
                len(
                    {
                        (r["init_hash"], r["initial_ce"], r["initial_hits"], r["weights"])
                        for r in group
                    }
                )
                == 1
            )
            for r in group:
                validate_row(r, ev_n)

    selected, grid_table = select_hparams(cal_rows)
    return selected, {
        "runs": len(cal_rows),
        "seeds": list(CAL_SEEDS),
        "radii": list(RADII),
        "learning_rates": list(LRS),
        "cells": grid_table,
    }


def summarize_main(main_rows, selected):
    cells = all_cells()
    arms = ("ray", "adamw_64", "adamw_320")
    mapping = {(r["task"], r["model"], r["seed"], r["arm"]): r for r in main_rows}
    assert len(mapping) == len(main_rows)
    expected = {
        (task, model, seed, arm)
        for task, model in cells
        for seed in MAIN_SEEDS
        for arm in arms
    }
    assert set(mapping) == expected

    for task, model in cells:
        cfg = selected[(task, model)]
        for seed in MAIN_SEEDS:
            group = [mapping[(task, model, seed, arm)] for arm in arms]
            assert (
                len(
                    {
                        (r["init_hash"], r["initial_ce"], r["initial_hits"], r["weights"])
                        for r in group
                    }
                )
                == 1
            )
            for r in group:
                validate_row(r, 1000)
                hp = r["radius"] if r["arm"] == "ray" else r["lr"]
                assert hp == cfg[r["arm"]], f"hparam mismatch for {task}/{model}/{r['arm']}"

    def metrics(group):
        return {
            "n": len(group),
            "ce": fmean(r["final_ce"] for r in group),
            "accuracy_pct": fmean(100.0 * r["hits"] / r["eval_n"] for r in group),
            "seconds": fmean(r["train_s"] for r in group),
            "updates": group[0]["updates"],
            "forwards": group[0]["forwards"],
            "backwards": group[0]["backwards"],
            "nominal_units": group[0]["nominal_units"],
        }

    def ce_diffs(task_filter, budget):
        subset = [c for c in cells if c[0] in task_filter]
        return [
            fmean(
                mapping[(t, m, seed, budget)]["final_ce"]
                - mapping[(t, m, seed, "ray")]["final_ce"]
                for t, m in subset
            )
            for seed in MAIN_SEEDS
        ]

    def acc_diffs(task_filter, budget):
        subset = [c for c in cells if c[0] in task_filter]
        return [
            fmean(
                (mapping[(t, m, seed, budget)]["hits"] - mapping[(t, m, seed, "ray")]["hits"])
                / 10.0
                for t, m in subset
            )
            for seed in MAIN_SEEDS
        ]

    budgets = ("adamw_64", "adamw_320")
    primary = {b: contrast(ce_diffs(("mnist", "fashion"), b)) for b in budgets}
    low, high = sorted(budgets, key=lambda k: primary[k]["flip_p"])
    primary[low]["holm_p"] = min(1.0, 2.0 * primary[low]["flip_p"])
    primary[high]["holm_p"] = max(primary[low]["holm_p"], primary[high]["flip_p"])

    by_task_ce = {
        label: {b: contrast(ce_diffs(tasks, b)) for b in budgets}
        for label, tasks in (
            ("images_20", ("mnist", "fashion")),
            ("mnist", ("mnist",)),
            ("fashion", ("fashion",)),
            ("marked", ("marked",)),
        )
    }
    by_task_acc = {
        label: {b: contrast(acc_diffs(tasks, b)) for b in budgets}
        for label, tasks in (
            ("images_20", ("mnist", "fashion")),
            ("mnist", ("mnist",)),
            ("fashion", ("fashion",)),
            ("marked", ("marked",)),
        )
    }

    overall = {
        label: {
            arm: metrics([r for r in main_rows if r["task"] in tasks and r["arm"] == arm])
            for arm in arms
        }
        for label, tasks in (
            ("images_20", ("mnist", "fashion")),
            ("mnist", ("mnist",)),
            ("fashion", ("fashion",)),
            ("marked", ("marked",)),
        )
    }

    per_cell = []
    regressions = {"adamw_64": [], "adamw_320": []}
    for task, model in cells:
        cfg = selected[(task, model)]
        arm_stats = {
            arm: metrics([mapping[(task, model, s, arm)] for s in MAIN_SEEDS])
            for arm in arms
        }
        cell_entry = {
            "task": task,
            "model": model,
            "weights": mapping[(task, model, MAIN_SEEDS[0], "ray")]["weights"],
            "selected": cfg,
            "arms": arm_stats,
            "diffs_vs_ray": {},
        }
        for b in budgets:
            ce_d = [
                mapping[(task, model, s, b)]["final_ce"]
                - mapping[(task, model, s, "ray")]["final_ce"]
                for s in MAIN_SEEDS
            ]
            acc_d = [
                (mapping[(task, model, s, b)]["hits"] - mapping[(task, model, s, "ray")]["hits"])
                / 10.0
                for s in MAIN_SEEDS
            ]
            mean_ce_d = fmean(ce_d)
            mean_acc_d = fmean(acc_d)
            adamw_ce_wins = sum(1 for d in ce_d if d < 0)
            adamw_acc_wins = sum(1 for d in acc_d if d > 0)
            cell_entry["diffs_vs_ray"][b] = {
                "ce_diff": mean_ce_d,
                "acc_diff_pct": mean_acc_d,
                "adamw_lower_ce_seeds": adamw_ce_wins,
                "adamw_higher_acc_seeds": adamw_acc_wins,
            }
            if mean_ce_d > 0 or mean_acc_d < 0:
                regressions[b].append(
                    {
                        "task": task,
                        "model": model,
                        "ce_diff": mean_ce_d,
                        "acc_diff_pct": mean_acc_d,
                    }
                )
        per_cell.append(cell_entry)

    return {
        "runs": len(main_rows),
        "seeds": list(MAIN_SEEDS),
        "sign_convention": "adamw_ce - es_ce (negative favors AdamW); adamw_acc_pct - es_acc_pct (positive favors AdamW)",
        "primary_ce_diff": primary,
        "by_task_ce_diff": by_task_ce,
        "by_task_acc_diff_pct": by_task_acc,
        "overall": overall,
        "regressions_vs_es": regressions,
        "cells": per_cell,
    }


def write_jsonl(path, rows):
    path.write_text(
        "".join(json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n" for r in rows)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("main_data", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    cal_rows = read(args.calibration)
    main_rows = read(args.main_data)
    selected, cal_summary = summarize_calibration(cal_rows)
    main_summary = summarize_main(main_rows, selected)

    cal_stem = args.out.with_name(args.out.stem + "_calibration")
    cal_stem.with_suffix(".json").write_text(
        json.dumps(cal_summary, allow_nan=False, indent=2) + "\n"
    )
    args.out.with_suffix(".json").write_text(
        json.dumps(main_summary, allow_nan=False, indent=2) + "\n"
    )
    if args.calibration.is_dir():
        write_jsonl(cal_stem.with_suffix(".jsonl"), cal_rows)
    if args.main_data.is_dir():
        write_jsonl(args.out.with_suffix(".jsonl"), main_rows)

    print("Primary (20 image cells, AdamW CE - ES CE):")
    for b, stats in main_summary["primary_ce_diff"].items():
        print(
            f"  {b:9s}: mean={stats['mean']:+.4f}, 95% CI=[{stats['ci95'][0]:+.4f}, {stats['ci95'][1]:+.4f}], "
            f"flip_p={stats['flip_p']:.6f}, holm_p={stats['holm_p']:.6f}"
        )
    print("\nOverall by task:")
    for label, arms in main_summary["overall"].items():
        print(f"  {label}:")
        for arm, m in arms.items():
            print(
                f"    {arm:9s}: CE={m['ce']:.4f}, acc={m['accuracy_pct']:.2f}%, "
                f"time={m['seconds']:.4f}s, updates={m['updates']}, fwd={m['forwards']}, bwd={m['backwards']}"
            )
    print("\nRegressions vs ES:", main_summary["regressions_vs_es"])


if __name__ == "__main__":
    main()
