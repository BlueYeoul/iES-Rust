"""Validate calibration and paired main runs of `bb_es`, `lhl_es`, `frozen_lh` against `backprop.jsonl`."""

import argparse
import json
import math
import random
from itertools import product
from pathlib import Path
from statistics import fmean

from backprop import CAL_SEEDS, MAIN_SEEDS, all_cells
from es_push import ARMS, BUDGET_FWDS, HEAD_LRS, TRUNK_RADII, grid_for, select_hparams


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


def holm(tests):
    keys = sorted(tests, key=lambda k: tests[k]["flip_p"])
    m = len(keys)
    prev = 0.0
    for idx, k in enumerate(keys):
        adj = min(1.0, max(prev, (m - idx) * tests[k]["flip_p"]))
        tests[k]["holm_p"] = adj
        prev = adj


def read(path):
    if path.is_dir():
        return [
            r for file in sorted(path.glob("*.json")) for r in json.loads(file.read_text())
        ]
    return [json.loads(line) for line in path.read_text().splitlines()]


def validate_row(r, expected_eval_n):
    assert r["arm"] in ARMS
    assert r["head_lr"] in HEAD_LRS
    assert r["trunk_radius"] is None or r["trunk_radius"] in TRUNK_RADII
    assert 0 < r["forwards"] <= BUDGET_FWDS
    assert r["backwards"] == 0 and r["updates"] > 0
    assert r["eval_n"] == expected_eval_n
    assert 0 <= r["hits"] <= expected_eval_n
    assert 0 <= r["train_hits"] <= r["train_n"]
    assert math.isfinite(r["final_ce"]) and math.isfinite(r["train_ce"])
    assert r["train_s"] > 0


def summarize_calibration(cal_rows):
    cells = all_cells()
    mapping = {}
    for r in cal_rows:
        key = (r["task"], r["model"], r["seed"], r["arm"], r["head_lr"], r["trunk_radius"])
        assert key not in mapping
        mapping[key] = r
    expected = {
        (
            task,
            model,
            seed,
            arm,
            lr,
            None if (arm == "frozen_lh" or model == "Linear") else rad,
        )
        for task, model in cells
        for seed in CAL_SEEDS
        for arm in ARMS
        for lr, rad in grid_for(model, arm)
    }
    assert set(mapping) == expected
    for task, model in cells:
        ev_n = 1000 if task == "marked" else 500
        for seed in CAL_SEEDS:
            group = [
                mapping[
                    (
                        task,
                        model,
                        seed,
                        arm,
                        lr,
                        None if (arm == "frozen_lh" or model == "Linear") else rad,
                    )
                ]
                for arm in ARMS
                for lr, rad in grid_for(model, arm)
            ]
            assert len({(r["init_hash"], r["initial_ce"], r["weights"]) for r in group}) == 1
            for r in group:
                validate_row(r, ev_n)

    selected, grid_table = select_hparams(cal_rows)
    return selected, {
        "runs": len(cal_rows),
        "seeds": list(CAL_SEEDS),
        "head_lrs": list(HEAD_LRS),
        "trunk_radii": list(TRUNK_RADII),
        "cells": grid_table,
    }


def summarize_main(main_rows, backprop_rows, selected):
    cells = all_cells()
    es_map = {(r["task"], r["model"], r["seed"], r["arm"]): r for r in main_rows}
    bp_map = {(r["task"], r["model"], r["seed"], r["arm"]): r for r in backprop_rows}
    assert len(es_map) == len(main_rows)
    expected = {
        (task, model, seed, arm)
        for task, model in cells
        for seed in MAIN_SEEDS
        for arm in ARMS
    }
    assert set(es_map) == expected

    all_arms = ("ray", "bb_es", "frozen_lh", "lhl_es", "adamw_64", "adamw_320")
    combined = {}
    for task, model in cells:
        cfg = selected[(task, model)]
        for seed in MAIN_SEEDS:
            bp_group = [bp_map[(task, model, seed, a)] for a in ("ray", "adamw_64", "adamw_320")]
            es_group = [es_map[(task, model, seed, a)] for a in ARMS]
            for r in es_group:
                validate_row(r, 1000)
                exp_lr, exp_r = cfg[r["arm"]]
                exp_r = None if (r["arm"] == "frozen_lh" or model == "Linear") else exp_r
                assert r["head_lr"] == exp_lr and r["trunk_radius"] == exp_r
            # Exact paired verification against results/backprop.jsonl!
            assert (
                len(
                    {
                        (r["init_hash"], r["initial_ce"], r["initial_hits"], r["weights"])
                        for r in (*bp_group, *es_group)
                    }
                )
                == 1
            ), f"init_hash/initial_ce mismatch vs backprop.jsonl for {task}/{model}/{seed}"
            for r in (*bp_group, *es_group):
                combined[(task, model, seed, r["arm"])] = r

    def metrics(group):
        base = {
            "n": len(group),
            "ce": fmean(r["final_ce"] for r in group),
            "accuracy_pct": fmean(100.0 * r["hits"] / r["eval_n"] for r in group),
            "seconds": fmean(r["train_s"] for r in group),
            "forwards": fmean(r["forwards"] for r in group),
            "updates": fmean(r["updates"] for r in group),
        }
        if "train_ce" in group[0]:
            base["train_ce"] = fmean(r["train_ce"] for r in group)
            base["train_accuracy_pct"] = fmean(
                100.0 * r["train_hits"] / r["train_n"] for r in group
            )
            base["ce_gap"] = base["ce"] - base["train_ce"]
            base["acc_gap_pct"] = base["train_accuracy_pct"] - base["accuracy_pct"]
        if "unseen_hits" in group[0]:
            base["unseen_accuracy_pct"] = fmean(
                100.0 * r["unseen_hits"] / r["unseen_n"] for r in group
            )
            base["ood17_accuracy_pct"] = fmean(r["ood17_hits"] / 10.0 for r in group)
            base["ood33_accuracy_pct"] = fmean(r["ood33_hits"] / 10.0 for r in group)
        return base

    def ce_diffs(task_filter, a, b):
        subset = [c for c in cells if c[0] in task_filter]
        return [
            fmean(
                combined[(t, m, seed, a)]["final_ce"] - combined[(t, m, seed, b)]["final_ce"]
                for t, m in subset
            )
            for seed in MAIN_SEEDS
        ]

    def acc_diffs(task_filter, a, b):
        subset = [c for c in cells if c[0] in task_filter]
        return [
            fmean(
                (combined[(t, m, seed, a)]["hits"] - combined[(t, m, seed, b)]["hits"]) / 10.0
                for t, m in subset
            )
            for seed in MAIN_SEEDS
        ]

    contrast_pairs = {
        "bb_es_minus_ray": ("bb_es", "ray"),
        "lhl_es_minus_ray": ("lhl_es", "ray"),
        "lhl_es_minus_frozen_lh": ("lhl_es", "frozen_lh"),
        "lhl_es_minus_adamw_64": ("lhl_es", "adamw_64"),
        "lhl_es_minus_adamw_320": ("lhl_es", "adamw_320"),
    }
    primary = {
        name: contrast(ce_diffs(("mnist", "fashion"), a, b))
        for name, (a, b) in contrast_pairs.items()
    }
    holm(primary)

    by_task_ce = {
        label: {
            name: contrast(ce_diffs(tasks, a, b)) for name, (a, b) in contrast_pairs.items()
        }
        for label, tasks in (
            ("images_20", ("mnist", "fashion")),
            ("mnist", ("mnist",)),
            ("fashion", ("fashion",)),
            ("marked", ("marked",)),
        )
    }
    by_task_acc = {
        label: {
            name: contrast(acc_diffs(tasks, a, b)) for name, (a, b) in contrast_pairs.items()
        }
        for label, tasks in (
            ("images_20", ("mnist", "fashion")),
            ("mnist", ("mnist",)),
            ("fashion", ("fashion",)),
            ("marked", ("marked",)),
        )
    }

    overall = {
        label: {
            arm: metrics(
                [
                    combined[(t, m, s, arm)]
                    for t, m in cells
                    if t in tasks
                    for s in MAIN_SEEDS
                ]
            )
            for arm in all_arms
        }
        for label, tasks in (
            ("images_20", ("mnist", "fashion")),
            ("mnist", ("mnist",)),
            ("fashion", ("fashion",)),
            ("marked", ("marked",)),
        )
    }

    per_cell = []
    for task, model in cells:
        arm_stats = {
            arm: metrics([combined[(task, model, s, arm)] for s in MAIN_SEEDS])
            for arm in all_arms
        }
        per_cell.append(
            {
                "task": task,
                "model": model,
                "weights": combined[(task, model, MAIN_SEEDS[0], "lhl_es")]["weights"],
                "selected": {
                    arm: {
                        "head_lr": selected[(task, model)][arm][0],
                        "trunk_radius": None
                        if (arm == "frozen_lh" or model == "Linear")
                        else selected[(task, model)][arm][1],
                    }
                    for arm in ARMS
                },
                "arms": arm_stats,
            }
        )

    return {
        "runs": len(main_rows),
        "seeds": list(MAIN_SEEDS),
        "sign_convention": "a - b in CE (negative favors a); a - b in accuracy_pct (positive favors a)",
        "primary_ce_contrasts": primary,
        "by_task_ce_contrasts": by_task_ce,
        "by_task_acc_contrasts_pct": by_task_acc,
        "overall": overall,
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
    parser.add_argument("--backprop", type=Path, default=Path("results/backprop.jsonl"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    cal_rows = read(args.calibration)
    main_rows = read(args.main_data)
    bp_rows = read(args.backprop)

    selected, cal_summary = summarize_calibration(cal_rows)
    main_summary = summarize_main(main_rows, bp_rows, selected)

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

    print("Primary 20-image-cell CE contrasts (negative favors first arm):")
    for k, st in main_summary["primary_ce_contrasts"].items():
        print(
            f"  {k:24s}: mean={st['mean']:+.4f}, 95% CI=[{st['ci95'][0]:+.4f}, {st['ci95'][1]:+.4f}], "
            f"flip_p={st['flip_p']:.6f}, holm_p={st['holm_p']:.6f}"
        )
    print("\nOverall by task:")
    for label, arms in main_summary["overall"].items():
        print(f"  {label}:")
        for arm, m in arms.items():
            extra = f", gap_ce={m['ce_gap']:+.3f}" if "ce_gap" in m else ""
            ood = (
                f", unseen={m['unseen_accuracy_pct']:.1f}%, L17={m['ood17_accuracy_pct']:.1f}%, L33={m['ood33_accuracy_pct']:.1f}%"
                if "unseen_accuracy_pct" in m
                else ""
            )
            print(
                f"    {arm:10s}: CE={m['ce']:.4f}, acc={m['accuracy_pct']:5.2f}%, "
                f"time={m['seconds']:.4f}s, fwds={m['forwards']:.0f}{extra}{ood}"
            )


if __name__ == "__main__":
    main()
