"""Validate and summarize all 4 scaling sweeps (width, depth, compute, data) across MNIST and Fashion-MNIST."""

import argparse
import json
import math
import random
from itertools import product
from pathlib import Path
from statistics import fmean

from scaling import (
    ARMS,
    BLOCK_LRS,
    BLOCK_RHOS,
    CAL_SEEDS,
    DATASETS,
    LRS,
    MAIN_SEEDS,
    grid_for,
    select_hparams,
    unique_specs,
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
        return [r for f in sorted(path.glob("*.json")) for r in json.loads(f.read_text())]
    return [json.loads(line) for line in path.read_text().splitlines()]


def validate_row(r, expected_eval_n):
    assert r["arm"] in ARMS
    assert r["eval_n"] == expected_eval_n
    assert 0 <= r["hits"] <= expected_eval_n
    assert 0 <= r["train_hits"] <= r["n_train"]
    assert math.isfinite(r["final_ce"]) and math.isfinite(r["train_ce"])
    assert r["updates"] > 0 and r["forwards"] > 0 and r["train_s"] > 0
    if r["arm"] != "adamw_1ep":
        assert r["forwards"] <= r["budget"] + 1e-6


def summarize_calibration(cal_rows):
    specs = unique_specs()
    mapping = {}
    for r in cal_rows:
        key = (
            r["dataset"],
            r["d"],
            r["depth"],
            r["budget"],
            r["n_train"],
            r["seed"],
            r["arm"],
            r["lr"],
            r["rho"],
        )
        assert key not in mapping
        mapping[key] = r
    expected = {
        (*spec, seed, arm, lr, rho if arm == "block_lhl" else None)
        for spec in specs
        for seed in CAL_SEEDS
        for arm in ARMS
        for lr, rho in grid_for(arm)
    }
    assert set(mapping) == expected
    for spec in specs:
        ev_n = 500 if spec[4] == 1280 else 1000
        for seed in CAL_SEEDS:
            group = [
                mapping[(*spec, seed, arm, lr, rho if arm == "block_lhl" else None)]
                for arm in ARMS
                for lr, rho in grid_for(arm)
            ]
            assert len({(r["init_hash"], r["initial_ce"], r["weights"]) for r in group}) == 1
            for r in group:
                validate_row(r, ev_n)

    selected, grid_table = select_hparams(cal_rows)
    return selected, {
        "runs": len(cal_rows),
        "seeds": list(CAL_SEEDS),
        "lrs": list(LRS),
        "block_lrs": list(BLOCK_LRS),
        "block_rhos": list(BLOCK_RHOS),
        "cells": grid_table,
    }


def summarize_main(main_rows, selected):
    specs = unique_specs()
    mapping = {
        (r["dataset"], r["d"], r["depth"], r["budget"], r["n_train"], r["seed"], r["arm"]): r
        for r in main_rows
    }
    assert len(mapping) == len(main_rows)
    expected = {(*spec, seed, arm) for spec in specs for seed in MAIN_SEEDS for arm in ARMS}
    assert set(mapping) == expected

    for spec in specs:
        ev_n = 1000 if spec[4] == 1280 else 2000
        cfg = selected[spec]
        for seed in MAIN_SEEDS:
            group = [mapping[(*spec, seed, arm)] for arm in ARMS]
            assert (
                len({(r["init_hash"], r["initial_ce"], r["initial_hits"], r["weights"]) for r in group})
                == 1
            )
            for r in group:
                validate_row(r, ev_n)
                exp_lr, exp_rho = cfg[r["arm"]]
                assert r["lr"] == exp_lr
                assert r["rho"] == (exp_rho if r["arm"] == "block_lhl" else None)

    def metrics(group):
        ce = fmean(r["final_ce"] for r in group)
        t_ce = fmean(r["train_ce"] for r in group)
        acc = fmean(100.0 * r["hits"] / r["eval_n"] for r in group)
        t_acc = fmean(100.0 * r["train_hits"] / r["n_train"] for r in group)
        return {
            "n": len(group),
            "ce": ce,
            "accuracy_pct": acc,
            "train_ce": t_ce,
            "train_accuracy_pct": t_acc,
            "ce_gap": ce - t_ce,
            "acc_gap_pct": t_acc - acc,
            "seconds": fmean(r["train_s"] for r in group),
            "forwards": fmean(r["forwards"] for r in group),
            "updates": fmean(r["updates"] for r in group),
        }

    axes_defs = {
        "width": [(d, 2, 960, 1280) for d in (8, 16, 32, 64, 128)],
        "depth": [(32, L, 960, 1280) for L in (1, 2, 4, 6, 8)],
        "compute": [(32, 4, B, 1280) for B in (384, 960, 1920, 3840)],
        "data": [(64, 4, 960, 1280), (64, 4, 3840, 5120)],
    }

    axes_out = {}
    for axis_name, cfgs in axes_defs.items():
        axis_rows = []
        for d, depth, budget, n_train in cfgs:
            by_ds = {}
            for ds in DATASETS:
                spec = (ds, d, depth, budget, n_train)
                by_ds[ds] = {
                    arm: metrics([mapping[(*spec, s, arm)] for s in MAIN_SEEDS])
                    for arm in ARMS
                }
            # Equal-weight average across MNIST & Fashion-MNIST
            combined = {
                arm: metrics(
                    [
                        mapping[(ds, d, depth, budget, n_train, s, arm)]
                        for ds in DATASETS
                        for s in MAIN_SEEDS
                    ]
                )
                for arm in ARMS
            }
            sample_row = mapping[("mnist", d, depth, budget, n_train, MAIN_SEEDS[0], "dfa_es")]
            axis_rows.append(
                {
                    "d": d,
                    "depth": depth,
                    "budget": budget,
                    "n_train": n_train,
                    "weights": sample_row["weights"],
                    "trunk_weights": sample_row["trunk_weights"],
                    "trunk_pct": sample_row["trunk_pct"],
                    "combined": combined,
                    "by_dataset": by_ds,
                }
            )
        axes_out[axis_name] = axis_rows

    # Seed-level contrasts averaged across all 28 cells (MNIST + Fashion)
    pairs = {
        "block_lhl_minus_frozen": ("block_lhl", "frozen_lh"),
        "dfa_es_minus_frozen": ("dfa_es", "frozen_lh"),
        "align_es_minus_frozen": ("align_es", "frozen_lh"),
        "dfa_es_minus_adamw_1ep": ("dfa_es", "adamw_1ep"),
        "align_es_minus_adamw_1ep": ("align_es", "adamw_1ep"),
        "dfa_es_minus_adamw_match": ("dfa_es", "adamw_match"),
        "align_es_minus_adamw_match": ("align_es", "adamw_match"),
    }
    contrasts = {}
    for cname, (a, b) in pairs.items():
        diffs = [
            fmean(
                mapping[(*spec, s, a)]["final_ce"] - mapping[(*spec, s, b)]["final_ce"]
                for spec in specs
            )
            for s in MAIN_SEEDS
        ]
        contrasts[cname] = contrast(diffs)

    return {
        "runs": len(main_rows),
        "seeds": list(MAIN_SEEDS),
        "sign_convention": "a - b in CE (negative favors a)",
        "all_28_cells_contrasts": contrasts,
        "axes": axes_out,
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

    print("All-28-cell CE contrasts (5 seeds, negative favors first arm):")
    for k, st in main_summary["all_28_cells_contrasts"].items():
        print(
            f"  {k:26s}: mean={st['mean']:+.4f}, 95% CI=[{st['ci95'][0]:+.4f}, {st['ci95'][1]:+.4f}], p={st['flip_p']:.4f}"
        )
    for axis_name, rows in main_summary["axes"].items():
        print(f"\n=== AXIS: {axis_name.upper()} (MNIST + Fashion combined) ===")
        print(
            f"{'Config':18s} | {'Params':>7s} | {'Trk%':>5s} | {'Frozen':>11s} | {'BlockLHL':>11s} | "
            f"{'DFA-ES':>11s} | {'Align-ES':>11s} | {'AdamW-1ep':>11s} | {'AdamW-Mat':>11s}"
        )
        def fmt(c, a):
            return f"{c[a]['ce']:.3f}/{c[a]['accuracy_pct']:4.1f}%"

        for r in rows:
            c = r["combined"]
            cfg_lbl = f"d{r['d']}-L{r['depth']}-B{r['budget']}-N{r['n_train']}"
            print(
                f"{cfg_lbl:18s} | {r['weights']:7d} | {r['trunk_pct']:4.1f}% | {fmt(c, 'frozen_lh'):>11s} | "
                f"{fmt(c, 'block_lhl'):>11s} | {fmt(c, 'dfa_es'):>11s} | {fmt(c, 'align_es'):>11s} | "
                f"{fmt(c, 'adamw_1ep'):>11s} | {fmt(c, 'adamw_match'):>11s}"
            )


if __name__ == "__main__":
    main()
