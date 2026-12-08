"""Run or summarize the fresh-seed diagnostic in precision-followup.md."""

import argparse
import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from statistics import median, stdev

from data import load
from ies_rust import GrayImages
from precision import DATASETS, run
from precision_summary import compare, resample

SEEDS = range(4201, 4211)
PENALTIES = (0, 1, 100)
ARMS = ("refit", "frozen3", "triple")


def execute(sets, job):
    s, p, a = job
    return run(sets, (s, "real", "real", a), p)


def measure(out, workers):
    w = None
    with ThreadPoolExecutor(workers) as pool:
        for ds in DATASETS:
            sets = load(ds, GrayImages)
            for row in pool.map(
                partial(execute, sets), product(SEEDS, PENALTIES, ARMS)
            ):
                record = {"dataset": ds, **row}
                if w is None:
                    w = csv.DictWriter(
                        out, fieldnames=list(record), lineterminator="\n"
                    )
                    w.writeheader()
                w.writerow(record)
                out.flush()


def summarize(source, out):
    grid = {}
    for r in csv.DictReader(source):
        key = r["dataset"], int(r["seed"]), int(r["penalty"]), r["arm"]
        if (
            key in grid
            or int(r["total"]) != 10000
            or r["filters"] != "real"
            or r["head"] != "real"
        ):
            raise ValueError(f"unexpected record for {key}")
        grid[key] = r
    if grid.keys() != set(product(DATASETS, SEEDS, PENALTIES, ARMS)):
        raise ValueError("incomplete sensitivity grid")
    draws = resample()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        [
            "dataset",
            "penalty",
            "comparison",
            "left_pct",
            "right_pct",
            "delta_pp",
            "lo95",
            "hi95",
            "wins",
            "ties",
            "sd_left",
            "sd_right",
            "left_median_peak",
            "right_median_peak",
        ]
    )
    for ds, p in product(DATASETS, PENALTIES):

        def col(a, name, dataset=ds, penalty=p):
            return [float(grid[dataset, s, penalty, a][name]) for s in SEEDS]

        for control, stat in [
            ("frozen3", "hits"),
            ("triple", "hits"),
            ("frozen3", "ridge_hits"),
        ]:
            x, y = col("refit", stat), col(control, stat)
            label = (
                "ridge_on_refit-ridge_on_frozen"
                if stat == "ridge_hits"
                else f"refit-{control}"
            )
            peaks = (
                ["", ""]
                if stat == "ridge_hits"
                else [
                    f"{median(col(a, 'max_abs_head')):.4f}" for a in ("refit", control)
                ]
            )
            writer.writerow(
                [
                    ds,
                    p,
                    label,
                    *compare(x, y, draws),
                    f"{stdev(x) / 100:.3f}",
                    f"{stdev(y) / 100:.3f}",
                    *peaks,
                ]
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path, default=Path("runs/robustness.csv"))
    parser.add_argument("--summarize", type=Path)
    opt = parser.parse_args()
    if opt.summarize:
        with opt.summarize.open() as source:
            summarize(source, sys.stdout)
    else:
        opt.output.parent.mkdir(parents=True, exist_ok=True)
        with opt.output.open("w", newline="") as output:
            measure(output, opt.workers)
