"""Validate the entire grid and bootstrap paired seeds conditional on fixed test sets."""

import csv
import random
import sys
from pathlib import Path
from statistics import mean

from precision import DATASETS, SEEDS, jobs


def resample():
    rng = random.Random(1411)
    return [rng.choices(range(len(SEEDS)), k=len(SEEDS)) for _ in range(10000)]


def compare(x, y, draws):
    diffs = [a - b for a, b in zip(x, y, strict=True)]
    dist = sorted(sum(diffs[i] for i in pick) / 1000 for pick in draws)
    metrics = mean(x) / 100, mean(y) / 100, mean(diffs) / 100, dist[249], dist[9749]
    return [*(f"{v:.3f}" for v in metrics), sum(d > 0 for d in diffs), diffs.count(0)]


def load_grid(rows):
    grid = {}
    expected = {
        (ds, enc, *job)
        for ds in DATASETS
        for enc in ["binary", "gray"]
        for job in jobs(enc == "binary")
    }
    for r in rows:
        key = (
            r["dataset"],
            r["input"],
            int(r["seed"]),
            r["filters"],
            r["head"],
            r["arm"],
        )
        if (
            key in grid
            or key not in expected
            or int(r["total"]) != 10000
            or not 0 <= int(r["hits"]) <= 10000
        ):
            raise ValueError(f"invalid or duplicate result {key}")
        needs_probe = r["filters"] == r["head"] == "real" and r["arm"] in (
            "refit",
            "frozen3",
        )
        if (
            needs_probe != bool(r["ridge_hits"])
            or needs_probe
            and not 0 <= int(r["ridge_hits"]) <= 10000
        ):
            raise ValueError(f"unexpected or missing probe {key}")
        for name in ("head", "filters"):
            if (r[name] == "real") != (int(r[f"nontrit_{name}"]) > 0):
                raise ValueError(f"check the actual weight precision in {key}")
        grid[key] = r
    if set(grid) != expected:
        raise ValueError(f"incomplete grid, missing {len(expected - grid.keys())} runs")
    return grid


def summarize(rows, file):
    grid = load_grid(rows)
    draws = resample()
    out = csv.writer(file, lineterminator="\n")
    out.writerow(
        [
            "dataset",
            "input",
            "filters",
            "head",
            "comparison",
            "left_pct",
            "right_pct",
            "delta_pp",
            "low_pp",
            "high_pp",
            "wins",
            "ties",
        ]
    )
    groups = sorted({(d, i, f, h) for d, i, _, f, h, _ in grid})
    for ds, enc, f, h in groups:

        def scores(arm, field="hits", key=(ds, enc, f, h)):
            d, i, filters, head = key
            return [int(grid[d, i, s, filters, head, arm][field]) for s in SEEDS]

        base = scores("refit")
        for other in (
            ["frozen3", "fixed", "triple"] if f == h == "real" else ["frozen3"]
        ):
            out.writerow(
                [ds, enc, f, h, "refit-" + other, *compare(base, scores(other), draws)]
            )
        if f == h == "real":
            out.writerow(
                [
                    ds,
                    enc,
                    f,
                    h,
                    "ridge_on_refit-ridge_on_frozen",
                    *compare(
                        scores("refit", "ridge_hits"),
                        scores("frozen3", "ridge_hits"),
                        draws,
                    ),
                ]
            )


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs/precision.csv")
    with path.open() as f:
        summarize(csv.DictReader(f), sys.stdout)
