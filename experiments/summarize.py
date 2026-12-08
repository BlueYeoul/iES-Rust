"""Paired comparisons on the same test sets. Only training seeds are resampled."""

import csv
import random
import sys
from pathlib import Path
from statistics import mean

SEEDS = list(range(4101, 4111))
ARMS = ("frozen", "fixed", "frozen3", "refit", "ridge")
COMPARISONS = (
    ("refit", "frozen3"),
    ("fixed", "frozen"),
    ("refit", "fixed"),
    ("refit", "ridge"),
)


def summarize(rows, out, probe=None):
    values = {}
    for row in rows:
        key = row["dataset"], row["arm"], int(row["seed"])
        if (
            key in values
            or int(row["total"]) != 10000
            or not 0 <= int(row["hits"]) <= 10000
        ):
            raise ValueError(f"invalid entry {key}")
        values[key] = int(row["hits"])
    if set(values) != {
        (d, a, s) for d in ("mnist", "fashion") for a in ARMS for s in SEEDS
    }:
        raise ValueError(
            "expected both datasets and all five arms for ten paired seeds"
        )
    comparisons = COMPARISONS
    if probe is not None:
        for r in probe:
            key = r["dataset"], r["arm"], int(r["seed"])
            if (
                key in values
                or int(r["total"]) != 10000
                or not 0 <= int(r["hits"]) <= 10000
            ):
                raise ValueError(f"invalid probe entry {key}")
            values[key] = int(r["hits"])
        if len(values) != 160:
            raise ValueError("expected sixty post-hoc probe scores")
        comparisons += (
            ("refit+ridge", "ridge"),
            ("refit+ridge", "refit"),
            ("refit+polish", "refit"),
            ("frozen3+polish", "frozen3"),
            ("refit+polish", "frozen3+polish"),
            ("refit+polish", "refit+ridge"),
        )
    rng = random.Random(613)
    draws = [rng.choices(range(10), k=10) for _ in range(10000)]
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        [
            "dataset",
            "left",
            "right",
            "left_pct",
            "right_pct",
            "delta_pp",
            "lo95_pp",
            "hi95_pp",
            "wins",
            "ties",
        ]
    )
    for ds in ("mnist", "fashion"):
        for a, b in comparisons:
            x = [values[ds, a, s] for s in SEEDS]
            y = [values[ds, b, s] for s in SEEDS]
            changes = [i - j for i, j in zip(x, y, strict=True)]
            dist = sorted(sum(changes[j] for j in indices) / 1000 for indices in draws)
            scores = [
                mean(x) / 100,
                mean(y) / 100,
                mean(changes) / 100,
                dist[249],
                dist[9749],
            ]
            writer.writerow(
                [
                    ds,
                    a,
                    b,
                    *(f"{z:.3f}" for z in scores),
                    sum(v > 0 for v in changes),
                    changes.count(0),
                ]
            )


if __name__ == "__main__":
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "runs")
    with (
        (root / "vision.csv").open(newline="") as f,
        (root / "probe.csv").open(newline="") as p,
    ):
        summarize(csv.DictReader(f), sys.stdout, csv.DictReader(p))
