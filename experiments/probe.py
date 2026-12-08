"""Post-hoc diagnostics with fixed, validation-selected filters."""

import argparse
import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from data import load
from ies_rust import Cnn


def probe(sets, seed, expected):
    train, _, test = sets
    model = Cnn(seed)
    for _ in range(int(expected["selected"])):
        model.epoch(train, expected["arm"])
    if hashlib.sha256(model.checkpoint()).hexdigest() != expected["checkpoint_sha256"]:
        raise ValueError("failed to reconstruct the preselected backbone")

    def score(arm, hits, pred, changed="", digest=""):
        return {
            "dataset": expected["dataset"],
            "seed": seed,
            "arm": arm,
            "hits": hits,
            "total": len(test),
            "changes": changed,
            "checkpoint_sha256": digest,
            "predictions_sha256": hashlib.sha256(pred).hexdigest(),
        }

    rows = []
    if expected["arm"] == "refit":
        rows.append(score("refit+ridge", *model.ridge(train, test, 100.0)))
    changed = model.polish(train, 16)
    hits, _, pred = model.evaluate(test)
    rows.append(
        score(
            expected["arm"] + "+polish",
            hits,
            pred,
            changed,
            hashlib.sha256(model.checkpoint()).hexdigest(),
        )
    )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--results", type=Path, default=Path("runs"))
    args = p.parse_args()
    with (args.results / "vision.csv").open() as f:
        selected = {
            (r["dataset"], int(r["seed"]), r["arm"]): r for r in csv.DictReader(f)
        }
    records = []
    for ds in ("mnist", "fashion"):
        sets = load(ds)
        with ThreadPoolExecutor(args.workers) as pool:
            jobs = [(s, a) for s in range(4101, 4111) for a in ("refit", "frozen3")]
            for group in pool.map(
                lambda job, data=sets, name=ds: probe(
                    data, job[0], selected[name, *job]
                ),
                jobs,
            ):
                records.extend(group)
    with (args.results / "probe.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
