"""Python chooses runs and checkpoints. Rust owns all model computations."""

import argparse
import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from data import load
from ies_rust import Cnn

ARMS = ("frozen", "fixed", "frozen3", "refit", "ridge")


def train(sets, seed, arm, depth=1, epochs=4):
    train_set, validation, test = sets
    model = Cnn(seed, depth)
    if arm == "ridge":
        hits, predictions = model.ridge(train_set, test, 100.0)
        return {
            "seed": seed,
            "arm": arm,
            "selected": "",
            "changes": 0,
            "hits": hits,
            "total": len(test),
            "checkpoint_sha256": "",
            "predictions_sha256": hashlib.sha256(predictions).hexdigest(),
        }
    best = None
    edits = 0
    for epoch in range(epochs + 1):
        if epoch:
            _, *layers = model.epoch(train_set, arm)
            edits += sum(layers)
        hits, sse, _ = model.evaluate(validation)
        if best is None or (hits, -sse) > best:
            best = hits, -sse
            selected = epoch
            checkpoint = model.checkpoint()
    if arm.startswith("frozen") and edits:
        raise AssertionError("a frozen filter changed")
    model.restore(checkpoint)
    hits, _, predictions = model.evaluate(test)
    return {
        "seed": seed,
        "arm": arm,
        "selected": selected,
        "changes": edits,
        "hits": hits,
        "total": len(test),
        "checkpoint_sha256": hashlib.sha256(checkpoint).hexdigest(),
        "predictions_sha256": hashlib.sha256(predictions).hexdigest(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--output", type=Path, default=Path("runs/vision.csv"))
    args = p.parse_args()
    records = []
    for ds in ("mnist", "fashion"):
        sets = load(ds)
        jobs = [(s, arm) for s in range(4101, 4111) for arm in ARMS]
        with ThreadPoolExecutor(args.workers) as pool:
            for result in pool.map(lambda job, data=sets: train(data, *job), jobs):
                print(ds, result["seed"], result["arm"], result["hits"], flush=True)
                records.append({"dataset": ds, **result})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
