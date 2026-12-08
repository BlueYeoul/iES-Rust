"""Paired precision transfer experiment. See precision-plan.md for the design."""

import argparse
import csv
import hashlib
import struct
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path

from data import load
from ies_rust import GrayImages, NumericCnn, pack

SEEDS = range(4101, 4111)
DOMAINS = ("ternary", "real")
DATASETS = ("mnist", "fashion")


def jobs(binary):
    cells = list(product(DOMAINS, repeat=2)) if binary else [("real", "real")]
    for seed in SEEDS:
        for filters, head in cells:
            arms = ["refit", "frozen3"]
            if filters == head == "real":
                arms.extend(["fixed", "triple"])
            for arm in arms:
                yield seed, filters, head, arm


def digest(data):
    return hashlib.sha256(data).hexdigest()


def run(sets, job, penalty=None):
    train, dev, test = sets
    seed, filters, head, arm = job
    model = NumericCnn(seed, filters, head)
    init = model.checkpoint()
    best = None
    changes = 0
    for epoch in range(5):
        if epoch:
            _, n = model.epoch(train, arm, penalty=0.0 if penalty is None else penalty)
            changes += n
        hits, sse, _ = model.evaluate(dev)
        if best is None or (hits, -sse) > best:
            best = hits, -sse
            selected = epoch
            state = model.checkpoint()
    model.restore(state)
    hits, _, pred = model.evaluate(test)
    for group, domain in ((True, filters), (False, head)):
        vals = [v for i, v in enumerate(state) if (i % 370 < 10) == group]
        if domain == "ternary" and not set(vals) <= {-1, 0, 1}:
            raise RuntimeError("weight left its domain")
    if arm == "frozen3" and (
        changes or any(w != init[i] for i, w in enumerate(state) if i % 370 < 10)
    ):
        raise RuntimeError("unexpected frozen filter update")
    nontrit_filters = sum(
        v not in (-1, 0, 1) for i, v in enumerate(state) if i % 370 < 10
    )
    nontrit_head = sum(
        v not in (-1, 0, 1) for i, v in enumerate(state) if i % 370 >= 10
    )
    if filters == head == "ternary":
        blob = pack([int(v) for v in state])
    else:
        blob = struct.pack("<4440d", *state)
    probe = ""
    if filters == head == "real" and arm in ("frozen3", "refit"):
        probe, _ = model.ridge(train, test)
    extra = (
        {}
        if penalty is None
        else {
            "penalty": penalty,
            "max_abs_head": f"{max(abs(v) for i, v in enumerate(state) if i % 370 >= 10):.8g}",
        }
    )
    return {
        "seed": seed,
        "filters": filters,
        "head": head,
        "arm": arm,
        "selected": selected,
        **extra,
        "changes": changes,
        "dev_hits": best[0],
        "hits": hits,
        "total": len(test),
        "ridge_hits": probe,
        "nontrit_filters": nontrit_filters,
        "nontrit_head": nontrit_head,
        "checkpoint_sha256": digest(blob),
        "predictions_sha256": digest(pred),
    }


def verify(row, prior):
    if row["filters"] == row["head"] == "ternary":
        old = prior[row["dataset"], row["arm"], row["seed"]]
        for key in (
            "hits",
            "selected",
            "changes",
            "checkpoint_sha256",
            "predictions_sha256",
        ):
            if old[key] != str(row[key]):
                raise RuntimeError(f"integer reference mismatch {key} {row}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--output", type=Path, default=Path("runs/precision.csv"))
    args = ap.parse_args()
    with (Path(__file__).resolve().parents[1] / "results" / "vision.csv").open() as f:
        prior = {(r["dataset"], r["arm"], int(r["seed"])): r for r in csv.DictReader(f)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    with (
        args.output.open("w", newline="") as out,
        ThreadPoolExecutor(args.workers) as pool,
    ):
        for binary in [True, False]:
            for ds in DATASETS:
                sets = load(ds, partial(GrayImages, binary=binary))
                for rec in pool.map(partial(run, sets), jobs(binary)):
                    row = {
                        "dataset": ds,
                        "input": "binary" if binary else "gray",
                        **rec,
                    }
                    verify(row, prior)
                    if writer is None:
                        writer = csv.DictWriter(
                            out, fieldnames=list(row), lineterminator="\n"
                        )
                        writer.writeheader()
                    writer.writerow(row)
                    out.flush()
                    print(*list(row.values())[:10], flush=True)


if __name__ == "__main__":
    main()
