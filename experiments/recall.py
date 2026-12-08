"""Small multi-query associative recall experiment with validation selection."""

import argparse
import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ies_rust import Mqar


def run(job):
    kind, seed, phases = job
    model = Mqar(kind, seed)
    best = None
    for i in range(phases + 1):
        if i:
            model.train_phase("fixed")
        hits, sse, _, _ = model.evaluate(0x8400620, 256)
        if best is None or (hits, -sse) > best:
            best = hits, -sse
            selected = i
            chosen = model.checkpoint()
    model.restore(chosen)
    for length, d in [(32, 2), (32, 4), (32, 8), (128, 4)]:
        sample = 0xD4000000 + length * 128 + d
        hits, _, y, p = model.evaluate(sample, 512, length, d)
        rotated, _, y2, rp = model.evaluate(sample, 512, length, d, True)
        if y != y2:
            raise RuntimeError("rotation must preserve the original labels")
        matches = sum(
            y[j : j + d].count(v) for j in range(0, len(y), d) for v in p[j : j + d]
        )
        record = bytes(v for triple in zip(y, p, rp, strict=True) for v in triple)
        yield {
            "model": kind,
            "seed": seed,
            "phases": phases,
            "selected": selected,
            "length": length,
            "pairs": d,
            "hits": hits,
            "total": len(y),
            "rotated": rotated,
            "binding_pp": f"{100 * (hits - matches / d) / len(y):.6f}",
            "checkpoint_sha256": hashlib.sha256(chosen).hexdigest(),
            "record_sha256": hashlib.sha256(record).hexdigest(),
        }


def collect(job):
    return list(run(job))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--phases", type=int, default=12)
    p.add_argument("--output", type=Path, default=Path("runs/recall.csv"))
    args = p.parse_args()
    if args.phases < 1:
        p.error("--phases must be positive")
    jobs = [
        (k, s, args.phases)
        for s in range(2101, 2106)
        for k in ("lag", "transformer", "mamba")
    ]
    with ThreadPoolExecutor(args.workers) as pool:
        records = [row for group in pool.map(collect, jobs) for row in group]
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(records)


if __name__ == "__main__":
    main()
