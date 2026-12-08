"""A Python-specified scalar loss with a Rust real-valued ask/tell optimizer."""

import argparse
import csv
import math
import random
from pathlib import Path

from ies_rust import RealSearch


def data(seed, n, task):
    rng = random.Random(seed)
    points = []
    for _ in range(n):
        x, y = rng.uniform(-1, 1), rng.uniform(-1, 1)
        label = (
            (1.0 if x * y < 0 else -1.0)
            if task == "xor"
            else math.sin(3 * x) + 0.4 * y * y
        )
        points.append((x, y, label))
    return points


def metrics(w, points, task):
    total = 0.0
    hits = 0
    units = [(w[3 * i], w[3 * i + 1], w[3 * i + 2], w[18 + i]) for i in range(6)]
    for x, y, t in points:
        p = w[24]
        for a, b, c, d in units:
            p += d * math.tanh(a * x + b * y + c)
        if task == "xor":
            z = -t * p
            total += max(0.0, z) + math.log1p(math.exp(-abs(z)))
            hits += int((p >= 0) == (t > 0))
        else:
            total += (p - t) ** 2
    return total / len(points), hits / len(points) if task == "xor" else None


def run(task, seed):
    train = data(7001, 128, task)
    test = data(7002, 1024, task)
    r = random.Random(seed)
    weights = [r.uniform(-0.5, 0.5) for _ in range(25)]
    optimizer = RealSearch(weights, seed)
    before, initial_acc = metrics(weights, test, task)
    accepted = 0
    for step in range(800):
        candidates = optimizer.ask(radius=0.75 * 0.03 ** (step / 799), edits=5)
        losses = [metrics(w, train, task)[0] for w in candidates]
        accepted += int(optimizer.tell(losses) != 0)
    after, final_acc = metrics(optimizer.weights, test, task)
    return [
        task,
        seed,
        accepted,
        f"{before:.9f}",
        f"{after:.9f}",
        initial_acc,
        final_acc,
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/blackbox.csv"))
    args = parser.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "task",
                "seed",
                "accepted",
                "initial_test_loss",
                "final_test_loss",
                "initial_accuracy",
                "final_accuracy",
            ]
        )
        for problem in ("xor", "regression"):
            for seed in range(5101, 5111):
                writer.writerow(run(problem, seed))
