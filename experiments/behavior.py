"""Fixed-budget comparisons from behavior-plan.md. Numerical kernels run in Rust."""

import argparse
import hashlib
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from pathlib import Path

import torch
from data import idx
from ies_rust import nn, optim
from nn_smoke import NAMES, build

SEEDS = range(6201, 6211)
TASKS = ("GRU", "Transformer", "Mamba2", "Mamba3")
ROUNDS = 64


@lru_cache(maxsize=1)
def images(dataset):
    y = idx(dataset, "train", 60000, False)
    x = idx(dataset, "train", 60000, True)
    train = [[i for i in range(55000) if y[i] == c][:128] for c in range(10)]
    dev = [[i for i in range(55000, 60000) if y[i] == c][40:140] for c in range(10)]

    def get(indices, n):
        buf = bytearray(
            b"".join(x[i * 784 : (i + 1) * 784] for group in indices for i in group)
        )
        values = (
            torch.frombuffer(buf, dtype=torch.uint8).reshape(-1, 1, 28, 28).double()
            / 255
        )
        return nn.MaxPool2d(4)(values).view(10, n, 1, 7, 7)

    return get(train, 128), get(dev, 100)


def digits(seed, dataset):
    train, dev = images(dataset)
    gen = torch.Generator().manual_seed(seed)
    x = torch.stack([group[torch.randperm(128, generator=gen)] for group in train])
    x = x.view(10, 64, 2, 1, 7, 7).transpose(0, 1).reshape(64, 20, 1, 7, 7)
    y = torch.arange(10).repeat_interleave(2)
    return [(row, y) for row in x], (
        dev.flatten(0, 1),
        torch.arange(10).repeat_interleave(100),
    )


def marked(seed):
    def generate(n, gen):
        labels = torch.arange(n) % 4
        perm = torch.rand(n, 8, generator=gen).argsort(dim=1)
        symbols = perm % 4
        # Pick the unique marked occurrence among two identical symbols.
        x = torch.zeros(n, 9, 7, dtype=torch.float64)
        x[:, :8, :4].scatter_(2, symbols.unsqueeze(-1), 1.0)
        x[:, :8, 4] = perm == labels[:, None]
        x[:, 8, 5] = 1.0
        x[:, :8, 6] = 1.0
        return x, labels

    train = generate(ROUNDS * 20, torch.Generator().manual_seed(seed + 10000))
    dev = generate(1000, torch.Generator().manual_seed(9201))
    return list(zip(*(a.split(20) for a in train), strict=True)), dev


def forward(model, name, x, task):
    if name == "Linear":
        out = model(x)
        return out, out
    if name == "CNN":
        h = model[2](model[1](model[0](x)))
        return model[4](model[3](h)), h
    z = model.embed(x.squeeze(1) if task != "marked" else x)
    if name.startswith("Mamba"):
        h, cache = model.mixer(z, return_state=True)
        state = cache[1]
    elif name == "Transformer":
        h = state = model.mixer(z)
    else:
        h, _ = model.mixer(z)
        state = h
    return model.head(h if task != "marked" else h[:, -1]), state


def digest(model):
    return hashlib.sha256(
        b"".join(p.detach().numpy().tobytes() for p in model.parameters())
    ).hexdigest()


@torch.no_grad()
def train_one(task, name, levels, seed, arm, training, dev):
    torch.manual_seed(seed)
    model = build(name)
    if task == "marked":
        model.head = nn.Sequential(nn.LayerNorm(8), nn.Linear(8, 4))
    model = model.double().eval()
    loss = nn.CrossEntropyLoss()
    count = sum(p.numel() for p in model.parameters())
    edits = max(1, count // {0: 50, 3: 100, 1: 200}[levels])
    if arm == "pair_wide":
        edits *= 2
    common = {"radius": 0.12, "edits": edits, "seed": seed}
    opt = (
        optim.ES(model.parameters(), **common)
        if arm == "original"
        else optim.BehaviorES(
            model.parameters(),
            rule={
                "pair": "pair",
                "pair_wide": "pair",
                "pair_extra": "pair",
                "additive": "additive",
                "ray_add": "additive",
            }.get(arm, "ce"),
            levels=levels,
            one_sided=arm.startswith("ray"),
            **common,
        )
    )

    def evaluate():
        logits, _ = forward(model, name, dev[0], task)
        return loss(logits, dev[1]).item(), (logits.argmax(1) == dev[1]).sum().item()

    start_hash = digest(model)
    initial, initial_hits = evaluate()
    calls = 0

    def objective():
        nonlocal calls
        calls += 1
        logits, state = forward(model, name, x, task)
        value = loss(logits, y)
        if arm in ("trace", "ray_trace"):
            return value, logits, state
        if arm in ("output", "ray"):
            return value, logits
        return value

    wins = [0, 0]
    changes = 0
    error = 0.0
    gain = 0.0
    started = time.perf_counter()
    for x, y in training:  # noqa: B007 - read by objective
        if arm == "original":
            for _ in range(5):
                opt.step(objective)
        elif arm.startswith("pair"):
            opt.step(objective, pairs=9 if arm == "pair_extra" else 7)
        else:
            opt.step(objective)
            info = opt.last
            assert info["calls"] == 15 and info["after"] <= info["best_single"]
            if info["winner"] >= 13:
                wins[info["winner"] - 13] += 1
                changes += info["blocks_changed"][info["winner"] - 13]
            gain += info["best_single"] - info["after"]
            error += sum(
                abs(a - b)
                for a, b in zip(info["predicted"], info["observed"], strict=True)
            )
    seconds = time.perf_counter() - started
    assert calls == (19 if arm == "pair_extra" else 15) * ROUNDS and all(
        p.grad is None for p in model.parameters()
    )
    if levels:
        for p, scale in zip(model.parameters(), opt.scales, strict=True):
            codes = p / scale
            assert (
                codes.abs().max() <= levels + 1e-10
                and (codes - codes.round()).abs().max() < 1e-10
            )
    final, hits = evaluate()
    return {
        "task": task,
        "model": name,
        "levels": levels,
        "seed": seed,
        "arm": arm,
        "weights": count,
        "edits": edits,
        "init_hash": start_hash,
        "final_hash": digest(model),
        "calls": calls,
        "initial_ce": initial,
        "initial_hits": initial_hits,
        "final_ce": final,
        "hits": hits,
        "train_s": round(seconds, 6),
        "merge_wins": wins,
        "merged_blocks": changes,
        "extra_gain": gain,
        "prediction_mae": error / (2 * ROUNDS)
        if arm != "original" and not arm.startswith("pair")
        else None,
    }


def job(spec):
    torch.set_num_threads(1)
    task, name, levels, seed = spec
    training, dev = digits(seed, task) if task != "marked" else marked(seed)
    arms = ["pair", "additive", "output", "trace"]
    if seed >= 7201:
        arms = ["pair", "output", "ray", "ray_trace", "ray_add"]
    if task == "fashion":
        arms = ["pair", "pair_wide", "pair_extra", "ray", "ray_add"]
    elif not levels:
        arms.append("original")
    random.Random(f"{seed}-{name}-{levels}").shuffle(arms)
    rows = [train_one(*spec, arm, training, dev) for arm in arms]
    assert len({row["init_hash"] for row in rows}) == 1
    assert len({row["initial_ce"] for row in rows}) == 1
    return rows


def specs(followup=False, transfer=False):
    if transfer:
        return list(product(["fashion"], NAMES, [0, 3, 1], range(8201, 8211)))
    seeds = range(7201, 7211) if followup else SEEDS
    return list(product(["mnist"], NAMES, [0, 3, 1], seeds)) + list(
        product(["marked"], TASKS, [0], seeds)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--followup", action="store_true")
    modes.add_argument("--transfer", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    pending = []
    for spec in specs(args.followup, args.transfer):
        dest = args.out / ("{}-{}-{}-{}.json".format(*spec))
        if not dest.exists():
            pending.append((spec, dest))
    print(f"{len(pending)} jobs pending", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, ((_, dest), rows) in enumerate(
            zip(pending, pool.map(job, [s for s, _ in pending]), strict=True)
        ):
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(rows, allow_nan=False))
            tmp.replace(dest)
            if i % 10 == 0 or i + 1 == len(pending):
                print(f"{i + 1}/{len(pending)} written", flush=True)


if __name__ == "__main__":
    main()
