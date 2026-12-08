"""Width, depth, compute, and data scaling study for forward-only ES vs. backpropagation.

Implements experiments/scaling-plan.md using pure-Rust f64 ResMLP kernels.
"""

import argparse
import hashlib
import json
import math
import random
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import product
from pathlib import Path
from statistics import fmean

import torch
import torch.nn as pt
import torch.nn.functional as F
from data import idx
from ies_rust._native import scaling_forward, scaling_train

CAL_SEEDS = (20301, 20302)
MAIN_SEEDS = (20401, 20402, 20403, 20404, 20405)
DATASETS = ("mnist", "fashion")

LRS = (0.001, 0.003, 0.01, 0.03)
BLOCK_LRS = (0.01, 0.03)
BLOCK_RHOS = (0.04, 0.08, 0.16)
ARMS = ("frozen_lh", "block_lhl", "dfa_es", "align_es", "adamw_1ep", "adamw_match")


def unique_specs():
    """Return deduplicated list of (dataset, d, depth, budget, n_train) covering all 4 scaling axes."""
    configs = [
        # Width sweep (depth=2, budget=960, N=1280)
        (8, 2, 960, 1280),
        (16, 2, 960, 1280),
        (32, 2, 960, 1280),
        (64, 2, 960, 1280),
        (128, 2, 960, 1280),
        # Depth sweep (d=32, budget=960, N=1280) — (32,2,960,1280) shared
        (32, 1, 960, 1280),
        (32, 4, 960, 1280),
        (32, 6, 960, 1280),
        (32, 8, 960, 1280),
        # Compute sweep (d=32, depth=4, N=1280) — (32,4,960,1280) shared
        (32, 4, 384, 1280),
        (32, 4, 1920, 1280),
        (32, 4, 3840, 1280),
        # Data sweep (d=64, depth=4, 5-epoch budget)
        (64, 4, 960, 1280),
        (64, 4, 3840, 5120),
    ]
    return [(ds, *cfg) for ds in DATASETS for cfg in configs]


class _ResBlock(pt.Module):
    def __init__(self, d):
        super().__init__()
        self.norm = pt.LayerNorm(d)
        self.fc1 = pt.Linear(d, d)
        self.fc2 = pt.Linear(d, d)


class _ResMLPInit(pt.Module):
    """Parameter container for exact PyTorch default initialization in f64."""

    def __init__(self, in_dim, d, depth, classes=10):
        super().__init__()
        self.embed = pt.Linear(in_dim, d)
        self.blocks = pt.ModuleList([_ResBlock(d) for _ in range(depth)])
        self.norm = pt.LayerNorm(d)
        self.head = pt.Linear(d, classes)


def init_weights(d, depth, seed):
    torch.manual_seed(seed)
    m = _ResMLPInit(196, d, depth, 10).double()
    flat = torch.cat([p.detach().reshape(-1) for p in m.parameters()]).contiguous()
    buf = flat.numpy().tobytes()
    total = int(flat.numel())
    head_n = 10 * d + 10
    return buf, total, total - head_n


@lru_cache(maxsize=8)
def load_14x14(dataset, split, n_train):
    y = idx(dataset, "train", 60000, False)
    x = idx(dataset, "train", 60000, True)
    per_cls = n_train // 10
    if split == "cal":
        tr = [[i for i in range(55000) if y[i] == c][per_cls : 2 * per_cls] for c in range(10)]
        ev_per = 50 if n_train == 1280 else 100
        ev = [
            [i for i in range(55000) if y[i] == c][2 * per_cls : 2 * per_cls + ev_per]
            for c in range(10)
        ]
    elif split == "main":
        tr = [[i for i in range(55000) if y[i] == c][:per_cls] for c in range(10)]
        if n_train == 1280:
            ev_per = 100
            ev = [[i for i in range(55000, 60000) if y[i] == c][140:240] for c in range(10)]
        else:
            ev_per = 200
            ev = [[i for i in range(55000, 60000) if y[i] == c][:200] for c in range(10)]
    else:
        raise ValueError(f"unknown split {split}")

    def get(groups, n):
        assert all(len(g) == n for g in groups)
        buf = bytearray(b"".join(x[i * 784 : (i + 1) * 784] for g in groups for i in g))
        vals = torch.frombuffer(buf, dtype=torch.uint8).reshape(-1, 1, 28, 28).double() / 255.0
        return F.max_pool2d(vals, 2).view(10, n, 196)

    return get(tr, per_cls), get(ev, ev_per)


def make_data(dataset, split, n_train, seed):
    tr, ev = load_14x14(dataset, split, n_train)
    per_cls = n_train // 10
    n_batches = per_cls // 2
    gen = torch.Generator().manual_seed(seed)
    x = torch.stack([g[torch.randperm(per_cls, generator=gen)] for g in tr])
    x = x.view(10, n_batches, 2, 196).transpose(0, 1).reshape(n_batches * 20, 196).contiguous()
    y = torch.arange(10, dtype=torch.int64).repeat_interleave(2).repeat(n_batches)
    ev_per = ev.shape[1]
    ev_x = ev.flatten(0, 1).contiguous()
    ev_y = torch.arange(10, dtype=torch.int64).repeat_interleave(ev_per)
    return (x, y), (ev_x, ev_y)


def eval_weights(d, depth, w_buf, x_buf, y_t):
    logits_buf = scaling_forward(196, d, depth, 10, w_buf, x_buf)
    logits = torch.frombuffer(bytearray(logits_buf), dtype=torch.float64).view(y_t.numel(), 10)
    ce = F.cross_entropy(logits, y_t).item()
    hits = int((logits.argmax(1) == y_t).sum().item())
    return ce, hits


def grid_for(arm):
    if arm == "block_lhl":
        return list(product(BLOCK_LRS, BLOCK_RHOS))
    return [(lr, 0.08) for lr in LRS]


def train_one(dataset, d, depth, budget, n_train, seed, arm, lr, rho, tr_pair, ev_pair):
    w0_buf, total, trunk_n = init_weights(d, depth, seed)
    init_hash = hashlib.sha256(w0_buf).hexdigest()
    tr_x, tr_y = tr_pair
    ev_x, ev_y = ev_pair
    tr_xb = tr_x.numpy().tobytes()
    ev_xb = ev_x.numpy().tobytes()
    tr_ylist = tr_y.tolist()

    init_ce, init_hits = eval_weights(d, depth, w0_buf, ev_xb, ev_y)

    if arm == "adamw_1ep":
        rust_mode = "adamw"
        # Exactly 1 pass over n_batches = n_train // 20 batches -> budget = 3 * n_batches
        eff_budget = 3 * (n_train // 20)
    elif arm == "adamw_match":
        rust_mode = "adamw"
        eff_budget = budget
    else:
        rust_mode = arm
        eff_budget = budget

    started = time.perf_counter()
    final_buf, fwds, updates = scaling_train(
        196,
        d,
        depth,
        10,
        rust_mode,
        w0_buf,
        tr_xb,
        tr_ylist,
        20,
        eff_budget,
        lr,
        rho,
        seed,
    )
    seconds = time.perf_counter() - started
    assert fwds <= eff_budget + 1e-9

    final_ce, hits = eval_weights(d, depth, final_buf, ev_xb, ev_y)
    train_ce, train_hits = eval_weights(d, depth, final_buf, tr_xb, tr_y)

    return {
        "dataset": dataset,
        "d": d,
        "depth": depth,
        "budget": budget,
        "n_train": n_train,
        "seed": seed,
        "arm": arm,
        "lr": lr,
        "rho": rho if arm == "block_lhl" else None,
        "weights": total,
        "trunk_weights": trunk_n,
        "trunk_pct": round(100.0 * trunk_n / total, 2),
        "eval_n": int(ev_y.numel()),
        "init_hash": init_hash,
        "final_hash": hashlib.sha256(final_buf).hexdigest(),
        "updates": updates,
        "forwards": round(fwds, 6),
        "initial_ce": init_ce,
        "initial_hits": init_hits,
        "train_ce": train_ce,
        "train_hits": train_hits,
        "final_ce": final_ce,
        "hits": hits,
        "train_s": round(seconds, 6),
    }


def calibration_job(item):
    torch.set_num_threads(1)
    dataset, d, depth, budget, n_train, seed = item
    tr_pair, ev_pair = make_data(dataset, "cal", n_train, seed)
    runs = [(arm, lr, rho) for arm in ARMS for lr, rho in grid_for(arm)]
    random.Random(f"sc-cal-{dataset}-{d}-{depth}-{budget}-{n_train}-{seed}").shuffle(runs)
    rows = [
        train_one(dataset, d, depth, budget, n_train, seed, arm, lr, rho, tr_pair, ev_pair)
        for arm, lr, rho in runs
    ]
    assert len({r["init_hash"] for r in rows}) == 1
    assert len({r["initial_ce"] for r in rows}) == 1
    return rows


def select_hparams(cal_rows):
    by_key = {}
    for r in cal_rows:
        key = (r["dataset"], r["d"], r["depth"], r["budget"], r["n_train"], r["arm"], r["lr"], r["rho"])
        by_key.setdefault(key, []).append(r)

    selected = {}
    grid_table = []
    for spec in unique_specs():
        cell = {}
        for arm in ARMS:
            best_hp = None
            best_ce = math.inf
            scores = {}
            for lr, rho in grid_for(arm):
                rho_val = rho if arm == "block_lhl" else None
                group = by_key[(*spec, arm, lr, rho_val)]
                assert {row["seed"] for row in group} == set(CAL_SEEDS)
                vals = [row["final_ce"] for row in group]
                mean_ce = fmean(vals) if all(math.isfinite(v) for v in vals) else math.inf
                lbl = f"lr={lr}" if rho_val is None else f"lr={lr},rho={rho_val}"
                scores[lbl] = {
                    "mean_ce": mean_ce if math.isfinite(mean_ce) else None,
                    "mean_accuracy_pct": fmean(100.0 * row["hits"] / row["eval_n"] for row in group),
                }
                if mean_ce < best_ce:
                    best_ce = mean_ce
                    best_hp = (lr, rho)
            assert best_hp is not None
            cell[arm] = best_hp
            grid_table.append(
                {
                    "dataset": spec[0],
                    "d": spec[1],
                    "depth": spec[2],
                    "budget": spec[3],
                    "n_train": spec[4],
                    "arm": arm,
                    "selected_lr": best_hp[0],
                    "selected_rho": best_hp[1] if arm == "block_lhl" else None,
                    "selected_mean_ce": best_ce,
                    "grid": scores,
                }
            )
        selected[spec] = cell
    return selected, grid_table


def main_job(item):
    torch.set_num_threads(1)
    dataset, d, depth, budget, n_train, seed, hparams = item
    tr_pair, ev_pair = make_data(dataset, "main", n_train, seed)
    arms = list(ARMS)
    random.Random(f"sc-main-{dataset}-{d}-{depth}-{budget}-{n_train}-{seed}").shuffle(arms)
    rows = [
        train_one(
            dataset, d, depth, budget, n_train, seed, arm, hparams[arm][0], hparams[arm][1], tr_pair, ev_pair
        )
        for arm in arms
    ]
    assert len({r["init_hash"] for r in rows}) == 1
    assert len({r["initial_ce"] for r in rows}) == 1
    return rows


def read_dir(path):
    return [r for f in sorted(path.glob("*.json")) for r in json.loads(f.read_text())]


def run_pool(pending, fn, workers):
    print(f"{len(pending)} jobs pending", flush=True)
    if not pending:
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, ((_, dest), rows) in enumerate(
            zip(pending, pool.map(fn, [s for s, _ in pending]), strict=True)
        ):
            tmp = dest.with_suffix(".tmp")
            tmp.write_text(json.dumps(rows, allow_nan=False))
            tmp.replace(dest)
            if i % 10 == 0 or i + 1 == len(pending):
                print(f"{i + 1}/{len(pending)} written", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=12)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--calibrate", action="store_true")
    mode.add_argument("--main", action="store_true")
    parser.add_argument("--calibration", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)

    if args.calibrate:
        pending = []
        for spec in unique_specs():
            for seed in CAL_SEEDS:
                dest = args.out / "cal-{}-d{}-L{}-B{}-N{}-{}.json".format(*spec, seed)
                if not dest.exists():
                    pending.append(((*spec, seed), dest))
        run_pool(pending, calibration_job, args.workers)
    else:
        if args.calibration is None:
            raise SystemExit("--main requires --calibration <dir-or-jsonl>")
        cal_rows = (
            read_dir(args.calibration)
            if args.calibration.is_dir()
            else [json.loads(line) for line in args.calibration.read_text().splitlines()]
        )
        selected, _ = select_hparams(cal_rows)
        pending = []
        for spec in unique_specs():
            hp = selected[spec]
            for seed in MAIN_SEEDS:
                dest = args.out / "main-{}-d{}-L{}-B{}-N{}-{}.json".format(*spec, seed)
                if not dest.exists():
                    pending.append(((*spec, seed, hp), dest))
        run_pool(pending, main_job, args.workers)


if __name__ == "__main__":
    main()
