"""Paired continuous-weight comparison of one-sided BehaviorES and decoupled AdamW.

Implements the frozen protocol in experiments/backprop-plan.md:
- Calibration on seeds 10301..10302 with disjoint image splits (128..255 train,
  256..305 calibration eval) and independent marked-symbol sequences (eval seed 11701).
- Main run on fresh seeds 10401..10410 with image splits (0..127 train, 140..239
  from 55000..59999 validation) and independent marked-symbol sequences (eval seed 11801).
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
from behavior import ROUNDS, TASKS, forward
from data import idx
from ies_rust import nn, optim
from ies_rust._native import backprop_adamw
from nn_smoke import NAMES, build

CAL_SEEDS = (10301, 10302)
MAIN_SEEDS = tuple(range(10401, 10411))
CAL_MARKED_EVAL_SEED = 11701
MAIN_MARKED_EVAL_SEED = 11801

RADII = (0.03, 0.06, 0.12, 0.24)
LRS = (0.001, 0.003, 0.01, 0.03)

BETA1 = 0.9
BETA2 = 0.999
EPS = 1e-8
WEIGHT_DECAY = 0.01


def all_cells():
    return (
        list(product(["mnist"], NAMES))
        + list(product(["fashion"], NAMES))
        + list(product(["marked"], TASKS))
    )


@lru_cache(maxsize=4)
def images(dataset, split):
    y = idx(dataset, "train", 60000, False)
    x = idx(dataset, "train", 60000, True)
    if split == "cal":
        train = [[i for i in range(55000) if y[i] == c][128:256] for c in range(10)]
        ev = [[i for i in range(55000) if y[i] == c][256:306] for c in range(10)]
        ev_per_class = 50
    elif split == "main":
        train = [[i for i in range(55000) if y[i] == c][:128] for c in range(10)]
        ev = [[i for i in range(55000, 60000) if y[i] == c][140:240] for c in range(10)]
        ev_per_class = 100
    else:
        raise ValueError(f"unknown split {split}")

    def get(indices, n):
        assert all(len(group) == n for group in indices)
        buf = bytearray(
            b"".join(x[i * 784 : (i + 1) * 784] for group in indices for i in group)
        )
        values = (
            torch.frombuffer(buf, dtype=torch.uint8).reshape(-1, 1, 28, 28).double()
            / 255
        )
        return nn.MaxPool2d(4)(values).view(10, n, 1, 7, 7)

    return get(train, 128), get(ev, ev_per_class)


def digits(seed, dataset, split):
    train, ev = images(dataset, split)
    gen = torch.Generator().manual_seed(seed)
    x = torch.stack([group[torch.randperm(128, generator=gen)] for group in train])
    x = x.view(10, 64, 2, 1, 7, 7).transpose(0, 1).reshape(64, 20, 1, 7, 7)
    y = torch.arange(10, dtype=torch.int64).repeat_interleave(2)
    ev_per_class = ev.shape[1]
    return [(row, y) for row in x], (
        ev.flatten(0, 1),
        torch.arange(10, dtype=torch.int64).repeat_interleave(ev_per_class),
    )


def marked_data(seed, split):
    def generate(n, gen):
        labels = torch.arange(n, dtype=torch.int64) % 4
        perm = torch.rand(n, 8, generator=gen).argsort(dim=1)
        symbols = perm % 4
        x = torch.zeros(n, 9, 7, dtype=torch.float64)
        x[:, :8, :4].scatter_(2, symbols.unsqueeze(-1), 1.0)
        x[:, :8, 4] = perm == labels[:, None]
        x[:, 8, 5] = 1.0
        x[:, :8, 6] = 1.0
        return x, labels

    eval_seed = CAL_MARKED_EVAL_SEED if split == "cal" else MAIN_MARKED_EVAL_SEED
    train = generate(ROUNDS * 20, torch.Generator().manual_seed(seed + 10000))
    ev = generate(1000, torch.Generator().manual_seed(eval_seed))
    return list(zip(*(a.split(20) for a in train), strict=True)), ev


def make_data(task, seed, split):
    return digits(seed, task, split) if task != "marked" else marked_data(seed, split)


def digest(model):
    return hashlib.sha256(
        b"".join(p.detach().double().contiguous().numpy().tobytes() for p in model.parameters())
    ).hexdigest()


def flat_bytes(model):
    return (
        torch.cat([p.detach().double().reshape(-1) for p in model.parameters()])
        .contiguous()
        .numpy()
        .tobytes()
    )


@torch.no_grad()
def install_bytes(model, buf):
    vals = torch.frombuffer(bytearray(buf), dtype=torch.float64)
    sizes = [p.numel() for p in model.parameters()]
    for p, chunk in zip(model.parameters(), vals.split(sizes), strict=True):
        p.copy_(chunk.view_as(p))


@torch.no_grad()
def train_one(task, name, seed, arm, hparam, training, ev):
    torch.manual_seed(seed)
    model = build(name)
    if task == "marked":
        model.head = nn.Sequential(nn.LayerNorm(8), nn.Linear(8, 4))
    model = model.double().eval()
    criterion = nn.CrossEntropyLoss()
    count = sum(p.numel() for p in model.parameters())
    edits = max(1, count // 50)

    def evaluate():
        logits, _ = forward(model, name, ev[0], task)
        val = criterion(logits, ev[1]).item()
        hits = int((logits.argmax(1) == ev[1]).sum().item())
        return val, hits

    start_hash = digest(model)
    initial_ce, initial_hits = evaluate()

    if arm == "ray":
        opt = optim.BehaviorES(
            model.parameters(),
            rule="ce",
            blocks=6,
            edits=edits,
            radius=hparam,
            levels=0,
            seed=seed,
            one_sided=True,
        )
        calls = 0
        wins = [0, 0]
        changes = 0
        gain = 0.0
        error = 0.0

        def objective():
            nonlocal calls
            calls += 1
            logits, _ = forward(model, name, bx, task)
            return criterion(logits, by), logits

        started = time.perf_counter()
        for bx, by in training:  # noqa: B007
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
        assert calls == 15 * ROUNDS
        assert all(p.grad is None for p in model.parameters())
        updates = ROUNDS
        forwards = calls
        backwards = 0
        nominal_units = calls
        extra = {
            "radius": hparam,
            "lr": None,
            "edits": edits,
            "merge_wins": wins,
            "merged_blocks": changes,
            "extra_gain": gain,
            "prediction_mae": error / (2 * ROUNDS),
        }
    elif arm in ("adamw_64", "adamw_320"):
        passes = 1 if arm == "adamw_64" else 5
        all_x = torch.cat([bx for bx, _ in training], dim=0).double().contiguous()
        all_y = torch.cat([by for _, by in training], dim=0).tolist()
        init_buf = flat_bytes(model)
        x_buf = all_x.numpy().tobytes()
        started = time.perf_counter()
        final_buf, _, updates = backprop_adamw(
            name,
            task == "marked",
            init_buf,
            x_buf,
            all_y,
            20,
            passes,
            hparam,
            BETA1,
            BETA2,
            EPS,
            WEIGHT_DECAY,
        )
        seconds = time.perf_counter() - started
        assert updates == passes * ROUNDS
        install_bytes(model, final_buf)
        forwards = updates
        backwards = updates
        nominal_units = 3 * updates
        extra = {
            "radius": None,
            "lr": hparam,
            "edits": None,
            "merge_wins": None,
            "merged_blocks": None,
            "extra_gain": None,
            "prediction_mae": None,
        }
    else:
        raise ValueError(f"unknown arm {arm}")

    final_ce, hits = evaluate()
    return {
        "task": task,
        "model": name,
        "seed": seed,
        "arm": arm,
        "weights": count,
        "eval_n": int(ev[1].numel()),
        "init_hash": start_hash,
        "final_hash": digest(model),
        "updates": updates,
        "forwards": forwards,
        "backwards": backwards,
        "nominal_units": nominal_units,
        "initial_ce": initial_ce,
        "initial_hits": initial_hits,
        "final_ce": final_ce,
        "hits": hits,
        "train_s": round(seconds, 6),
        **extra,
    }


def calibration_job(spec):
    torch.set_num_threads(1)
    task, name, seed = spec
    training, ev = make_data(task, seed, "cal")
    runs = (
        [("ray", r) for r in RADII]
        + [("adamw_64", lr) for lr in LRS]
        + [("adamw_320", lr) for lr in LRS]
    )
    random.Random(f"cal-{task}-{name}-{seed}").shuffle(runs)
    rows = [train_one(task, name, seed, arm, hp, training, ev) for arm, hp in runs]
    assert len({r["init_hash"] for r in rows}) == 1
    assert len({r["initial_ce"] for r in rows}) == 1
    return rows


def select_hparams(cal_rows):
    by_key = {}
    for r in cal_rows:
        hp = r["radius"] if r["arm"] == "ray" else r["lr"]
        by_key.setdefault((r["task"], r["model"], r["arm"], hp), []).append(r)

    selected = {}
    grid_table = []
    for task, name in all_cells():
        cell = {}
        for arm, grid in (("ray", RADII), ("adamw_64", LRS), ("adamw_320", LRS)):
            best_hp = None
            best_ce = math.inf
            scores = {}
            for hp in grid:
                group = by_key[(task, name, arm, hp)]
                assert {r["seed"] for r in group} == set(CAL_SEEDS)
                vals = [r["final_ce"] for r in group]
                mean_ce = fmean(vals) if all(math.isfinite(v) for v in vals) else math.inf
                scores[str(hp)] = {
                    "mean_ce": mean_ce if math.isfinite(mean_ce) else None,
                    "mean_accuracy_pct": fmean(100.0 * r["hits"] / r["eval_n"] for r in group),
                    "by_seed": {str(r["seed"]): r["final_ce"] for r in group},
                }
                # Strict '<' over ascending grid breaks ties in favor of the smaller value.
                if mean_ce < best_ce:
                    best_ce = mean_ce
                    best_hp = hp
            assert best_hp is not None, f"all hyperparameters diverged for {task}/{name}/{arm}"
            cell[arm] = best_hp
            grid_table.append(
                {
                    "task": task,
                    "model": name,
                    "arm": arm,
                    "selected": best_hp,
                    "selected_mean_ce": best_ce,
                    "grid": scores,
                }
            )
        selected[(task, name)] = cell
    return selected, grid_table


def main_job(item):
    torch.set_num_threads(1)
    task, name, seed, hparams = item
    training, ev = make_data(task, seed, "main")
    arms = ["ray", "adamw_64", "adamw_320"]
    random.Random(f"main-{task}-{name}-{seed}").shuffle(arms)
    rows = [train_one(task, name, seed, arm, hparams[arm], training, ev) for arm in arms]
    assert len({r["init_hash"] for r in rows}) == 1
    assert len({r["initial_ce"] for r in rows}) == 1
    return rows


def read_dir(path):
    return [
        r
        for file in sorted(path.glob("*.json"))
        for r in json.loads(file.read_text())
    ]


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
        for task, name in all_cells():
            for seed in CAL_SEEDS:
                dest = args.out / f"cal-{task}-{name}-{seed}.json"
                if not dest.exists():
                    pending.append(((task, name, seed), dest))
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
        for task, name in all_cells():
            hparams = selected[(task, name)]
            for seed in MAIN_SEEDS:
                dest = args.out / f"main-{task}-{name}-{seed}.json"
                if not dest.exists():
                    pending.append(((task, name, seed, hparams), dest))
        run_pool(pending, main_job, args.workers)


if __name__ == "__main__":
    main()
