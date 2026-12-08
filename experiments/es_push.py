"""Paired continuous-weight evaluation of forward-only ES methods (`bb_es`, `lhl_es`, `frozen_lh`).

Follows experiments/es_push-plan.md on the exact same splits, initializations, and batch order
as experiments/backprop-plan.md so every main run pairs bit-for-bit on `init_hash` with
`ray`, `adamw_64`, and `adamw_320` in results/backprop.jsonl.
"""

import argparse
import json
import math
import random
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import fmean

import torch
from backprop import (
    CAL_SEEDS,
    MAIN_SEEDS,
    all_cells,
    digest,
    flat_bytes,
    install_bytes,
    make_data,
)
from behavior import forward
from ies_rust import nn
from ies_rust._native import es_push_train
from nn_smoke import build

HEAD_LRS = (0.003, 0.01, 0.03)
TRUNK_RADII = (0.06, 0.12, 0.24, 0.48)
BUDGET_FWDS = 960
ARMS = ("bb_es", "lhl_es", "frozen_lh")


def generate_marked_len(n, n_sym_tokens, seed):
    gen = torch.Generator().manual_seed(seed)
    labels = torch.arange(n, dtype=torch.int64) % 4
    perm = torch.rand(n, n_sym_tokens, generator=gen).argsort(dim=1)
    symbols = perm % 4
    x = torch.zeros(n, n_sym_tokens + 1, 7, dtype=torch.float64)
    x[:, :n_sym_tokens, :4].scatter_(2, symbols.unsqueeze(-1), 1.0)
    x[:, :n_sym_tokens, 4] = perm == labels[:, None]
    x[:, n_sym_tokens, 5] = 1.0
    x[:, :n_sym_tokens, 6] = 1.0
    return x, labels


def grid_for(name, arm):
    if arm == "frozen_lh" or name == "Linear":
        return [(lr, TRUNK_RADII[0]) for lr in HEAD_LRS]
    return list(product(HEAD_LRS, TRUNK_RADII))


@torch.no_grad()
def train_one(task, name, seed, arm, head_lr, trunk_radius, training, ev, *, measure_ood=False):
    torch.manual_seed(seed)
    marked = task == "marked"
    model = build(name)
    if marked:
        model.head = nn.Sequential(nn.LayerNorm(8), nn.Linear(8, 4))
    model = model.double().eval()
    criterion = nn.CrossEntropyLoss()
    count = sum(p.numel() for p in model.parameters())

    def evaluate(x, y):
        logits, _ = forward(model, name, x, task)
        return criterion(logits, y).item(), int((logits.argmax(1) == y).sum().item())

    start_hash = digest(model)
    initial_ce, initial_hits = evaluate(ev[0], ev[1])

    all_x = torch.cat([bx for bx, _ in training], dim=0).double().contiguous()
    all_y = torch.cat([by for _, by in training], dim=0)
    init_buf = flat_bytes(model)
    x_buf = all_x.numpy().tobytes()
    y_list = all_y.tolist()

    started = time.perf_counter()
    final_buf, fwds, updates = es_push_train(
        name,
        marked,
        arm,
        init_buf,
        x_buf,
        y_list,
        20,
        BUDGET_FWDS,
        head_lr,
        trunk_radius,
        seed,
    )
    seconds = time.perf_counter() - started
    assert fwds <= BUDGET_FWDS

    install_bytes(model, final_buf)
    final_ce, hits = evaluate(ev[0], ev[1])
    train_ce, train_hits = evaluate(all_x, all_y)

    ood = {}
    if measure_ood and marked:
        tr_set = {row.tobytes() for row in all_x.numpy()}
        unseen_mask = torch.tensor(
            [row.tobytes() not in tr_set for row in ev[0].numpy()], dtype=torch.bool
        )
        u_ce, u_hits = evaluate(ev[0][unseen_mask], ev[1][unseen_mask])
        o16_x, o16_y = generate_marked_len(1000, 16, 19901)
        o32_x, o32_y = generate_marked_len(1000, 32, 19902)
        o16_ce, o16_hits = evaluate(o16_x, o16_y)
        o32_ce, o32_hits = evaluate(o32_x, o32_y)
        ood = {
            "unseen_n": int(unseen_mask.sum().item()),
            "unseen_ce": u_ce,
            "unseen_hits": u_hits,
            "ood17_ce": o16_ce,
            "ood17_hits": o16_hits,
            "ood33_ce": o32_ce,
            "ood33_hits": o32_hits,
        }

    return {
        "task": task,
        "model": name,
        "seed": seed,
        "arm": arm,
        "head_lr": head_lr,
        "trunk_radius": None if (arm == "frozen_lh" or name == "Linear") else trunk_radius,
        "weights": count,
        "eval_n": int(ev[1].numel()),
        "train_n": int(all_y.numel()),
        "init_hash": start_hash,
        "final_hash": digest(model),
        "updates": updates,
        "forwards": fwds,
        "backwards": 0,
        "nominal_units": fwds,
        "initial_ce": initial_ce,
        "initial_hits": initial_hits,
        "train_ce": train_ce,
        "train_hits": train_hits,
        "final_ce": final_ce,
        "hits": hits,
        "train_s": round(seconds, 6),
        **ood,
    }


def calibration_job(spec):
    torch.set_num_threads(1)
    task, name, seed = spec
    training, ev = make_data(task, seed, "cal")
    runs = [(arm, lr, r) for arm in ARMS for lr, r in grid_for(name, arm)]
    random.Random(f"es-cal-{task}-{name}-{seed}").shuffle(runs)
    rows = [train_one(task, name, seed, arm, lr, r, training, ev) for arm, lr, r in runs]
    assert len({r["init_hash"] for r in rows}) == 1
    assert len({r["initial_ce"] for r in rows}) == 1
    return rows


def select_hparams(cal_rows):
    by_key = {}
    for r in cal_rows:
        key = (r["task"], r["model"], r["arm"], r["head_lr"], r["trunk_radius"])
        by_key.setdefault(key, []).append(r)

    selected = {}
    grid_table = []
    for task, name in all_cells():
        cell = {}
        for arm in ARMS:
            best_hp = None
            best_ce = math.inf
            scores = {}
            for lr, r in grid_for(name, arm):
                tr_val = None if (arm == "frozen_lh" or name == "Linear") else r
                group = by_key[(task, name, arm, lr, tr_val)]
                assert {row["seed"] for row in group} == set(CAL_SEEDS)
                vals = [row["final_ce"] for row in group]
                mean_ce = fmean(vals) if all(math.isfinite(v) for v in vals) else math.inf
                label = f"lr={lr}" if tr_val is None else f"lr={lr},r={tr_val}"
                scores[label] = {
                    "mean_ce": mean_ce if math.isfinite(mean_ce) else None,
                    "mean_accuracy_pct": fmean(
                        100.0 * row["hits"] / row["eval_n"] for row in group
                    ),
                }
                if mean_ce < best_ce:
                    best_ce = mean_ce
                    best_hp = (lr, r)
            assert best_hp is not None
            cell[arm] = best_hp
            grid_table.append(
                {
                    "task": task,
                    "model": name,
                    "arm": arm,
                    "selected_head_lr": best_hp[0],
                    "selected_trunk_radius": None
                    if (arm == "frozen_lh" or name == "Linear")
                    else best_hp[1],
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
    arms = list(ARMS)
    random.Random(f"es-main-{task}-{name}-{seed}").shuffle(arms)
    rows = [
        train_one(
            task, name, seed, arm, hparams[arm][0], hparams[arm][1], training, ev, measure_ood=True
        )
        for arm in arms
    ]
    assert len({r["init_hash"] for r in rows}) == 1
    assert len({r["initial_ce"] for r in rows}) == 1
    return rows


def read_dir(path):
    return [
        r for file in sorted(path.glob("*.json")) for r in json.loads(file.read_text())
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
