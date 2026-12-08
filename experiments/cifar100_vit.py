"""Long-horizon supervised CIFAR-100 ViT-Tiny study:
  - Compares end-to-end backprop (AdamW) vs native Rust+Metal forward-only final-residual ES (eL)
    vs frozen-trunk linear-head control (frozen_lh) over 100 epochs (39,000 steps) + equal-wall-clock eL.
  - Strictly paired initializations (init_hash verified), identical CIFAR-100 augmentations & batch order,
    zero autograd asserted on all eL/frozen arms, and incremental JSON saving.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import pickle
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scale1b as s1b  # noqa: E402
import scale1b_el as s1el  # noqa: E402
from ies_rust import MetalTransformerES  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
DEFAULT_CIFAR100 = Path(
    os.environ.get("IES_CIFAR100", "/Users/yeoul/holy/transfer-rs/data/cifar-100-python.tar.gz")
)

# ViT-Tiny architecture (4.78M params)
D_MODEL = 256
L_LAYERS = 6
NHEAD = 4
NUM_CLASSES = 100
SEQ_LEN = 64
PATCH_DIM = 48
BATCH_SIZE = 128


def load_cifar100(path: Path = DEFAULT_CIFAR100) -> dict[str, Any]:
    raw_bytes = path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    with tarfile.open(path, "r:gz") as tf:
        f_tr = tf.extractfile("cifar-100-python/train")
        f_te = tf.extractfile("cifar-100-python/test")
        assert f_tr is not None and f_te is not None
        tr = pickle.loads(f_tr.read(), encoding="bytes")
        te = pickle.loads(f_te.read(), encoding="bytes")
    X_tr = tr[b"data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
    Y_tr = np.array(tr[b"fine_labels"], dtype=np.int64)
    X_te = te[b"data"].reshape(-1, 3, 32, 32).astype(np.float32) / 255.0
    Y_te = np.array(te[b"fine_labels"], dtype=np.int64)
    mean = X_tr.mean(axis=(0, 2, 3), keepdims=True)
    std = X_tr.std(axis=(0, 2, 3), keepdims=True)
    X_tr = (X_tr - mean) / std
    X_te = (X_te - mean) / std
    return {
        "X_tr": torch.from_numpy(np.ascontiguousarray(X_tr)),
        "Y_tr": torch.from_numpy(Y_tr),
        "X_te": torch.from_numpy(np.ascontiguousarray(X_te)),
        "Y_te": torch.from_numpy(Y_te),
        "sha256": sha256,
    }


def patchify(imgs: torch.Tensor) -> torch.Tensor:
    n = imgs.size(0)
    return imgs.reshape(n, 3, 8, 4, 8, 4).permute(0, 2, 4, 1, 3, 5).reshape(n, SEQ_LEN, PATCH_DIM).contiguous()


def augment_batch(imgs: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Fast vectorized CIFAR-100 augmentation: RandomCrop(32, pad=4) + HFlip(0.5) + RandomErasing(0.25)."""
    B = imgs.size(0)
    padded = F.pad(imgs, (4, 4, 4, 4), mode="reflect")  # [B, 3, 40, 40]
    dy = torch.randint(0, 9, (B,), generator=gen)
    dx = torch.randint(0, 9, (B,), generator=gen)
    # Vectorized gather indices for 32x32 crops
    r = torch.arange(32)[None, :] + dy[:, None]  # [B, 32]
    c = torch.arange(32)[None, :] + dx[:, None]  # [B, 32]
    b_idx = torch.arange(B)[:, None, None, None]
    ch_idx = torch.arange(3)[None, :, None, None]
    out = padded[b_idx, ch_idx, r[:, None, :, None], c[:, None, None, :]]  # [B, 3, 32, 32]

    # Random horizontal flip (p=0.5)
    flips = torch.rand(B, generator=gen) < 0.5
    if flips.any():
        out = out.clone()
        out[flips] = torch.flip(out[flips], dims=[-1])

    # Random Erasing / Cutout (p=0.25, 8x8 square zeroed in normalized space)
    erase = torch.rand(B, generator=gen) < 0.25
    if erase.any():
        ey = torch.randint(0, 25, (B,), generator=gen)
        ex = torch.randint(0, 25, (B,), generator=gen)
        yy = torch.arange(32)[None, :, None]
        xx = torch.arange(32)[None, None, :]
        mask_y = (yy >= ey[:, None, None]) & (yy < (ey + 8)[:, None, None])
        mask_x = (xx >= ex[:, None, None]) & (xx < (ex + 8)[:, None, None])
        cut_mask = (mask_y & mask_x) & erase[:, None, None]
        out = out.masked_fill(cut_mask[:, None, :, :], 0.0)
    return out


def cosine_warmup_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / max(1, warmup_steps)
    prog = float(step - warmup_steps) / max(1, total_steps - warmup_steps - 1)
    return base_lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))


@torch.no_grad()
def eval_classifier(
    model: s1b.UnifiedTransformer,
    X: torch.Tensor,
    Y: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
    max_n: int | None = None,
) -> dict[str, float]:
    n = X.size(0) if max_n is None else min(X.size(0), max_n)
    tot_ce = 0.0
    tot_top1 = 0.0
    tot_top5 = 0.0
    for i in range(0, n, 256):
        j = min(i + 256, n)
        p = patchify(X[i:j]).to(device, dtype=dtype)
        yb = Y[i:j].to(device)
        logits = model(p).float()
        tot_ce += F.cross_entropy(logits, yb, reduction="sum").item()
        tot_top1 += (logits.argmax(dim=-1) == yb).float().sum().item()
        tot_top5 += (logits.topk(5, dim=-1).indices == yb[:, None]).any(dim=-1).float().sum().item()
    return {
        "ce": round(tot_ce / n, 4),
        "top1": round(tot_top1 / n * 100.0, 2),
        "top5": round(tot_top5 / n * 100.0, 2),
    }


def forward_enc_features(model: s1b.UnifiedTransformer, xp: torch.Tensor) -> torch.Tensor:
    h = model.embed(xp)
    for blk in model.blocks:
        h = blk(h)
    return model.ln_f(h)


def train_cifar100_vit(
    label: str,
    optimizer_kind: str,  # "adamw", "el_metal", "frozen_lh"
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    X_ev: torch.Tensor,
    Y_ev: torch.Tensor,
    epochs: int,
    lr: float,
    lr_head: float,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
    eval_every: int = 5,
    wd_el: float = 0.01,
) -> dict[str, Any]:
    s1b.sync_and_clear(device)
    model, init_hash, n_params = s1b.init_model_paired(
        "vision", D_MODEL, L_LAYERS, NHEAD, NUM_CLASSES, seed, torch.device("cpu"), dtype
    )

    n_tr = X_tr.size(0)
    steps_per_ep = n_tr // BATCH_SIZE
    total_steps = epochs * steps_per_ep
    warmup_steps = min(5 * steps_per_ep, max(1, total_steps // 10))
    gen = torch.Generator().manual_seed(seed * 1000 + 31)
    curve: list[dict[str, Any]] = []
    train_wall_sec = 0.0
    driver_mb = 0.0
    alloc_mb = 0.0

    if optimizer_kind == "adamw":
        model = model.to(device=device, dtype=dtype)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
        gstep = 0
        for ep in range(1, epochs + 1):
            perm = torch.randperm(n_tr, generator=gen)
            if device.type == "mps":
                torch.mps.synchronize()
            t_ep = time.perf_counter()
            for st in range(steps_per_ep):
                lr_c = cosine_warmup_lr(gstep, total_steps, lr, warmup_steps)
                for pg in opt.param_groups:
                    pg["lr"] = lr_c
                idx = perm[st * BATCH_SIZE : (st + 1) * BATCH_SIZE]
                xp = patchify(augment_batch(X_tr[idx], gen)).to(device, dtype=dtype)
                yb = Y_tr[idx].to(device)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(xp).float(), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                gstep += 1
            if device.type == "mps":
                torch.mps.synchronize()
            train_wall_sec += time.perf_counter() - t_ep
            if device.type == "mps":
                alloc_mb = max(alloc_mb, torch.mps.current_allocated_memory() / (1024.0 * 1024.0))
                driver_mb = max(driver_mb, torch.mps.driver_allocated_memory() / (1024.0 * 1024.0))

            if ep == 1 or ep % eval_every == 0 or ep == epochs:
                ev = eval_classifier(model, X_ev, Y_ev, device, dtype)
                tr = eval_classifier(model, X_tr, Y_tr, device, dtype, max_n=5000)
                pt = {
                    "epoch": ep,
                    "steps": gstep,
                    "val_ce": ev["ce"],
                    "val_top1": ev["top1"],
                    "val_top5": ev["top5"],
                    "train_ce": tr["ce"],
                    "train_top1": tr["top1"],
                    "gen_gap": round(ev["ce"] - tr["ce"], 4),
                    "train_sec": round(train_wall_sec, 1),
                }
                curve.append(pt)
                print(
                    f"[{label:22s}] ep={ep:3d}/{epochs} val_ce={pt['val_ce']:.4f} "
                    f"top1={pt['val_top1']:5.2f}% top5={pt['val_top5']:5.2f}% "
                    f"tr1={pt['train_top1']:5.2f}% gap={pt['gen_gap']:+.3f} | {train_wall_sec:6.1f}s",
                    flush=True,
                )
        del opt
    elif optimizer_kind == "frozen_lh":
        model = model.to(device=device, dtype=dtype)
        hm_w = torch.zeros_like(model.head.weight, dtype=torch.float32)
        hv_w = torch.zeros_like(model.head.weight, dtype=torch.float32)
        hm_b = torch.zeros_like(model.head.bias, dtype=torch.float32)
        hv_b = torch.zeros_like(model.head.bias, dtype=torch.float32)
        gstep = 0
        with torch.no_grad():
            for ep in range(1, epochs + 1):
                perm = torch.randperm(n_tr, generator=gen)
                if device.type == "mps":
                    torch.mps.synchronize()
                t_ep = time.perf_counter()
                for st in range(steps_per_ep):
                    gstep += 1
                    lr_c = cosine_warmup_lr(gstep - 1, total_steps, lr_head, warmup_steps)
                    idx = perm[st * BATCH_SIZE : (st + 1) * BATCH_SIZE]
                    xp = patchify(augment_batch(X_tr[idx], gen)).to(device, dtype=dtype)
                    yb = Y_tr[idx].to(device)
                    hf = forward_enc_features(model, xp).mean(dim=1).float()
                    logits = hf @ model.head.weight.float().T + model.head.bias.float()
                    p = F.softmax(logits, dim=-1)
                    p[torch.arange(BATCH_SIZE, device=device), yb] -= 1.0
                    e = p / BATCH_SIZE
                    gw, gb = e.T @ hf, e.sum(dim=0)
                    hm_w = 0.9 * hm_w + 0.1 * gw
                    hv_w = 0.999 * hv_w + 0.001 * (gw * gw)
                    hm_b = 0.9 * hm_b + 0.1 * gb
                    hv_b = 0.999 * hv_b + 0.001 * (gb * gb)
                    bc1, bc2 = 1.0 - 0.9**gstep, 1.0 - 0.999**gstep
                    model.head.weight.copy_(
                        (
                            model.head.weight.float() * (1.0 - lr_c * 0.01)
                            - lr_c * (hm_w / bc1) / (torch.sqrt(hv_w / bc2) + 1e-8)
                        ).to(dtype)
                    )
                    model.head.bias.copy_(
                        (
                            model.head.bias.float() - lr_c * (hm_b / bc1) / (torch.sqrt(hv_b / bc2) + 1e-8)
                        ).to(dtype)
                    )
                if device.type == "mps":
                    torch.mps.synchronize()
                train_wall_sec += time.perf_counter() - t_ep
                if device.type == "mps":
                    alloc_mb = max(alloc_mb, torch.mps.current_allocated_memory() / (1024.0 * 1024.0))
                    driver_mb = max(driver_mb, torch.mps.driver_allocated_memory() / (1024.0 * 1024.0))

                if ep == 1 or ep % eval_every == 0 or ep == epochs:
                    ev = eval_classifier(model, X_ev, Y_ev, device, dtype)
                    tr = eval_classifier(model, X_tr, Y_tr, device, dtype, max_n=5000)
                    pt = {
                        "epoch": ep,
                        "steps": gstep,
                        "val_ce": ev["ce"],
                        "val_top1": ev["top1"],
                        "val_top5": ev["top5"],
                        "train_ce": tr["ce"],
                        "train_top1": tr["top1"],
                        "gen_gap": round(ev["ce"] - tr["ce"], 4),
                        "train_sec": round(train_wall_sec, 1),
                    }
                    curve.append(pt)
                    print(
                        f"[{label:22s}] ep={ep:3d}/{epochs} val_ce={pt['val_ce']:.4f} "
                        f"top1={pt['val_top1']:5.2f}% top5={pt['val_top5']:5.2f}% "
                        f"tr1={pt['train_top1']:5.2f}% gap={pt['gen_gap']:+.3f} | {train_wall_sec:6.1f}s",
                        flush=True,
                    )
        assert all(p.grad is None for p in model.parameters())
    else:
        # Native Rust+Metal align_el_es (ZERO autograd, ZERO inter-layer backprop!)
        eng = MetalTransformerES(False, BATCH_SIZE, SEQ_LEN, D_MODEL, L_LAYERS, NHEAD, NUM_CLASSES, PATCH_DIM)
        s1el.load_into_metal(eng, model)
        gstep = 0
        tr_acc_sum = 0
        tr_tot_sum = 0
        for ep in range(1, epochs + 1):
            perm = torch.randperm(n_tr, generator=gen)
            t_ep = time.perf_counter()
            xs_ep: list[bytes] = []
            ys_ep: list[bytes] = []
            for st in range(steps_per_ep):
                idx = perm[st * BATCH_SIZE : (st + 1) * BATCH_SIZE]
                xp = patchify(augment_batch(X_tr[idx], gen)).to(dtype)
                xs_ep.append(s1el.tensor_to_bf16_bytes(xp))
                ys_ep.append(Y_tr[idx].to(torch.int32).numpy().tobytes())
            lr_ep = cosine_warmup_lr(gstep + steps_per_ep // 2, total_steps, lr, warmup_steps)
            lr_h_ep = cosine_warmup_lr(gstep + steps_per_ep // 2, total_steps, lr_head, warmup_steps)
            stats = eng.train_epoch(xs_ep, ys_ep, float(lr_ep), float(lr_h_ep), wd_el, 4, 0.02, False, gstep)
            train_wall_sec += time.perf_counter() - t_ep
            gstep += steps_per_ep
            tr_acc_sum += int(stats["tr_accept"])
            tr_tot_sum += int(stats["tr_total"])
            alloc_mb = max(alloc_mb, float(stats["alloc_bytes"]) / (1024.0 * 1024.0))
            driver_mb = max(driver_mb, float(stats["driver_bytes"]) / (1024.0 * 1024.0))

            if ep == 1 or ep % eval_every == 0 or ep == epochs:
                s1el.copy_back_from_metal(eng, model)
                m_ev = model.to(device=device, dtype=dtype)
                ev = eval_classifier(m_ev, X_ev, Y_ev, device, dtype)
                tr = eval_classifier(m_ev, X_tr, Y_tr, device, dtype, max_n=5000)
                model = m_ev.to("cpu")
                pt = {
                    "epoch": ep,
                    "steps": gstep,
                    "val_ce": ev["ce"],
                    "val_top1": ev["top1"],
                    "val_top5": ev["top5"],
                    "train_ce": tr["ce"],
                    "train_top1": tr["top1"],
                    "gen_gap": round(ev["ce"] - tr["ce"], 4),
                    "train_sec": round(train_wall_sec, 1),
                    "tr_accept_rate": round(tr_acc_sum / max(1, tr_tot_sum), 4),
                }
                curve.append(pt)
                print(
                    f"[{label:22s}] ep={ep:3d}/{epochs} val_ce={pt['val_ce']:.4f} "
                    f"top1={pt['val_top1']:5.2f}% top5={pt['val_top5']:5.2f}% "
                    f"tr1={pt['train_top1']:5.2f}% gap={pt['gen_gap']:+.3f} "
                    f"tr={pt['tr_accept_rate']:.2f} | {train_wall_sec:6.1f}s",
                    flush=True,
                )
        s1el.copy_back_from_metal(eng, model)
        del eng
        gc.collect()
        assert all(p.grad is None for p in model.parameters())

    final = curve[-1]
    best = max(curve, key=lambda c: c["val_top1"])
    del model
    s1b.sync_and_clear(device)
    return {
        "label": label,
        "optimizer": optimizer_kind,
        "seed": seed,
        "init_hash": init_hash,
        "params": n_params,
        "epochs": epochs,
        "steps": total_steps,
        "lr": lr,
        "lr_head": lr_head,
        "train_wall_sec": round(train_wall_sec, 2),
        "ms_per_step": round(train_wall_sec / max(1, total_steps) * 1000.0, 2),
        "alloc_mb": round(alloc_mb, 1),
        "driver_mb": round(driver_mb, 1),
        "backprop_steps": total_steps if optimizer_kind == "adamw" else 0,
        "zero_grad_verified": optimizer_kind != "adamw",
        "final_val_ce": final["val_ce"],
        "final_val_top1": final["val_top1"],
        "final_val_top5": final["val_top5"],
        "final_train_ce": final["train_ce"],
        "final_train_top1": final["train_top1"],
        "final_gen_gap": final["gen_gap"],
        "best_val_top1": best["val_top1"],
        "best_epoch": best["epoch"],
        "curve": curve,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Long-horizon CIFAR-100 ViT-Tiny supervised study")
    parser.add_argument("--mode", choices=("calibrate", "run", "all"), default="all")
    parser.add_argument("--cal-epochs", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202])
    parser.add_argument("--eval-every", type=int, default=5)
    args = parser.parse_args()

    device, dtype = s1b.get_device_dtype()
    ds = load_cifar100()
    X_tr, Y_tr, X_te, Y_te = ds["X_tr"], ds["Y_tr"], ds["X_te"], ds["Y_te"]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    cal_path = RESULTS_DIR / "cifar100_vit_cal.json"
    out_path = RESULTS_DIR / "cifar100_vit.json"

    # Leak-free 45k/5k calibration split (official 10k test set untouched)
    X_ctr, Y_ctr = X_tr[:45000], Y_tr[:45000]
    X_cval, Y_cval = X_tr[45000:], Y_tr[45000:]

    cal_sel: dict[str, Any] = {}
    if args.mode in ("calibrate", "all"):
        cal_records: list[dict[str, Any]] = []
        print(f"=== CALIBRATION ({args.cal_epochs} epochs on 45K train / 5K cal_val — zero test leakage) ===", flush=True)
        for m_name, kind, lrs in (
            ("adamw", "adamw", (3e-4, 6e-4, 1e-3, 2e-3)),
            ("el_metal", "el_metal", (1e-3, 2e-3, 3e-3, 5e-3, 1e-2, 2e-2)),
        ):
            best_lr, best_ce, best_top1 = lrs[0], 1e9, 0.0
            for lr_v in lrs:
                res = train_cifar100_vit(
                    f"cal_{m_name}_{lr_v:g}",
                    kind,
                    X_ctr,
                    Y_ctr,
                    X_cval,
                    Y_cval,
                    args.cal_epochs,
                    lr_v,
                    3e-3,
                    9001,
                    device,
                    dtype,
                    eval_every=args.cal_epochs,
                )
                ce = res["final_val_ce"]
                top1 = res["final_val_top1"]
                cal_records.append(
                    {
                        "method": m_name,
                        "lr": lr_v,
                        "cal_val_ce": ce,
                        "cal_val_top1": top1,
                        "train_sec": res["train_wall_sec"],
                        "ms_per_step": res["ms_per_step"],
                    }
                )
                if ce < best_ce:
                    best_ce, best_top1, best_lr = ce, top1, lr_v
            cal_sel[m_name] = {"lr": best_lr, "cal_val_ce": best_ce, "cal_val_top1": best_top1}

        cal_path.write_text(json.dumps({"cal_epochs": args.cal_epochs, "selected": cal_sel, "records": cal_records}, indent=2), encoding="utf-8")
        print(f"Selected LRs: {cal_sel}", flush=True)
    else:
        cal_sel = json.loads(cal_path.read_text(encoding="utf-8"))["selected"]

    if args.mode == "calibrate":
        return

    results: dict[str, Any] = {
        "protocol": "experiments/cifar100_vit-plan.md",
        "dataset": "CIFAR-100 (official 50,000 train / 10,000 test, C=100)",
        "dataset_sha256": ds["sha256"],
        "arch": {
            "name": "ViT-Tiny",
            "d": D_MODEL,
            "L": L_LAYERS,
            "nhead": NHEAD,
            "seq_len": SEQ_LEN,
            "patch_dim": PATCH_DIM,
            "num_classes": NUM_CLASSES,
            "batch_size": BATCH_SIZE,
        },
        "calibration": cal_sel,
        "epochs": args.epochs,
        "seeds": args.seeds,
        "runs": [],
        "matched_wallclock": None,
    }

    def save_now() -> None:
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # 1. Control: frozen random trunk + AdamW head (seed 0)
    print(f"\n=== CONTROL: FROZEN RANDOM TRUNK ({args.epochs} epochs, seed={args.seeds[0]}) ===", flush=True)
    res_frz = train_cifar100_vit(
        f"frozen_lh_s{args.seeds[0]}",
        "frozen_lh",
        X_tr,
        Y_tr,
        X_te,
        Y_te,
        args.epochs,
        0.0,
        3e-3,
        args.seeds[0],
        device,
        dtype,
        eval_every=args.eval_every,
    )
    results["runs"].append(res_frz)
    save_now()

    # 2. Paired Long-Horizon Seeds: AdamW vs Rust+Metal eL
    adamw_s0_sec = 0.0
    el_s0_sec = 0.0
    for s in args.seeds:
        print(f"\n=== SEED {s}: ADAMW ({args.epochs} epochs, {args.epochs * (X_tr.size(0) // BATCH_SIZE)} steps) ===", flush=True)
        res_ad = train_cifar100_vit(
            f"adamw_s{s}",
            "adamw",
            X_tr,
            Y_tr,
            X_te,
            Y_te,
            args.epochs,
            cal_sel["adamw"]["lr"],
            3e-3,
            s,
            device,
            dtype,
            eval_every=args.eval_every,
        )
        results["runs"].append(res_ad)
        save_now()

        print(f"\n=== SEED {s}: RUST+METAL eL ({args.epochs} epochs, 0 backprop) ===", flush=True)
        res_el = train_cifar100_vit(
            f"el_metal_s{s}",
            "el_metal",
            X_tr,
            Y_tr,
            X_te,
            Y_te,
            args.epochs,
            cal_sel["el_metal"]["lr"],
            3e-3,
            s,
            device,
            dtype,
            eval_every=args.eval_every,
        )
        assert res_el["init_hash"] == res_ad["init_hash"], "Init hash mismatch!"
        results["runs"].append(res_el)
        save_now()
        if s == args.seeds[0]:
            adamw_s0_sec = res_ad["train_wall_sec"]
            el_s0_sec = res_el["train_wall_sec"]

    # 3. Equal-Wall-Clock Bonus Arm: Rust+Metal eL trained for AdamW's 100-epoch wall-clock budget!
    if el_s0_sec > 0.0 and adamw_s0_sec > el_s0_sec * 1.15:
        matched_ep = max(args.epochs + 20, min(250, int(round(args.epochs * adamw_s0_sec / el_s0_sec))))
        print(
            f"\n=== EQUAL-WALL-CLOCK: RUST+METAL eL ({matched_ep} epochs ≈ {adamw_s0_sec:.0f}s AdamW budget, seed={args.seeds[0]}) ===",
            flush=True,
        )
        res_eq = train_cifar100_vit(
            f"el_metal_eqtime_s{args.seeds[0]}",
            "el_metal",
            X_tr,
            Y_tr,
            X_te,
            Y_te,
            matched_ep,
            cal_sel["el_metal"]["lr"],
            3e-3,
            args.seeds[0],
            device,
            dtype,
            eval_every=10,
        )
        results["matched_wallclock"] = res_eq
        save_now()

    print(f"\nCompleted full CIFAR-100 ViT-Tiny supervised study -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
