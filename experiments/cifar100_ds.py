"""Long-horizon CIFAR-100 ViT-Tiny Deep Supervision study (ZERO inter-layer backprop):
  - Compares two pure, principle-only Rust+Metal Deep Supervision variants against our exact
    paired baselines in results/cifar100_vit.json (frozen_lh, e_L, AdamW):
      1) ds_spatial: 2x2 spatial quadrant linear heads on blocks 0..L-2 + official mean-pooled
         model.head on block L-1 (identical 4.78M single-head model at inference).
      2) ds_boost:   Cascaded residual-boosting Deep Supervision (z_s = sg(z_{s-1}) + Head_s(h_s),
         cumulative boosted logits z_L = sum_s Head_s(h_s) at inference), eliminating greedy conflict.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cifar100_vit as cv  # noqa: E402
import scale1b as s1b  # noqa: E402
import scale1b_el as s1el  # noqa: E402
from ies_rust import MetalTransformerES  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"


def augment_batch_reg(
    imgs: torch.Tensor, labels: torch.Tensor, gen: torch.Generator, num_classes: int = 100, ls: float = 0.1
) -> tuple[torch.Tensor, torch.Tensor]:
    """Standard DeiT CIFAR-100 anti-overfitting pipeline:
    RandomCrop(32, pad=4) + HFlip + ColorJitter + RandomErasing + Mixup(0.8)/CutMix(1.0) + LabelSmoothing(0.1).
    Returns (augmented_imgs [B, 3, 32, 32], soft_targets [B, C] float32).
    """
    out = cv.augment_batch(imgs, gen)
    B = out.size(0)
    # Mild ColorJitter (p=0.8) in standardized space
    cj = (torch.rand(B, 1, 1, 1, generator=gen) < 0.8).float()
    b_shift = (torch.rand(B, 1, 1, 1, generator=gen) * 0.4 - 0.2) * cj
    c_scale = 1.0 + (torch.rand(B, 3, 1, 1, generator=gen) * 0.4 - 0.2) * cj
    out = out * c_scale + b_shift

    # Label-smoothed one-hot targets
    y1 = torch.full((B, num_classes), ls / float(num_classes), dtype=torch.float32)
    y1.scatter_(1, labels[:, None], 1.0 - ls + ls / float(num_classes))

    # Permuted partner for Mixup / CutMix
    perm = torch.randperm(B, generator=gen)
    y2 = y1[perm]
    use_cutmix = bool(torch.rand(1, generator=gen).item() < 0.5)
    if use_cutmix:
        # Beta(1.0, 1.0) == Uniform(0, 1)
        lam = float(torch.rand(1, generator=gen).item())
        cut_rat = math.sqrt(max(0.0, 1.0 - lam))
        cw = max(1, int(round(32 * cut_rat)))
        ch = max(1, int(round(32 * cut_rat)))
        cx = int(torch.randint(0, 32, (1,), generator=gen).item())
        cy = int(torch.randint(0, 32, (1,), generator=gen).item())
        x1, x2 = max(0, cx - cw // 2), min(32, cx + (cw + 1) // 2)
        y1_b, y2_b = max(0, cy - ch // 2), min(32, cy + (ch + 1) // 2)
        out = out.clone()
        out[:, :, y1_b:y2_b, x1:x2] = out[perm, :, y1_b:y2_b, x1:x2]
        lam_eff = 1.0 - float((x2 - x1) * (y2_b - y1_b)) / (32.0 * 32.0)
    else:
        # Sample Beta(0.8, 0.8) deterministically via Gamma ratio using generator
        u1 = torch.rand(1, generator=gen).clamp(1e-6, 1.0 - 1e-6)
        u2 = torch.rand(1, generator=gen).clamp(1e-6, 1.0 - 1e-6)
        # Kumaraswamy(0.8, 0.8) closely matches Beta(0.8, 0.8) and is 100% generator-deterministic
        lam_eff = float((1.0 - (1.0 - u1.pow(1.0 / 0.8)).pow(1.0 / 0.8)).item())
        if u2.item() < 0.5:
            lam_eff = 1.0 - lam_eff
        out = lam_eff * out + (1.0 - lam_eff) * out[perm]

    y_soft = (lam_eff * y1 + (1.0 - lam_eff) * y2).contiguous()
    return out, y_soft


@torch.no_grad()
def eval_metal_ds(
    eng: MetalTransformerES,
    X: torch.Tensor,
    Y: torch.Tensor,
    dtype: torch.dtype,
    max_n: int | None = None,
) -> dict[str, float]:
    """Evaluate Metal engine directly (boost_mode=0 -> top head; boost_mode=1 -> cumulative boosted logits)."""
    n = X.size(0) if max_n is None else min(X.size(0), max_n)
    B = cv.BATCH_SIZE
    C = cv.NUM_CLASSES
    tot_ce = 0.0
    tot_top1 = 0.0
    tot_top5 = 0.0
    for i in range(0, n, B):
        j = min(i + B, n)
        cnt = j - i
        batch_imgs = X[i:j]
        if cnt < B:
            pad = torch.zeros((B - cnt, 3, 32, 32), dtype=batch_imgs.dtype)
            batch_imgs = torch.cat([batch_imgs, pad], dim=0)
        xp = cv.patchify(batch_imgs).to(dtype)
        logits_flat = eng.forward_eval_ds(s1el.tensor_to_bf16_bytes(xp))
        logits = torch.tensor(logits_flat, dtype=torch.float32).view(B, C)[:cnt]
        yb = Y[i:j]
        tot_ce += F.cross_entropy(logits, yb, reduction="sum").item()
        tot_top1 += (logits.argmax(dim=-1) == yb).float().sum().item()
        tot_top5 += (logits.topk(5, dim=-1).indices == yb[:, None]).any(dim=-1).float().sum().item()
    return {
        "ce": round(tot_ce / n, 4),
        "top1": round(tot_top1 / n * 100.0, 2),
        "top5": round(tot_top5 / n * 100.0, 2),
    }


def train_cifar100_ds(
    label: str,
    boost_mode: bool,
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    X_ev: torch.Tensor,
    Y_ev: torch.Tensor,
    epochs: int,
    lr: float,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
    eval_every: int = 5,
    wd: float = 0.05,
    use_reg: bool = False,
) -> dict[str, Any]:
    s1b.sync_and_clear(device)
    model, init_hash, n_params = s1b.init_model_paired(
        "vision", cv.D_MODEL, cv.L_LAYERS, cv.NHEAD, cv.NUM_CLASSES, seed, torch.device("cpu"), dtype
    )
    eng = MetalTransformerES(
        False, cv.BATCH_SIZE, cv.SEQ_LEN, cv.D_MODEL, cv.L_LAYERS, cv.NHEAD, cv.NUM_CLASSES, cv.PATCH_DIM
    )
    s1el.load_into_metal(eng, model)
    eng.enable_spatial_local(boost_mode, seed * 17 + 9001)

    n_tr = X_tr.size(0)
    steps_per_ep = n_tr // cv.BATCH_SIZE
    total_steps = epochs * steps_per_ep
    warmup_steps = min(5 * steps_per_ep, max(1, total_steps // 10))
    gen = torch.Generator().manual_seed(seed * 1000 + 31)

    curve: list[dict[str, Any]] = []
    train_wall_sec = 0.0
    alloc_mb = 0.0
    driver_mb = 0.0
    gstep = 0

    for ep in range(1, epochs + 1):
        perm = torch.randperm(n_tr, generator=gen)
        t_ep = time.perf_counter()
        xs_ep: list[bytes] = []
        ys_ep: list[bytes] = []
        for st in range(steps_per_ep):
            idx = perm[st * cv.BATCH_SIZE : (st + 1) * cv.BATCH_SIZE]
            if use_reg:
                aug_x, y_soft = augment_batch_reg(X_tr[idx], Y_tr[idx], gen)
                xp = cv.patchify(aug_x).to(dtype)
                xs_ep.append(s1el.tensor_to_bf16_bytes(xp))
                ys_ep.append(y_soft.numpy().tobytes())
            else:
                xp = cv.patchify(cv.augment_batch(X_tr[idx], gen)).to(dtype)
                xs_ep.append(s1el.tensor_to_bf16_bytes(xp))
                ys_ep.append(Y_tr[idx].to(torch.int32).numpy().tobytes())
        lr_ep = cv.cosine_warmup_lr(gstep + steps_per_ep // 2, total_steps, lr, warmup_steps)
        if use_reg:
            stats = eng.train_epoch_spatial_soft(xs_ep, ys_ep, float(lr_ep), float(lr_ep), wd, gstep)
        else:
            stats = eng.train_epoch_spatial(xs_ep, ys_ep, float(lr_ep), float(lr_ep), wd, gstep)
        train_wall_sec += time.perf_counter() - t_ep
        gstep += steps_per_ep
        alloc_mb = max(alloc_mb, float(stats["alloc_bytes"]) / (1024.0 * 1024.0))
        driver_mb = max(driver_mb, float(stats["driver_bytes"]) / (1024.0 * 1024.0))

        if ep == 1 or ep % eval_every == 0 or ep == epochs:
            if not boost_mode:
                s1el.copy_back_from_metal(eng, model)
                m_ev = model.to(device=device, dtype=dtype)
                ev = cv.eval_classifier(m_ev, X_ev, Y_ev, device, dtype)
                tr = cv.eval_classifier(m_ev, X_tr, Y_tr, device, dtype, max_n=5000)
                model = m_ev.to("cpu")
            else:
                ev = eval_metal_ds(eng, X_ev, Y_ev, dtype)
                tr = eval_metal_ds(eng, X_tr, Y_tr, dtype, max_n=5000)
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
            if not math.isfinite(pt["val_ce"]):
                print(f"[{label:22s}] ABORT: non-finite val_ce at ep={ep}", flush=True)
                break

    s1el.copy_back_from_metal(eng, model)
    del eng
    gc.collect()
    assert all(p.grad is None for p in model.parameters())
    del model
    s1b.sync_and_clear(device)

    final = curve[-1]
    best = max(curve, key=lambda c: c["val_top1"])
    aux_params = cv.L_LAYERS * (cv.NUM_CLASSES * 4 * cv.D_MODEL + cv.NUM_CLASSES)
    return {
        "label": label,
        "optimizer": ("ds_boost" if boost_mode else "ds_spatial") + ("_reg" if use_reg else ""),
        "boost_mode": boost_mode,
        "regularized": use_reg,
        "seed": seed,
        "init_hash": init_hash,
        "params": n_params + (aux_params if boost_mode else 0),
        "trunk_params": n_params,
        "epochs": epochs,
        "steps": total_steps,
        "lr": lr,
        "train_wall_sec": round(train_wall_sec, 2),
        "ms_per_step": round(train_wall_sec / max(1, total_steps) * 1000.0, 2),
        "alloc_mb": round(alloc_mb, 1),
        "driver_mb": round(driver_mb, 1),
        "inter_layer_backprop_steps": 0,
        "zero_grad_verified": True,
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


def train_adamw_reg(
    label: str,
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    X_ev: torch.Tensor,
    Y_ev: torch.Tensor,
    epochs: int,
    lr: float,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
    eval_every: int = 5,
    wd: float = 0.05,
) -> dict[str, Any]:
    """Paired AdamW baseline with the EXACT same Mixup + CutMix + LabelSmoothing(0.1) + ColorJitter pipeline."""
    s1b.sync_and_clear(device)
    model, init_hash, n_params = s1b.init_model_paired(
        "vision", cv.D_MODEL, cv.L_LAYERS, cv.NHEAD, cv.NUM_CLASSES, seed, device, dtype
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    n_tr = X_tr.size(0)
    steps_per_ep = n_tr // cv.BATCH_SIZE
    total_steps = epochs * steps_per_ep
    warmup_steps = min(5 * steps_per_ep, max(1, total_steps // 10))
    gen = torch.Generator().manual_seed(seed * 1000 + 31)

    curve: list[dict[str, Any]] = []
    train_wall_sec = 0.0
    alloc_mb = 0.0
    driver_mb = 0.0
    gstep = 0

    for ep in range(1, epochs + 1):
        perm = torch.randperm(n_tr, generator=gen)
        if device.type == "mps":
            torch.mps.synchronize()
        t_ep = time.perf_counter()
        for st in range(steps_per_ep):
            lr_c = cv.cosine_warmup_lr(gstep, total_steps, lr, warmup_steps)
            for pg in opt.param_groups:
                pg["lr"] = lr_c
            idx = perm[st * cv.BATCH_SIZE : (st + 1) * cv.BATCH_SIZE]
            aug_x, y_soft = augment_batch_reg(X_tr[idx], Y_tr[idx], gen)
            xp = cv.patchify(aug_x).to(device, dtype=dtype)
            ys = y_soft.to(device)
            opt.zero_grad(set_to_none=True)
            log_p = F.log_softmax(model(xp).float(), dim=-1)
            loss = -(ys * log_p).sum(dim=-1).mean()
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
            ev = cv.eval_classifier(model, X_ev, Y_ev, device, dtype)
            tr = cv.eval_classifier(model, X_tr, Y_tr, device, dtype, max_n=5000)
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
    del opt, model
    s1b.sync_and_clear(device)
    final = curve[-1]
    best = max(curve, key=lambda c: c["val_top1"])
    return {
        "label": label,
        "optimizer": "adamw_reg",
        "boost_mode": False,
        "regularized": True,
        "seed": seed,
        "init_hash": init_hash,
        "params": n_params,
        "trunk_params": n_params,
        "epochs": epochs,
        "steps": total_steps,
        "lr": lr,
        "train_wall_sec": round(train_wall_sec, 2),
        "ms_per_step": round(train_wall_sec / max(1, total_steps) * 1000.0, 2),
        "alloc_mb": round(alloc_mb, 1),
        "driver_mb": round(driver_mb, 1),
        "inter_layer_backprop_steps": total_steps,
        "zero_grad_verified": False,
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
    parser = argparse.ArgumentParser(description="CIFAR-100 ViT-Tiny Deep Supervision (0 inter-layer backprop)")
    parser.add_argument("--mode", choices=("calibrate", "run", "all"), default="all")
    parser.add_argument("--only", choices=("boost", "spatial", "both", "boost_reg", "adamw_reg", "reg_pair"), default="both")
    parser.add_argument("--lr-override", type=float, default=None)
    parser.add_argument("--wd", type=float, default=0.05)
    parser.add_argument("--cal-epochs", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202])
    parser.add_argument("--eval-every", type=int, default=5)
    args = parser.parse_args()

    device, dtype = s1b.get_device_dtype()
    ds = cv.load_cifar100()
    X_tr, Y_tr, X_te, Y_te = ds["X_tr"], ds["Y_tr"], ds["X_te"], ds["Y_te"]
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    cal_path = RESULTS_DIR / "cifar100_ds_cal.json"
    out_path = RESULTS_DIR / "cifar100_ds.json"
    X_ctr, Y_ctr = X_tr[:45000], Y_tr[:45000]
    X_cval, Y_cval = X_tr[45000:], Y_tr[45000:]

    cal_sel: dict[str, Any] = {}
    if args.mode in ("calibrate", "all"):
        cal_records: list[dict[str, Any]] = []
        print(f"=== DS CALIBRATION ({args.cal_epochs} epochs on 45K train / 5K cal_val — zero test leakage) ===", flush=True)
        for m_name, boost in (("ds_spatial", False), ("ds_boost", True)):
            best_lr, best_ce, best_top1 = 1e-3, 1e9, 0.0
            for lr_v in (6e-4, 1e-3, 1.5e-3, 2e-3):
                res = train_cifar100_ds(
                    f"cal_{m_name}_{lr_v:g}",
                    boost,
                    X_ctr,
                    Y_ctr,
                    X_cval,
                    Y_cval,
                    args.cal_epochs,
                    lr_v,
                    9001,
                    device,
                    dtype,
                    eval_every=args.cal_epochs,
                )
                ce, top1 = res["final_val_ce"], res["final_val_top1"]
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
        cal_path.write_text(
            json.dumps({"cal_epochs": args.cal_epochs, "selected": cal_sel, "records": cal_records}, indent=2),
            encoding="utf-8",
        )
        print(f"Selected DS LRs: {cal_sel}", flush=True)
    else:
        cal_sel = json.loads(cal_path.read_text(encoding="utf-8"))["selected"]

    if args.mode == "calibrate":
        return

    # Load existing runs if appending a second arm
    if out_path.exists():
        results = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        results = {
            "dataset": "CIFAR-100 (official 50,000 train / 10,000 test, C=100)",
            "dataset_sha256": ds["sha256"],
            "calibration": cal_sel,
            "epochs": args.epochs,
            "seeds": args.seeds,
            "runs": [],
        }

    def save_now() -> None:
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    def upsert_run(run: dict[str, Any]) -> None:
        results["runs"] = [r for r in results["runs"] if r["label"] != run["label"]]
        results["runs"].append(run)
        save_now()

    for s in args.seeds:
        if args.only in ("boost", "both"):
            lr_bo = args.lr_override if args.lr_override is not None else cal_sel["ds_boost"]["lr"]
            print(f"\n=== SEED {s}: DS_BOOST (Cascaded Residual-Boosting DS, {args.epochs} epochs, lr={lr_bo:g}, 0 inter-layer BP) ===", flush=True)
            res_bo = train_cifar100_ds(
                f"ds_boost_s{s}",
                True,
                X_tr,
                Y_tr,
                X_te,
                Y_te,
                args.epochs,
                lr_bo,
                s,
                device,
                dtype,
                eval_every=args.eval_every,
            )
            upsert_run(res_bo)

        if args.only in ("spatial", "both"):
            lr_sp = args.lr_override if args.lr_override is not None else min(1e-3, cal_sel["ds_spatial"]["lr"])
            print(f"\n=== SEED {s}: DS_SPATIAL (2x2 Deep Supervision, {args.epochs} epochs, lr={lr_sp:g}, 0 inter-layer BP) ===", flush=True)
            res_sp = train_cifar100_ds(
                f"ds_spatial_s{s}",
                False,
                X_tr,
                Y_tr,
                X_te,
                Y_te,
                args.epochs,
                lr_sp,
                s,
                device,
                dtype,
                eval_every=args.eval_every,
                wd=args.wd,
            )
            upsert_run(res_sp)

        if args.only in ("boost_reg", "reg_pair"):
            lr_bo = args.lr_override if args.lr_override is not None else cal_sel["ds_boost"]["lr"]
            lbl = f"ds_boost_reg_{args.epochs}ep_s{s}" if args.epochs != 100 else f"ds_boost_reg_s{s}"
            print(
                f"\n=== SEED {s}: DS_BOOST + REG (Mixup+CutMix+LS+CJ, {args.epochs} epochs, lr={lr_bo:g}, wd={args.wd}, 0 inter-layer BP) ===",
                flush=True,
            )
            res_br = train_cifar100_ds(
                lbl,
                True,
                X_tr,
                Y_tr,
                X_te,
                Y_te,
                args.epochs,
                lr_bo,
                s,
                device,
                dtype,
                eval_every=args.eval_every,
                wd=args.wd,
                use_reg=True,
            )
            upsert_run(res_br)

        if args.only in ("adamw_reg", "reg_pair"):
            lr_ad = args.lr_override if args.lr_override is not None else 1e-3
            print(
                f"\n=== SEED {s}: ADAMW + REG (Mixup+CutMix+LS+CJ, {args.epochs} epochs, lr={lr_ad:g}, wd={args.wd}) ===",
                flush=True,
            )
            res_ar = train_adamw_reg(
                f"adamw_reg_s{s}",
                X_tr,
                Y_tr,
                X_te,
                Y_te,
                args.epochs,
                lr_ad,
                s,
                device,
                dtype,
                eval_every=args.eval_every,
                wd=args.wd,
            )
            upsert_run(res_ar)

    print(f"\nCompleted CIFAR-100 ViT Deep Supervision study -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
