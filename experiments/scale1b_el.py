"""Native Rust+Metal (`ies_rust.MetalTransformerES`) 1M -> 1.007B Language & Vision sweep for
`align_el_es` (Final-Residual e_L + Zero-Memory Global ES Trust-Region Newton), strictly paired
bit-for-bit (`init_hash` & mini-batches) with `results/scale1b.json`.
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

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scale1b as s1b  # noqa: E402
from ies_rust import MetalTransformerES  # noqa: E402

RESULTS_DIR = s1b.RESULTS_DIR
METHOD_NAME = "align_el_es"


def tensor_to_bf16_bytes(t: torch.Tensor) -> bytes:
    return t.detach().to("cpu", dtype=torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()


def load_into_metal(eng: MetalTransformerES, model: s1b.UnifiedTransformer) -> None:
    eng.set_global_weights(
        tensor_to_bf16_bytes(model.in_proj.weight),
        tensor_to_bf16_bytes(model.pos[0]),
        tensor_to_bf16_bytes(model.ln_f.weight),
        tensor_to_bf16_bytes(model.ln_f.bias),
        tensor_to_bf16_bytes(model.head.weight),
        tensor_to_bf16_bytes(model.head.bias),
    )
    for s, blk in enumerate(model.blocks):
        eng.set_block_weights(
            s,
            tensor_to_bf16_bytes(blk.ln1.weight),
            tensor_to_bf16_bytes(blk.ln1.bias),
            tensor_to_bf16_bytes(blk.q_proj.weight),
            tensor_to_bf16_bytes(blk.k_proj.weight),
            tensor_to_bf16_bytes(blk.v_proj.weight),
            tensor_to_bf16_bytes(blk.o_proj.weight),
            tensor_to_bf16_bytes(blk.ln2.weight),
            tensor_to_bf16_bytes(blk.ln2.bias),
            tensor_to_bf16_bytes(blk.fc1.weight),
            tensor_to_bf16_bytes(blk.fc2.weight),
        )


def copy_back_from_metal(eng: MetalTransformerES, model: s1b.UnifiedTransformer) -> None:
    def assign(p: torch.Tensor, raw: bytes) -> None:
        arr = np.frombuffer(raw, dtype=np.uint16).copy()
        t = torch.from_numpy(arr).view(torch.bfloat16).reshape(p.shape)
        p.data.copy_(t.to(p.device, dtype=p.dtype))

    in_p, pos_b, lfw, lfb, hw, hb = eng.get_global_weights()
    assign(model.in_proj.weight, in_p)
    assign(model.pos[0], pos_b)
    assign(model.ln_f.weight, lfw)
    assign(model.ln_f.bias, lfb)
    assign(model.head.weight, hw)
    assign(model.head.bias, hb)
    for s, blk in enumerate(model.blocks):
        q, k, v, o, fc1, fc2 = eng.get_block_weights(s)
        assign(blk.q_proj.weight, q)
        assign(blk.k_proj.weight, k)
        assign(blk.v_proj.weight, v)
        assign(blk.o_proj.weight, o)
        assign(blk.fc1.weight, fc1)
        assign(blk.fc2.weight, fc2)


def pack_batches(
    domain: str,
    batches: list[tuple[torch.Tensor, torch.Tensor]],
) -> tuple[list[bytes], list[bytes]]:
    if domain == "language":
        xs = [x.detach().to("cpu", dtype=torch.int32).contiguous().numpy().tobytes() for x, _ in batches]
    else:
        xs = [tensor_to_bf16_bytes(x) for x, _ in batches]
    ys = [y.detach().to("cpu", dtype=torch.int32).contiguous().numpy().tobytes() for _, y in batches]
    return xs, ys


def calibration_grid_el(scale_tag: str) -> list[dict[str, float]]:
    if scale_tag in ("1M", "10M"):
        return [{"lr_trunk": v, "lr_head": 3e-3} for v in (1e-2, 3e-2, 6e-2)]
    if scale_tag == "100M":
        return [{"lr_trunk": v, "lr_head": 3e-3} for v in (3e-3, 1e-2, 3e-2)]
    return [{"lr_trunk": v, "lr_head": 3e-3} for v in (1e-3, 3e-3, 1e-2)]


def run_single_el_metal(
    domain: str,
    spec: s1b.ScaleSpec,
    seed: int,
    hparams: dict[str, float],
    train_batches: list[tuple[torch.Tensor, torch.Tensor]],
    eval_batches: list[tuple[torch.Tensor, torch.Tensor]],
    train_eval_batches: list[tuple[torch.Tensor, torch.Tensor]],
    num_classes: int,
    device: torch.device,
    dtype: torch.dtype,
    split_label: str,
    tr_every: int = 4,
) -> dict[str, Any]:
    s1b.sync_and_clear(device)
    # Build paired model directly on CPU in bf16 so 1B doesn't occupy MPS while Metal engine owns GPU buffers
    model, init_hash, n_params = s1b.init_model_paired(
        domain=domain,
        d=spec.d,
        L=spec.L,
        nhead=spec.nhead,
        num_classes=num_classes,
        seed=seed,
        device=torch.device("cpu"),
        dtype=dtype,
    )
    xs, ys = pack_batches(domain, train_batches)

    eng = MetalTransformerES(
        domain == "language",
        s1b.BATCH_SIZE,
        s1b.SEQ_LEN,
        spec.d,
        spec.L,
        spec.nhead,
        num_classes,
        s1b.PATCH_DIM,
    )
    load_into_metal(eng, model)

    t0 = time.perf_counter()
    st = eng.train_epoch(
        xs,
        ys,
        float(hparams["lr_trunk"]),
        float(hparams["lr_head"]),
        float(s1b.WEIGHT_DECAY),
        tr_every,
        0.02,
    )
    wall_sec = time.perf_counter() - t0

    copy_back_from_metal(eng, model)
    alloc_gb = st["alloc_bytes"] / 1e9
    driver_gb = st["driver_bytes"] / 1e9
    del eng
    gc.collect()

    # Verify zero-grad invariant and evaluate with the EXACT same PyTorch evaluator as scale1b.py!
    zero_grad_verified = all(p.grad is None for p in model.parameters())
    assert zero_grad_verified, "Non-None grad detected in Rust+Metal align_el_es!"

    model = model.to(device=device, dtype=dtype)
    val_ce, val_acc = s1b.evaluate_model(model, eval_batches, domain)
    train_ce, train_acc = s1b.evaluate_model(model, train_eval_batches, domain)
    val_ppl = math.exp(min(20.0, val_ce)) if domain == "language" else None

    del model
    s1b.sync_and_clear(device)

    n_steps = len(train_batches)
    return {
        "domain": domain,
        "scale": spec.tag,
        "d": spec.d,
        "L": spec.L,
        "nhead": spec.nhead,
        "params": n_params,
        "method": METHOD_NAME,
        "backend": "rust_metal",
        "seed": seed,
        "split": split_label,
        "steps": n_steps,
        "batch_size": s1b.BATCH_SIZE,
        "seq_len": s1b.SEQ_LEN,
        "dtype": "bfloat16",
        "init_hash": init_hash,
        "hparams": hparams,
        "tr_every": tr_every,
        "val_ce": round(val_ce, 6),
        "val_acc": round(val_acc, 6),
        "val_ppl": round(val_ppl, 4) if val_ppl is not None else None,
        "train_ce": round(train_ce, 6),
        "train_acc": round(train_acc, 6),
        "gen_gap": round(val_ce - train_ce, 6),
        "wall_sec": round(wall_sec, 4),
        "ms_per_step": round(wall_sec / max(1, n_steps) * 1000.0, 2),
        "peak_alloc_gb": round(alloc_gb, 4),
        "peak_driver_gb": round(driver_gb, 4),
        "forward_equivs": round(float(st["forward_equivs"]), 2),
        "backprop_steps": 0,
        "tr_accept_rate": round(float(st["tr_accept_rate"]), 4),
        "zero_grad_verified": zero_grad_verified,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Rust+Metal 1M -> 1.007B align_el_es benchmark")
    parser.add_argument("--mode", choices=("calibrate", "eval", "both"), default="both")
    parser.add_argument("--domains", nargs="+", choices=s1b.DOMAINS, default=list(s1b.DOMAINS))
    parser.add_argument("--scales", nargs="+", choices=list(s1b.SCALE_BY_TAG.keys()), default=list(s1b.SCALE_BY_TAG.keys()))
    parser.add_argument("--tr-every", type=int, default=4)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    assert MetalTransformerES.is_available(), "Rust+Metal backend requires macOS"
    device, dtype = s1b.get_device_dtype()
    datasets = {"language": s1b.load_shakespeare(), "vision": s1b.load_cifar10()}
    selected_domains = tuple(args.domains)
    selected_scales = tuple(s1b.SCALE_BY_TAG[s] for s in args.scales)

    cal_path = RESULTS_DIR / "scale1b_el_calibration.json"
    jsonl_path = RESULTS_DIR / "scale1b_el.jsonl"
    json_path = RESULTS_DIR / "scale1b_el.json"

    base_hashes: dict[tuple[str, str, int], str] = {}
    base_json = RESULTS_DIR / "scale1b.json"
    if base_json.exists():
        for r in json.loads(base_json.read_text(encoding="utf-8"))["records"]:
            base_hashes[(r["domain"], r["scale"], r["seed"])] = r["init_hash"]

    cal_data: dict[str, Any] = {"records": [], "selected": {}}
    if (not args.no_resume) and cal_path.exists():
        cal_data = json.loads(cal_path.read_text(encoding="utf-8"))

    if args.mode in ("calibrate", "both"):
        done_cal = {
            (r["domain"], r["scale"], json.dumps(r["hparams"], sort_keys=True)) for r in cal_data.get("records", [])
        }
        for domain in selected_domains:
            ds = datasets[domain]
            for spec in selected_scales:
                n_steps = 60 if spec.tag == "1B" else spec.cal_steps
                tr_b = s1b.make_batches(domain, ds["train"], n_steps, s1b.BATCH_SIZE, s1b.SEQ_LEN, s1b.CAL_SEED + 1, device, dtype)
                ev_b = s1b.make_batches(domain, ds["cal_val"], s1b.EVAL_BATCHES, s1b.BATCH_SIZE, s1b.SEQ_LEN, s1b.CAL_SEED + 2, device, dtype)
                tr_ev_b = tr_b[-min(s1b.EVAL_BATCHES, len(tr_b)) :]
                for hp in calibration_grid_el(spec.tag):
                    key = (domain, spec.tag, json.dumps(hp, sort_keys=True))
                    if key in done_cal:
                        continue
                    rec = run_single_el_metal(
                        domain, spec, s1b.CAL_SEED, hp, tr_b, ev_b, tr_ev_b, ds["num_classes"], device, dtype, "cal_val", args.tr_every
                    )
                    cal_data["records"].append(rec)
                    done_cal.add(key)
                    print(
                        f"[CAL-METAL] {domain:8s} {spec.tag:4s} hp={hp} | val_ce={rec['val_ce']:.4f} "
                        f"acc={rec['val_acc']*100:5.2f}% gap={rec['gen_gap']:+.4f} tr={rec['tr_accept_rate']:.2f} | "
                        f"{rec['wall_sec']:5.1f}s ({rec['ms_per_step']:5.1f}ms/st) | alloc={rec['peak_alloc_gb']:.2f}GB",
                        flush=True,
                    )
                    cal_path.write_text(json.dumps(cal_data, indent=2), encoding="utf-8")
                cands = [
                    r for r in cal_data["records"]
                    if r["domain"] == domain and r["scale"] == spec.tag and math.isfinite(r["val_ce"])
                ]
                best = min(cands, key=lambda r: r["val_ce"])
                cal_data["selected"][f"{domain}:{spec.tag}:{METHOD_NAME}"] = {
                    "hparams": best["hparams"],
                    "cal_val_ce": best["val_ce"],
                    "cal_val_acc": best["val_acc"],
                    "cal_steps": best["steps"],
                }
                cal_path.write_text(json.dumps(cal_data, indent=2), encoding="utf-8")
                del tr_b, ev_b, tr_ev_b
                s1b.sync_and_clear(device)

    if args.mode in ("eval", "both"):
        records: list[dict[str, Any]] = []
        if (not args.no_resume) and jsonl_path.exists():
            for line in jsonl_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    records.append(json.loads(line))
        done_eval = {(r["domain"], r["scale"], r["seed"]) for r in records}

        for domain in selected_domains:
            ds = datasets[domain]
            for spec in selected_scales:
                sel_key = f"{domain}:{spec.tag}:{METHOD_NAME}"
                hp = cal_data["selected"][sel_key]["hparams"]
                for seed in spec.holdout_seeds:
                    if (domain, spec.tag, seed) in done_eval:
                        continue
                    tr_b = s1b.make_batches(domain, ds["train"], s1b.MAIN_STEPS, s1b.BATCH_SIZE, s1b.SEQ_LEN, seed * 100 + 1, device, dtype)
                    ev_b = s1b.make_batches(domain, ds["test_val"], s1b.EVAL_BATCHES, s1b.BATCH_SIZE, s1b.SEQ_LEN, seed * 100 + 2, device, dtype)
                    tr_ev_b = tr_b[-s1b.EVAL_BATCHES :]
                    rec = run_single_el_metal(
                        domain, spec, seed, hp, tr_b, ev_b, tr_ev_b, ds["num_classes"], device, dtype, "test_val", args.tr_every
                    )
                    if (domain, spec.tag, seed) in base_hashes:
                        assert rec["init_hash"] == base_hashes[(domain, spec.tag, seed)], (
                            f"init_hash mismatch vs scale1b.json on {domain}/{spec.tag}/s={seed}!"
                        )
                    records.append(rec)
                    done_eval.add((domain, spec.tag, seed))
                    with jsonl_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec) + "\n")
                    ppl_str = f" ppl={rec['val_ppl']:6.2f}" if rec["val_ppl"] is not None else ""
                    print(
                        f"[EVAL-METAL] {domain:8s} {spec.tag:4s} s={seed} | val_ce={rec['val_ce']:.4f}{ppl_str} "
                        f"acc={rec['val_acc']*100:5.2f}% gap={rec['gen_gap']:+.4f} tr={rec['tr_accept_rate']:.2f} | "
                        f"{rec['wall_sec']:5.1f}s ({rec['ms_per_step']:5.1f}ms/st) | "
                        f"alloc={rec['peak_alloc_gb']:.2f}GB drv={rec['peak_driver_gb']:.2f}GB",
                        flush=True,
                    )
                    del tr_b, ev_b, tr_ev_b
                    s1b.sync_and_clear(device)

        payload = {
            "method": METHOD_NAME,
            "backend": "rust_metal",
            "paired_with": "results/scale1b.json",
            "tr_every": args.tr_every,
            "calibration": cal_data["selected"],
            "records": records,
        }
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
