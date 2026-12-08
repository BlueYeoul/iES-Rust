# 1M → 1B Scaling Protocol (Language & Vision): Forward-Only ES vs Backprop (`AdamW`) and Baseline ES

This document freezes the experimental protocol for scaling continuous-weight (`bf16`) Transformer training from **~1M to 1.007B parameters (`>1,000×` span)** across both **Language** and **Vision**, comparing our forward-only ES methods (`dfa_es`, `align_es`) directly against **end-to-end backpropagation (`adamw`)**, **existing zero-order ES (`mezo_es`, `ray_es`)**, and a **frozen-trunk random-feature control (`frozen_lh`)**.

---

## 1. Research Questions

1. **vs Backpropagation (`AdamW`) up to 1B**: Do forward-only, zero-autograd ES methods (`align_es`, `dfa_es`) match or outperform end-to-end backpropagation (`AdamW`) on **Language** and **Vision** as Transformer scale increases from `1M → 10M → 100M → 300M → 1.007B`?
2. **vs Existing ES (`mezo_es`, `ray_es`)**: How do `dfa_es` and `align_es` compare against standard 1B-capable black-box ES (`MeZO` 2-point antithetic SPSA and `ray_es`, our `BehaviorES` output-recombination scaled via in-place seed regeneration)?
3. **Generalization vs Overfitting/Memorization**: At 100M–1.007B parameters, how does the train-to-validation generalization gap (`val_ce - train_ce`) evolve for ES vs `AdamW`?
4. **Memory & Compute Scaling**: How do peak GPU memory (GB), forward-equivalent cost, and wall-clock time scale from `1M` to `1.007B` when eliminating inter-layer backward activation graphs?

---

## 2. Unified Backbone & 5-Scale Ladder (`1M → 1.007B`)

Both domains use the **exact same Pre-LN Transformer architecture** (`T = 64` tokens, `d_head = 64`, `ff = 4d`, `GELU`, residual scale $1/\sqrt{2L}$, `bf16` weights on Apple M5 Pro MPS GPU, `fp32` loss/softmax/Newton surrogate):

| Scale Tag | Width `d` | Depth `L` | Heads (`d_head=64`) | Language Params | Vision Params |
|---|---:|---:|---:|---:|---:|
| `1M` | 192 | 2 | 3 | 0.93M | 0.92M |
| `10M` | 512 | 3 | 8 | 9.54M | 9.50M |
| `100M` | 1024 | 8 | 16 | 100.92M | 100.85M |
| `300M` | 1536 | 11 | 24 | 311.83M | 311.73M |
| `1B` | 2048 | 20 | 32 | **1,007.23M (1.007B)** | **1,007.09M (1.007B)** |

---

## 3. Datasets & Leak-Free Splits

1. **Language (`language`)**: TinyShakespeare (`/Users/yeoul/holy/ternary-rs/input.txt`, 1,115,394 characters, `vocab = 65`), causal autoregressive next-character prediction (`T = 64`, `is_causal = True`).
   - Strict chronological 3-way split:
     - `train`: `0 .. 892,315` (80%)
     - `cal_val`: `892,315 .. 1,003,854` (10%, calibration only)
     - `test_val`: `1,003,854 .. 1,115,394` (10%, untouched holdout)
   - Metrics: `val_ce`, `val_ppl = exp(val_ce)`, `val_acc`, `train_ce`, `gen_gap = val_ce - train_ce`.

2. **Vision (`vision`)**: CIFAR-10 (`/Users/yeoul/holy/transfer-rs/data/cifar-10-binary.tar.gz`, 32×32 RGB, 10 classes), Vision Transformer with `4×4` patches (`T = 64` patch tokens, patch dim `48`, `is_causal = False`, mean-pooled readout).
   - Strict 3-way split (standardized using train-only per-channel mean/std):
     - `train`: first 45,000 training images
     - `cal_val`: remaining 5,000 training images (calibration only)
     - `test_val`: official 10,000 test images (untouched holdout)
   - Metrics: `val_ce`, `val_acc`, `train_ce`, `gen_gap = val_ce - train_ce`.

---

## 4. Six Strictly Paired Methods

On every `(domain, scale, seed)` cell, all 6 methods start from the **exact same initial weights** (verified by SHA-256 `init_hash`) and receive the **exact same ordered sequence of mini-batches** (`B = 32, T = 64, S = 120` steps = 245,760 Language tokens / 3,840 Vision images):

1. **`frozen_lh`**: Frozen random trunk + AdamW linear readout head (`0` trunk updates, `0` autograd). Random-feature control.
2. **`mezo_es`**: Existing 1B-capable zero-order ES (Malladi et al. 2023). 2-point antithetic SPSA with seed-regenerated in-place Gaussian perturbations (`eps = 1e-2` for `bf16` stability), cosine LR decay. `0` autograd, `0` optimizer state.
3. **`ray_es`**: Existing `iES-Rust` `BehaviorES` scaled to 1B via seed-regenerated in-place `K = 2` disjoint-block perturbations + exact `K`-D damped Newton output-logit recombination. `0` autograd, `0` optimizer state.
4. **`dfa_es`**: Forward-only Direct Feedback Alignment + ES Trust-Region. Fixed random feedback matrices (`B_h, B_mlp[s], B_v[s]`, **zero weight transport / zero transpose of any learned matrix**), per-block auxiliary heads, `O(d)` factorized Adafactor + `bf16` momentum, block-local ES forward verification + 1D convex Newton trust region. `0` autograd, `O(1)` depth activation memory.
5. **`align_es`**: Forward-only Residual-Boosting Local Alignment + ES Trust-Region. Shared readout `W_head^T` + sub-block-local Attention/MLP outer products (**zero autograd, zero inter-layer backpropagation, `O(1)` depth activation memory**), `O(d)` factorized Adafactor + `bf16` momentum, sub-block ES forward verification + 1D convex Newton trust region.
6. **`adamw`**: Standard end-to-end backpropagation (`loss.backward()` through all `L` blocks + `clip_grad_norm(1.0)` + `torch.optim.AdamW`, `wd = 0.01`, cosine LR decay `1.0 → 0.1`).

**Hard invariant**: Every ES arm (`frozen_lh`, `mezo_es`, `ray_es`, `dfa_es`, `align_es`) executes strictly inside `@torch.no_grad()` and asserts `all(p.grad is None for p in model.parameters())` after every run.

---

## 5. Calibration & Holdout Evaluation Design

- **Calibration** (`seed = 9001`, evaluated strictly on `cal_val`):
  - Select the single best `lr` (or `eps` for `ray_es`) per `(domain, scale, method)` on `cal_val`.
  - Grids:
    - `frozen_lh`: `lr_head ∈ {1e-3, 3e-3, 1e-2}`
    - `mezo_es`: `lr ∈ {1e-4, 3e-4, 1e-3}` (`eps = 1e-2`)
    - `ray_es`: `eps ∈ {3e-3, 1e-2, 3e-2}` (`K = 2`)
    - `dfa_es`: `lr_trunk ∈ {3e-3, 1e-2, 3e-2, 6e-2}` at `1M, 10M`; `{1e-3, 3e-3, 1e-2, 3e-2}` at `100M, 300M, 1B` (`lr_head = 1e-2` Language `1M–100M`, `3e-3` otherwise to prevent 2048-dim readout explosion)
    - `align_es`: `lr_trunk ∈ {1e-2, 3e-2, 6e-2}` at `1M, 10M`; `{3e-3, 1e-2, 3e-2}` at `100M`; `{1e-3, 3e-3, 1e-2, 3e-2}` at `300M, 1B` (`lr_head = 3e-3`)
    - `adamw`: `lr ∈ {1e-4, 3e-4, 1e-3, 3e-3}` for `1M, 10M`; `lr ∈ {3e-5, 1e-4, 3e-4, 1e-3}` for `100M, 300M, 1B`
  - Calibration steps: `120` steps at `1M, 10M, 100M`; `60` steps at `300M`; `40` steps at `1B` (saved to `results/scale1b_calibration.json`).
- **Holdout Evaluation** (evaluated strictly on `test_val`, full `120` steps):
  - `1M, 10M, 100M, 300M`: **3 paired holdout seeds** (`101, 202, 303`) × 2 domains × 6 methods = 144 runs.
  - `1B` (`1.007B`): **2 paired holdout seeds** (`101, 202`) × 2 domains × 6 methods = 24 runs.
  - Total holdout runs: **168 runs**, persisted incrementally to `results/scale1b.jsonl` and aggregated into `results/scale1b.json`.
- **Evaluation**: `64` deterministic holdout mini-batches (`2,048` Vision test images / `131,072` Language test tokens) + `64` training mini-batches for `train_ce` and `gen_gap`.
- **Memory & Timing Measurement**: Before every run, call `torch.mps.synchronize()`, `gc.collect()`, and `torch.mps.empty_cache()`, then track true in-loop peak `torch.mps.current_allocated_memory()` and `torch.mps.driver_allocated_memory()` plus steady-state wall-clock time.
