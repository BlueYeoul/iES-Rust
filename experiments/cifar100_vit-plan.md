# CIFAR-100 ViT-Tiny Long-Horizon Supervised Classification Study

## Goal
Test whether our native Rust + Apple Metal forward-only final-residual ES (`e_L` / `align_el_es`, **0 backpropagation**) can match or beat exact end-to-end backpropagation (`AdamW`) over **long-horizon supervised training (100 epochs = 39,000 steps)** on the official 100-class **CIFAR-100** benchmark, and measure the exact **equal-epoch** and **equal-wall-clock** trade-offs.

## Dataset & Architecture
- **Dataset**: Official CIFAR-100 (`cifar-100-python.tar.gz`, SHA-256 `85cd44d02ba6437773c5bbd22e183051d648de2e7d6b014e1ef29b855ba677a7`):
  - `50,000` train images + `10,000` official test images (`3×32×32` RGB, `C=100` fine classes), channel-standardized with train mean/std.
  - Identical hard-label data augmentation across all arms: `RandomCrop(32, pad=4, reflect)` + `RandomHorizontalFlip(0.5)` + `RandomErasing(p=0.25)` with strictly matched RNG seed.
- **Model**: `ViT-Tiny` (`d=256, L=6, nhead=4, patch=4×4 → T=64, C=100`, `4.78M` parameters, `bfloat16` weights & compute).
- **Batch Size**: `B=128` (`390` steps/epoch; `100 epochs = 39,000 steps`).

## Experimental Arms (Strictly Paired Initializations)
All arms share identical starting weights (`init_hash` verified) and identical augmented batch order:
1. **`frozen_lh` (Control, 100 epochs)**: Frozen random ViT trunk + fp32 AdamW linear classification head (proves non-trivial trunk representation learning).
2. **`adamw` (Backprop Baseline, 100 epochs × 2 seeds)**: PyTorch MPS `bfloat16` end-to-end exact backpropagation (`weight_decay=0.05`, grad clip `1.0`, 5-epoch warmup + cosine schedule).
3. **`el_metal` (Forward-Only Rust+Metal `e_L`, 100 epochs × 2 seeds)**: Native Rust + Metal 4 / MPSGraph `MetalTransformerES` (`0` autograd, `0` inter-layer backprop, `p.grad is None` asserted, smooth 5-epoch warmup + cosine schedule with continuous `step_offset`).
4. **`el_metal_matched_time` (Equal-Wall-Clock Bonus, seed 101)**: Runs `el_metal` for `epochs_matched = round(100 * wall_adamw / wall_el)` epochs (~180–200 epochs) to compare accuracy at **identical wall-clock time**.

## Calibration (Zero Test Leakage)
- Split `50,000` train into `45,000` cal-train / `5,000` cal-val (test set never touched).
- Run 10-epoch sweeps:
  - `adamw`: `lr ∈ {3e-4, 6e-4, 1e-3, 2e-3}`
  - `el_metal`: `lr_trunk ∈ {5e-3, 1e-2, 2e-2, 4e-2}` (`lr_head = 3e-3`)
- Select LR minimizing 10-epoch `cal_val_ce` and lock it for all main runs.

## Metrics & Honesty Criteria
- **Primary**: Official 10,000-image CIFAR-100 **Test Top-1%**, **Test Top-5%**, and **Test CE**.
- **Diagnostics**: Train CE, Train Top-1%, Generalization Gap (`test_ce - train_ce`), pure training wall-clock time (`train_wall_sec`, excluding periodic evals), `ms/step`, speedup vs `AdamW`, peak GPU memory, and `zero_grad_verified`.
- Report all outcomes transparently: whether `e_L` beats, matches, or trails `AdamW` at 100 epochs and at matched wall-clock time.
