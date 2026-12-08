# Scaling study: width, depth, compute, and data scaling of forward-only ES vs. backpropagation

This study tests how forward-only ES methods scale into the **trunk-dominant regime** (92%–99.1% trunk parameters, up to 70K+ weights and 8 residual blocks) on 14×14 pooled MNIST and Fashion-MNIST (`f64`, continuous weights only, no STE).

## Architecture
`ResMLP(in_dim=196, d, depth, classes=10)`:
- `embed`: `Linear(196, d)` followed by `ReLU` (stage 0).
- `blocks[0..depth]`: pre-norm residual blocks `x + fc2(ReLU(fc1(LayerNorm(x))))` with `fc1, fc2: Linear(d, d)` (stages `1..depth`).
- `norm`: `LayerNorm(d)` followed by `head`: `Linear(d, 10)` (head is only `10d + 10` weights = 0.9%–5.0% of total parameters across the scaling ladder).

## Methods (all paired on identical `init_hash` and balanced batch order)
1. **`frozen_lh`** (random-feature control): frozen trunk, local forward-only AdamW on `head` for `budget_fwds / 4` steps (≤ `budget_fwds`). Isolates pure random-feature width scaling.
2. **`block_lhl`** (pure zero-order μP block-coordinate ES, zero feedback matrix, zero backprop): cycles through stages with cached partial forwards (`2.5` full-forward equivalents/step), μP activation-normalized input-aligned rank-1 perturbations, per-stage momentum trajectory, 2-step normalized head lookahead, damped convex Newton surrogate (`λ = 0.5`), step shrink (`0.5`), and trunk decay (`5e-4`).
3. **`dfa_es`** (Direct-Feedback-Aligned verified ES, zero backprop, zero inter-layer weight transport): each stage receives a fixed random feedback matrix `B_s ∈ R^{d × 10}` projecting its local auxiliary readout error `e_s = softmax(z_s) − y`, computes a local outer-product proposal preconditioned by AdamW moments, evaluates the proposal and its 1D convex Newton line-search optimum (`λ = 0.05`) on that single stage (`3` full-forward equivalents/step across all `depth + 1` stages — strictly `O(1)` depth-invariant!), and monotonically accepts only verified loss reductions.
4. **`align_es`** (Local-Readout-Aligned verified ES, zero backprop): identical to `dfa_es` except each stage projects `e_s` through its own local auxiliary head transpose `W_aux_s^T` (no inter-layer backpropagation).
5. **`adamw_1ep` & `adamw_5ep`** (exact end-to-end backpropagation + decoupled `AdamW`, `β1=0.9, β2=0.999, ε=1e-8, wd=0.01`, no clipping or schedule): 1 pass (`64` updates at `N=1,280`) and matched-nominal-compute passes (`budget_fwds / 3` updates, i.e., 5 passes = `320` updates at `budget_fwds=960`).

## Scaling Axes & Splits
- **Disjoint calibration seeds `20301, 20302`**:
  - Images from `0..54999`: `N=1,280` uses class slices `[128:256]` train / `[256:306]` cal eval (`500`); `N=5,120` uses `[512:1024]` train / `[1024:1124]` cal eval (`1,000`).
  - Independent grid search per `(axis, dataset, d, depth, budget, N, method)` minimizing mean calibration CE (tie-break to smaller value):
    - `lr ∈ (0.001, 0.003, 0.01, 0.03)` for `frozen_lh`, `dfa_es`, `align_es`, `adamw_1ep`, `adamw_5ep`.
    - `lr ∈ (0.01, 0.03)` × `rho ∈ (0.04, 0.08, 0.16)` for `block_lhl`.
- **Fresh holdout seeds `20401..20405` (5 paired seeds per cell)**:
  - `N=1,280`: class slices `[0:128]` train from `0..54999`, `[140:240]` validation (`1,000`) from `55000..59999`.
  - `N=5,120`: class slices `[0:512]` train from `0..54999`, `[0:200]` validation (`2,000`) from `55000..59999`.
- **Four scaling sweeps (MNIST + Fashion-MNIST)**:
  1. **Width sweep** (`depth=2, budget=960, N=1,280`): `d ∈ {8, 16, 32, 64, 128}` (`~2K → ~68K` params).
  2. **Depth sweep** (`d=32, budget=960, N=1,280`): `depth ∈ {1, 2, 4, 6, 8}` (`~8.7K → ~24.1K` params).
  3. **Compute sweep** (`d=32, depth=4, N=1,280`): `budget ∈ {384, 960, 1920, 3840}` full-forward equivalents (`2, 5, 10, 20` epochs for `dfa_es`/`align_es`/`adamw_match`).
  4. **Data sweep** (`d=64, depth=4, budget=5 epochs` = `3 × batches × 5` fwds): `N ∈ {1280, 5120}` (`budget=960` at `N=1,280`, `budget=3840` at `N=5,120`).
- Report paired seed-level validation CE, accuracy, train-vs-val generalization gap, exact forward/update counts, wall-clock timing, and paired 95% bootstrap intervals.
