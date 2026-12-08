# Pushing forward-only ES: pure black-box class-decoupled ES and bi-level lookahead trajectory ES

This study extends `experiments/backprop-plan.md` on the exact same continuous-weight (`f64`, `levels=0`) architectures, data splits, calibration seeds (`10301–10302`), and 10 fresh paired main seeds (`10401–10410`), enabling exact paired comparison against `ray`, `adamw_64`, and `adamw_320` on identical initial weights (`init_hash`) and batch order. **No backpropagation is used in any new arm.** Every new arm obeys the strict budget of **at most 960 batch forward evaluations** (19,200 example forwards).

- **Track 1 — `bb_es` (100% pure black-box ES, `w -> logits` only, zero internal features)**:
  - Uses 192 steps (3 epochs) × 5 batch forwards/step = 960 batch forwards (for `Linear` with no trunk: 480 steps × 2 = 960).
  - Head parameters (`[C, F] + [C]`) receive 1 per-example class-decoupled Rademacher perturbation pass (`ε = 1e-6`, yielding `20 × C` independent unbiased directional derivatives per batch forward) fed into decoupled AdamW (`β1=0.9, β2=0.999, ε=1e-8, wd=0.01`, cosine LR decay `1.0 -> 0.3`).
  - Trunk parameters receive 2 probes (1 orthonormalized trajectory-momentum direction + 1 sparse coordinate block of `max(1, min(trunk_n / 20, trunk_n / 2))` coords) plus 1 damped continuous convex Newton composite (`λ = 0.15`, max norm `2.5`), verified by actual forward passes.
- **Track 2 — `lhl_es` (forward-only bi-level lookahead trajectory ES, zero backprop)**:
  - Uses 240 steps (3.75 epochs) × 4 batch forwards/step = 960 batch forwards (`Linear`: 240 × 1 = 240 ≤ 960).
  - Final linear head is updated via the exact forward-pass local delta rule `(p − y)^T h / B` using the winning trunk's already-computed forward features (0 extra forwards) with decoupled AdamW (`β1=0.9, β2=0.999, ε=1e-8, wd=0.01`, cosine LR decay `1.0 -> 0.3`).
  - Trunk parameters receive 2 probes (1 orthonormalized trajectory-momentum direction + 1 sparse coordinate block) plus 1 damped continuous convex Newton composite (`λ = 0.15`, max norm `2.5`), scored via **2-step normalized local head lookahead** (`α = 0.75`, 0 extra trunk forwards).
- **Control — `frozen_lh` (frozen random trunk + 240-step local forward-only head)**:
  - Exact same 240-step local head update as `lhl_es` with zero trunk updates, isolating genuine trunk ES learning (`lhl_es − frozen_lh`).
- **Calibration (seeds `10301–10302`, disjoint splits as in `backprop-plan.md`)**:
  - Independently minimize mean calibration CE per `(task, model)` over `head_lr ∈ (0.003, 0.01, 0.03)` × `trunk_radius ∈ (0.06, 0.12, 0.24, 0.48)` for `bb_es` and `lhl_es` (`head_lr` only for `Linear` and `frozen_lh`), breaking ties toward smaller `(lr, radius)`.
- **Evaluation & diagnostics**:
  - Primary 20-image-cell seed-level contrasts (paired 95% bootstrap intervals over the 10 seeds and exact two-sided sign flips with Holm correction across contrasts): `bb_es − ray`, `lhl_es − ray`, `lhl_es − frozen_lh`, `lhl_es − adamw_64`, and `lhl_es − adamw_320`.
  - Secondary: per-dataset (`mnist`, `fashion`, `marked`), per-model tables, train-vs-validation generalization gaps on every run, and `marked` strictly-unseen + length-extrapolation OOD (`L=17`, `L=33`) checks.
