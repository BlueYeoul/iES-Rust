# Frozen feature controls

Local plan written before the new runs. The motivation and experimental choices
were informed by earlier experiments on the same test sets. This is exploratory.

- Seeds 4101 through 4110. MNIST and Fashion-MNIST, 55k / 5k / 10k,
  official order, identical paired initialization and reshuffles. Depth 1 only.
- Compare refit against frozen3 (primary), fixed against frozen (secondary)
  and refit against fixed. Four epochs, batches of 1,000, 500 to fit,
  500 to select. Choose the checkpoint by validation accuracy, then lower
  validation SSE, then earlier epoch. Include the untrained model.
- Frozen and frozen3 hold all 12 convolution filters fixed at initialization.
  They spend one and three coordinate sweeps on each branch, respectively.
  Matching sweep counts does not match feature computation or running time.
- Diagnostic comparator. Use those same frozen features to fit an unrestricted
  floating-point linear head with ridge regression on all 55k examples. Sum
  of squared error plus 100 times the squared weight norm. Include a penalized
  intercept. No tuning. This changes both the readout precision and fitting
  procedure. The score is a reference for representation quality.
- Report all seeds, paired mean differences in percentage points, wins, ties
  and 95% percentile intervals from 10,000 paired seed resamples on the fixed
  test set. No multiple testing correction or claim of statistical superiority.
- Check the binding against archived Rust checkpoints from other seeds.
  Exclude parity checks from the comparison.

## Post-hoc diagnostic

After viewing the five-arm scores, keep the validation-selected refit filters
and replace their readout with the very same ridge solver, penalty and data.
Compare with ridge on the paired initial filters. Do not use this fit to
reselect checkpoints. This asks if the gain transfers to a different readout.

## Second post-hoc diagnostic

After observing the floating-point probe, use the original ternary head and
target scores (72 for the class and -8 otherwise). Accumulate the full
training Gram matrix and response sums in integers. Start from the selected
checkpoint and take up to 16 cyclic coordinate sweeps on the full training
SSE, stopping if an entire sweep leaves the weights unchanged. No intercept,
rescaling, validation reselection, or change to the backbone. Do this for
both refit and frozen3. The extra work is outside the original training budget.
