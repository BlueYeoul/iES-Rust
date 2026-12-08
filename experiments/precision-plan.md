# Does candidate-specific refitting transfer to real weights?

Exploratory local plan. The earlier image results informed this design.
We reuse the test sets. No external preregistration.

- Run a one-layer, 12-branch grayscale CNN on MNIST and Fashion-MNIST.
  Keep the earlier 55,000 / 5,000 / 10,000 split, batch size 1,000,
  first 500 for fitting, second 500 for selection, 4 epochs. Select by
  validation hits, then lower validation SSE, then earlier epoch including 0.
- Use matched seeds 4101..4110. For binary input, cross ternary and real
  filters with ternary and real readouts. Include all-real weights with
  continuous-valued 2x2 pooled grayscale input as a separate check.
  The real values use f64 throughout. No final polish or ridge pass.
- Compare refit against frozen3 for each cell. Also compare refit against
  fixed and triple in the two all-real input conditions. In the binary
  all-ternary cell verify paired outcomes against the previous Rust kernels.
  'frozen3' freezes filters and performs three successive readout sweeps.
  'fixed' shares one parent sweep between structures. 'triple' shares
  three parent sweeps and also explores both mutations. 'refit' uses one
  sweep per structure. All arms preserve an unchanged incumbent.
- Real filters start uniform on [-sqrt(2), sqrt(2)] with variance 2/3.
  One filter coefficient or bias per branch and batch. Try both signs
  of a common continuous magnitude drawn uniformly in [0.25,0.75).
  Use an independent stream for the radius so sites remain paired.
  Real heads start at zero and take the exact least-squares coordinate
  minimum if feature energy exceeds 1e-12. Ternary heads minimize over
  {-1, 0, 1}. Preserve the earlier targets and clipping of activations.
- Primary test on grayscale with real filters and head. Compare refit
  against triple and frozen3 separately on each dataset. Report paired
  wins, differences and 95% percentile intervals with 10,000 resamples
  of seed pairs conditional on the official test set. Secondary conditions
  probe transfer, not a sweep to select the best configuration.
- Follow up on the representation with the same full-training ridge
  readout on selected all-real and frozen filters. Keep the penalty at
  100 and a penalized intercept, use one-hot labels. Separate this
  diagnostic from any performance attributed to the original training.
- Check generic real-valued ask/tell separately on classification and
  regression with nonlinear predictors and different scalar objectives.
  These are smoke tests of the interface, not evidence of superiority.
