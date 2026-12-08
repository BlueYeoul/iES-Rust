# Robustness diagnostic after inspecting the first grid

The unregularized all-real MNIST results showed substantial seed variation.
We now add a squared weight penalty when fitting a branch on the first 500
images. The original selection loss, data pipeline, validation rule, targets
and step distribution remain unchanged. Fit unnormalized SSE plus lambda
times the squared norm of the active readout. For each real coordinate with
energy e and partial-residual dot product b, set the weight to b/(e+lambda).

Use fresh seeds 4201 through 4210 with both grayscale datasets. Run all-real
refit, frozen3 and triple at lambda 0, 1 and 100. These three levels test
sensitivity, with no selection among them. Record the largest absolute head
weight of the validation-selected checkpoint and the seed standard deviation
of test accuracy. Compare refit to both controls at each lambda. Fit the
same full-data ridge probe to the refit and frozen filters at each level.
All results are exploratory. This reuses both official test splits.

The black-box interface check uses a separate synthetic problem for each
loss. For each of ten seeds 5101 through 5110, initialize a 2-6-1 tanh MLP,
optimize all 25 real weights for 800 steps with two symmetric proposals and
a uniform random initialization in [-0.5,0.5]. Fit XOR
using binary log loss and a smooth oscillatory regression using mean squared
error. Use the same 128 training and 1024 test points across seeds, report
initial and final test loss. These runs test whether the scalar interface
works without a linear solve. No comparison to other optimizers is implied.
