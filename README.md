# iES-Rust

Gradient-free search for real, ternary and mixed-weight networks. Rust implements
the CPU kernels, model state, proposals and readout fitting. Python schedules
runs, defines custom scalar objectives and compares paired seeds. The Rust core
uses `libm` for the Gaussian error function in GELU.

[출력 변화 기반 변이 재조합 연구](note.md) · [역전파 비교 및 순전파 ES 심화](BACKPROP_AND_ES.ko.md) · [트렁크 지배 스케일링 연구](SCALING.ko.md) · [1M → 1.007B Language & Vision 스케일링](SCALE_1B.ko.md) · [CIFAR-100 ViT 100-에폭 장기 지도학습](CIFAR100_VIT.ko.md) · [Rust algorithm](crates/core/src/behavior.rs) · [Torch optimizer](python/ies_rust/optim.py)

[신경망 모듈과 수치 검증](NN.ko.md) · [Mamba reference results](results/mamba_parity.json) · [Initialization diagnostic](results/nn_retention.json)

[실수와 삼진 비교](PRECISION.ko.md) · [삼진 연구 노트](RESEARCH.ko.md) · [Study design](experiments/precision-plan.md) · [Python types](python/ies_rust/_native.pyi)

## Quick start

Use Rust 1.88+ with Cargo on your path, a standard CPython 3.12+ build and uv.
The first invocation builds the native extension locally. The base package has
no Python runtime dependencies. Install the optional `nn` extra for Torch tensors.

```sh
git clone https://github.com/BlueYeoul/iES-Rust.git
cd iES-Rust
uv sync --locked
uv run --locked pytest -q
cargo test --locked --release -p ies-core
```

After editing Rust sources, run `uv run --locked maturin develop --release --locked`
to refresh the extension. The standalone Rust API is in [ies-core](crates/core/src/lib.rs).
The package is distributed from this repository. No package registry is required
for iES-Rust itself.

## Torch modules with Rust forward passes

Run `uv sync --locked --extra nn` and `uv run --locked --extra nn pytest -q`.
Use the following example in a script with `uv run --locked --extra nn`.

```python
import torch
from ies_rust import nn, optim

torch.manual_seed(7)
model = nn.Sequential(
    nn.Embedding(32, 16),
    nn.Mamba3(16, d_state=8, headdim=4, is_mimo=True, mimo_rank=2),
    nn.RMSNorm(16),
    nn.Linear(16, 32),
).eval()
tokens = torch.randint(32, (4, 17))
loss = nn.CrossEntropyLoss()
search = optim.ES(model.parameters(), radius=0.03, edits=64, seed=42)

def objective():
    logits = model(tokens[:, :-1])
    return loss(logits.transpose(1, 2), tokens[:, 1:])

for _ in range(10):
    print(search.step(objective))
```

The example scores three candidates on the same batch per step. Modules use
real Torch containers, parameters, initialization draws and state dictionaries.
Rust evaluates the forward kernels and proposes and selects ES candidates.
The CPU bridge copies buffers and uses f64 arithmetic internally. It accepts
float32/float64 tensors and provides no backward pass. The API also covers
CNN components, stacked bidirectional RNN/GRU/LSTM, Transformer encoders and
decoders, Mamba-1, Mamba-2, and both SISO and MIMO Mamba-3. See the
[validation guide](NN.ko.md) for exact coverage and limitations.

## Recombining mutations from forward responses

`optim.BehaviorES` uses changes in predictions to estimate which disjoint
mutations work well together. With six blocks and `one_sided=True`, each
step evaluates the parent, twelve isolated moves and two distinct composites.
Only actual losses determine the next weights. The closure returns the mean
loss and its predictions on one fixed batch. For cross entropy pass raw logits
with classes last. For mean squared error set `rule="mse"`.

```python
import torch
from ies_rust import nn, optim

torch.manual_seed(11)
model = nn.Sequential(nn.Linear(12, 16), nn.Tanh(), nn.Linear(16, 4)).eval()
x = torch.randn(32, 12)
target = torch.arange(32) % 4
criterion = nn.CrossEntropyLoss()
opt = optim.BehaviorES(
    model.parameters(), rule="ce", one_sided=True, blocks=6,
    edits=4, radius=0.12, levels=0, seed=11,
)

def score():
    hidden = model[1](model[0](x))
    logits = model[2](hidden)
    return criterion(logits, target), logits

for _ in range(32):
    opt.step(score)
print(opt.last)
```

Optionally return a third tensor such as `hidden` to constrain the second
proposal's predicted drift. The output-only variant above is the primary
method in the follow-up. `levels=0` keeps continuous weights. **Setting
`levels=1` or `levels=3` immediately projects the model** to ternary or
seven-level weights with one fixed scale per tensor. Computation remains
floating point. Choose `edits` so that `2 * blocks * edits` fits in the
parameter vector for one-sided search. The default two-sided mode needs
`blocks * edits` coordinates and exhaustively ranks the multi-block choices.
Use ordinary `optim.ES` for a scalar-only objective.

On the small 7×7 image protocol the one-sided method averaged 33.42% validation
accuracy on MNIST and 40.38% on Fashion-MNIST, versus 28.01% and 35.70%
for sequential pair search with a cached parent. Both used 960 training
forwards. Recombination took about 8% longer on this CPU. The chart shows
all ten architectures, including the four ternary regressions. These are
small-budget validation experiments with shared examples across seeds.

![Changes in validation accuracy across models and weight domains](results/behavior.svg)

[Method, derivation and limitations](note.md) · [Initial study](results/behavior.json) · [Follow-up](results/behavior_rays.json) · [Transfer](results/behavior_transfer.json)

Run `uv run --locked --extra nn python experiments/verify_behavior.py`
to validate the aggregate tables and figure against the committed raw runs.

### Continuous-weight primary comparison with backpropagation (AdamW)

Following [the frozen comparison plan](experiments/backprop-plan.md), we compared
calibrated one-sided `BehaviorES` (64 rounds, 960 forwards) against decoupled
AdamW (`β1=0.9`, `β2=0.999`, `ε=1e-8`, `weight_decay=0.01`) implemented with a
validated Rust `f64` reverse-mode tape across all 10 image architectures on
MNIST and Fashion-MNIST and the 4 marked-symbol sequence models, using continuous
weights only and 10 fresh paired seeds (`10401–10410`). Across the 20 image
cells, AdamW achieved substantially lower validation cross-entropy than ES at
both 64 updates (1 pass: 0.8638 vs. 1.5504 CE, `AdamW − ES = −0.6866`, 95% CI
`[−0.7004, −0.6712]`, Holm `p = 0.0039`, accuracy 69.33% vs. 45.07%) and 320
updates (5 passes, 960 nominal units: 0.7203 vs. 1.5504 CE, `AdamW − ES = −0.8301`,
95% CI `[−0.8446, −0.8153]`, Holm `p = 0.0039`, accuracy 74.43% vs. 45.07%),
outperforming ES on all 200 paired image runs. On marked-symbol retrieval,
AdamW-320 reached 0.0094 CE (99.39% accuracy, including 97.57% on Mamba-2) vs.
0.9151 CE (60.52%) for ES.

![Continuous-weight validation CE: one-sided ES vs. AdamW](results/backprop.svg)

[Backprop results](results/backprop.json) · [Calibration grid](results/backprop_calibration.json) ·
run `uv run --locked --extra nn python experiments/verify_backprop.py` to verify
all 1,296 calibration and main runs and the figure.

### Pushing forward-only ES: `BB-ES` and `LHL-ES` (zero backprop, ≤ 960 forwards)

Following [the frozen forward-only ES plan](experiments/es_push-plan.md) on the
exact same paired seeds (`10401–10410`) and initializations (`init_hash`), we
implemented two Rust forward-only optimizers in [es_push.rs](crates/core/src/es_push.rs):
1. **`bb_es`** (100% pure black-box `w -> logits`, zero internal features): combines
   per-example class-decoupled output perturbations on the head with verified
   trajectory-momentum Newton trunk ES, improving 20-image-cell CE over `ray` by
   `−0.1673` (`1.3832 / 51.26%` vs `1.5504 / 45.07%`, Holm `p = 0.0098`) in 3× less time.
2. **`lhl_es`** (forward-only bi-level lookahead trajectory ES, zero backprop):
   pairs exact forward-pass local head updates (0 extra forwards) with 2-step
   normalized head-lookahead scoring on verified trajectory-momentum Newton trunk
   ES. On the 20 image cells, `lhl_es` achieved **`0.8416` CE / `70.56%` accuracy**,
   statistically outperforming 1-pass `AdamW-64` (`0.8638 / 69.33%`,
   `LHL-ES − AdamW-64 = −0.0223`, 95% CI `[−0.0323, −0.0135]`, Holm `p = 0.0098`,
   10/10 seeds) and a frozen-trunk local-head control (`0.9496 / 68.39%`,
   `−0.1080` CE, Holm `p = 0.0098`), closing 85.4% of the CE gap to 5-pass
   `AdamW-320` (`0.7203 / 74.43%`). On marked-symbol retrieval, `lhl_es` reached
   `0.4818` CE / `79.05%` vs `0.5583 / 73.70%` for `AdamW-64` and `1.3586 / 45.25%`
   for the frozen-trunk control.

![Forward-only ES push versus AdamW](results/es_push.svg)

[Forward-only ES results](results/es_push.json) · [Calibration grid](results/es_push_calibration.json) ·
run `uv run --locked --extra nn python experiments/verify_es_push.py` to verify
all 1,944 calibration and main runs and the figure.

### Scaling into the trunk-dominant regime (up to 93K params, 8 blocks, 98.6% trunk)

Following [the frozen scaling plan](experiments/scaling-plan.md), we tested
four scaling axes—width (`d=8..128`, up to 93,322 params), depth (`L=1..8`
residual blocks), compute (`384..3,840` forward equivalents), and dataset size
(`N=1,280 → 5,120`)—on 14×14 MNIST and Fashion-MNIST `ResMLP` models where the
final linear head is only 1.4%–4.5% of weights, using pure safe Rust kernels in
[scaling.rs](crates/core/src/scaling.rs).

- Pure zero-order `block_lhl` (μP activation-normalized input-aligned rank-1
  perturbations + partial forwards) beat the `frozen_lh` control across all 28
  cells (`−0.0775` CE, 5/5 seeds) but retained a gap to backprop at high width.
- Forward-only `dfa_es` (fixed random local feedback + verified single-stage
  1D convex Newton ES, zero backprop, zero inter-layer weight transport, `O(1)`
  depth-invariant cost) and `align_es` matched or beat end-to-end `AdamW`
  across all four axes (`dfa_es − adamw_match = +0.0062` CE, `align_es −
  adamw_match = −0.0203` CE across all 28 cells; at `N=5,120` on 47K-param
  `d=64, L=4`, MNIST `92.1%–92.3%` vs `92.1%` and Fashion-MNIST `78.4%–78.9%`
  vs `79.1%`).

![Scaling curves across width, depth, compute, and data](results/scaling.svg)

[Scaling report (Korean)](SCALING.ko.md) · [Scaling results](results/scaling.json) ·
run `uv run --locked --extra nn python experiments/verify_scaling.py` to verify
all 2,296 calibration and main runs and the figure.

### Scaling Transformers to 1.007B parameters (Language & Vision, Native Rust + Metal 4)

Following [the frozen 1M → 1B protocol](experiments/scale1b-plan.md), we scaled
a unified Pre-LN Transformer backbone (`T=64`, `d_head=64`) across five scales
(`1M → 10M → 100M → 300M → 1.007B`, `>1,000×` span) on both **Language**
(TinyShakespeare causal LM) and **Vision** (CIFAR-10 4×4-patch ViT), comparing
seven strictly paired arms (`frozen_lh`, `mezo_es`, `ray_es`, `dfa_es`,
`align_es`, native Rust+Metal `align_el_es`, and PyTorch MPS `adamw`) with
identical `init_hash`, ordered mini-batches, leak-free `cal_val`/`test_val`
splits, and hard `p.grad is None` assertions across all 168 ES/control runs
(`196` holdout + `246` calibration runs):

- **Native Rust + Metal 4 `align_el_es` (`crates/metal`, 0 backprop, 0 autograd)**:
  Replaces greedy per-layer error $e_s$ with the **final residual $e_L$**, adds
  a zero-memory global 1D convex Newton ES Trust-Region verifier, and executes
  fused `QKV` `MPSGraph` `bf16` GEMMs (`27.4 TFLOP/s`) + custom vectorized
  1-pass Metal `bf16` Adafactor+Momentum+Weight kernels with zero `.item()`
  sync stalls and zero inter-layer `dX` chain rule (`29 d²` vs `36 d²` FLOPs).
  Across **all 10 scale×domain cells and 28/28 paired seeds**, `align_el_es`
  achieved **strictly lower validation CE, higher accuracy, AND `1.5×–2.7×`
  faster wall-clock time than `AdamW`**, while cutting `1.007B` peak GPU driver
  memory by 38% (**6.12–6.15 GB** vs **9.88–9.92 GB**):
  - **`1.007B` Language**: **2.7558 (`ppl 15.73`, 23.63%)** in **57.3s** vs
    `AdamW` 2.8822 (18.99%) in 86.8s (`−0.1264` CE, `+4.64pp`, **`1.52×` faster**),
    also beating `frozen_lh` (2.8693), `ray_es` (3.6130), and `mezo_es` (4.7237).
  - **`1.007B` Vision**: **1.8650 (34.59%)** in **57.7s** vs `AdamW` 1.9481
    (25.37%) in 86.4s (`−0.0831` CE, `+9.23pp`, **`1.50×` faster**), also
    beating `frozen_lh` (1.9027 / 30.35%), `ray_es` (2.2011), and `mezo_es` (2.2373).
- Scope note: these comparisons use a short 120-step budget (`B=32, T=64`) from
  scratch; long-horizon convergence beyond 120 steps remains a separate question.

![1M to 1.007B Language, Vision, wall-clock speed, and GPU memory scaling](results/scale1b.svg)

[1B scaling report (Korean)](SCALE_1B.ko.md) · [Rust+Metal crate](crates/metal/src/lib.rs) ·
[1B summary](results/scale1b_summary.json) ·
run `uv run --locked --extra nn python experiments/verify_scale1b.py --replay`
to verify all 196 holdout + 246 calibration runs and 1M Rust+Metal replay.

## Continuous search and mixed precision

The scalar interface needs three losses per step. You can use a custom
objective without providing gradients, features or linear-layer access.

```python
from ies_rust import RealSearch

search = RealSearch([0.0, 0.0], seed=7)
for step in range(150):
    candidates = search.ask(radius=0.5 * 0.97**step, edits=2)
    search.tell([(x - 0.37)**2 + (y + 0.83)**2 for x, y in candidates])
print(search.weights)
```

Each selected coordinate gets a continuous uniform perturbation in
[`-radius`, `radius`) and its reflection. The first vector is the parent.
Score all three on the same samples. The optimizer minimizes finite losses
and preserves the incumbent on ties. The [scalar experiment](experiments/blackbox.py)
trains every parameter of a small MLP on two Python-defined objectives.

The supervised CNN uses extra information. It fits a linear head on one
half-batch and scores each candidate on the other half. Set the two weight
constraints separately and choose whether to binarize the input.

```python
from ies_rust import GrayImages, NumericCnn

def epoch(pixels: bytes, labels: bytes):
    data = GrayImages(pixels, labels, binary=False)
    model = NumericCnn(seed=4201, filters="real", head="real")
    accepted, changes = model.epoch(data, "refit", batch=1000, penalty=100.0)
    return model.checkpoint(), accepted, changes
```

Use `"real"` or `"ternary"` for either domain. This 1-layer CNN expects
28×28 images. The batch must divide the number of examples and be even.
The checkpoint is a list of 4,440 f64 values, even in the matched discrete
control. Save the domain settings alongside the weights and restore into
the same model. The original `Cnn` keeps its packed ternary format.

### Paired controls with real filters and a real head

On 10 fresh seeds with grayscale input and L2 coefficient 100, mean test
accuracy (%) was as follows. The two search arms test the same number of
structural proposals and use the same number of readout sweeps.

| Dataset | Three sweeps shared | One sweep per candidate | Paired gain (pp) | Frozen + ridge | Searched + ridge |
|---|---:|---:|---:|---:|---:|
| MNIST | 93.223 | 94.446 | +1.223 | 95.142 | 95.987 |
| Fashion-MNIST | 80.118 | 81.334 | +1.216 | 83.449 | 84.477 |

The last two columns use an additional full-training ridge solve. This
follow-up was motivated by unstable unregularized runs. The initial MNIST
comparison without regularization had a paired 95% interval that included
zero. Read the [full precision grid](results/precision_summary.csv) and
[all three penalty settings](results/robustness_summary.csv) before interpreting
the selected example. There is no matched-time comparison to backpropagation.

```sh
# Recompute the two comparison tables from published data.
uv run --locked python experiments/precision_summary.py results/precision.csv
uv run --locked python experiments/robustness.py --summarize results/robustness.csv

# Run the models again. New records go to runs/.
uv run --locked python experiments/precision.py --workers 6
uv run --locked python experiments/robustness.py --workers 6
uv run --locked python experiments/blackbox.py
```

The [precision protocol](experiments/precision-plan.md) and
[follow-up](experiments/precision-followup.md) describe the 280 initial
CNN runs, 180 additional CNN runs and 20 scalar optimization runs. The
grayscale and binary controls use the same pooled regions. A ternary
weight domain restricts values while leaving the arithmetic in f64 for
this experiment. All 40 binary-input fully ternary controls are checked
against the original integer kernels by checkpoint and prediction hashes.

## Ternary search and compact models

### A custom scalar objective

```python
from ies_rust import Search, pack, unpack

target = [1, -1, 0, 1]
search = Search([0] * len(target), seed=7)
for _ in range(64):
    candidates = search.ask(edits=1)
    losses = [sum((x - y) ** 2 for x, y in zip(w, target)) for w in candidates]
    search.tell(losses)
assert search.weights == target
blob = pack(search.weights)
assert unpack(blob, len(target)) == target
```

`ask` returns the parent and two children. Each selected weight takes its two
other possible values in random order. This is a discrete (1+2) search.
Evaluate all three on the same sample. `tell` minimizes finite losses and
preserves the parent on ties. Use `cancel()` to abandon a pending generation.
The API copies three complete candidates into Python, so it is intended for
small objectives. For the models below, a single native call evaluates a whole
epoch or training phase with the GIL released.

### A small associative memory experiment

```python
from ies_rust import Mqar

model = Mqar("lag", seed=2101)  # or "transformer", "mamba"
for _ in range(4):
    model.train_phase("fixed", steps=256)
hits, sse, labels, predictions = model.evaluate(seed=123, length=32, pairs=4)
print(hits / len(labels))
```

`Mqar` implements a small variant of [Zoology's multi-query associative recall](https://arxiv.org/abs/2312.04927).
The lag control scores a token by comparing its predecessor with the query.
It knows the one-token offset and the key/value vocabulary split. The matching
table starts at zero. The other models use two width-8 blocks, with causal
softmax attention or a quantized [Mamba-1](https://arxiv.org/abs/2312.00752)
selective recurrence. These are small custom models.

### Images

```python
from ies_rust import Cnn, Images

def fit(train_pixels: bytes, labels: bytes, test: Images):
    train = Images(train_pixels, labels)
    model = Cnn(seed=4101, depth=1)
    for _ in range(4):
        model.epoch(train, arm="refit", batch=1000)
    model.polish(train, sweeps=16)
    hits, sse, predictions = model.evaluate(test)
    return hits / len(test), model.checkpoint()
```

Use one label byte in 0–9 per image. Grayscale images are row-major 28×28.
For 32×32 planar RGB, pass `channels=3` to both constructors. The even batch size
must divide the training count. `epoch` returns accepted updates and structural
edits by layer. `Cnn` and `Mqar` checkpoints hold model weights only. Save the
architecture separately. Restoring weights leaves the current RNG and shuffle
state intact. Five trits fit in one byte, with a partial last byte if needed.
Working weights use i8. Activations, cached features and statistics use more
memory than the packed checkpoint.

## Original ternary results

One-layer CNN, 12 branches, 4,440 ternary parameters before any floating-point
probe. Mean test accuracy (%) over ten matched seeds per dataset.

| Filters | Readout | MNIST | Fashion-MNIST |
|---|---|---:|---:|
| Frozen random | Three ternary sweeps per branch | 86.325 | 71.782 |
| Searched | Candidate-specific ternary fit | 89.188 | 72.258 |
| Frozen random | Three sweeps + full-data ternary fit | 89.010 | 74.140 |
| Searched | Candidate-specific fit + full-data ternary fit | **91.412** | **74.529** |
| Frozen random | Floating-point ridge | 92.914 | 77.338 |
| Searched | Floating-point ridge | 93.905 | 77.598 |

The full-data pass improved the searched model in every seed on both datasets.
Frozen filters improved too. Under the same full-data ternary procedure the
searched model led by 2.402 points on MNIST and 0.389 on Fashion-MNIST.
Even random filters with a floating-point ridge head scored higher than our
fully ternary models. Ridge changes precision, targets, regularization, the
intercept and the solver. The gap cannot be attributed to precision alone.

The recall experiment gave 15.80% for the small Transformer, 12.43% for the
Mamba variant and 100% for the lag control at length 32 with four queries.
Accuracy above 12.5% alone does not establish binding. We report the excess
over uniformly reassigning answers within a sequence and test a rotation of
prefix keys. The two general models showed little evidence of binding.

### Reproduce

```sh
# No image downloads for these two commands.
uv run --locked python experiments/summarize.py results
uv run --locked python experiments/recall.py --workers 4

# Fetch checksum-verified IDX files on first use. Set IES_DATA for a local cache.
uv run --locked python experiments/vision.py --workers 4
uv run --locked python experiments/probe.py --workers 4
uv run --locked python experiments/summarize.py > runs/summary.csv
```

The scripts write to `runs/`. The [reference CSV files](results/) include
per-seed scores and SHA-256 digests. The probe reconstructs each selected
checkpoint and checks its digest before changing the readout. Training order,
splits and inference are deterministic on the tested machine (Apple M5 Pro,
Rust 1.100.1, CPython 3.14.4). Floating-point math in ridge and lookup-table
initialization can vary across platforms.

- `frozen` and `frozen3` keep the filters fixed for one and three head sweeps.
- `fixed` shares the freshly fitted parent head across the three structures.
  `refit` fits each separately from the incumbent head. Both use the first
  half of each batch to fit and the second half to choose among candidates
  and the unchanged incumbent. These are all training examples.
- `polish` keeps the filters fixed, accumulates integer feature moments on the
  training split, then performs up to 16 exact discrete coordinate sweeps on
  training SSE. No extra parameters or floating-point master weights are used.
  Each coordinate is solved exactly. A global optimum is not guaranteed.
- `ridge` is a separate f64 diagnostic using one-hot labels and a penalized
  intercept. It leaves the stored ternary checkpoint untouched.

This study reuses the official test sets and includes exploratory follow-ups
with extra computation. Matching sweep counts does not match runtime. No
backpropagation or STE baseline has been measured here. No speed, memory or
general superiority claim follows from these results.

The scalar search is inspired by [evolution strategies](https://arxiv.org/abs/2509.24372).
The supervised model trainers also use feature and label access to refit the
linear readout, related to [variable projection](https://arxiv.org/abs/2007.13171).
Dataset sources are [MNIST](https://github.com/cvdfoundation/mnist) and
[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist).
