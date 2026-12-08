# iES-Rust

Gradient-free search for small ternary networks. Rust owns the CPU kernels, model
state, proposals and readout fitting. Python schedules runs, selects checkpoints,
compares paired seeds and writes the results. The Rust core has no dependencies.

[한국어 연구 노트](RESEARCH.ko.md) · [Study design](experiments/protocol.md) · [Paired results](results/summary.csv) · [Python types](python/ies_rust/_native.pyi)

## Quick start

Use Rust 1.88+ with Cargo on your path, a standard CPython 3.12+ build and uv.
The first invocation builds the native extension locally. There are no Python
runtime dependencies.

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

## What the experiments show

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
