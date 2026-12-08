"""Paired untrained-state diagnostic. Only the inverse-softplus time-step bias changes."""

import json
from statistics import median

import torch
from ies_rust import nn

LAGS = (1, 8, 32, 128, 512)
SEEDS = (17, 23, 31, 43, 59)
NAMES = ("Mamba", "Mamba2", "Mamba3", "Mamba3-MIMO")


def build(name):
    if name == "Mamba":
        return nn.Mamba(16, d_state=8)
    if name == "Mamba2":
        return nn.Mamba2(16, d_state=8, headdim=4)
    return nn.Mamba3(
        16, d_state=8, headdim=4, is_mimo=name.endswith("MIMO"), mimo_rank=2
    )


def measure(m, x, delta):
    # State index 1 is the SSM tensor for all four mixers. Change only this tensor.
    a = m.initial_state(x.shape[0])
    b = m.initial_state(x.shape[0])
    b[1].copy_(delta)
    scale = delta.norm().item()
    prev = 0
    ratios = []
    for lag in LAGS:
        _, a = m(x[:, prev:lag], a, return_state=True)
        _, b = m(x[:, prev:lag], b, return_state=True)
        ratios.append((b[1] - a[1]).norm().item() / scale)
        prev = lag
    assert all(
        0 <= right <= left + 1e-12
        for left, right in zip([1.0, *ratios[:-1]], ratios, strict=True)
    )
    return ratios


@torch.no_grad()
def run():
    rows = []
    for name in NAMES:
        for seed in SEEDS:
            torch.manual_seed(seed)
            x = torch.randn(8, LAGS[-1], 16, dtype=torch.float64)
            noise = torch.randn(8, 32, 8, dtype=torch.float64)
            m = build(name).double().eval()
            delta = noise.reshape_as(m.initial_state(8)[1])
            baseline = measure(m, x, delta)
            bias = m.dt_proj.bias if name == "Mamba" else m.dt_bias
            bias.zero_()
            zero = measure(m, x, delta)
            rows.append({"name": name, "seed": seed, "default": baseline, "zero": zero})
    summary = {
        name: {
            arm: [
                median(row[arm][i] for row in rows if row["name"] == name)
                for i in range(len(LAGS))
            ]
            for arm in ("default", "zero")
        }
        for name in NAMES
    }
    return {"lags": LAGS, "seeds": SEEDS, "median": summary, "rows": rows}


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(run(), indent=2, allow_nan=False))
