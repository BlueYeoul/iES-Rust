"""Tests for Rust forward-only ES kernels: bb_es, lhl_es, and frozen_lh."""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from behavior import TASKS, forward  # noqa: E402
from ies_rust import nn  # noqa: E402
from ies_rust._native import es_push_train  # noqa: E402
from nn_smoke import NAMES, build  # noqa: E402


def build_model(name, marked, seed=10401):
    torch.manual_seed(seed)
    model = build(name)
    if marked:
        model.head = nn.Sequential(nn.LayerNorm(8), nn.Linear(8, 4))
    return model.double().eval()


def flat_bytes(model):
    return (
        torch.cat([p.detach().double().reshape(-1) for p in model.parameters()])
        .contiguous()
        .numpy()
        .tobytes()
    )


def install_bytes(model, buf):
    vals = torch.frombuffer(bytearray(buf), dtype=torch.float64)
    sizes = [p.numel() for p in model.parameters()]
    with torch.no_grad():
        for p, chunk in zip(model.parameters(), vals.split(sizes), strict=True):
            p.copy_(chunk.view_as(p))


@pytest.mark.parametrize(
    "marked,name",
    [(False, n) for n in NAMES] + [(True, n) for n in TASKS],
)
def test_all_modes_budget_determinism_and_loss_drop(marked, name):
    model = build_model(name, marked)
    gen = torch.Generator().manual_seed(77)
    classes = 4 if marked else 10
    if marked:
        x = torch.randn(40, 9, 7, generator=gen, dtype=torch.float64)
    else:
        x = torch.randn(40, 1, 7, 7, generator=gen, dtype=torch.float64)
    y = torch.arange(40, dtype=torch.int64) % classes

    init_buf = flat_bytes(model)
    x_buf = x.contiguous().numpy().tobytes()
    y_list = y.tolist()
    task = "marked" if marked else "mnist"
    crit = nn.CrossEntropyLoss()
    l0 = crit(forward(model, name, x, task)[0], y).item()

    head_n = sum(p.numel() for p in list(model.parameters())[-2:])
    total_n = sum(p.numel() for p in model.parameters())
    trunk_n = total_n - head_n

    for mode in ("bb_es", "lhl_es", "frozen_lh"):
        w1, f1, u1 = es_push_train(
            name, marked, mode, init_buf, x_buf, y_list, 20, 200, 0.01, 0.12, 123
        )
        w2, f2, u2 = es_push_train(
            name, marked, mode, init_buf, x_buf, y_list, 20, 200, 0.01, 0.12, 123
        )
        assert w1 == w2 and f1 == f2 and u1 == u2
        assert 0 < f1 <= 200 and u1 > 0

        w0_t = torch.frombuffer(bytearray(init_buf), dtype=torch.float64)
        w1_t = torch.frombuffer(bytearray(w1), dtype=torch.float64)
        assert torch.isfinite(w1_t).all()
        if mode == "frozen_lh" and trunk_n > 0:
            assert torch.equal(w0_t[:trunk_n], w1_t[:trunk_n])
            assert not torch.equal(w0_t[trunk_n:], w1_t[trunk_n:])
        elif trunk_n > 0:
            assert not torch.equal(w0_t[:trunk_n], w1_t[:trunk_n])
            assert not torch.equal(w0_t[trunk_n:], w1_t[trunk_n:])

        install_bytes(model, w1)
        l1 = crit(forward(model, name, x, task)[0], y).item()
        assert l1 < l0, f"{name} marked={marked} mode={mode}: {l0} -> {l1}"
        install_bytes(model, init_buf)
