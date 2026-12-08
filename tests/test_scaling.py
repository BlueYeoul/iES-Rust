"""Tests for Rust ResMLP scaling kernels: PyTorch forward/AdamW parity, budgets, determinism."""

import pytest

torch = pytest.importorskip("torch")
pt = torch.nn
F = torch.nn.functional

from ies_rust._native import scaling_forward, scaling_train  # noqa: E402


class TorchResBlock(pt.Module):
    def __init__(self, d):
        super().__init__()
        self.norm = pt.LayerNorm(d)
        self.fc1 = pt.Linear(d, d)
        self.fc2 = pt.Linear(d, d)

    def forward(self, x):
        return x + self.fc2(F.relu(self.fc1(self.norm(x))))


class TorchResMLP(pt.Module):
    def __init__(self, in_dim, d, depth, classes=10):
        super().__init__()
        self.embed = pt.Linear(in_dim, d)
        self.blocks = pt.ModuleList([TorchResBlock(d) for _ in range(depth)])
        self.norm = pt.LayerNorm(d)
        self.head = pt.Linear(d, classes)

    def forward(self, x):
        h = F.relu(self.embed(x))
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.norm(h))


def flat_bytes(model):
    return (
        torch.cat([p.detach().double().reshape(-1) for p in model.parameters()])
        .contiguous()
        .numpy()
        .tobytes()
    )


@pytest.mark.parametrize("d,depth", [(8, 1), (16, 2), (32, 4)])
def test_forward_and_adamw_match_pytorch(d, depth):
    torch.manual_seed(101 + d + depth)
    ref = TorchResMLP(24, d, depth, classes=6).double()
    x = torch.randn(12, 24, dtype=torch.float64)
    y = torch.arange(12, dtype=torch.int64) % 6
    w0 = flat_bytes(ref)
    xb = x.contiguous().numpy().tobytes()

    # Forward parity
    out_rs = torch.frombuffer(
        bytearray(scaling_forward(24, d, depth, 6, w0, xb)), dtype=torch.float64
    ).view(12, 6)
    with torch.no_grad():
        out_pt = ref(x)
    torch.testing.assert_close(out_rs, out_pt, atol=1e-12, rtol=1e-12)

    # 6-step AdamW parity (3 passes over 2 batches of 6 -> budget_fwds = 18 = 6 * 3)
    opt = torch.optim.AdamW(
        ref.parameters(), lr=0.01, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01
    )
    for _ in range(3):
        for s in (0, 6):
            opt.zero_grad()
            F.cross_entropy(ref(x[s : s + 6]), y[s : s + 6]).backward()
            opt.step()
    expected_w = torch.cat([p.detach().reshape(-1) for p in ref.parameters()])

    final_w, fwds, steps = scaling_train(
        24, d, depth, 6, "adamw", w0, xb, y.tolist(), 6, 18, 0.01
    )
    assert steps == 6 and fwds == 18.0
    actual_w = torch.frombuffer(bytearray(final_w), dtype=torch.float64)
    torch.testing.assert_close(actual_w, expected_w, atol=1e-11, rtol=1e-11)


def test_frozen_and_es_modes_invariants():
    torch.manual_seed(55)
    d, depth = 16, 3
    ref = TorchResMLP(20, d, depth, classes=4).double()
    x = torch.randn(40, 20, dtype=torch.float64)
    y = torch.arange(40, dtype=torch.int64) % 4
    w0 = flat_bytes(ref)
    xb = x.contiguous().numpy().tobytes()
    head_n = 4 * d + 4
    w0_t = torch.frombuffer(bytearray(w0), dtype=torch.float64)
    trunk_n = w0_t.numel() - head_n

    for mode in ("frozen_lh", "block_lhl", "dfa_es", "align_es"):
        w1, f1, u1 = scaling_train(
            20, d, depth, 4, mode, w0, xb, y.tolist(), 20, 120, 0.01, 0.08, 99
        )
        w2, f2, u2 = scaling_train(
            20, d, depth, 4, mode, w0, xb, y.tolist(), 20, 120, 0.01, 0.08, 99
        )
        assert w1 == w2 and f1 == f2 and u1 == u2
        assert 0 < f1 <= 120.0 + 1e-9 and u1 > 0
        w1_t = torch.frombuffer(bytearray(w1), dtype=torch.float64)
        assert torch.isfinite(w1_t).all()
        if mode == "frozen_lh":
            assert torch.equal(w0_t[:trunk_n], w1_t[:trunk_n])
            assert not torch.equal(w0_t[trunk_n:], w1_t[trunk_n:])
        else:
            assert not torch.equal(w0_t[:trunk_n], w1_t[:trunk_n])
            assert not torch.equal(w0_t[trunk_n:], w1_t[trunk_n:])
