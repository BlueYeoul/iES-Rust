"""Unit tests for the 1M -> 1.007B Language & Vision Transformer ES vs Backprop harness."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "experiments"))

import scale1b as s1b  # noqa: E402


def _analytic_param_count(domain: str, d: int, L: int, num_classes: int) -> int:
    # in_proj + pos + L*(ln1 + q,k,v,o + ln2 + fc1,fc2) + ln_f + head(w+b)
    in_p = num_classes * d if domain == "language" else s1b.PATCH_DIM * d
    pos_p = s1b.SEQ_LEN * d
    blk_p = 4 * d + 4 * d * d + 8 * d * d  # 2*LN (4d) + 4*d^2 attn + 8*d^2 mlp
    head_p = 2 * d + num_classes * d + num_classes
    return in_p + pos_p + L * blk_p + head_p


def test_scale_ladder_reaches_one_billion() -> None:
    for domain, num_classes in (("language", 65), ("vision", 10)):
        counts = {spec.tag: _analytic_param_count(domain, spec.d, spec.L, num_classes) for spec in s1b.SCALES}
        assert 900_000 <= counts["1M"] <= 1_100_000
        assert 9_000_000 <= counts["10M"] <= 10_500_000
        assert 95_000_000 <= counts["100M"] <= 105_000_000
        assert 300_000_000 <= counts["300M"] <= 320_000_000
        assert counts["1B"] >= 1_000_000_000, f"{domain} 1B scale must be >= 1B, got {counts['1B']}"
        # Exact match on 1M model instantiation
        m = s1b.UnifiedTransformer(domain, 192, 2, 3, num_classes)
        actual = sum(p.numel() for p in m.parameters())
        assert actual == counts["1M"]


def test_gelu_deriv_matches_fd() -> None:
    x = torch.linspace(-3.0, 3.0, 61, dtype=torch.float64)
    eps = 1e-6
    fd = (F.gelu(x + eps) - F.gelu(x - eps)) / (2.0 * eps)
    ana = s1b.gelu_deriv(x.float()).double()
    assert torch.allclose(ana, fd, atol=1e-6, rtol=1e-6)


def test_newton_1d_ce_minimizes_convex_objective() -> None:
    torch.manual_seed(0)
    z0 = torch.randn(32, 10)
    y = torch.randint(0, 10, (32,))
    # Construct a true descent direction on logits
    p = F.softmax(z0, dim=-1)
    p[torch.arange(32), y] -= 1.0
    dz = -p * 2.0
    a_star = s1b.newton_1d_ce(z0, dz, y, a_max=2.0)
    l0 = F.cross_entropy(z0, y).item()
    l_star = F.cross_entropy(z0 + a_star * dz, y).item()
    assert a_star > 0.0
    assert l_star < l0
    # Check against dense grid
    grid = torch.linspace(0.0, 2.0, 201)
    grid_min = min(F.cross_entropy(z0 + g.item() * dz, y).item() for g in grid)
    assert l_star <= grid_min + 1e-3


def test_paired_init_hash_and_all_six_methods_zero_grad() -> None:
    device = torch.device("cpu")
    dtype = torch.float32
    tiny_spec = s1b.ScaleSpec("tiny", 32, 2, 2, 4, (1,))

    for domain, num_classes in (("language", 16), ("vision", 10)):
        torch.manual_seed(7)
        if domain == "language":
            tr = [(torch.randint(0, num_classes, (4, 16)), torch.randint(0, num_classes, (4, 16))) for _ in range(4)]
            ev = [(torch.randint(0, num_classes, (4, 16)), torch.randint(0, num_classes, (4, 16))) for _ in range(2)]
        else:
            tr = [(torch.randn(4, 16, s1b.PATCH_DIM), torch.randint(0, num_classes, (4,))) for _ in range(4)]
            ev = [(torch.randn(4, 16, s1b.PATCH_DIM), torch.randint(0, num_classes, (4,))) for _ in range(2)]

        hashes = set()
        for method in s1b.METHODS:
            hp = s1b.calibration_grid(domain, "1M", method)[0]
            rec = s1b.run_single(domain, tiny_spec, method, 42, hp, tr, ev, tr, num_classes, device, dtype, "test_val")
            hashes.add(rec["init_hash"])
            assert math.isfinite(rec["val_ce"])
            assert math.isfinite(rec["train_ce"])
            if method != "adamw":
                assert rec["zero_grad_verified"] is True
                assert rec["backprop_steps"] == 0
            else:
                assert rec["backprop_steps"] == 4
        assert len(hashes) == 1, f"All 6 methods must share identical init_hash, got {hashes}"


def test_rust_metal_engine_parity_and_training() -> None:
    from ies_rust import MetalTransformerES

    if not MetalTransformerES.is_available() or not torch.backends.mps.is_available():
        return
    import numpy as np
    import scale1b_el as s1el

    dev = torch.device("mps")
    dt = torch.bfloat16
    for domain, num_classes in (("language", 16), ("vision", 10)):
        m, _, _ = s1b.init_model_paired(domain, 64, 2, 2, num_classes, 17, dev, dt, seq_len=16)
        with torch.no_grad():
            torch.manual_seed(3)
            m.head.weight.copy_(torch.randn_like(m.head.weight) * 0.05)
            m.head.bias.copy_(torch.randn_like(m.head.bias) * 0.05)
        if domain == "language":
            x = torch.randint(0, num_classes, (4, 16), device=dev)
            y = torch.randint(0, num_classes, (4, 16), device=dev)
            xb = x.cpu().to(torch.int32).numpy().tobytes()
        else:
            x = torch.randn(4, 16, s1b.PATCH_DIM, device=dev, dtype=dt)
            y = torch.randint(0, num_classes, (4,), device=dev)
            xb = s1el.tensor_to_bf16_bytes(x)
        yb = y.cpu().to(torch.int32).numpy().tobytes()

        with torch.no_grad():
            ref = m(x).float().cpu().reshape(-1).numpy()
        eng = MetalTransformerES(domain == "language", 4, 16, 64, 2, 2, num_classes, s1b.PATCH_DIM)
        s1el.load_into_metal(eng, m)
        got = np.array(eng.forward_eval(xb), dtype=np.float32)
        assert float(np.abs(ref - got).mean()) < 0.02

        st = eng.train_epoch([xb] * 6, [yb] * 6, 0.03, 0.01, 0.01, 4, 0.02)
        assert st["backprop_steps"] == 0
        assert math.isfinite(st["last_loss"])
        s1el.copy_back_from_metal(eng, m)
        assert all(p.grad is None for p in m.parameters())

