"""API, budget and transaction checks for forward response recombination."""

import itertools
from math import isclose

import pytest

torch = pytest.importorskip("torch")
from ies_rust import nn, optim  # noqa: E402
from ies_rust._native import MutationBatch, behavior_grid  # noqa: E402


def buf(x):
    return x.detach().double().numpy().tobytes()


def decode(raw):
    return torch.frombuffer(bytearray(raw), dtype=torch.double)


@pytest.mark.parametrize(
    "one_sided,levels,criterion",
    list(itertools.product((False, True), (0, 1, 3), ("ce", "mse"))),
)
def test_affine_api(one_sided, levels, criterion):
    torch.manual_seed(32)
    m = nn.Linear(8, 4).double()
    x = torch.randn(11, 8, dtype=torch.double)
    labels = torch.arange(11) % 4
    target = torch.randn(11, 4, dtype=torch.double)
    opt = optim.BehaviorES(
        m.parameters(),
        rule=criterion,
        levels=levels,
        one_sided=one_sided,
        edits=2,
        seed=37,
    )

    def loss():
        pred = m(x)
        val = (
            nn.CrossEntropyLoss()(pred, labels)
            if criterion == "ce"
            else nn.MSELoss()(pred, target)
        )
        return val, pred

    for _ in range(5):
        original = loss()[0].item()
        result = opt.step(loss)
        assert result == loss()[0].item() <= original
        assert opt.last["calls"] == 15
        assert opt.last["observed"] == pytest.approx(
            opt.last["predicted"], abs=1e-11, rel=0.0
        )
        assert len(set(opt.last["codes"])) == 2
        if levels:
            for p, scale in zip(m.parameters(), opt.scales, strict=True):
                code = p / scale
                assert code.abs().max() <= levels + 1e-10
                torch.testing.assert_close(code, code.round(), rtol=0, atol=1e-12)


def test_pair_caches_and_uses_shared_rng():
    p = nn.Parameter(torch.zeros(18))
    opt = optim.BehaviorES([p], rule="pair", edits=3)
    samples = []

    def loss():
        samples.append(torch.rand(5))
        return ((p - 0.5) ** 2).sum()

    opt.step(loss, pairs=7)
    assert len(samples) == opt.last["calls"] == 15
    assert all(torch.equal(s, samples[0]) for s in samples)


@pytest.mark.parametrize("at", [1, 7, 14, 15])
def test_atomic_retry(at):
    torch.manual_seed(345)
    p = nn.Parameter(torch.randn(24))
    opt = optim.BehaviorES([p], rule="mse", one_sided=True, levels=3)
    initial = p.detach().clone()
    seen = []
    rng = torch.get_rng_state()

    def run():
        seen.append(p.detach().clone())
        torch.rand(1)
        if len(seen) == at:
            raise RuntimeError("probe failed")
        return p.square().mean(), p

    with pytest.raises(RuntimeError, match="probe failed"):
        opt.step(run)
    assert torch.equal(initial, p) and torch.equal(torch.get_rng_state(), rng)
    assert not opt.last
    opt.step(run)
    for first, retry in zip(seen[:at], seen[at : 2 * at], strict=True):
        assert torch.equal(first, retry)


def test_bad_trace_shape_and_nonfinite_verification_roll_back():
    p = nn.Parameter(torch.randn(18))
    old = p.detach().clone()
    opt = optim.BehaviorES([p], rule="mse")
    calls = 0

    def bad_shape():
        nonlocal calls
        calls += 1
        return 1.0, p, p[:calls]

    with pytest.raises(ValueError, match="shapes"):
        opt.step(bad_shape)
    assert torch.equal(old, p)
    calls = 0

    def invalid():
        nonlocal calls
        calls += 1
        return (float("nan") if calls == 15 else 1.0), p

    with pytest.raises(ValueError, match="finite"):
        opt.step(invalid)
    assert torch.equal(old, p)


def test_nonadditive_forward_requires_verification():
    # Any individual nonzero coordinate gives a perfect fit. Combining two
    # makes the output worse than the parent. Only verified losses may win.
    p = nn.Parameter(torch.zeros(16, dtype=torch.double))
    opt = optim.BehaviorES([p], rule="mse", blocks=4)

    def score():
        k = torch.count_nonzero(p).item()
        output = torch.tensor([0.0 if k == 1 else 1.0 if k == 0 else 3.0])
        return output.square().mean(), output

    assert opt.step(score) == 0.0
    assert opt.last["observed"] == [9.0, 9.0]
    assert torch.count_nonzero(p) == 1


@pytest.mark.parametrize("levels", [1, 3])
def test_mixed_boundary_ray_grid(levels):
    p = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 1.0])
    base, scales = behavior_grid(buf(p), [8], levels)
    batch = MutationBatch.rays(base, scales, levels, 2, 2, 0.1, 4)
    assert len(batch.probes()) == 5
    valid = 0
    for code in range(81):
        try:
            v = decode(batch.merge(code))
        except ValueError as exc:
            assert "incompatible" in str(exc)
            continue
        valid += 1
        codes = v / decode(scales)
        assert (codes.round() == codes).all()
        assert codes.abs().max() <= levels
    assert valid == 54


def test_exact_exhaustive_result_against_torch():
    torch.manual_seed(71)
    p = torch.randn(12, dtype=torch.double)
    x = torch.randn(6, 12, 3, dtype=torch.double)
    labels = torch.arange(6) % 3
    group = MutationBatch(buf(p), b"", 0, 6, 2, 0.22, 29)
    probes = torch.stack([decode(w) for w in group.probes()])
    all_w = torch.stack([decode(group.merge(i)) for i in range(729)])

    def score(w):
        logits = torch.einsum("kd,bdc->kbc", w, x)
        loss = (
            torch.nn.functional.cross_entropy(
                logits.flatten(0, 1), labels.repeat(w.shape[0]), reduction="none"
            )
            .view(w.shape[0], -1)
            .mean(1)
        )
        return loss, logits

    observed, out = score(probes)
    choices = group.select(observed.tolist(), [buf(z) for z in out], [], "ce", 3)
    exact, _ = score(all_w)
    assert isclose(
        min(observed.min().item(), choices[0][2]), exact.min().item(), abs_tol=1e-11
    )
    for raw, code, predicted, _, _ in choices:
        assert torch.equal(decode(raw), all_w[code])
        assert isclose(predicted, exact[code].item(), abs_tol=1e-11)


def test_invalid_options_do_not_project():
    p = nn.Parameter(torch.randn(9))
    saved = p.detach().clone()
    with pytest.raises(ValueError):
        optim.BehaviorES([p], one_sided=True, levels=1)
    assert torch.equal(p, saved)
    with pytest.raises(ValueError):
        optim.BehaviorES([p], rule="pair", one_sided=True)
    with pytest.raises(ValueError):
        optim.BehaviorES([p, p], levels=3)
    with pytest.raises(ValueError):
        optim.BehaviorES([p], rule="bad")
