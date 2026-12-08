import math
import random

import pytest
from ies_rust import Cnn, GrayImages, Images, NumericCnn, RealSearch, pack


def test_real_ask_tell():
    x = [0.213, 1.44, -0.023]
    s = RealSearch(x, seed=3)
    with pytest.raises(ValueError):
        s.ask(0)
    a, b, c = s.ask(0.3, edits=3)
    assert a == x
    assert all(
        abs(y + z - 2 * q) < 1e-12 and 0 < abs(q - z) <= 0.3
        for q, y, z in zip(a, b, c, strict=True)
    )
    with pytest.raises(ValueError):
        s.ask(0.2)
    with pytest.raises(ValueError):
        s.tell([math.inf, 0, 1])
    assert s.tell([1, 1, 1]) == 0
    assert s.weights == x
    s.ask(0.2)
    s.cancel()
    for step in range(100):
        trials = s.ask(0.5 * 0.97**step)
        s.tell([sum((v - 0.32) ** 2 for v in w) for w in trials])
    assert max(abs(v - 0.32) for v in s.weights) < 0.02


@pytest.mark.parametrize("arm", ["fixed", "refit", "triple", "frozen3"])
def test_legacy_binary_exact(arm):
    x = random.Random(71).randbytes(40 * 784)
    y = bytes(range(10)) * 4
    a, b = Images(x, y), GrayImages(x, y, True)
    m, n = Cnn(73), NumericCnn(73, "ternary", "ternary")
    for _ in range(2):
        assert m.epoch(a, arm, 20)[:2] == n.epoch(b, arm, 20)
        assert m.evaluate(a) == n.evaluate(b)
        assert m.checkpoint() == pack([int(v) for v in n.checkpoint()])
    assert m.ridge(a, a) == n.ridge(b, b)


@pytest.mark.parametrize("filters", ["real", "ternary"])
@pytest.mark.parametrize("head", ["real", "ternary"])
def test_independent_precision(filters, head):
    rng = random.Random(45)
    # Repeated class prototypes give both batch halves a shared signal.
    # With independent random labels a correct search can reject every edit.
    x = GrayImages(rng.randbytes(10 * 784) * 10, bytes(range(10)) * 10)
    m = NumericCnn(55, filters, head)
    m.epoch(x, "refit", 50, penalty=1.0)
    state = m.checkpoint()
    assert len(state) == 4440
    for group, d in [(True, filters), (False, head)]:
        values = [v for i, v in enumerate(state) if (i % 370 < 10) == group]
        assert all(math.isfinite(v) for v in values)
        assert any(v not in (-1, 0, 1) for v in values) == (d == "real")
    before = m.evaluate(x)
    m.epoch(x, "triple", 50)
    m.restore(state)
    assert before == m.evaluate(x)
    m.ridge(x, x)
    assert m.checkpoint() == state


def test_invalid_precision_inputs():
    data = GrayImages(bytes(2 * 784), bytes([1, 2]))
    m = NumericCnn(1, "ternary", "real")
    before = m.checkpoint()
    for op in [
        lambda: RealSearch([math.nan]),
        lambda: RealSearch([]),
        lambda: NumericCnn(5, "oops"),
        lambda: GrayImages(bytes(10), bytes([1])),
        lambda: m.epoch(data, "unknown", 2),
        lambda: m.epoch(data, "fixed", 2, penalty=-1),
        lambda: m.restore(before[:-1]),
        lambda: m.restore([0.5, *before[1:]]),
        lambda: m.restore([0.0, math.inf, *before[2:]]),
        lambda: m.ridge(data, data, 0),
    ]:
        with pytest.raises(ValueError):
            op()
    assert m.checkpoint() == before
