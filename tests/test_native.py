import hashlib
import random
from concurrent.futures import ThreadPoolExecutor

import pytest
from ies_rust import Cnn, Images, Mqar, Search, pack, unpack


def test_pack():
    w = [-1, 0, 1, -1, 1, 0]
    assert pack(w) == bytes([0 + 3 + 18 + 0 + 162, 1])
    assert unpack(pack(w), len(w)) == w
    assert pack([]) == b""
    for data, n in [(b"", 1), (bytes([243]), 5), (bytes([3]), 1), (b"xx", 2)]:
        with pytest.raises(ValueError):
            unpack(data, n)
    with pytest.raises(ValueError):
        pack([2])


def test_ask_tell():
    s = Search([0] * 6, seed=2)
    with pytest.raises(ValueError):
        s.tell([1, 2, 3])
    first = s.ask(2)
    assert len(first) == 3
    assert sum(a != b for a, b in zip(first[1], first[2], strict=False)) == 2
    with pytest.raises(ValueError):
        s.ask()
    with pytest.raises(ValueError):
        s.tell([1, float("nan"), 3])
    assert s.tell([2, 0, 1]) == 1
    assert s.weights == first[1]
    s.ask()
    s.cancel()
    target = [1, -1, 1, 0, 1, 0]
    for _ in range(100):
        batch = s.ask()
        s.tell(
            [
                sum((w - y) ** 2 for w, y in zip(candidate, target, strict=False))
                for candidate in batch
            ]
        )
    assert s.weights == target


def small():
    return Images(random.Random(0).randbytes(20 * 784), bytes(range(10)) * 2)


def test_concurrent_determinism():
    data = small()

    def run(s):
        m = Cnn(s, 3)
        m.epoch(data, "warm", 10)
        return m.checkpoint(), m.evaluate(data)

    with ThreadPoolExecutor(2) as pool:
        a, b = pool.map(run, [23, 23])
    assert a == b


def test_score_restore_and_readouts():
    data = small()
    model = Cnn(54)
    assert len(data) == 20 and model.n_weights == 4440
    assert model.epoch(data, "frozen3", 10)[1:] == [0, 0, 0]
    before = model.checkpoint()
    _, loss, p = model.evaluate(data)
    assert len(p) == len(data)
    hits, out = model.ridge(data, data)
    assert hits == sum(a == b for a, b in zip(out, bytes(range(10)) * 2, strict=False))
    assert model.checkpoint() == before
    model.polish(data, 3)
    assert model.evaluate(data)[1] <= loss
    after = unpack(model.checkpoint(), model.n_weights)
    original = unpack(before, model.n_weights)
    for j in range(0, len(after), 370):
        assert original[j : j + 10] == after[j : j + 10]
    model.restore(before)
    assert model.evaluate(data)[2] == p


def test_reject_invalid_input():
    data = small()
    model = Cnn(2)
    for op in [
        lambda: Images(b"", b""),
        lambda: Images(bytes(784), bytes([10])),
        lambda: Cnn(3, 4),
        lambda: model.epoch(data, "oops", 10),
        lambda: model.epoch(data, "refit", 3),
        lambda: model.restore(b""),
        lambda: model.polish(data, 0),
        lambda: model.ridge(data, data, -1),
        lambda: Cnn(2, 1, 3).evaluate(data),
        lambda: Mqar("unknown", 2),
        lambda: Mqar("mamba", 1).evaluate(1, 3, 8, 4),
    ]:
        with pytest.raises(ValueError):
            op()


@pytest.mark.parametrize(
    "kind,size", [("lag", 200), ("transformer", 1224), ("mamba", 1608)]
)
def test_memory(kind, size):
    m = Mqar(kind, 3)
    assert m.n_weights == size
    _, fits, passes = m.train_phase("refit", 3)
    assert fits == passes == 9
    record = m.checkpoint()
    hits, _, y, p = m.evaluate(3, 7)
    assert len(p) == len(y) == 28 and hits == sum(
        a == b for a, b in zip(p, y, strict=False)
    )
    assert m.evaluate(3, 7, rotate=True)[2] == y
    m.train_phase("fixed", 2)
    m.restore(record)
    assert m.evaluate(3, 7)[3] == p


def test_lag_golden():
    m = Mqar("lag", 2101)
    best = None
    for i in range(13):
        if i:
            m.train_phase("fixed")
        hits, sse, *_ = m.evaluate(0x8400620, 256)
        if best is None or (hits, -sse) > best:
            keep = m.checkpoint()
            best = hits, -sse
    m.restore(keep)
    assert m.evaluate(0xD4001004)[0] == 2048
    assert (
        hashlib.sha256(keep).hexdigest()
        == "9225e2e1e9b5cd31c2ab8c7da7a45d45239b1de1491e1bd7dfbbfef56e15ceb6"
    )
