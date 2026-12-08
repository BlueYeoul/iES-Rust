"""Offline reference tests. Install the nn extra to enable them."""

import pytest

torch = pytest.importorskip("torch")
from ies_rust import nn, optim  # noqa: E402
from ies_rust._native import nn_run  # noqa: E402

pt = torch.nn


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(42)


def parity(model, reference, *args, **kw):
    model.double().eval()
    reference.double().eval()
    model.load_state_dict(reference.state_dict(), strict=True)
    assert all(not p.requires_grad for p in model.parameters())
    actual = model(*args, **kw)
    expected = reference(*args, **kw)
    torch.testing.assert_close(actual, expected, atol=2e-11, rtol=2e-11)
    return actual


def rand(*shape):
    return torch.randn(*shape, dtype=torch.float64)


@pytest.mark.parametrize(
    "name,args",
    [
        ("Linear", (8, 5)),
        ("LayerNorm", ((5, 8),)),
        ("RMSNorm", (8,)),
        ("ReLU", ()),
        ("SiLU", ()),
        ("Tanh", ()),
        ("GELU", ()),
    ],
)
def test_basic(name, args):
    x = rand(3, 8, 5).transpose(1, 2).requires_grad_()
    y = parity(getattr(nn, name)(*args), getattr(pt, name)(*args), x)
    assert y.grad_fn is None and not y.requires_grad


def test_embedding():
    parity(
        nn.Embedding(11, 7), pt.Embedding(11, 7), torch.tensor([[0, 4, 7], [3, 10, 7]])
    )
    with pytest.raises(ValueError):
        nn.Embedding(11, 7)(torch.tensor([-1]))


def test_cnn_full():
    def cnn(api):
        return api.Sequential(
            api.Conv2d(
                4, 8, (3, 2), stride=(1, 2), padding=(2, 1), dilation=(2, 1), groups=2
            ),
            api.ReLU(),
            api.MaxPool2d(2),
            api.Conv2d(8, 8, 3, groups=8, bias=False),
            api.Flatten(),
            api.Linear(8 * 4 * 2, 10),
        )

    parity(cnn(nn), cnn(pt), rand(3, 4, 12, 15))


@pytest.mark.parametrize("name", ["RNN", "LSTM", "GRU"])
@pytest.mark.parametrize(
    "batch_first,bidi,bias",
    [(False, False, False), (True, True, True), (False, True, False)],
)
def test_recurrent(name, batch_first, bidi, bias):
    kw = {
        "num_layers": 2,
        "batch_first": batch_first,
        "bidirectional": bidi,
        "bias": bias,
    }
    if name == "RNN" and not bias:
        kw["nonlinearity"] = "relu"
    x = rand(3, 7, 5)
    if not batch_first:
        x = x.transpose(0, 1)
    h = rand(4 if bidi else 2, 3, 4)
    initial = (h, torch.randn_like(h)) if name == "LSTM" else h
    parity(getattr(nn, name)(5, 4, **kw), getattr(pt, name)(5, 4, **kw), x, initial)


@pytest.mark.parametrize("name", ["RNN", "LSTM", "GRU"])
def test_unbatched_recurrent(name):
    parity(getattr(nn, name)(5, 4), getattr(pt, name)(5, 4), rand(9, 5))


@pytest.mark.parametrize("average", [True, False])
def test_attention_cross(average):
    kw = {"batch_first": True, "kdim": 6, "vdim": 5}
    q, k, v = rand(2, 3, 8), rand(2, 5, 6), rand(2, 5, 5)
    pad = torch.zeros(2, 5, dtype=torch.bool)
    pad[0, -1] = True
    mask = torch.zeros(4, 3, 5, dtype=torch.bool)
    mask[2, 1, 2] = True
    parity(
        nn.MultiheadAttention(8, 2, **kw),
        pt.MultiheadAttention(8, 2, **kw),
        q,
        k,
        v,
        attn_mask=mask,
        key_padding_mask=pad,
        average_attn_weights=average,
    )


def test_fully_masked_attention():
    x = rand(4, 2, 8)
    mask = torch.zeros(4, 4, dtype=torch.float64)
    mask[2, :] = -torch.inf
    parity(
        nn.MultiheadAttention(8, 2),
        pt.MultiheadAttention(8, 2),
        x,
        x,
        x,
        attn_mask=mask,
        need_weights=False,
    )


@pytest.mark.parametrize("pre", [False, True])
def test_encoder_stack_causal(pre):
    def model(api):
        layer = api.TransformerEncoderLayer(
            8, 2, 13, activation="gelu", batch_first=True, norm_first=pre
        )
        opts = {"enable_nested_tensor": False} if api is pt else {}
        return api.TransformerEncoder(layer, 2, norm=api.LayerNorm(8), **opts)

    x = rand(3, 9, 8)
    mask = torch.ones(9, 9, dtype=torch.bool).triu(1)
    m = model(nn)
    out = parity(m, model(pt), x, mask=mask)
    torch.testing.assert_close(m(x, is_causal=True), out)
    x[:, 5:] += 4
    torch.testing.assert_close(m(x, is_causal=True)[:, :5], out[:, :5])


@pytest.mark.parametrize("batch_first,pre", [(True, False), (False, True)])
def test_encoder_decoder(batch_first, pre):
    kw = {
        "d_model": 8,
        "nhead": 2,
        "num_encoder_layers": 2,
        "num_decoder_layers": 2,
        "dim_feedforward": 13,
        "dropout": 0.0,
        "batch_first": batch_first,
        "norm_first": pre,
    }
    src, tgt = rand(2, 7, 8), rand(2, 4, 8)
    if not batch_first:
        src, tgt = src.transpose(0, 1), tgt.transpose(0, 1)
    mask = pt.Transformer.generate_square_subsequent_mask(4, dtype=torch.float64)
    pad = torch.zeros(2, 7, dtype=torch.bool)
    pad[0, -2:] = True
    parity(
        nn.Transformer(**kw),
        pt.Transformer(**kw),
        src,
        tgt,
        tgt_mask=mask,
        src_key_padding_mask=pad,
        memory_key_padding_mask=pad,
    )


def test_dropout_and_masks():
    x = torch.ones(128)
    dropout = nn.Dropout(0.5)
    assert set(dropout(x).tolist()) == {0.0, 2.0}
    assert torch.equal(dropout.eval()(x), x)
    with pytest.raises(ValueError):
        nn.MultiheadAttention(8, 2)(*[rand(3, 2, 8)] * 3, attn_mask=rand(3, 4))


@pytest.mark.parametrize(
    "make",
    [
        lambda: nn.Mamba(8, d_state=6, dt_rank=2),
        lambda: nn.Mamba2(8, d_state=8, headdim=4, ngroups=2, D_has_hdim=True),
        lambda: nn.Mamba3(8, d_state=8, headdim=4, ngroups=2),
        lambda: nn.Mamba3(
            8,
            d_state=8,
            headdim=4,
            ngroups=2,
            is_mimo=True,
            mimo_rank=3,
            is_outproj_norm=True,
        ),
    ],
)
def test_streaming_initialization(make):
    model = make().double().eval()
    dt = torch.nn.functional.softplus(
        model.dt_proj.bias if isinstance(model, nn.Mamba) else model.dt_bias
    )
    assert 0.0009999 <= dt.min() <= dt.max() <= 0.10001
    assert (model.D == 1).all()
    if isinstance(model, nn.Mamba):
        torch.testing.assert_close(
            model.A_log.exp()[0], torch.arange(1, 7, dtype=torch.float64)
        )
    elif isinstance(model, nn.Mamba2):
        assert 1 <= model.A_log.exp().min() <= model.A_log.exp().max() <= 16
    else:
        assert (model.B_bias == 1).all() and (model.C_bias == 1).all()
        if model.is_mimo:
            torch.testing.assert_close(
                model.mimo_x, torch.full_like(model.mimo_x, 1 / 3)
            )
            torch.testing.assert_close(model.mimo_o, model.mimo_x)
            assert (model.mimo_z == 1).all()
    x = rand(2, 31, 8)
    initial = tuple(torch.randn_like(a) for a in model.initial_state(2))
    save = tuple(a.clone() for a in initial)
    full, final = model(x, initial, return_state=True)
    state = initial
    outputs = []
    for token in x.unbind(1):
        y, state = model.step(token, state)
        outputs.append(y)
    torch.testing.assert_close(initial, save)
    torch.testing.assert_close(torch.stack(outputs, 1), full, atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(state, final, atol=1e-12, rtol=1e-12)
    with pytest.raises(ValueError):
        model(x, state[:-1])


def test_grouped_mamba2_dense_ssd():
    # Independent dense semiseparable matrix evaluation with grouped B/C.
    m = nn.Mamba2(8, d_state=6, headdim=4, ngroups=2, D_has_hdim=True).double()
    m.D.copy_(rand(16))
    x = rand(2, 11, 8)
    f = torch.nn.functional
    z, xbc, dt = f.linear(x, m.in_proj.weight).split([16, 40, 4], -1)
    xbc = f.silu(m.conv1d(xbc.transpose(1, 2))[:, :, :11].transpose(1, 2))
    v, b, c = xbc.split([16, 12, 12], -1)
    v = v.view(2, 11, 4, 4)
    b, c = [a.view(2, 11, 2, 6).repeat_interleave(2, 2) for a in (b, c)]
    dt = f.softplus(dt + m.dt_bias)
    log_decay = (-dt * m.A_log.exp()).cumsum(1).transpose(1, 2)
    decay = (log_decay.unsqueeze(-1) - log_decay.unsqueeze(-2)).exp().tril()
    matrix = torch.einsum("bthn,bshn->bhts", c, b) * decay
    y = torch.einsum("bhts,bshp,bsh->bthp", matrix, v, dt) + v * m.D.view(4, 4)
    y = (y.flatten(2) * f.silu(z)).view(2, 11, 2, 8)
    y = f.rms_norm(y, (8,), eps=1e-5).flatten(2) * m.norm.weight
    expected = f.linear(y, m.out_proj.weight)
    torch.testing.assert_close(m(x), expected, atol=1e-11, rtol=1e-11)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        nn.Mamba(8, dt_min=0)
    with pytest.raises(ValueError):
        nn.Mamba3(8, headdim=3)
    with pytest.raises(TypeError):
        nn.Linear(3, 2)(torch.ones(2, 3, dtype=torch.float16))
    with pytest.raises(ValueError):
        nn_run("linear", [1, 2, 4], [b"bad"], [])
    with pytest.raises(ValueError):
        nn_run("mamba3", [1] * 9, [b""] * 15, [1e-4])


def test_es_restores_weights_and_cpu_rng():
    model = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 1))
    opt = optim.ES(model.parameters(), seed=5, edits=5)
    x = rand(7, 3).float()
    start = model(x)
    rng = torch.get_rng_state()

    def fail():
        torch.rand(1)
        return float("nan")

    with pytest.raises(ValueError):
        opt.step(fail)
    torch.testing.assert_close(start, model(x))
    assert torch.equal(rng, torch.get_rng_state())
    samples = []

    def loss():
        samples.append(torch.rand(1).item())
        return (model(x) - 1).square().mean()

    for _ in range(40):
        best = opt.step(loss)
        assert len(set(samples[-3:])) == 1
    assert best == loss().item() < (start - 1).square().mean().item()
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_losses(reduction):
    x = rand(3, 4, 5) * 500
    labels = torch.randint(4, (3, 5))
    parity(
        nn.CrossEntropyLoss(reduction=reduction),
        pt.CrossEntropyLoss(reduction=reduction),
        x,
        labels,
    )
    parity(
        nn.MSELoss(reduction=reduction),
        pt.MSELoss(reduction=reduction),
        x,
        rand(*x.shape),
    )
    with pytest.raises(ValueError):
        nn.CrossEntropyLoss()(x, labels + 4)


def test_es_external_change():
    model = nn.Linear(2, 1)
    opt = optim.ES(model.parameters())
    model.bias.fill_(91)
    with pytest.raises(RuntimeError, match="outside ES"):
        opt.step(lambda: 0.0)
    assert model.bias.item() == 91
