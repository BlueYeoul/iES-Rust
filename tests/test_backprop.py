"""Verify Rust reverse-mode gradients and AdamW against existing forward, finite differences, and PyTorch."""

import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from behavior import TASKS, forward  # noqa: E402
from ies_rust import nn  # noqa: E402
from ies_rust._native import backprop_adamw, backprop_forward, backprop_grad  # noqa: E402
from nn_smoke import NAMES, build  # noqa: E402

pt = torch.nn
CONVENTIONAL = ("Linear", "CNN", "RNN", "GRU", "LSTM", "Transformer")
CONVENTIONAL_MARKED = ("GRU", "Transformer")


def flat_bytes(model):
    return (
        torch.cat([p.detach().double().reshape(-1) for p in model.parameters()])
        .contiguous()
        .numpy()
        .tobytes()
    )


def build_model(name, marked, seed=10401):
    torch.manual_seed(seed)
    model = build(name)
    if marked:
        model.head = nn.Sequential(nn.LayerNorm(8), nn.Linear(8, 4))
    return model.double().eval()


def build_torch_conventional(name, marked):
    if name == "Linear":
        return pt.Sequential(pt.Flatten(), pt.Linear(49, 10)).double().eval()
    if name == "CNN":
        return (
            pt.Sequential(
                pt.Conv2d(1, 4, 3, padding=1),
                pt.ReLU(),
                pt.MaxPool2d(2),
                pt.Flatten(),
                pt.Linear(36, 10),
            )
            .double()
            .eval()
        )

    class TorchRows(pt.Module):
        def __init__(self):
            super().__init__()
            self.embed = pt.Linear(7, 8)
            if name in ("RNN", "GRU", "LSTM"):
                self.mixer = getattr(pt, name)(8, 8, batch_first=True)
            elif name == "Transformer":
                self.mixer = pt.TransformerEncoderLayer(
                    8, 2, 16, batch_first=True, dropout=0.0
                )
            if marked:
                self.head = pt.Sequential(pt.LayerNorm(8), pt.Linear(8, 4))
            else:
                self.head = pt.Sequential(pt.LayerNorm(8), pt.Flatten(), pt.Linear(56, 10))

        def forward(self, x):
            z = self.embed(x.squeeze(1) if not marked else x)
            y = self.mixer(z)
            h = y[0] if isinstance(y, tuple) else y
            return self.head(h[:, -1] if marked else h)

    return TorchRows().double().eval()


def sample_batch(marked, n=5, seed=77):
    gen = torch.Generator().manual_seed(seed)
    if marked:
        x = torch.randn(n, 9, 7, generator=gen, dtype=torch.float64)
        y = torch.arange(n, dtype=torch.int64) % 4
    else:
        x = torch.randn(n, 1, 7, 7, generator=gen, dtype=torch.float64)
        y = torch.arange(n, dtype=torch.int64) % 10
    return x, y


@pytest.mark.parametrize(
    "marked,name",
    [(False, n) for n in NAMES] + [(True, n) for n in TASKS],
)
def test_forward_and_loss_match_existing_rust_forward(marked, name):
    model = build_model(name, marked)
    x, y = sample_batch(marked, n=4)
    task = "marked" if marked else "mnist"
    expected_logits, _ = forward(model, name, x, task)
    expected_loss = nn.CrossEntropyLoss()(expected_logits, y).item()

    w_bytes = flat_bytes(model)
    x_bytes = x.contiguous().numpy().tobytes()
    actual_bytes = backprop_forward(name, marked, w_bytes, x_bytes)
    classes = 4 if marked else 10
    actual_logits = torch.frombuffer(bytearray(actual_bytes), dtype=torch.float64).view(
        4, classes
    )
    loss, _ = backprop_grad(name, marked, w_bytes, x_bytes, y.tolist())

    torch.testing.assert_close(actual_logits, expected_logits, atol=1e-12, rtol=1e-12)
    assert abs(loss - expected_loss) < 1e-12


@pytest.mark.parametrize(
    "marked,name",
    [(False, n) for n in NAMES] + [(True, n) for n in TASKS],
)
def test_all_gradients_match_existing_forward_finite_differences(marked, name):
    model = build_model(name, marked, seed=10402)
    x, y = sample_batch(marked, n=2, seed=88)
    task = "marked" if marked else "mnist"
    criterion = nn.CrossEntropyLoss()

    w_bytes = flat_bytes(model)
    x_bytes = x.contiguous().numpy().tobytes()
    _, grad_bytes = backprop_grad(name, marked, w_bytes, x_bytes, y.tolist())
    analytic = torch.frombuffer(bytearray(grad_bytes), dtype=torch.float64)

    params = list(model.parameters())
    h = 1e-6
    offset = 0
    max_err = 0.0
    for p in params:
        flat = p.view(-1)
        for idx in range(flat.numel()):
            orig = flat[idx].item()
            flat[idx] = orig + h
            lp = criterion(forward(model, name, x, task)[0], y).item()
            flat[idx] = orig - h
            lm = criterion(forward(model, name, x, task)[0], y).item()
            flat[idx] = orig
            fd = (lp - lm) / (2 * h)
            err = abs(analytic[offset + idx].item() - fd)
            if err > max_err:
                max_err = err
        offset += flat.numel()
    assert offset == analytic.numel()
    assert max_err < 1e-7, f"{name} (marked={marked}) max_err={max_err:.3e}"


@pytest.mark.parametrize(
    "marked,name",
    [(False, n) for n in CONVENTIONAL] + [(True, n) for n in CONVENTIONAL_MARKED],
)
def test_conventional_gradients_and_adamw_match_pytorch(marked, name):
    model = build_model(name, marked, seed=10403)
    ref = build_torch_conventional(name, marked)
    ref.load_state_dict(model.state_dict(), strict=True)
    for p in ref.parameters():
        p.requires_grad_(True)

    x, y = sample_batch(marked, n=12, seed=99)
    w_bytes = flat_bytes(model)
    x_bytes = x.contiguous().numpy().tobytes()

    loss_rs, grad_bytes = backprop_grad(name, marked, w_bytes, x_bytes, y.tolist())
    grad_rs = torch.frombuffer(bytearray(grad_bytes), dtype=torch.float64)

    loss_pt = pt.CrossEntropyLoss()(ref(x), y)
    loss_pt.backward()
    grad_pt = torch.cat([p.grad.detach().reshape(-1) for p in ref.parameters()])

    assert abs(loss_rs - loss_pt.item()) < 1e-12
    torch.testing.assert_close(grad_rs, grad_pt, atol=1e-11, rtol=1e-11)

    # Check 6 updates (3 passes over 2 batches of 6) against torch.optim.AdamW.
    opt = torch.optim.AdamW(
        ref.parameters(), lr=0.01, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01
    )
    for _ in range(3):
        for start in (0, 6):
            opt.zero_grad()
            pt.CrossEntropyLoss()(ref(x[start : start + 6]), y[start : start + 6]).backward()
            opt.step()
    expected_w = torch.cat([p.detach().reshape(-1) for p in ref.parameters()])

    final_bytes, _, steps = backprop_adamw(
        name, marked, w_bytes, x_bytes, y.tolist(), 6, 3, 0.01
    )
    assert steps == 6
    actual_w = torch.frombuffer(bytearray(final_bytes), dtype=torch.float64)
    torch.testing.assert_close(actual_w, expected_w, atol=1e-11, rtol=1e-11)
