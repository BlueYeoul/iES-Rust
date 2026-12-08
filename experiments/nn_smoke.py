"""Full-parameter ES integration check on a small, fixed MNIST training subset."""

import json

import torch
from data import idx
from ies_rust import nn, optim

SEEDS = (11, 29, 41)
NAMES = (
    "Linear",
    "CNN",
    "RNN",
    "GRU",
    "LSTM",
    "Transformer",
    "Mamba",
    "Mamba2",
    "Mamba3",
    "Mamba3-MIMO",
)
STEPS = 100


def mnist():
    pixels = idx("mnist", "train", 60000, True)
    labels = idx("mnist", "train", 60000, False)

    def subset(start, end, count):
        indices = [
            i
            for c in range(10)
            for i in [j for j in range(start, end) if labels[j] == c][:count]
        ]
        buf = bytearray(b"".join(pixels[i * 784 : (i + 1) * 784] for i in indices))
        x = (
            torch.frombuffer(buf, dtype=torch.uint8).reshape(-1, 1, 28, 28).float()
            / 255
        )
        return nn.MaxPool2d(4)(x), torch.tensor([labels[i] for i in indices])

    return subset(0, 55000, 4), subset(55000, 60000, 40)


class Rows(nn.Module):
    """Read each 7-pixel row as a token. Flatten all positions for the readout."""

    def __init__(self, name):
        super().__init__()
        self.embed = nn.Linear(7, 8)
        if name in ("RNN", "GRU", "LSTM"):
            self.mixer = getattr(nn, name)(8, 8, batch_first=True)
        elif name == "Transformer":
            self.mixer = nn.TransformerEncoderLayer(
                8, 2, 16, batch_first=True, dropout=0.0
            )
        elif name == "Mamba":
            self.mixer = nn.Mamba(8, d_state=4, expand=1)
        elif name == "Mamba2":
            self.mixer = nn.Mamba2(8, d_state=4, expand=1, headdim=4)
        else:
            self.mixer = nn.Mamba3(
                8,
                d_state=4,
                expand=1,
                headdim=4,
                is_mimo=name == "Mamba3-MIMO",
                mimo_rank=2,
            )
        self.head = nn.Sequential(nn.LayerNorm(8), nn.Flatten(), nn.Linear(56, 10))

    def forward(self, x):
        y = self.mixer(self.embed(x.squeeze(1)))
        return self.head(y[0] if isinstance(y, tuple) else y)


def build(name):
    if name == "Linear":
        return nn.Sequential(nn.Flatten(), nn.Linear(49, 10))
    if name == "CNN":
        return nn.Sequential(
            nn.Conv2d(1, 4, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(36, 10),
        )
    return Rows(name)


def run(name, seed, train, dev):
    torch.manual_seed(seed)
    model = build(name).eval()
    params = list(model.parameters())
    initial = [p.detach().clone() for p in params]
    count = sum(p.numel() for p in params)
    opt = optim.ES(params, radius=0.08, edits=max(1, count // 10), seed=seed)
    loss = nn.CrossEntropyLoss()

    def closure():
        return loss(model(train[0]), train[1])

    def accuracy():
        return (model(dev[0]).argmax(-1) == dev[1]).sum().item() / len(dev[1])

    start = prev = closure().item()
    before = accuracy()
    for _ in range(STEPS):
        current = opt.step(closure)
        assert current <= prev
        prev = current
    changed = [(a != b).sum().item() for a, b in zip(initial, params, strict=True)]
    assert prev == closure().item() < start and sum(changed) > 0
    assert all(p.grad is None for p in params)
    return {
        "name": name,
        "seed": seed,
        "parameters": count,
        "changed": sum(changed),
        "train_ce_before": start,
        "train_ce_after": prev,
        "dev_accuracy_before": before,
        "dev_accuracy_after": accuracy(),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    train, dev = mnist()
    rows = [run(name, seed, train, dev) for name in NAMES for seed in SEEDS]
    print(
        json.dumps(
            {
                "dataset": "MNIST",
                "train": 40,
                "dev": 400,
                "steps": STEPS,
                "evaluations_per_step": 3,
                "rows": rows,
            },
            indent=2,
            allow_nan=False,
        )
    )
