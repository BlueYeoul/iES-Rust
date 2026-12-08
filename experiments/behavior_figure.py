"""Render a GitHub-compatible SVG from paired correct counts, without plotting dependencies."""

import json
from pathlib import Path
from statistics import fmean
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1] / "results"
LABELS = {
    "Mamba": "Mamba-1",
    "Mamba2": "Mamba-2",
    "Mamba3": "Mamba-3 SISO",
    "Mamba3-MIMO": "Mamba-3 MIMO",
}
NAMES = ["Linear", "CNN", "RNN", "GRU", "LSTM", "Transformer", *LABELS]


def data(file, task):
    rows = [json.loads(s) for s in (ROOT / file).read_text().splitlines()]
    rows = [r for r in rows if r["task"] == task and r["arm"] in ("ray", "pair")]
    assert len(rows) == 600
    pairs = {(r["model"], r["levels"], r["seed"], r["arm"]): r for r in rows}
    seeds = sorted({r["seed"] for r in rows})
    assert len(seeds) == 10 and len(pairs) == len(rows)

    def gain(m, level, seed):
        a, b = [pairs[m, level, seed, k] for k in ("ray", "pair")]
        assert a["calls"] == b["calls"] == 960 and a["init_hash"] == b["init_hash"]
        return (a["hits"] - b["hits"]) / 10.0

    return [
        [fmean(gain(m, level, s) for s in seeds) for level in (0, 3, 1)] for m in NAMES
    ]


def color(d):
    # Symmetric diverging scale. Tints are deliberately pale around zero.
    end = (0, 88, 100) if d >= 0 else (172, 54, 23)
    t = min(abs(d) / 15, 1) ** 0.72
    return "#" + "".join(
        f"{round((1 - t) * base + t * stop):02x}"
        for base, stop in zip((245, 247, 247), end, strict=True)
    )


def svg():
    first = data("behavior_rays.jsonl", "mnist")
    second = data("behavior_transfer.jsonl", "fashion")
    grid = [x + y for x, y in zip(first, second, strict=True)]
    grid.append([fmean(col) for col in zip(*grid, strict=True)])
    ink = "#142f38"
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1056" height="816" viewBox="0 0 1056 816" role="img" aria-labelledby="title desc">',
        '<title id="title">Validation accuracy change in percentage points</title>',
        '<desc id="desc">One-sided response recombination versus cached paired search, ten seeds per cell. Positive changes are teal. Negative changes are orange.</desc>',
        '<rect width="1056" height="816" fill="white"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]

    def text(x, y, value, size=18, weight=400, fill=ink, anchor="start"):
        lines.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{escape(value)}</text>'
        )

    text(35, 48, "Validation accuracy change by model and weight grid", 32, 700)
    text(
        36,
        81,
        "One-sided recombination minus cached pair search, in percentage points",
        20,
        400,
        "#465f67",
    )
    starts = [232, 364, 496, 644, 776, 908]
    for center, name in [(427, "MNIST"), (839, "Fashion-MNIST")]:
        text(center, 130, name, 21, 700, anchor="middle")
    for j, x in enumerate(starts):
        text(
            x + 63,
            160,
            ["Real", "7 levels", "Ternary"][j % 3],
            17,
            600,
            "#465f67",
            "middle",
        )
    for i, row in enumerate(grid):
        y = 174 + 48 * i + (10 if i == 10 else 0)
        label = LABELS.get(NAMES[i], NAMES[i]) if i < 10 else "Mean"
        text(36, y + 29, label, 19, 700 if i == 10 else 400)
        for x, v in zip(starts, row, strict=True):
            lines.append(
                f'<rect x="{x}" y="{y}" width="126" height="44" fill="{color(v)}"/>'
            )
            text(
                x + 63,
                y + 29,
                f"{v:+.2f}".replace("-", "−"),
                19,
                700 if i == 10 else 500,
                "white" if abs(v) > 7.2 else "#102a32",
                "middle",
            )
    for j, val in enumerate([-15, -10, -5, 0, 5, 10, 15]):
        x = 36 + 54 * j
        lines.append(
            f'<rect x="{x}" y="735" width="54" height="12" fill="{color(val)}"/>'
        )
        text(x + 27, 769, str(val).replace("-", "−"), 15, 400, ink, "middle")
    text(466, 746, "10 paired seeds per cell   ·   1,000 validation images", 17)
    text(466, 771, "960 training forwards per run   ·   7 × 7 pooled images", 17)
    text(
        36,
        802,
        "Source   iES-Rust   /   behavior_rays.jsonl   +   behavior_transfer.jsonl",
        14,
        400,
        "#526b74",
    )
    return "\n".join([*lines, "</g>", "</svg>", ""])


if __name__ == "__main__":
    (ROOT / "behavior.svg").write_text(svg())
