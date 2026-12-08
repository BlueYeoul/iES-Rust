"""Render a GitHub-compatible SVG summarizing the continuous-weight backprop comparison."""

import json
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1] / "results"
LABELS = {
    "Mamba": "Mamba-1",
    "Mamba2": "Mamba-2",
    "Mamba3": "Mamba-3 SISO",
    "Mamba3-MIMO": "Mamba-3 MIMO",
}
NAMES = ["Linear", "CNN", "RNN", "GRU", "LSTM", "Transformer", *LABELS]


def color_ce(ce):
    # Sequential teal-to-slate scale for validation cross-entropy (lower is darker/better).
    t = max(0.0, min((1.85 - ce) / 1.30, 1.0)) ** 0.85
    base = (244, 246, 247)
    stop = (0, 88, 100)
    return "#" + "".join(
        f"{round((1 - t) * b + t * s):02x}" for b, s in zip(base, stop, strict=True)
    )


def svg():
    summary = json.loads((ROOT / "backprop.json").read_text())
    cells = {(c["task"], c["model"]): c for c in summary["cells"]}
    overall = summary["overall"]
    primary = summary["primary_ce_diff"]

    ink = "#142f38"
    muted = "#465f67"
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="860" viewBox="0 0 1080 860" role="img" aria-labelledby="title desc">',
        '<title id="title">Validation cross-entropy: one-sided ES versus decoupled AdamW</title>',
        '<desc id="desc">Continuous-weight comparison across 10 architectures on MNIST and Fashion-MNIST (10 fresh paired seeds per cell). Lower cross-entropy is darker teal.</desc>',
        '<rect width="1080" height="860" fill="white"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]

    def text(x, y, value, size=18, weight=400, fill=ink, anchor="start"):
        lines.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{escape(value)}</text>'
        )

    text(35, 48, "Continuous-weight validation CE: one-sided ES vs. AdamW", 30, 700)
    text(
        36,
        80,
        "Lower is better · accuracy (%) shown beneath CE · calibrated on separate seeds 10301–10302",
        18,
        400,
        muted,
    )

    starts = [228, 360, 492, 646, 778, 910]
    for center, name in [(424, "MNIST (10 seeds)"), (842, "Fashion-MNIST (10 seeds)")]:
        text(center, 126, name, 20, 700, anchor="middle")
    col_labels = ["ES (960 fwd)", "AdamW (64)", "AdamW (320)"]
    for j, x in enumerate(starts):
        text(x + 63, 154, col_labels[j % 3], 15, 600, muted, "middle")

    arms = ("ray", "adamw_64", "adamw_320")
    for i in range(11):
        y = 168 + 52 * i + (10 if i == 10 else 0)
        is_mean = i == 10
        label = "Mean (10 models)" if is_mean else LABELS.get(NAMES[i], NAMES[i])
        text(36, y + 30, label, 18, 700 if is_mean else 400)
        vals = []
        for task in ("mnist", "fashion"):
            for arm in arms:
                m = overall[task][arm] if is_mean else cells[(task, NAMES[i])]["arms"][arm]
                vals.append((m["ce"], m["accuracy_pct"]))
        for x, (ce, acc) in zip(starts, vals, strict=True):
            bg = color_ce(ce)
            fg = "white" if ce < 1.15 else "#102a32"
            sub_fg = "#d7ecee" if ce < 1.15 else "#465f67"
            lines.append(
                f'<rect x="{x}" y="{y}" width="126" height="48" fill="{bg}"/>'
            )
            text(x + 63, y + 22, f"{ce:.3f}", 17, 700 if is_mean else 600, fg, "middle")
            text(x + 63, y + 40, f"{acc:.1f}%", 13, 400, sub_fg, "middle")

    a64 = primary["adamw_64"]
    a320 = primary["adamw_320"]
    mk = overall["marked"]
    text(
        36,
        772,
        f"Primary 20-cell CE diff (AdamW − ES):  64 updates {a64['mean']:+.4f} "
        f"(95% CI [{a64['ci95'][0]:+.4f}, {a64['ci95'][1]:+.4f}], Holm p={a64['holm_p']:.4f})   ·   "
        f"320 updates {a320['mean']:+.4f} (95% CI [{a320['ci95'][0]:+.4f}, {a320['ci95'][1]:+.4f}], Holm p={a320['holm_p']:.4f})".replace(
            "-", "−"
        ),
        14,
        600,
        ink,
    )
    text(
        36,
        798,
        f"Marked-symbol retrieval (4 models, 10 seeds):  ES CE {mk['ray']['ce']:.3f} ({mk['ray']['accuracy_pct']:.1f}%)   ·   "
        f"AdamW-64 CE {mk['adamw_64']['ce']:.3f} ({mk['adamw_64']['accuracy_pct']:.1f}%)   ·   "
        f"AdamW-320 CE {mk['adamw_320']['ce']:.3f} ({mk['adamw_320']['accuracy_pct']:.1f}%)",
        14,
        400,
        muted,
    )
    text(
        36,
        824,
        "Fresh paired seeds 10401–10410 · 1,000 validation examples per task · 7 × 7 pooled images · f64 Rust kernels · no checkpoint selection",
        14,
        400,
        muted,
    )
    text(
        36,
        846,
        "Source   iES-Rust   /   results/backprop.jsonl   +   results/backprop_calibration.jsonl",
        13,
        400,
        "#526b74",
    )
    return "\n".join([*lines, "</g>", "</svg>", ""])


if __name__ == "__main__":
    (ROOT / "backprop.svg").write_text(svg())
