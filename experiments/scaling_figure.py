"""Render a clean 4-panel GitHub-compatible SVG of width, depth, compute, and data scaling curves."""

import json
import math
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[1] / "results"

SERIES = [
    ("frozen_lh", "Frozen+LH (control)", "#9aa8ae", "6,4"),
    ("block_lhl", "Block-LHL (pure 0th-order)", "#d97706", ""),
    ("dfa_es", "DFA-ES (0 backprop, 0 transport)", "#0f766e", ""),
    ("align_es", "Align-ES (0 backprop, local head)", "#0369a1", ""),
    ("adamw_1ep", "AdamW 1-pass (backprop)", "#7c3aed", "4,3"),
    ("adamw_match", "AdamW matched-budget (backprop)", "#be123c", ""),
]


def svg():
    summary = json.loads((ROOT / "scaling.json").read_text())
    axes = summary["axes"]
    ink = "#142f38"
    muted = "#465f67"
    grid_c = "#e2e8ea"

    W, H = 1140, 820
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-labelledby="title desc">',
        '<title id="title">Scaling behavior of forward-only ES versus backpropagation</title>',
        '<desc id="desc">Validation cross-entropy (MNIST + Fashion-MNIST average, 5 fresh paired seeds) across width, depth, compute, and dataset scale.</desc>',
        f'<rect width="{W}" height="{H}" fill="white"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]

    def text(x, y, val, size=14, weight=400, fill=ink, anchor="start"):
        lines.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{escape(val)}</text>'
        )

    text(34, 44, "Scaling forward-only ES into the trunk-dominant regime (92%–99% trunk)", 26, 700)
    text(
        35,
        72,
        "Mean validation CE across 14×14 MNIST & Fashion-MNIST (lower is better · 5 fresh paired seeds · calibrated on separate seeds)",
        15,
        400,
        muted,
    )

    # Legend bar
    lx = 35
    for idx, (_, label, color, dash) in enumerate(SERIES):
        row = idx // 3
        col = idx % 3
        x0 = lx + col * 360
        y0 = 100 + row * 24
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(
            f'<line x1="{x0}" y1="{y0}" x2="{x0 + 26}" y2="{y0}" stroke="{color}" stroke-width="3"{d_attr}/>'
        )
        lines.append(f'<circle cx="{x0 + 13}" cy="{y0}" r="3.5" fill="{color}"/>')
        text(x0 + 34, y0 + 5, label, 13, 600, ink)

    panels = [
        ("width", "A. Width Scaling (L=2, 960 fwd)", lambda r: f"d={r['d']} ({r['weights']//1000}K)" if r["weights"] >= 10000 else f"d={r['d']} ({r['weights']/1000:.1f}K)", 74, 178),
        ("depth", "B. Depth Scaling (d=32, 960 fwd)", lambda r: f"L={r['depth']} ({r['weights']/1000:.1f}K)", 616, 178),
        ("compute", "C. Compute Scaling (d=32, L=4)", lambda r: f"{r['budget']} fwd", 74, 492),
        ("data", "D. Data Scaling (d=64, L=4, 47K)", lambda r: f"N={r['n_train']} ({r['budget']} fwd)", 616, 492),
    ]
    pw, ph = 480, 232

    for axis_key, title, x_fmt, px, py in panels:
        rows = axes[axis_key]
        vals = [r["combined"][arm]["ce"] for r in rows for arm, *_ in SERIES]
        ymin = max(0.2, math.floor(min(vals) * 10) / 10 - 0.05)
        ymax = math.ceil(max(vals) * 10) / 10 + 0.05
        if ymax - ymin < 0.4:
            ymax = ymin + 0.4

        text(px, py - 12, title, 16, 700, ink)
        lines.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="#fafcfd" stroke="#cbd5d8" stroke-width="1"/>')

        # Y grid lines
        n_ticks = 4
        for t in range(n_ticks + 1):
            frac = t / n_ticks
            yv = ymin + (1.0 - frac) * (ymax - ymin)
            yy = py + frac * ph
            lines.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px + pw}" y2="{yy:.1f}" stroke="{grid_c}" stroke-width="1"/>')
            text(px - 8, yy + 4, f"{yv:.2f}", 11, 400, muted, "end")

        n_pts = len(rows)
        xs = [
            px + 34 + (i / max(1, n_pts - 1)) * (pw - 68)
            if n_pts > 1
            else px + pw / 2
            for i in range(n_pts)
        ]
        for x, r in zip(xs, rows, strict=True):
            lines.append(f'<line x1="{x:.1f}" y1="{py}" x2="{x:.1f}" y2="{py + ph}" stroke="{grid_c}" stroke-width="1"/>')
            text(x, py + ph + 18, x_fmt(r), 11, 500, ink, "middle")

        for arm, _, color, dash in SERIES:
            pts = []
            for x, r in zip(xs, rows, strict=True):
                ce = r["combined"][arm]["ce"]
                yy = py + (ymax - ce) / (ymax - ymin) * ph
                pts.append((x, yy, ce))
            d_attr = f' stroke-dasharray="{dash}"' if dash else ""
            poly = " ".join(f"{x:.1f},{yy:.1f}" for x, yy, _ in pts)
            lines.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="2.6" points="{poly}"{d_attr}/>'
            )
            for x, yy, _ in pts:
                lines.append(f'<circle cx="{x:.1f}" cy="{yy:.1f}" r="3.6" fill="{color}" stroke="white" stroke-width="1"/>')

    c = summary["all_28_cells_contrasts"]
    text(
        34,
        772,
        (
            f"All-28-cell CE contrasts (5 seeds):   Block-LHL − Frozen = {c['block_lhl_minus_frozen']['mean']:+.4f}   ·   "
            f"DFA-ES − Frozen = {c['dfa_es_minus_frozen']['mean']:+.4f}   ·   "
            f"DFA-ES − AdamW-1ep = {c['dfa_es_minus_adamw_1ep']['mean']:+.4f}   ·   "
            f"DFA-ES − AdamW-matched = {c['dfa_es_minus_adamw_match']['mean']:+.4f}"
        ).replace("-", "−"),
        13,
        600,
        ink,
    )
    text(
        34,
        798,
        "Source   iES-Rust   /   results/scaling.jsonl   +   results/scaling_calibration.jsonl   (14×14 ResMLP, f64 Rust kernels)",
        12,
        400,
        "#526b74",
    )
    return "\n".join([*lines, "</g>", "</svg>", ""])


if __name__ == "__main__":
    (ROOT / "scaling.svg").write_text(svg())
