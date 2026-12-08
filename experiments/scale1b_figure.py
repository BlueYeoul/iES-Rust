"""Generate publication-grade 2x2 SVG figure (results/scale1b.svg) for the 1M -> 1.007B
Language & Vision ES vs Backprop scaling study:
  (A) Language Validation CE across 1M -> 1.007B
  (B) Vision (CIFAR-10 ViT) Validation CE across 1M -> 1.007B
  (C) Vision Top-1 Accuracy (%) across 1M -> 1.007B
  (D) Peak Allocated GPU Memory (GB) on MPS across 1M -> 1.007B (log-log)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"

SCALES = ("1M", "10M", "100M", "300M", "1B")
METHODS = (
    ("align_es", "Align-ES (0 backprop)", "#0F766E", "solid", "circle"),
    ("dfa_es", "DFA-ES (0 backprop, random B)", "#2563EB", "solid", "square"),
    ("adamw", "AdamW (Full Backprop)", "#DC2626", "solid", "diamond"),
    ("frozen_lh", "Frozen Trunk + Head", "#6B7280", "dashed", "triangle"),
    ("ray_es", "Ray-ES (Existing BehaviorES)", "#D97706", "dotted", "circle"),
    ("mezo_es", "MeZO-ES (Existing 2-pt ZO)", "#9333EA", "dotted", "square"),
)


def _stroke_dash(style: str) -> str:
    if style == "dashed":
        return ' stroke-dasharray="6,4"'
    if style == "dotted":
        return ' stroke-dasharray="2,3"'
    return ""


def _marker(shape: str, cx: float, cy: float, color: str) -> str:
    if shape == "circle":
        return f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.2" fill="{color}" stroke="#FFFFFF" stroke-width="1.2"/>'
    if shape == "square":
        return f'<rect x="{cx-3.8:.1f}" y="{cy-3.8:.1f}" width="7.6" height="7.6" fill="{color}" stroke="#FFFFFF" stroke-width="1.2"/>'
    if shape == "diamond":
        pts = f"{cx:.1f},{cy-5.0:.1f} {cx+5.0:.1f},{cy:.1f} {cx:.1f},{cy+5.0:.1f} {cx-5.0:.1f},{cy:.1f}"
        return f'<polygon points="{pts}" fill="{color}" stroke="#FFFFFF" stroke-width="1.2"/>'
    pts = f"{cx:.1f},{cy-4.8:.1f} {cx+4.5:.1f},{cy+3.8:.1f} {cx-4.5:.1f},{cy+3.8:.1f}"
    return f'<polygon points="{pts}" fill="{color}" stroke="#FFFFFF" stroke-width="1.2"/>'


def render_svg(summary: dict, out_path: Path) -> None:
    W, H = 1120, 780
    panels = [
        ("A. Language (TinyShakespeare) — Holdout Val CE (↓)", 75, 95, 455, 255),
        ("B. Vision (CIFAR-10 ViT) — Holdout Val CE (↓)", 615, 95, 455, 255),
        ("C. Vision (CIFAR-10 ViT) — Holdout Accuracy % (↑)", 75, 435, 455, 255),
        ("D. Peak GPU Memory on M5 Pro MPS (GB, ↓)", 615, 435, 455, 255),
    ]

    # Log10 parameter positions from language table
    params_by_scale = {s: summary["table"]["language"][s]["adamw"]["params"] for s in SCALES}
    log_p = {s: math.log10(params_by_scale[s]) for s in SCALES}
    x_min, x_max = math.log10(7e5), math.log10(1.4e9)

    def map_x(px: float, pw: float, scale: str) -> float:
        return px + (log_p[scale] - x_min) / (x_max - x_min) * pw

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="#FFFFFF"/>',
        '<style>',
        '  text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; fill: #111827; }',
        '  .title { font-size: 18px; font-weight: 700; }',
        '  .subtitle { font-size: 12px; fill: #4B5563; }',
        '  .ptitle { font-size: 13.5px; font-weight: 700; }',
        '  .axis { font-size: 10.5px; fill: #4B5563; }',
        '  .legend { font-size: 11px; font-weight: 500; }',
        '</style>',
        f'<text x="{W/2}" y="30" text-anchor="middle" class="title">1M → 1.007B Transformer Scaling: Forward-Only ES vs Backprop (AdamW) &amp; Baseline ES</text>',
        f'<text x="{W/2}" y="50" text-anchor="middle" class="subtitle">Apple M5 Pro MPS (bf16), T=64, B=32, 120 steps | Strictly paired init_hash &amp; mini-batches | 168 holdout runs (0 autograd in ES)</text>',
    ]

    # Top Legend (2 rows of 3)
    for idx, (_key, label, color, style, shape) in enumerate(METHODS):
        lx = 110 + (idx % 3) * 320
        ly = 720 + (idx // 3) * 26
        parts.append(
            f'<line x1="{lx}" y1="{ly}" x2="{lx+26}" y2="{ly}" stroke="{color}" stroke-width="2.4"{_stroke_dash(style)}/>'
        )
        parts.append(_marker(shape, lx + 13, ly, color))
        parts.append(f'<text x="{lx+34}" y="{ly+4}" class="legend">{label}</text>')

    def draw_panel(panel_idx: int, title: str, px: float, py: float, pw: float, ph: float) -> None:
        parts.append(f'<text x="{px}" y="{py-12}" class="ptitle">{title}</text>')
        parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="#FAFAFA" stroke="#D1D5DB" stroke-width="1"/>')

        # Collect y values
        series: dict[str, list[tuple[str, float, float]]] = {}
        all_y: list[float] = []
        for mkey, *_ in METHODS:
            pts = []
            for s in SCALES:
                if panel_idx == 0:
                    c = summary["table"]["language"][s][mkey]
                    y, err = c["val_ce_mean"], c["val_ce_std"]
                elif panel_idx == 1:
                    c = summary["table"]["vision"][s][mkey]
                    y, err = c["val_ce_mean"], c["val_ce_std"]
                elif panel_idx == 2:
                    c = summary["table"]["vision"][s][mkey]
                    y, err = c["val_acc_mean"], c["val_acc_std"]
                else:
                    c = summary["table"]["language"][s][mkey]
                    y, err = max(0.008, c["peak_alloc_gb"]), 0.0
                pts.append((s, y, err))
                all_y.append(y)
            series[mkey] = pts

        is_logy = panel_idx == 3
        if is_logy:
            ymin, ymax = -2.15, 1.05  # log10(0.007 GB) .. log10(11.2 GB)
            yticks = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 8.0]
        elif panel_idx == 0:
            ymin, ymax = 2.4, max(4.2, min(5.0, max(all_y) + 0.15))
            yticks = [2.5, 3.0, 3.5, 4.0, 4.5]
        elif panel_idx == 1:
            ymin, ymax = 1.7, max(2.45, min(2.8, max(all_y) + 0.1))
            yticks = [1.8, 2.0, 2.2, 2.4, 2.6]
        else:
            ymin, ymax = 8.0, max(40.0, max(all_y) + 3.0)
            yticks = [10, 15, 20, 25, 30, 35, 40]

        def map_y(val: float) -> float:
            v = math.log10(val) if is_logy else val
            v = max(ymin, min(ymax, v))
            return py + ph - (v - ymin) / (ymax - ymin) * ph

        # Horizontal grid + y labels
        for yt in yticks:
            yv = math.log10(yt) if is_logy else yt
            if ymin <= yv <= ymax:
                yy = map_y(yt)
                parts.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px+pw}" y2="{yy:.1f}" stroke="#E5E7EB" stroke-width="1"/>')
                lbl = f"{yt:g}" if is_logy else (f"{yt:.0f}%" if panel_idx == 2 else f"{yt:.1f}")
                parts.append(f'<text x="{px-8}" y="{yy+3.5:.1f}" text-anchor="end" class="axis">{lbl}</text>')

        # Vertical grid + x labels
        for s in SCALES:
            xx = map_x(px, pw, s)
            parts.append(f'<line x1="{xx:.1f}" y1="{py}" x2="{xx:.1f}" y2="{py+ph}" stroke="#E5E7EB" stroke-width="1"/>')
            parts.append(f'<text x="{xx:.1f}" y="{py+ph+16}" text-anchor="middle" class="axis">{s}</text>')
        parts.append(f'<text x="{px+pw/2:.1f}" y="{py+ph+32}" text-anchor="middle" class="axis">Model Parameters (log scale)</text>')

        # Plot lines + markers
        for mkey, _label, color, style, shape in METHODS:
            pts = series[mkey]
            coords = [(map_x(px, pw, s), map_y(y)) for s, y, _ in pts]
            poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
            parts.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="2.2"{_stroke_dash(style)} points="{poly}"/>'
            )
            for (x, y), (_s, raw_y, err) in zip(coords, pts, strict=True):
                if err > 0.0 and not is_logy:
                    y_hi = map_y(raw_y + err)
                    y_lo = map_y(raw_y - err)
                    parts.append(
                        f'<line x1="{x:.1f}" y1="{y_hi:.1f}" x2="{x:.1f}" y2="{y_lo:.1f}" stroke="{color}" stroke-width="1.2" opacity="0.65"/>'
                    )
                parts.append(_marker(shape, x, y, color))

        # Direct callout on Panel D at 1B
        if panel_idx == 3:
            adam_1b = summary["table"]["language"]["1B"]["adamw"]["peak_alloc_gb"]
            align_1b = summary["table"]["language"]["1B"]["align_es"]["peak_alloc_gb"]
            mezo_1b = summary["table"]["language"]["1B"]["mezo_es"]["peak_alloc_gb"]
            x1b = map_x(px, pw, "1B")
            parts.append(f'<text x="{x1b-8:.1f}" y="{map_y(adam_1b)-8:.1f}" text-anchor="end" class="axis" style="fill:#DC2626;font-weight:700">AdamW {adam_1b:.2f}GB</text>')
            parts.append(f'<text x="{x1b-8:.1f}" y="{map_y(align_1b)-7:.1f}" text-anchor="end" class="axis" style="fill:#0F766E;font-weight:700">Align/DFA {align_1b:.2f}GB (2× less)</text>')
            parts.append(f'<text x="{x1b-8:.1f}" y="{map_y(mezo_1b)+14:.1f}" text-anchor="end" class="axis" style="fill:#9333EA;font-weight:700">MeZO/Ray {mezo_1b:.2f}GB (4× less)</text>')

    for idx, (title, px, py, pw, ph) in enumerate(panels):
        draw_panel(idx, title, px, py, pw, ph)

    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    summary = json.loads((RESULTS_DIR / "scale1b_summary.json").read_text(encoding="utf-8"))
    out_path = RESULTS_DIR / "scale1b.svg"
    render_svg(summary, out_path)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
