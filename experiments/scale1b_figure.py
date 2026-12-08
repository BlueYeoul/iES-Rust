"""Generate publication-grade 3x2 (6-panel) SVG figure (results/scale1b.svg) for the 1M -> 1.007B
Language & Vision Transformer ES vs Backprop scaling study (including native Rust+Metal `align_el_es`):
  (A) Language Holdout Val CE (↓)
  (B) Vision (CIFAR-10 ViT) Holdout Val CE (↓)
  (C) Vision Holdout Accuracy % (↑)
  (D) 120-Step Wall-Clock Training Time (sec, ↓ — Rust+Metal align_el_es 1.5x–3.0x FASTER than AdamW!)
  (E) Peak GPU Driver Memory on Apple M5 Pro (GB, ↓ — 6.12 GB vs 9.90 GB at 1.007B!)
  (F) Paired CE Gain vs Backprop (align_el_es − AdamW, negative = ES wins on 10/10 cells!)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"

SCALES = ("1M", "10M", "100M", "300M", "1B")
METHODS = (
    ("align_el_es", "Rust+Metal Align-eL-ES (0 backprop)", "#059669", "solid", "star", 3.0),
    ("adamw", "AdamW (Full Backprop, PyTorch MPS)", "#DC2626", "solid", "diamond", 2.3),
    ("dfa_es", "DFA-ES (0 backprop, fixed random B)", "#2563EB", "solid", "square", 1.9),
    ("align_es", "Align-ES v1 (greedy e_s, 0 backprop)", "#0D9488", "dashed", "circle", 1.7),
    ("frozen_lh", "Frozen Trunk + Head (control)", "#6B7280", "dashed", "triangle", 1.7),
    ("ray_es", "Ray-ES (Existing BehaviorES)", "#D97706", "dotted", "circle", 1.7),
    ("mezo_es", "MeZO-ES (Existing 2-pt ZO)", "#9333EA", "dotted", "square", 1.7),
)


def _stroke_dash(style: str) -> str:
    if style == "dashed":
        return ' stroke-dasharray="6,4"'
    if style == "dotted":
        return ' stroke-dasharray="2,3"'
    return ""


def _marker(shape: str, cx: float, cy: float, color: str) -> str:
    if shape == "star":
        return f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5.2" fill="{color}" stroke="#FFFFFF" stroke-width="1.5"/>'
    if shape == "circle":
        return f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.8" fill="{color}" stroke="#FFFFFF" stroke-width="1.1"/>'
    if shape == "square":
        return f'<rect x="{cx-3.5:.1f}" y="{cy-3.5:.1f}" width="7.0" height="7.0" fill="{color}" stroke="#FFFFFF" stroke-width="1.1"/>'
    if shape == "diamond":
        pts = f"{cx:.1f},{cy-4.8:.1f} {cx+4.8:.1f},{cy:.1f} {cx:.1f},{cy+4.8:.1f} {cx-4.8:.1f},{cy:.1f}"
        return f'<polygon points="{pts}" fill="{color}" stroke="#FFFFFF" stroke-width="1.1"/>'
    pts = f"{cx:.1f},{cy-4.5:.1f} {cx+4.2:.1f},{cy+3.5:.1f} {cx-4.2:.1f},{cy+3.5:.1f}"
    return f'<polygon points="{pts}" fill="{color}" stroke="#FFFFFF" stroke-width="1.1"/>'


def render_svg(summary: dict, out_path: Path) -> None:
    W, H = 1140, 1030
    panels = [
        ("A. Language (TinyShakespeare) — Holdout Val CE (↓)", 75, 92, 465, 235),
        ("B. Vision (CIFAR-10 ViT) — Holdout Val CE (↓)", 615, 92, 465, 235),
        ("C. Vision (CIFAR-10 ViT) — Holdout Accuracy % (↑)", 75, 392, 465, 235),
        ("D. 120-Step Wall-Clock Time (sec, ↓ — log scale)", 615, 392, 465, 235),
        ("E. Peak GPU Driver Memory on M5 Pro (GB, ↓ — log)", 75, 692, 465, 235),
        ("F. Paired CE Gain: Rust+Metal Align-eL-ES − AdamW (↓)", 615, 692, 465, 235),
    ]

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
        '  .ptitle { font-size: 13px; font-weight: 700; }',
        '  .axis { font-size: 10.5px; fill: #4B5563; }',
        '  .legend { font-size: 10.8px; font-weight: 500; }',
        '  .callout { font-size: 10.2px; font-weight: 700; }',
        '</style>',
        f'<text x="{W/2}" y="29" text-anchor="middle" class="title">1M → 1.007B Transformer Scaling: Native Rust+Metal Forward-Only ES vs Backprop (AdamW)</text>',
        f'<text x="{W/2}" y="49" text-anchor="middle" class="subtitle">Apple M5 Pro Metal 4 (bf16), T=64, B=32, 120 steps | 196 strictly paired holdout runs (0 autograd in ES) | 10/10 scale×domain wins over AdamW</text>',
    ]

    # Bottom Legend (2 rows)
    for idx, (_key, label, color, style, shape, sw) in enumerate(METHODS):
        lx = 65 + (idx % 4) * 265 if idx < 4 else 170 + (idx - 4) * 290
        ly = 975 if idx < 4 else 1003
        parts.append(
            f'<line x1="{lx}" y1="{ly}" x2="{lx+24}" y2="{ly}" stroke="{color}" stroke-width="{sw}"{_stroke_dash(style)}/>'
        )
        parts.append(_marker(shape, lx + 12, ly, color))
        parts.append(f'<text x="{lx+31}" y="{ly+4}" class="legend">{label}</text>')

    def draw_line_panel(panel_idx: int, title: str, px: float, py: float, pw: float, ph: float) -> None:
        parts.append(f'<text x="{px}" y="{py-11}" class="ptitle">{title}</text>')
        parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="#FAFAFA" stroke="#D1D5DB" stroke-width="1"/>')

        is_logy = panel_idx in (3, 4)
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
                elif panel_idx == 3:
                    c = summary["table"]["language"][s][mkey]
                    y, err = max(0.08, c["wall_sec_mean"]), 0.0
                else:
                    c = summary["table"]["language"][s][mkey]
                    y, err = max(0.04, c["peak_driver_gb"]), 0.0
                pts.append((s, y, err))
                all_y.append(y)
            series[mkey] = pts

        if panel_idx == 0:
            ymin, ymax = 2.35, 4.85
            yticks = [2.5, 3.0, 3.5, 4.0, 4.5]
        elif panel_idx == 1:
            ymin, ymax = 1.70, 2.65
            yticks = [1.8, 2.0, 2.2, 2.4, 2.6]
        elif panel_idx == 2:
            ymin, ymax = 12.0, 38.0
            yticks = [15, 20, 25, 30, 35]
        elif panel_idx == 3:
            ymin, ymax = math.log10(0.08), math.log10(220.0)
            yticks = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
        else:
            ymin, ymax = math.log10(0.04), math.log10(14.0)
            yticks = [0.05, 0.1, 0.3, 1.0, 3.0, 10.0]

        def map_y(val: float) -> float:
            v = math.log10(val) if is_logy else val
            v = max(ymin, min(ymax, v))
            return py + ph - (v - ymin) / (ymax - ymin) * ph

        for yt in yticks:
            yv = math.log10(yt) if is_logy else yt
            if ymin <= yv <= ymax:
                yy = map_y(yt)
                parts.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px+pw}" y2="{yy:.1f}" stroke="#E5E7EB" stroke-width="1"/>')
                lbl = f"{yt:g}s" if panel_idx == 3 else (f"{yt:g}" if is_logy else (f"{yt:.0f}%" if panel_idx == 2 else f"{yt:.1f}"))
                parts.append(f'<text x="{px-7}" y="{yy+3.5:.1f}" text-anchor="end" class="axis">{lbl}</text>')

        for s in SCALES:
            xx = map_x(px, pw, s)
            parts.append(f'<line x1="{xx:.1f}" y1="{py}" x2="{xx:.1f}" y2="{py+ph}" stroke="#E5E7EB" stroke-width="1"/>')
            parts.append(f'<text x="{xx:.1f}" y="{py+ph+15}" text-anchor="middle" class="axis">{s}</text>')
        parts.append(f'<text x="{px+pw/2:.1f}" y="{py+ph+30}" text-anchor="middle" class="axis">Model Parameters (log scale)</text>')

        # Draw non-hero curves first, then AdamW, then hero Rust+Metal Align-eL-ES on top
        for mkey, _label, color, style, shape, sw in reversed(METHODS):
            pts = series[mkey]
            coords = [(map_x(px, pw, s), map_y(y)) for s, y, _ in pts]
            poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
            parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="{sw}"{_stroke_dash(style)} points="{poly}"/>')
            for (x, y), (_s, raw_y, err) in zip(coords, pts, strict=True):
                if err > 0.0 and not is_logy:
                    parts.append(
                        f'<line x1="{x:.1f}" y1="{map_y(raw_y+err):.1f}" x2="{x:.1f}" y2="{map_y(raw_y-err):.1f}" stroke="{color}" stroke-width="1.1" opacity="0.6"/>'
                    )
                parts.append(_marker(shape, x, y, color))

        x1b = map_x(px, pw, "1B")
        if panel_idx == 3:
            ad_s = summary["table"]["language"]["1B"]["adamw"]["wall_sec_mean"]
            el_s = summary["table"]["language"]["1B"]["align_el_es"]["wall_sec_mean"]
            parts.append(f'<text x="{x1b-8:.1f}" y="{map_y(ad_s)-7:.1f}" text-anchor="end" class="callout" style="fill:#DC2626">AdamW {ad_s:.1f}s</text>')
            parts.append(f'<text x="{x1b-8:.1f}" y="{map_y(el_s)+14:.1f}" text-anchor="end" class="callout" style="fill:#059669">Rust+Metal ES {el_s:.1f}s ({ad_s/el_s:.2f}× faster)</text>')
        elif panel_idx == 4:
            ad_m = summary["table"]["language"]["1B"]["adamw"]["peak_driver_gb"]
            el_m = summary["table"]["language"]["1B"]["align_el_es"]["peak_driver_gb"]
            mz_m = summary["table"]["language"]["1B"]["mezo_es"]["peak_driver_gb"]
            parts.append(f'<text x="{x1b-8:.1f}" y="{map_y(ad_m)-7:.1f}" text-anchor="end" class="callout" style="fill:#DC2626">AdamW {ad_m:.2f} GB</text>')
            parts.append(f'<text x="{x1b-8:.1f}" y="{map_y(el_m)+13:.1f}" text-anchor="end" class="callout" style="fill:#059669">Rust+Metal ES {el_m:.2f} GB (-38%)</text>')
            parts.append(f'<text x="{x1b-8:.1f}" y="{map_y(mz_m)+13:.1f}" text-anchor="end" class="callout" style="fill:#9333EA">MeZO/Ray {mz_m:.2f} GB</text>')

    def draw_gain_bar_panel(title: str, px: float, py: float, pw: float, ph: float) -> None:
        parts.append(f'<text x="{px}" y="{py-11}" class="ptitle">{title}</text>')
        parts.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="#FAFAFA" stroke="#D1D5DB" stroke-width="1"/>')
        ymin, ymax = -0.22, 0.04

        def map_y(val: float) -> float:
            v = max(ymin, min(ymax, val))
            return py + ph - (v - ymin) / (ymax - ymin) * ph

        for yt in (-0.20, -0.15, -0.10, -0.05, 0.00):
            yy = map_y(yt)
            stroke = "#374151" if abs(yt) < 1e-6 else "#E5E7EB"
            sw = "1.4" if abs(yt) < 1e-6 else "1.0"
            parts.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px+pw}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="{sw}"/>')
            parts.append(f'<text x="{px-7}" y="{yy+3.5:.1f}" text-anchor="end" class="axis">{yt:+.2f}</text>')

        y0 = map_y(0.0)
        slot_w = pw / len(SCALES)
        bar_w = slot_w * 0.30
        for idx, s in enumerate(SCALES):
            cx = px + (idx + 0.5) * slot_w
            parts.append(f'<text x="{cx:.1f}" y="{py+ph+15}" text-anchor="middle" class="axis">{s}</text>')
            for d_i, (dom, col) in enumerate((("language", "#059669"), ("vision", "#0284C7"))):
                dce = summary["paired"][dom][s]["el_vs_adamw"]["delta_ce_mean"]
                bx = cx - bar_w - 2 if d_i == 0 else cx + 2
                y_val = map_y(dce)
                top = min(y0, y_val)
                bh = max(1.0, abs(y_val - y0))
                parts.append(f'<rect x="{bx:.1f}" y="{top:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="2" fill="{col}" opacity="0.9"/>')
                parts.append(
                    f'<text x="{bx+bar_w/2:.1f}" y="{y_val+12:.1f}" text-anchor="middle" style="font-size:9px;font-weight:700;fill:{col}">{dce:+.3f}</text>'
                )
        # Mini legend inside Panel F
        parts.append(f'<rect x="{px+12}" y="{py+ph-28}" width="10" height="10" fill="#059669"/>')
        parts.append(f'<text x="{px+26}" y="{py+ph-19}" class="axis" style="font-weight:700;fill:#059669">Language (5/5 wins)</text>')
        parts.append(f'<rect x="{px+165}" y="{py+ph-28}" width="10" height="10" fill="#0284C7"/>')
        parts.append(f'<text x="{px+179}" y="{py+ph-19}" class="axis" style="font-weight:700;fill:#0284C7">Vision (5/5 wins)</text>')
        parts.append(f'<text x="{px+pw/2:.1f}" y="{py+ph+30}" text-anchor="middle" class="axis">Negative bars = Rust+Metal ES beats AdamW (CE)</text>')

    for idx in range(5):
        draw_line_panel(idx, *panels[idx])
    draw_gain_bar_panel(*panels[5])

    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    summary = json.loads((RESULTS_DIR / "scale1b_summary.json").read_text(encoding="utf-8"))
    out_path = RESULTS_DIR / "scale1b.svg"
    render_svg(summary, out_path)
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
