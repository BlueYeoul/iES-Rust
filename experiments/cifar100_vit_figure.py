"""Generate publication-grade 2x2 SVG figure for the complete CIFAR-100 ViT-Tiny study.

Reads results/cifar100_vit.json, results/cifar100_vit_cal.json, and results/cifar100_ds.json
and writes results/cifar100_vit.svg.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"


def _esc(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def _mean_curve(runs: list[dict[str, Any]], key: str) -> list[tuple[float, float, float, float]]:
    n_pts = len(runs[0]["curve"])
    out = []
    for i in range(n_pts):
        ep = float(runs[0]["curve"][i]["epoch"])
        vals = [float(r["curve"][i][key]) for r in runs]
        mean = sum(vals) / len(vals)
        out.append((ep, mean, min(vals), max(vals)))
    return out


def _polyline(pts: list[tuple[float, float]]) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)


def _band_polygon(top_pts: list[tuple[float, float]], bot_pts: list[tuple[float, float]]) -> str:
    pts = top_pts + list(reversed(bot_pts))
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)


def build_svg(data: dict[str, Any], ds_data: dict[str, Any]) -> str:
    runs = data["runs"]
    adamw_runs = [r for r in runs if r["optimizer"] == "adamw"]
    el_runs = [r for r in runs if r["optimizer"] == "el_metal"]
    frz_runs = [r for r in runs if r["optimizer"] == "frozen_lh"]

    ds_runs = ds_data["runs"]
    ds_boost_runs = [r for r in ds_runs if r["optimizer"] == "ds_boost"]
    ds_boost_reg_100 = next(r for r in ds_runs if r["label"] == "ds_boost_reg_s101")
    ds_boost_reg_170 = next(r for r in ds_runs if r["label"] == "ds_boost_reg_170ep_s101")
    adamw_reg_50 = ds_data["adamw_reg_partial"]

    W, H = 1280, 860
    C_BG = "#fafaf9"
    C_CARD = "#ffffff"
    C_BORDER = "#e5e5e5"
    C_GRID = "#ececec"
    C_TEXT = "#18181b"
    C_MUTED = "#52525b"
    C_ADAMW = "#2563eb"
    C_ADAMW_REG = "#1d4ed8"
    C_EL = "#059669"
    C_DS = "#7c3aed"
    C_DS_REG = "#d97706"
    C_FRZ = "#71717a"

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        f'style="background:{C_BG};font-family:-apple-system,BlinkMacSystemFont,\'Segoe UI\',Roboto,sans-serif">',
        f'<text x="36" y="38" font-size="20.5" font-weight="700" fill="{C_TEXT}">'
        "CIFAR-100 ViT-Tiny (4.78M) Long-Horizon Study: eL vs Deep-Supervision Boost vs Backprop (AdamW)</text>",
        f'<text x="36" y="60" font-size="12.5" fill="{C_MUTED}">'
        "Official 50K train / 10K test (C=100) · Paired seeds (101, 202) · Native Rust+Metal (0 inter-layer BP) vs PyTorch MPS AdamW</text>",
    ]

    def panel_box(px: float, py: float, pw: float, ph: float, title: str, subtitle: str) -> None:
        parts.append(
            f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="{C_CARD}" stroke="{C_BORDER}" stroke-width="1"/>'
        )
        parts.append(f'<text x="{px + 18}" y="{py + 26}" font-size="14" font-weight="700" fill="{C_TEXT}">{_esc(title)}</text>')
        parts.append(f'<text x="{px + 18}" y="{py + 44}" font-size="11.5" fill="{C_MUTED}">{_esc(subtitle)}</text>')

    # ---------------- PANEL A: Equal-Epoch Test Top-1% (Base vs Regularized) ----------------
    ax, ay, aw, ah = 36, 78, 594, 360
    panel_box(ax, ay, aw, ah, "(A) CIFAR-100 Test Top-1% vs Epochs (1 → 100)", "ds_boost breaks eL 38% ceiling (+16.4%p → 54.3%), yet AdamW+Reg hits 64.4% by ep 50")
    gx0, gy0, gw, gh = ax + 56, ay + 64, aw - 80, ah - 110

    def map_a(ep: float, acc: float) -> tuple[float, float]:
        return gx0 + (ep / 100.0) * gw, gy0 + gh - (acc / 72.0) * gh

    for yv in (0, 10, 20, 30, 40, 50, 60, 70):
        _, yy = map_a(0, yv)
        parts.append(f'<line x1="{gx0}" y1="{yy:.1f}" x2="{gx0 + gw}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{gx0 - 8}" y="{yy + 4:.1f}" font-size="10.5" text-anchor="end" fill="{C_MUTED}">{yv}%</text>')
    for xv in (0, 20, 40, 60, 80, 100):
        xx, _ = map_a(xv, 0)
        parts.append(f'<line x1="{xx:.1f}" y1="{gy0}" x2="{xx:.1f}" y2="{gy0 + gh}" stroke="{C_GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{gy0 + gh + 18:.1f}" font-size="10.5" text-anchor="middle" fill="{C_MUTED}">{xv}</text>')
    parts.append(f'<text x="{gx0 + gw / 2:.1f}" y="{gy0 + gh + 36:.1f}" font-size="11.5" text-anchor="middle" fill="{C_MUTED}">Epoch (390 steps / epoch)</text>')

    # Multi-seed bands for adamw, ds_boost, e_L
    for series, col in (
        (_mean_curve(adamw_runs, "val_top1"), C_ADAMW),
        (_mean_curve(ds_boost_runs, "val_top1"), C_DS),
        (_mean_curve(el_runs, "val_top1"), C_EL),
    ):
        top_p = [map_a(ep, hi) for ep, _, _, hi in series]
        bot_p = [map_a(ep, lo) for ep, _, lo, _ in series]
        mid_p = [map_a(ep, m) for ep, m, _, _ in series]
        parts.append(f'<polygon points="{_band_polygon(top_p, bot_p)}" fill="{col}" fill-opacity="0.14"/>')
        parts.append(f'<polyline points="{_polyline(mid_p)}" fill="none" stroke="{col}" stroke-width="2.4"/>')

    # Single-seed curves: adamw_reg (ep 50), ds_boost_reg (ep 100), frozen_lh
    for run, col, dash, sw in (
        (adamw_reg_50, C_ADAMW_REG, "6,3", 2.6),
        (ds_boost_reg_100, C_DS_REG, "6,3", 2.3),
        (frz_runs[0], C_FRZ, "4,4", 1.8),
    ):
        pts = [map_a(float(c["epoch"]), float(c["val_top1"])) for c in run["curve"]]
        parts.append(f'<polyline points="{_polyline(pts)}" fill="none" stroke="{col}" stroke-width="{sw}" stroke-dasharray="{dash}"/>')
        lx, ly = pts[-1]
        parts.append(f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="3.8" fill="{col}"/>')

    # End labels Panel A
    ad_m = sum(r["final_val_top1"] for r in adamw_runs) / len(adamw_runs)
    ds_m = sum(r["final_val_top1"] for r in ds_boost_runs) / len(ds_boost_runs)
    el_m = sum(r["final_val_top1"] for r in el_runs) / len(el_runs)
    for ep_x, val, col, lbl, anchor, dx, dy in (
        (50, adamw_reg_50["final_val_top1"], C_ADAMW_REG, "AdamW+Reg (ep50): 64.42%", "start", 6, -4),
        (100, ad_m, C_ADAMW, f"AdamW: {ad_m:.2f}%", "end", -6, -6),
        (100, ds_boost_reg_100["final_val_top1"], C_DS_REG, f"ds_boost+Reg: {ds_boost_reg_100['final_val_top1']:.2f}%", "end", -6, -6),
        (100, ds_m, C_DS, f"ds_boost: {ds_m:.2f}%", "end", -6, 13),
        (100, el_m, C_EL, f"eL (0 BP): {el_m:.2f}%", "end", -6, -6),
        (100, frz_runs[0]["final_val_top1"], C_FRZ, f"Frozen: {frz_runs[0]['final_val_top1']:.2f}%", "end", -6, -6),
    ):
        ex, ey = map_a(ep_x, val)
        parts.append(f'<text x="{ex + dx:.1f}" y="{ey + dy:.1f}" font-size="10.5" font-weight="700" text-anchor="{anchor}" fill="{col}">{_esc(lbl)}</text>')

    # ---------------- PANEL B: Equal-Wall-Clock Curve (0 -> 1,560 s) ----------------
    bx, by, bw, bh = 650, 78, 594, 360
    panel_box(bx, by, bw, bh, "(B) Equal-Wall-Clock Test Top-1% (0 → 1,550 s)", "AdamW+Reg hits 64.4% in 752 s — beating 170-ep ds_boost+Reg (55.9% in 1,533 s) in HALF the time")
    bgx0, bgy0, bgw, bgh = bx + 56, by + 64, bw - 80, bh - 110
    max_t = 1560.0

    def map_b(sec: float, acc: float) -> tuple[float, float]:
        return bgx0 + (sec / max_t) * bgw, bgy0 + bgh - (acc / 72.0) * bgh

    for yv in (0, 10, 20, 30, 40, 50, 60, 70):
        _, yy = map_b(0, yv)
        parts.append(f'<line x1="{bgx0}" y1="{yy:.1f}" x2="{bgx0 + bgw}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{bgx0 - 8}" y="{yy + 4:.1f}" font-size="10.5" text-anchor="end" fill="{C_MUTED}">{yv}%</text>')
    for xv in (0, 300, 600, 900, 1200, 1500):
        xx, _ = map_b(xv, 0)
        parts.append(f'<line x1="{xx:.1f}" y1="{bgy0}" x2="{xx:.1f}" y2="{bgy0 + bgh}" stroke="{C_GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{bgy0 + bgh + 18:.1f}" font-size="10.5" text-anchor="middle" fill="{C_MUTED}">{xv}s</text>')
    parts.append(f'<text x="{bgx0 + bgw / 2:.1f}" y="{bgy0 + bgh + 36:.1f}" font-size="11.5" text-anchor="middle" fill="{C_MUTED}">Pure Training Wall-Clock Time (seconds)</text>')

    for run, col, dash, width in (
        (adamw_reg_50, C_ADAMW_REG, "6,3", 2.7),
        (adamw_runs[0], C_ADAMW, "", 2.4),
        (ds_boost_runs[0], C_DS, "", 2.4),
        (ds_boost_reg_170, C_DS_REG, "6,3", 2.4),
        (el_runs[0], C_EL, "", 2.2),
    ):
        pts = [map_b(float(c["train_sec"]), float(c["val_top1"])) for c in run["curve"]]
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<polyline points="{_polyline(pts)}" fill="none" stroke="{col}" stroke-width="{width}"{da}/>')
        lx, ly = pts[-1]
        parts.append(f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="3.8" fill="{col}"/>')

    leg_b = [
        (C_ADAMW_REG, "6,3", "AdamW+Reg 50ep (752s → 64.42%)"),
        (C_ADAMW, "", "AdamW 100ep (1,470s → 60.98%)"),
        (C_DS_REG, "6,3", "ds_boost+Reg 170ep (1,533s → 55.91%)"),
        (C_DS, "", "ds_boost 100ep (855s → 54.47%, 1.72×)"),
        (C_EL, "", "eL 100ep (763s → 38.31%, 1.93×)"),
    ]
    for i, (col, dash, lbl) in enumerate(leg_b):
        ly = bgy0 + bgh - 82 + i * 17
        lx = bgx0 + bgw - 258
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 20}" y2="{ly - 4}" stroke="{col}" stroke-width="2.4"{da}/>')
        parts.append(f'<text x="{lx + 26}" y="{ly}" font-size="10.4" fill="{C_TEXT}">{_esc(lbl)}</text>')

    # ---------------- PANEL C: Anti-Overfitting Diagnostic (Generalization Gap vs Epoch) ----------------
    cx, cy, cw, ch = 36, 456, 594, 376
    panel_box(cx, cy, cw, ch, "(C) Overfitting Diagnosis: Generalization Gap (Val CE − Train CE)", "Mixup+CutMix+LS slashes gap 4× (+0.87 → +0.22 for ds_boost; +1.63 → +0.40 for AdamW)")
    cgx0, cgy0, cgw, cgh = cx + 56, cy + 64, cw - 80, ch - 114

    def map_c(ep: float, gap: float) -> tuple[float, float]:
        return cgx0 + (ep / 100.0) * cgw, cgy0 + cgh - (gap / 1.8) * cgh

    for yv in (0.0, 0.3, 0.6, 0.9, 1.2, 1.5, 1.8):
        _, yy = map_c(0, yv)
        parts.append(f'<line x1="{cgx0}" y1="{yy:.1f}" x2="{cgx0 + cgw}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{cgx0 - 8}" y="{yy + 4:.1f}" font-size="10.5" text-anchor="end" fill="{C_MUTED}">+{yv:.1f}</text>')
    for xv in (0, 20, 40, 60, 80, 100):
        xx, _ = map_c(xv, 0)
        parts.append(f'<line x1="{xx:.1f}" y1="{cgy0}" x2="{xx:.1f}" y2="{cgy0 + cgh}" stroke="{C_GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{cgy0 + cgh + 18:.1f}" font-size="10.5" text-anchor="middle" fill="{C_MUTED}">{xv}</text>')
    parts.append(f'<text x="{cgx0 + cgw / 2:.1f}" y="{cgy0 + cgh + 36:.1f}" font-size="11.5" text-anchor="middle" fill="{C_MUTED}">Epoch</text>')

    for run, col, dash, lbl, dy in (
        (adamw_runs[0], C_ADAMW, "", "AdamW (+1.63)", -6),
        (ds_boost_runs[0], C_DS, "", "ds_boost (+0.87)", -6),
        (el_runs[0], C_EL, "", "eL (+0.54)", -6),
        (adamw_reg_50, C_ADAMW_REG, "6,3", "AdamW+Reg ep50 (+0.40)", -6),
        (ds_boost_reg_100, C_DS_REG, "6,3", "ds_boost+Reg (+0.22)", 13),
    ):
        pts = [map_c(float(c["epoch"]), float(c["gen_gap"])) for c in run["curve"]]
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<polyline points="{_polyline(pts)}" fill="none" stroke="{col}" stroke-width="2.4"{da}/>')
        lx, ly = pts[-1]
        parts.append(f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="3.5" fill="{col}"/>')
        anchor = "start" if run is adamw_reg_50 else "end"
        dx = 6 if run is adamw_reg_50 else -6
        parts.append(f'<text x="{lx + dx:.1f}" y="{ly + dy:.1f}" font-size="10.4" font-weight="700" text-anchor="{anchor}" fill="{col}">{_esc(lbl)}</text>')

    # ---------------- PANEL D: Final Summary Bar Chart ----------------
    dx, dy, dw, dh = 650, 456, 594, 376
    panel_box(dx, dy, dw, dh, "(D) Complete Progression Summary (CIFAR-100 Official 10K Test)", "Zero inter-layer BP jumps +38.6%p above frozen (17.3% → 55.9%), still loses clearly to backprop")
    dgx0, dgy0, dgw, dgh = dx + 160, dy + 72, dw - 210, dh - 108

    bars = [
        ("Frozen trunk (100ep)", 17.29, C_FRZ, "297s · 0 BP"),
        ("eL 0th-order (100ep)", el_m, C_EL, "763s · 0 BP · 1.93×"),
        ("ds_boost (100ep)", ds_m, C_DS, "856s · 0 inter-BP · 1.72×"),
        ("ds_boost+Reg (100ep)", ds_boost_reg_100["final_val_top1"], C_DS_REG, "987s · gap +0.22"),
        ("ds_boost+Reg (170ep)", ds_boost_reg_170["final_val_top1"], C_DS_REG, "1,533s · best 56.11%"),
        ("AdamW (100ep)", ad_m, C_ADAMW, "1,470s · full BP"),
        ("AdamW+Reg (ep 50!)", adamw_reg_50["final_val_top1"], C_ADAMW_REG, "752s · full BP · WINNER"),
    ]
    row_h = dgh / len(bars)
    for i, (name, val, col, meta) in enumerate(bars):
        by_r = dgy0 + i * row_h + 6
        bh_r = row_h - 14
        bw_r = (val / 70.0) * dgw
        parts.append(f'<text x="{dgx0 - 10}" y="{by_r + bh_r * 0.72:.1f}" font-size="11" font-weight="600" text-anchor="end" fill="{C_TEXT}">{_esc(name)}</text>')
        parts.append(f'<rect x="{dgx0}" y="{by_r:.1f}" width="{bw_r:.1f}" height="{bh_r:.1f}" rx="4" fill="{col}" fill-opacity="0.88"/>')
        parts.append(f'<text x="{dgx0 + bw_r + 6:.1f}" y="{by_r + bh_r * 0.72:.1f}" font-size="10.5" font-weight="700" fill="{col}">{val:.2f}%</text>')
        parts.append(f'<text x="{dgx0 + bw_r + 50:.1f}" y="{by_r + bh_r * 0.72:.1f}" font-size="9.8" fill="{C_MUTED}">{_esc(meta)}</text>')

    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    data = json.loads((RESULTS_DIR / "cifar100_vit.json").read_text(encoding="utf-8"))
    ds_data = json.loads((RESULTS_DIR / "cifar100_ds.json").read_text(encoding="utf-8"))
    out = RESULTS_DIR / "cifar100_vit.svg"
    out.write_text(build_svg(data, ds_data), encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
