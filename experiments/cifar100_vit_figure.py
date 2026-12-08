"""Generate publication-grade 2x2 SVG figure for the long-horizon CIFAR-100 ViT-Tiny study.

Reads results/cifar100_vit.json and results/cifar100_vit_cal.json and writes results/cifar100_vit.svg.
"""

from __future__ import annotations

import json
import math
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
    """Return list of (epoch, mean, lo, hi) across seeds."""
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


def build_svg(data: dict[str, Any], cal: dict[str, Any]) -> str:
    runs = data["runs"]
    adamw_runs = [r for r in runs if r["optimizer"] == "adamw"]
    el_runs = [r for r in runs if r["optimizer"] == "el_metal"]
    frz_runs = [r for r in runs if r["optimizer"] == "frozen_lh"]
    eq_run = data.get("matched_wallclock")

    W, H = 1280, 860
    C_BG = "#fafaf9"
    C_CARD = "#ffffff"
    C_BORDER = "#e5e5e5"
    C_GRID = "#ececec"
    C_TEXT = "#18181b"
    C_MUTED = "#52525b"
    C_ADAMW = "#2563eb"
    C_EL = "#059669"
    C_EL_EQ = "#d97706"
    C_FRZ = "#71717a"

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        f'style="background:{C_BG};font-family:-apple-system,BlinkMacSystemFont,\'Segoe UI\',Roboto,sans-serif">',
        # Title banner
        f'<text x="36" y="38" font-size="21" font-weight="700" fill="{C_TEXT}">'
        "CIFAR-100 ViT-Tiny (4.78M) Long-Horizon Supervised Study: AdamW vs Rust+Metal eL (0 Backprop)</text>",
        f'<text x="36" y="60" font-size="12.5" fill="{C_MUTED}">'
        "Official 50,000 train / 10,000 test (C=100) · Paired seeds (101, 202) · 100 epochs (39,000 steps) + Equal-Wall-Clock 193-ep eL · Apple M5 Pro bf16</text>",
    ]

    # Helper to draw a panel frame
    def panel_box(px: float, py: float, pw: float, ph: float, title: str, subtitle: str) -> None:
        parts.append(
            f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" fill="{C_CARD}" stroke="{C_BORDER}" stroke-width="1"/>'
        )
        parts.append(f'<text x="{px + 18}" y="{py + 26}" font-size="14" font-weight="700" fill="{C_TEXT}">{_esc(title)}</text>')
        parts.append(f'<text x="{px + 18}" y="{py + 44}" font-size="11.5" fill="{C_MUTED}">{_esc(subtitle)}</text>')

    # ---------------- PANEL A: Test Top-1% vs Epochs ----------------
    ax, ay, aw, ah = 36, 78, 594, 360
    panel_box(ax, ay, aw, ah, "(A) Equal-Epoch Test Top-1% (1 → 100 Epochs)", "Solid: 2-seed mean · Band: min–max · eL +20.6%p over frozen, -23.0%p vs AdamW")
    gx0, gy0, gw, gh = ax + 56, ay + 64, aw - 80, ah - 110

    def map_a(ep: float, acc: float) -> tuple[float, float]:
        return gx0 + (ep / 100.0) * gw, gy0 + gh - (acc / 70.0) * gh

    for yv in (0, 10, 20, 30, 40, 50, 60, 70):
        _, yy = map_a(0, yv)
        parts.append(f'<line x1="{gx0}" y1="{yy:.1f}" x2="{gx0 + gw}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{gx0 - 8}" y="{yy + 4:.1f}" font-size="10.5" text-anchor="end" fill="{C_MUTED}">{yv}%</text>')
    for xv in (0, 20, 40, 60, 80, 100):
        xx, _ = map_a(xv, 0)
        parts.append(f'<line x1="{xx:.1f}" y1="{gy0}" x2="{xx:.1f}" y2="{gy0 + gh}" stroke="{C_GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{gy0 + gh + 18:.1f}" font-size="10.5" text-anchor="middle" fill="{C_MUTED}">{xv}</text>')
    parts.append(f'<text x="{gx0 + gw / 2:.1f}" y="{gy0 + gh + 36:.1f}" font-size="11.5" text-anchor="middle" fill="{C_MUTED}">Epoch (390 steps / epoch)</text>')

    for series, col, dash in (
        (_mean_curve(adamw_runs, "val_top1"), C_ADAMW, ""),
        (_mean_curve(el_runs, "val_top1"), C_EL, ""),
        (_mean_curve(frz_runs, "val_top1"), C_FRZ, "5,4"),
    ):
        top_p = [map_a(ep, hi) for ep, _, _, hi in series]
        bot_p = [map_a(ep, lo) for ep, _, lo, _ in series]
        mid_p = [map_a(ep, m) for ep, m, _, _ in series]
        if len(runs) > 1 and not dash:
            parts.append(f'<polygon points="{_band_polygon(top_p, bot_p)}" fill="{col}" fill-opacity="0.14"/>')
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<polyline points="{_polyline(mid_p)}" fill="none" stroke="{col}" stroke-width="2.5"{dash_attr}/>')

    # End labels Panel A
    ad_final = sum(r["final_val_top1"] for r in adamw_runs) / len(adamw_runs)
    el_final = sum(r["final_val_top1"] for r in el_runs) / len(el_runs)
    frz_final = frz_runs[0]["final_val_top1"]
    for val, col, lbl, dy in (
        (ad_final, C_ADAMW, f"AdamW: {ad_final:.2f}%", -6),
        (el_final, C_EL, f"eL (0 BP): {el_final:.2f}%", -6),
        (frz_final, C_FRZ, f"Frozen trunk: {frz_final:.2f}%", -6),
    ):
        ex, ey = map_a(100, val)
        parts.append(f'<circle cx="{ex:.1f}" cy="{ey:.1f}" r="3.5" fill="{col}"/>')
        parts.append(f'<text x="{ex - 6:.1f}" y="{ey + dy:.1f}" font-size="11" font-weight="700" text-anchor="end" fill="{col}">{lbl}</text>')

    # ---------------- PANEL B: Equal-Wall-Clock Curve ----------------
    bx, by, bw, bh = 650, 78, 594, 360
    panel_box(bx, by, bw, bh, "(B) Equal-Wall-Clock Test Top-1% (0 → 1,470 s)", "eL is 1.93× faster/epoch, but 193 epochs in 1,464 s still plateaus at 36.8% (transport ceiling)")
    bgx0, bgy0, bgw, bgh = bx + 56, by + 64, bw - 80, bh - 110
    max_t = 1500.0

    def map_b(sec: float, acc: float) -> tuple[float, float]:
        return bgx0 + (sec / max_t) * bgw, bgy0 + bgh - (acc / 70.0) * bgh

    for yv in (0, 10, 20, 30, 40, 50, 60, 70):
        _, yy = map_b(0, yv)
        parts.append(f'<line x1="{bgx0}" y1="{yy:.1f}" x2="{bgx0 + bgw}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{bgx0 - 8}" y="{yy + 4:.1f}" font-size="10.5" text-anchor="end" fill="{C_MUTED}">{yv}%</text>')
    for xv in (0, 300, 600, 900, 1200, 1500):
        xx, _ = map_b(xv, 0)
        parts.append(f'<line x1="{xx:.1f}" y1="{bgy0}" x2="{xx:.1f}" y2="{bgy0 + bgh}" stroke="{C_GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{bgy0 + bgh + 18:.1f}" font-size="10.5" text-anchor="middle" fill="{C_MUTED}">{xv}s</text>')
    parts.append(f'<text x="{bgx0 + bgw / 2:.1f}" y="{bgy0 + bgh + 36:.1f}" font-size="11.5" text-anchor="middle" fill="{C_MUTED}">Pure Training Wall-Clock Time (seconds)</text>')

    ad0 = adamw_runs[0]
    el0 = el_runs[0]
    frz0 = frz_runs[0]
    for run, col, dash, width in (
        (ad0, C_ADAMW, "", 2.5),
        (el0, C_EL, "", 2.5),
        (eq_run, C_EL_EQ, "6,3", 2.2),
        (frz0, C_FRZ, "4,4", 2.0),
    ):
        if run is None:
            continue
        pts = [map_b(float(c["train_sec"]), float(c["val_top1"])) for c in run["curve"]]
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<polyline points="{_polyline(pts)}" fill="none" stroke="{col}" stroke-width="{width}"{dash_attr}/>')
        lx, ly = pts[-1]
        parts.append(f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="3.5" fill="{col}"/>')

    # Legend Panel B
    leg_b = [
        (C_ADAMW, "", f"AdamW 100ep ({ad0['train_wall_sec']:.0f}s → {ad0['final_val_top1']:.2f}%)"),
        (C_EL, "", f"eL 100ep ({el0['train_wall_sec']:.0f}s → {el0['final_val_top1']:.2f}%, 1.93× faster)"),
        (C_EL_EQ, "6,3", f"eL 193ep eq-time ({eq_run['train_wall_sec']:.0f}s → {eq_run['final_val_top1']:.2f}%)" if eq_run else ""),
        (C_FRZ, "4,4", f"Frozen trunk 100ep ({frz0['train_wall_sec']:.0f}s → {frz0['final_val_top1']:.2f}%)"),
    ]
    for i, (col, dash, lbl) in enumerate(leg_b):
        if not lbl:
            continue
        ly = bgy0 + 16 + i * 18
        lx = bgx0 + bgw - 285
        da = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 22}" y2="{ly - 4}" stroke="{col}" stroke-width="2.5"{da}/>')
        parts.append(f'<text x="{lx + 28}" y="{ly}" font-size="10.8" fill="{C_TEXT}">{_esc(lbl)}</text>')

    # ---------------- PANEL C: Train vs Test Top-1% (Underfitting Diagnosis) ----------------
    cx, cy, cw, ch = 36, 456, 594, 376
    panel_box(cx, cy, cw, ch, "(C) Optimization Ceiling Diagnosis: Train vs Test Top-1%", "Dashed: Train Top-1% · Solid: Test Top-1% · eL plateaus at ~48% train (underfitting, NOT overfitting)")
    cgx0, cgy0, cgw, cgh = cx + 56, cy + 64, cw - 80, ch - 114

    def map_c(ep: float, acc: float) -> tuple[float, float]:
        return cgx0 + (ep / 100.0) * cgw, cgy0 + cgh - (acc / 105.0) * cgh

    for yv in (0, 20, 40, 60, 80, 100):
        _, yy = map_c(0, yv)
        parts.append(f'<line x1="{cgx0}" y1="{yy:.1f}" x2="{cgx0 + cgw}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{cgx0 - 8}" y="{yy + 4:.1f}" font-size="10.5" text-anchor="end" fill="{C_MUTED}">{yv}%</text>')
    for xv in (0, 20, 40, 60, 80, 100):
        xx, _ = map_c(xv, 0)
        parts.append(f'<line x1="{xx:.1f}" y1="{cgy0}" x2="{xx:.1f}" y2="{cgy0 + cgh}" stroke="{C_GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{cgy0 + cgh + 18:.1f}" font-size="10.5" text-anchor="middle" fill="{C_MUTED}">{xv}</text>')
    parts.append(f'<text x="{cgx0 + cgw / 2:.1f}" y="{cgy0 + cgh + 36:.1f}" font-size="11.5" text-anchor="middle" fill="{C_MUTED}">Epoch</text>')

    for r_list, col, name in ((adamw_runs, C_ADAMW, "AdamW"), (el_runs, C_EL, "eL")):
        tr_c = _mean_curve(r_list, "train_top1")
        te_c = _mean_curve(r_list, "val_top1")
        tr_pts = [map_c(ep, m) for ep, m, _, _ in tr_c]
        te_pts = [map_c(ep, m) for ep, m, _, _ in te_c]
        parts.append(f'<polyline points="{_polyline(tr_pts)}" fill="none" stroke="{col}" stroke-width="2.0" stroke-dasharray="5,4"/>')
        parts.append(f'<polyline points="{_polyline(te_pts)}" fill="none" stroke="{col}" stroke-width="2.6"/>')
        tx, ty = tr_pts[-1]
        vx, vy = te_pts[-1]
        parts.append(f'<text x="{tx - 4:.1f}" y="{ty - 6:.1f}" font-size="10.5" font-weight="600" text-anchor="end" fill="{col}">{name} train {tr_c[-1][1]:.1f}%</text>')
        parts.append(f'<text x="{vx - 4:.1f}" y="{vy + 14:.1f}" font-size="10.5" font-weight="700" text-anchor="end" fill="{col}">{name} test {te_c[-1][1]:.1f}%</text>')

    # ---------------- PANEL D: Leak-Free 10-Epoch Calibration + Speedup Summary ----------------
    dx, dy, dw, dh = 650, 456, 594, 376
    panel_box(dx, dy, dw, dh, "(D) Leak-Free 10-Epoch Calibration U-Curves (45K/5K Split)", "Log-scale LR · Interior optima: AdamW lr=1e-3 (38.94%) · eL lr=5e-3 (29.64%, 1.93× faster)")
    dgx0, dgy0, dgw, dgh = dx + 56, dy + 64, dw - 80, dh - 114

    log_min, log_max = math.log10(2e-4), math.log10(3e-2)

    def map_d(lr: float, acc: float) -> tuple[float, float]:
        t = (math.log10(lr) - log_min) / (log_max - log_min)
        return dgx0 + t * dgw, dgy0 + dgh - (acc / 45.0) * dgh

    for yv in (0, 10, 20, 30, 40):
        _, yy = map_d(1e-3, yv)
        parts.append(f'<line x1="{dgx0}" y1="{yy:.1f}" x2="{dgx0 + dgw}" y2="{yy:.1f}" stroke="{C_GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{dgx0 - 8}" y="{yy + 4:.1f}" font-size="10.5" text-anchor="end" fill="{C_MUTED}">{yv}%</text>')
    for lrv, lrl in ((3e-4, "3e-4"), (1e-3, "1e-3"), (3e-3, "3e-3"), (1e-2, "1e-2"), (2e-2, "2e-2")):
        xx, _ = map_d(lrv, 0)
        parts.append(f'<line x1="{xx:.1f}" y1="{dgy0}" x2="{xx:.1f}" y2="{dgy0 + dgh}" stroke="{C_GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{xx:.1f}" y="{dgy0 + dgh + 18:.1f}" font-size="10.5" text-anchor="middle" fill="{C_MUTED}">{lrl}</text>')
    parts.append(f'<text x="{dgx0 + dgw / 2:.1f}" y="{dgy0 + dgh + 36:.1f}" font-size="11.5" text-anchor="middle" fill="{C_MUTED}">Learning Rate (log10 scale)</text>')

    cal_recs = cal["records"]
    for m_name, col in (("adamw", C_ADAMW), ("el_metal", C_EL)):
        pts_m = [r for r in cal_recs if r["method"] == m_name and math.isfinite(float(r["cal_val_ce"]))]
        pts_m.sort(key=lambda r: float(r["lr"]))
        xy = [map_d(float(r["lr"]), float(r["cal_val_top1"])) for r in pts_m]
        parts.append(f'<polyline points="{_polyline(xy)}" fill="none" stroke="{col}" stroke-width="2.5"/>')
        sel_lr = float(cal["selected"][m_name]["lr"])
        for r, (px, py) in zip(pts_m, xy, strict=True):
            is_best = abs(float(r["lr"]) - sel_lr) < 1e-12
            parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{"5.5" if is_best else "3.8"}" fill="{col}" stroke="#fff" stroke-width="1.5"/>')
            if is_best:
                parts.append(
                    f'<text x="{px:.1f}" y="{py - 10:.1f}" font-size="10.5" font-weight="700" text-anchor="middle" fill="{col}">'
                    f'★ {r["lr"]:g} ({r["cal_val_top1"]:.1f}%)</text>'
                )
        # Mark NaN point(s) cleanly with red cross
        for r in [r for r in cal_recs if r["method"] == m_name and not math.isfinite(float(r["cal_val_ce"]))]:
            nx, ny = map_d(float(r["lr"]), 1.5)
            parts.append(f'<text x="{nx:.1f}" y="{ny:.1f}" font-size="12" font-weight="700" text-anchor="middle" fill="#dc2626">✕ NaN</text>')

    # Throughput summary pill inside Panel D
    ad_ms = sum(r["ms_per_step"] for r in adamw_runs) / len(adamw_runs)
    el_ms = sum(r["ms_per_step"] for r in el_runs) / len(el_runs)
    sp = ad_ms / el_ms
    parts.append(
        f'<rect x="{dgx0 + dgw - 220}" y="{dgy0 + 8}" width="212" height="62" rx="7" fill="#f4f4f5" stroke="{C_BORDER}"/>'
        f'<text x="{dgx0 + dgw - 208}" y="{dgy0 + 27}" font-size="11" font-weight="700" fill="{C_TEXT}">100-Epoch Throughput</text>'
        f'<text x="{dgx0 + dgw - 208}" y="{dgy0 + 44}" font-size="10.8" fill="{C_ADAMW}">AdamW: {ad_ms:.2f} ms/step (1,470s)</text>'
        f'<text x="{dgx0 + dgw - 208}" y="{dgy0 + 60}" font-size="10.8" font-weight="700" fill="{C_EL}">eL: {el_ms:.2f} ms/step (763s · {sp:.2f}×)</text>'
    )

    parts.append("</svg>")
    return "\n".join(parts)


def main() -> None:
    data = json.loads((RESULTS_DIR / "cifar100_vit.json").read_text(encoding="utf-8"))
    cal = json.loads((RESULTS_DIR / "cifar100_vit_cal.json").read_text(encoding="utf-8"))
    out = RESULTS_DIR / "cifar100_vit.svg"
    out.write_text(build_svg(data, cal), encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
