"""Aggregate and analyze the 1M -> 1.007B Language & Vision ES vs Backprop holdout sweep,
combining the 6-arm PyTorch MPS baseline (168 runs) and the strictly paired Rust+Metal `align_el_es` arm (28 runs).
"""

from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
SCALES_ORDER = ("1M", "10M", "100M", "300M", "1B")
METHODS_ORDER = ("frozen_lh", "mezo_es", "ray_es", "dfa_es", "align_es", "align_el_es", "adamw")
DOMAINS_ORDER = ("language", "vision")


def _mean_std(vals: list[float]) -> tuple[float, float]:
    m = statistics.fmean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return m, s


def build_summary(
    json_path: Path = RESULTS_DIR / "scale1b.json",
    el_path: Path = RESULTS_DIR / "scale1b_el.json",
) -> dict[str, Any]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = list(data["records"])
    if el_path.exists():
        el_data = json.loads(el_path.read_text(encoding="utf-8"))
        records.extend(el_data["records"])

    by_cell: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    by_seed_cell: dict[tuple[str, str, int], dict[str, dict[str, Any]]] = defaultdict(dict)
    for r in records:
        by_cell[(r["domain"], r["scale"], r["method"])].append(r)
        by_seed_cell[(r["domain"], r["scale"], r["seed"])][r["method"]] = r

    table: dict[str, dict[str, dict[str, Any]]] = {}
    paired: dict[str, dict[str, dict[str, Any]]] = {}

    for domain in DOMAINS_ORDER:
        table[domain] = {}
        paired[domain] = {}
        for scale in SCALES_ORDER:
            table[domain][scale] = {}
            for method in METHODS_ORDER:
                rs = by_cell[(domain, scale, method)]
                if not rs:
                    continue
                ce_m, ce_s = _mean_std([r["val_ce"] for r in rs])
                acc_m, acc_s = _mean_std([r["val_acc"] * 100.0 for r in rs])
                tr_m, _ = _mean_std([r["train_ce"] for r in rs])
                gap_m, gap_s = _mean_std([r["gen_gap"] for r in rs])
                sec_m, _ = _mean_std([r["wall_sec"] for r in rs])
                ms_m, _ = _mean_std([r["ms_per_step"] for r in rs])
                alloc_m, _ = _mean_std([r["peak_alloc_gb"] for r in rs])
                drv_m, _ = _mean_std([r["peak_driver_gb"] for r in rs])
                fwd_m, _ = _mean_std([r["forward_equivs"] for r in rs])
                ppl_vals = [r["val_ppl"] for r in rs if r["val_ppl"] is not None]
                ppl_m = statistics.fmean(ppl_vals) if ppl_vals else None
                tr_acc_vals = [r["tr_accept_rate"] for r in rs if r["tr_accept_rate"] is not None]
                tr_accept_m = statistics.fmean(tr_acc_vals) if tr_acc_vals else None
                table[domain][scale][method] = {
                    "n_seeds": len(rs),
                    "params": rs[0]["params"],
                    "val_ce_mean": round(ce_m, 4),
                    "val_ce_std": round(ce_s, 4),
                    "val_ppl_mean": round(ppl_m, 2) if ppl_m is not None else None,
                    "val_acc_mean": round(acc_m, 2),
                    "val_acc_std": round(acc_s, 2),
                    "train_ce_mean": round(tr_m, 4),
                    "gen_gap_mean": round(gap_m, 4),
                    "gen_gap_std": round(gap_s, 4),
                    "wall_sec_mean": round(sec_m, 2),
                    "ms_per_step_mean": round(ms_m, 2),
                    "peak_alloc_gb": round(alloc_m, 3),
                    "peak_driver_gb": round(drv_m, 3),
                    "forward_equivs_mean": round(fwd_m, 1),
                    "tr_accept_rate": round(tr_accept_m, 4) if tr_accept_m is not None else None,
                    "hparams": rs[0]["hparams"],
                }

            seeds = sorted(seed for (d, s, seed) in by_seed_cell if d == domain and s == scale)
            comparisons: dict[str, Any] = {}
            pairs = [
                ("el_vs_adamw", "align_el_es", "adamw"),
                ("el_vs_frozen", "align_el_es", "frozen_lh"),
                ("el_vs_align", "align_el_es", "align_es"),
                ("el_vs_ray", "align_el_es", "ray_es"),
                ("el_vs_mezo", "align_el_es", "mezo_es"),
                ("align_vs_adamw", "align_es", "adamw"),
                ("dfa_vs_adamw", "dfa_es", "adamw"),
            ]
            for label, a_m, b_m in pairs:
                d_ce, d_acc, speedups, wins_ce, wins_acc = [], [], [], 0, 0
                for seed in seeds:
                    cell = by_seed_cell[(domain, scale, seed)]
                    if a_m in cell and b_m in cell:
                        dce = cell[a_m]["val_ce"] - cell[b_m]["val_ce"]
                        dacc = (cell[a_m]["val_acc"] - cell[b_m]["val_acc"]) * 100.0
                        d_ce.append(dce)
                        d_acc.append(dacc)
                        speedups.append(cell[b_m]["wall_sec"] / max(1e-6, cell[a_m]["wall_sec"]))
                        if dce < 0.0:
                            wins_ce += 1
                        if dacc > 0.0:
                            wins_acc += 1
                if d_ce:
                    comparisons[label] = {
                        "n": len(d_ce),
                        "delta_ce_mean": round(statistics.fmean(d_ce), 4),
                        "delta_acc_mean": round(statistics.fmean(d_acc), 2),
                        "ce_wins": f"{wins_ce}/{len(d_ce)}",
                        "acc_wins": f"{wins_acc}/{len(d_ce)}",
                        "speedup_ratio": round(statistics.fmean(speedups), 2),
                    }
            paired[domain][scale] = comparisons

    return {
        "total_runs": len(records),
        "table": table,
        "paired": paired,
    }


def print_report(summary: dict[str, Any]) -> None:
    print(f"=== 1M -> 1.007B Scaling Summary ({summary['total_runs']} paired holdout runs across 7 arms) ===")
    for domain in DOMAINS_ORDER:
        print(f"\n==================== {domain.upper()} ====================")
        for scale in SCALES_ORDER:
            cell = summary["table"][domain].get(scale, {})
            if not cell:
                continue
            params = next(iter(cell.values()))["params"]
            print(f"\n[{domain} | {scale} | {params/1e6:.2f}M params]")
            print(
                f"{'method':12s} {'n':>2s} {'val_ce':>14s} {'val_acc%':>12s} {'gen_gap':>9s} "
                f"{'sec':>7s} {'allocGB':>8s} {'drvGB':>7s} {'fwds':>7s}"
            )
            for method in METHODS_ORDER:
                if method not in cell:
                    continue
                c = cell[method]
                print(
                    f"{method:12s} {c['n_seeds']:2d} "
                    f"{c['val_ce_mean']:6.4f}±{c['val_ce_std']:<6.4f} "
                    f"{c['val_acc_mean']:5.2f}±{c['val_acc_std']:<5.2f} "
                    f"{c['gen_gap_mean']:+9.4f} "
                    f"{c['wall_sec_mean']:7.1f} {c['peak_alloc_gb']:8.2f} {c['peak_driver_gb']:7.2f} "
                    f"{c['forward_equivs_mean']:7.1f}"
                )
            p = summary["paired"][domain][scale]
            for k in ("el_vs_adamw", "el_vs_frozen", "el_vs_ray", "el_vs_mezo"):
                if k in p:
                    v = p[k]
                    print(
                        f"   paired {k:14s}: dCE={v['delta_ce_mean']:+.4f} (wins {v['ce_wins']}), "
                        f"dAcc={v['delta_acc_mean']:+.2f}pp (wins {v['acc_wins']}), speedup={v['speedup_ratio']:.2f}x"
                    )


def main() -> None:
    summary = build_summary()
    out_path = RESULTS_DIR / "scale1b_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print_report(summary)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
