"""Render a GitHub-compatible SVG summarizing the forward-only ES push vs. AdamW."""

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
    t = max(0.0, min((1.85 - ce) / 1.30, 1.0)) ** 0.85
    base = (244, 246, 247)
    stop = (0, 88, 100)
    return "#" + "".join(
        f"{round((1 - t) * b + t * s):02x}" for b, s in zip(base, stop, strict=True)
    )


def svg():
    summary = json.loads((ROOT / "es_push.json").read_text())
    cells = {(c["task"], c["model"]): c for c in summary["cells"]}
    overall = summary["overall"]
    pr = summary["primary_ce_contrasts"]

    ink = "#142f38"
    muted = "#465f67"
    arms = ("ray", "bb_es", "frozen_lh", "lhl_es", "adamw_64", "adamw_320")
    col_labels = ["ES (ray)", "BB-ES", "Frozen+LH", "LHL-ES", "AdamW-64", "AdamW-320"]

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1260" height="870" viewBox="0 0 1260 870" role="img" aria-labelledby="title desc">',
        '<title id="title">Forward-only ES push versus backpropagation across 10 architectures</title>',
        '<desc id="desc">Validation CE and accuracy on MNIST and Fashion-MNIST across 10 fresh paired seeds for ray ES, pure black-box BB-ES, frozen-trunk control, bi-level lookahead LHL-ES, and AdamW.</desc>',
        '<rect width="1260" height="870" fill="white"/>',
        '<g font-family="Arial, Helvetica, sans-serif">',
    ]

    def text(x, y, value, size=18, weight=400, fill=ink, anchor="start"):
        lines.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{escape(value)}</text>'
        )

    text(32, 46, "Forward-only ES push (≤ 960 forwards, zero backprop) vs. AdamW", 28, 700)
    text(
        33,
        76,
        "Mean validation CE (lower = darker teal) and accuracy (%) across 20 image cells (10 fresh paired seeds 10401–10410)",
        17,
        400,
        muted,
    )

    # Left panel: MNIST (6 cols), Right panel: Fashion-MNIST (6 cols)
    w_col = 82
    gap_col = 4
    left_x = [208 + j * (w_col + gap_col) for j in range(6)]
    right_x = [740 + j * (w_col + gap_col) for j in range(6)]
    text(sum(left_x) / 6 + w_col / 2, 120, "MNIST (10 seeds)", 19, 700, anchor="middle")
    text(sum(right_x) / 6 + w_col / 2, 120, "Fashion-MNIST (10 seeds)", 19, 700, anchor="middle")

    for xs in (left_x, right_x):
        for x, lbl in zip(xs, col_labels, strict=True):
            text(x + w_col / 2, 148, lbl, 12, 700 if lbl == "LHL-ES" else 600, ink if lbl == "LHL-ES" else muted, "middle")

    for i in range(11):
        y = 162 + 52 * i + (10 if i == 10 else 0)
        is_mean = i == 10
        label = "Mean (10 models)" if is_mean else LABELS.get(NAMES[i], NAMES[i])
        text(32, y + 30, label, 16, 700 if is_mean else 400)
        for task, xs in (("mnist", left_x), ("fashion", right_x)):
            for x, arm in zip(xs, arms, strict=True):
                m = overall[task][arm] if is_mean else cells[(task, NAMES[i])]["arms"][arm]
                ce, acc = m["ce"], m["accuracy_pct"]
                bg = color_ce(ce)
                fg = "white" if ce < 1.15 else "#102a32"
                sub_fg = "#d7ecee" if ce < 1.15 else "#465f67"
                stroke = ' stroke="#142f38" stroke-width="1.5"' if arm == "lhl_es" else ""
                lines.append(
                    f'<rect x="{x}" y="{y}" width="{w_col}" height="46" fill="{bg}"{stroke}/>'
                )
                text(x + w_col / 2, y + 21, f"{ce:.3f}", 14, 700 if (is_mean or arm == "lhl_es") else 600, fg, "middle")
                text(x + w_col / 2, y + 38, f"{acc:.1f}%", 11, 400, sub_fg, "middle")

    p_bb = pr["bb_es_minus_ray"]
    p_lhl_ray = pr["lhl_es_minus_ray"]
    p_lhl_fr = pr["lhl_es_minus_frozen_lh"]
    p_lhl_64 = pr["lhl_es_minus_adamw_64"]
    p_lhl_320 = pr["lhl_es_minus_adamw_320"]
    mk = overall["marked"]
    text(
        32,
        768,
        (
            f"Primary 20-image-cell CE contrasts (Holm p=0.0098 for all 5, 10/10 seeds):   "
            f"BB-ES − ray = {p_bb['mean']:+.4f}   ·   LHL-ES − ray = {p_lhl_ray['mean']:+.4f}   ·   "
            f"LHL-ES − Frozen+LH = {p_lhl_fr['mean']:+.4f}"
        ).replace("-", "−"),
        14,
        600,
        ink,
    )
    text(
        32,
        794,
        (
            f"LHL-ES vs. Backprop (20 image cells):   LHL-ES − AdamW-64 = {p_lhl_64['mean']:+.4f} "
            f"(95% CI [{p_lhl_64['ci95'][0]:+.4f}, {p_lhl_64['ci95'][1]:+.4f}], acc 70.6% vs 69.3%)   ·   "
            f"LHL-ES − AdamW-320 = {p_lhl_320['mean']:+.4f} (acc 70.6% vs 74.4%)"
        ).replace("-", "−"),
        14,
        600,
        ink,
    )
    text(
        32,
        820,
        f"Marked-symbol retrieval (4 models, 10 seeds):   ray {mk['ray']['ce']:.3f} ({mk['ray']['accuracy_pct']:.1f}%)  ·  "
        f"BB-ES {mk['bb_es']['ce']:.3f} ({mk['bb_es']['accuracy_pct']:.1f}%)  ·  "
        f"Frozen+LH {mk['frozen_lh']['ce']:.3f} ({mk['frozen_lh']['accuracy_pct']:.1f}%)  ·  "
        f"LHL-ES {mk['lhl_es']['ce']:.3f} ({mk['lhl_es']['accuracy_pct']:.1f}%)  ·  "
        f"AdamW-64 {mk['adamw_64']['ce']:.3f} ({mk['adamw_64']['accuracy_pct']:.1f}%)  ·  "
        f"AdamW-320 {mk['adamw_320']['ce']:.3f} ({mk['adamw_320']['accuracy_pct']:.1f}%)",
        13,
        400,
        muted,
    )
    text(
        32,
        848,
        "Source   iES-Rust   /   results/es_push.jsonl   +   results/backprop.jsonl   (paired on identical init_hash and batch order)",
        13,
        400,
        "#526b74",
    )
    return "\n".join([*lines, "</g>", "</svg>", ""])


if __name__ == "__main__":
    (ROOT / "es_push.svg").write_text(svg())
