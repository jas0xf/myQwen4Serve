#!/usr/bin/env python3
"""Generate clean, self-contained SVG benchmark charts directly from JSON receipts."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "benchmarks" / "results"
DOCS = ROOT / "docs"


def make_scaling_svg() -> None:
    data = json.loads((RES / "myqwen4serve-dp3-metrics.json").read_text())
    sc_t0 = data["suites"]["scaling"]["code_t0"]
    sc_t06 = data["suites"]["scaling"]["code_t06"]

    cs = [1, 3, 6, 12, 18, 24]
    w_t0 = [sc_t0[f"c{c}"]["wall_agg_tok_s"] for c in cs]
    o_t0 = [sc_t0[f"c{c}"]["overlapped_decode_agg_tok_s"] for c in cs]
    o_t06 = [sc_t06[f"c{c}"]["overlapped_decode_agg_tok_s"] for c in cs]
    med_t0 = [sc_t0[f"c{c}"]["per_req_decode_median"] for c in cs]

    W, H = 860, 420
    ML, MR, MT, MB = 78, 78, 62, 62
    PW, PH = W - ML - MR, H - MT - MB
    max_y = 3000.0
    max_r = 250.0

    def x_pos(i: int) -> float:
        return ML + PW * (i / (len(cs) - 1))

    def y_pos(v: float) -> float:
        return MT + PH * (1.0 - v / max_y)

    def y_right(v: float) -> float:
        return MT + PH * (1.0 - v / max_r)

    def poly(vals, yfn):
        return " ".join(f"{x_pos(i):.1f},{yfn(v):.1f}" for i, v in enumerate(vals))

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<rect width="100%" height="100%" fill="#0d1117" rx="10"/>',
        f'<text x="{W/2}" y="28" fill="#f0f6fc" font-family="system-ui,-apple-system,sans-serif" font-size="16" font-weight="700" text-anchor="middle">myQwen4Serve (3× CMP 170HX DP3) — Concurrency Scaling (c = 1 → 24, HTTP SSE)</text>',
        f'<text x="{W/2}" y="47" fill="#8b949e" font-family="system-ui,-apple-system,sans-serif" font-size="11.5" text-anchor="middle">Qwen4-35B-A3B + DFlash2 Optimal Tree (N=7) + Seal2 HiSparse (12.45× 1M) | Unique Cold Code Prompts, 512 Output Tokens</text>',
    ]

    # Grid lines
    for yv in (0, 500, 1000, 1500, 2000, 2500, 3000):
        yy = y_pos(yv)
        lines.append(f'<line x1="{ML}" y1="{yy:.1f}" x2="{W-MR}" y2="{yy:.1f}" stroke="#21262d" stroke-width="1"/>')
        lines.append(f'<text x="{ML-10}" y="{yy+4:.1f}" fill="#8b949e" font-family="ui-monospace,monospace" font-size="11" text-anchor="end">{yv:,}</text>')

    # Right axis ticks (per-req median)
    for rv in (0, 50, 100, 150, 200, 250):
        yy = y_right(rv)
        lines.append(f'<text x="{W-MR+10}" y="{yy+4:.1f}" fill="#d2a8ff" font-family="ui-monospace,monospace" font-size="11" text-anchor="start">{rv}</text>')

    # X axis labels
    for i, c in enumerate(cs):
        xx = x_pos(i)
        lines.append(f'<line x1="{xx:.1f}" y1="{MT}" x2="{xx:.1f}" y2="{H-MB}" stroke="#161b22" stroke-width="1"/>')
        lines.append(f'<text x="{xx:.1f}" y="{H-MB+20}" fill="#c9d1d9" font-family="ui-monospace,monospace" font-size="12" text-anchor="middle">c={c}</text>')

    # Axis titles
    lines.append(f'<text x="20" y="{MT + PH/2}" fill="#58a6ff" font-family="system-ui,sans-serif" font-size="12" font-weight="600" text-anchor="middle" transform="rotate(-90 20 {MT + PH/2})">Aggregate Throughput (tok/s)</text>')
    lines.append(f'<text x="{W-18}" y="{MT + PH/2}" fill="#d2a8ff" font-family="system-ui,sans-serif" font-size="12" font-weight="600" text-anchor="middle" transform="rotate(90 {W-18} {MT + PH/2})">Per-Agent Median Decode (tok/s)</text>')

    # Series
    lines.append(f'<polyline fill="none" stroke="#58a6ff" stroke-width="3" points="{poly(o_t0, y_pos)}"/>')
    lines.append(f'<polyline fill="none" stroke="#3fb950" stroke-width="2.5" stroke-dasharray="6,4" points="{poly(w_t0, y_pos)}"/>')
    lines.append(f'<polyline fill="none" stroke="#f0883e" stroke-width="2.5" points="{poly(o_t06, y_pos)}"/>')
    lines.append(f'<polyline fill="none" stroke="#d2a8ff" stroke-width="2" stroke-dasharray="3,3" points="{poly(med_t0, y_right)}"/>')

    # Points & annotations
    for i, (ov, wv, o6, mv) in enumerate(zip(o_t0, w_t0, o_t06, med_t0)):
        xx = x_pos(i)
        lines.append(f'<circle cx="{xx:.1f}" cy="{y_pos(ov):.1f}" r="4.5" fill="#58a6ff"/>')
        lines.append(f'<circle cx="{xx:.1f}" cy="{y_pos(wv):.1f}" r="3.8" fill="#3fb950"/>')
        lines.append(f'<circle cx="{xx:.1f}" cy="{y_pos(o6):.1f}" r="3.8" fill="#f0883e"/>')
        lines.append(f'<circle cx="{xx:.1f}" cy="{y_right(mv):.1f}" r="3.5" fill="#d2a8ff"/>')
        if i in (0, 3, 5):
            lines.append(f'<text x="{xx:.1f}" y="{y_pos(ov)-10:.1f}" fill="#58a6ff" font-family="ui-monospace,monospace" font-size="11" font-weight="700" text-anchor="middle">{ov:,.0f}</text>')
            lines.append(f'<text x="{xx:.1f}" y="{y_pos(wv)+16:.1f}" fill="#3fb950" font-family="ui-monospace,monospace" font-size="10.5" text-anchor="middle">{wv:,.0f}</text>')

    # Legend
    ly = H - 16
    legend = [
        (ML + 10, "#58a6ff", "Overlapped Decode Agg (t=0.0)"),
        (ML + 220, "#3fb950", "Wall-Clock Agg (t=0.0)"),
        (ML + 385, "#f0883e", "Overlapped Decode Agg (t=0.6)"),
        (ML + 585, "#d2a8ff", "Per-Req Median (right)"),
    ]
    for lx, col, lbl in legend:
        lines.append(f'<rect x="{lx}" y="{ly-9}" width="12" height="4" fill="{col}" rx="1"/>')
        lines.append(f'<text x="{lx+17}" y="{ly-3}" fill="#c9d1d9" font-family="system-ui,sans-serif" font-size="10.5">{lbl}</text>')

    lines.append("</svg>")
    (DOCS / "scaling_chart.svg").write_text("\n".join(lines))
    print(f"Wrote {DOCS / 'scaling_chart.svg'}")


def make_tree_ab_svg() -> None:
    base = json.loads((RES / "tree-ab-A_base_98k.json").read_text())["results"]
    tree = json.loads((RES / "tree-ab-B_tree_N7_cg_exact.json").read_text())["results"]
    bmap = {r["name"]: r for r in base}
    tmap = {r["name"]: r for r in tree}

    keys = ["c1_t0", "c1_t06", "c4_t0", "c4_t06", "c8_t0", "c8_t06"]
    labels = ["c=1\nt=0.0", "c=1\nt=0.6", "c=4\nt=0.0", "c=4\nt=0.6", "c=8\nt=0.0", "c=8\nt=0.6"]

    W, H = 860, 390
    ML, MR, MT, MB = 70, 30, 62, 62
    PW, PH = W - ML - MR, H - MT - MB
    max_y = 900.0

    def y_pos(v: float) -> float:
        return MT + PH * (1.0 - v / max_y)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<rect width="100%" height="100%" fill="#0d1117" rx="10"/>',
        f'<text x="{W/2}" y="28" fill="#f0f6fc" font-family="system-ui,-apple-system,sans-serif" font-size="16" font-weight="700" text-anchor="middle">Controlled Single-GPU A/B — Linear DFlash2 vs FULL-CUDA-Graph Optimal Tree (N=7)</text>',
        f'<text x="{W/2}" y="47" fill="#8b949e" font-family="system-ui,-apple-system,sans-serif" font-size="11.5" text-anchor="middle">Identical CMP 170HX GPU, W8A16 + 98K Draft Vocab + FULL CUDA Graphs | Zero CPU Sync, 100% Lossless</text>',
    ]

    for yv in (0, 200, 400, 600, 800):
        yy = y_pos(yv)
        lines.append(f'<line x1="{ML}" y1="{yy:.1f}" x2="{W-MR}" y2="{yy:.1f}" stroke="#21262d" stroke-width="1"/>')
        lines.append(f'<text x="{ML-10}" y="{yy+4:.1f}" fill="#8b949e" font-family="ui-monospace,monospace" font-size="11" text-anchor="end">{yv}</text>')

    gw = PW / len(keys)
    bw = 36
    for i, (k, lbl) in enumerate(zip(keys, labels)):
        bv = bmap[k]["agg_dec_tok_s"]
        tv = tmap[k]["agg_dec_tok_s"]
        pct = 100.0 * (tv - bv) / bv
        cx = ML + gw * (i + 0.5)
        x1, x2 = cx - bw - 3, cx + 3
        y1, y2 = y_pos(bv), y_pos(tv)
        y0 = y_pos(0)
        lines.append(f'<rect x="{x1:.1f}" y="{y1:.1f}" width="{bw}" height="{y0-y1:.1f}" fill="#484f58" rx="3"/>')
        lines.append(f'<rect x="{x2:.1f}" y="{y2:.1f}" width="{bw}" height="{y0-y2:.1f}" fill="#3fb950" rx="3"/>')
        lines.append(f'<text x="{x1+bw/2:.1f}" y="{y1-6:.1f}" fill="#8b949e" font-family="ui-monospace,monospace" font-size="10.5" text-anchor="middle">{bv:.0f}</text>')
        lines.append(f'<text x="{x2+bw/2:.1f}" y="{y2-6:.1f}" fill="#3fb950" font-family="ui-monospace,monospace" font-size="11" font-weight="700" text-anchor="middle">{tv:.0f}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{min(y1,y2)-22:.1f}" fill="#58a6ff" font-family="ui-monospace,monospace" font-size="11" font-weight="700" text-anchor="middle">+{pct:.1f}%</text>')
        l1, l2 = lbl.split("\n")
        lines.append(f'<text x="{cx:.1f}" y="{H-MB+18}" fill="#c9d1d9" font-family="ui-monospace,monospace" font-size="11.5" text-anchor="middle">{l1}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{H-MB+33}" fill="#8b949e" font-family="ui-monospace,monospace" font-size="10.5" text-anchor="middle">{l2}</text>')

    lines.append(f'<text x="20" y="{MT + PH/2}" fill="#c9d1d9" font-family="system-ui,sans-serif" font-size="12" font-weight="600" text-anchor="middle" transform="rotate(-90 20 {MT + PH/2})">Aggregate Decode (tok/s)</text>')
    ly = H - 12
    lines.append(f'<rect x="{W/2-185}" y="{ly-10}" width="12" height="10" fill="#484f58" rx="2"/>')
    lines.append(f'<text x="{W/2-168}" y="{ly-1}" fill="#c9d1d9" font-family="system-ui,sans-serif" font-size="11">Linear DFlash2 (TREE=0)</text>')
    lines.append(f'<rect x="{W/2+10}" y="{ly-10}" width="12" height="10" fill="#3fb950" rx="2"/>')
    lines.append(f'<text x="{W/2+27}" y="{ly-1}" fill="#c9d1d9" font-family="system-ui,sans-serif" font-size="11">Optimal Tree Verify (TREE=1, N=7)</text>')
    lines.append("</svg>")
    (DOCS / "tree_ab_chart.svg").write_text("\n".join(lines))
    print(f"Wrote {DOCS / 'tree_ab_chart.svg'}")


if __name__ == "__main__":
    DOCS.mkdir(parents=True, exist_ok=True)
    make_scaling_svg()
    make_tree_ab_svg()
