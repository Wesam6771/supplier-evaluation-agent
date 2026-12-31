"""גרף P_succ עם רווח וילסון 95% לכל מודל — SVG בלי תלויות חיצוניות.

שימוש (אחרי run_eval.py):
    python evaluation/make_graph.py
קורא evaluation/results/<model>/eval_results.json ויוצר evaluation/results/p_succ.svg
(מתאים לדוח, לדף ההצגה ולמצגת).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"


def main() -> int:
    summaries = []
    for path in sorted(RESULTS.glob("*/eval_results.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("r"):
            summaries.append(data)
    if not summaries:
        print("לא נמצאו תוצאות. יש להריץ קודם: python evaluation/run_eval.py")
        return 1

    width, height = 720, 420
    left, right, top, bottom = 90, 40, 50, 80
    plot_w = width - left - right
    plot_h = height - top - bottom
    n = len(summaries)
    slot = plot_w / n
    bar_w = min(140, slot * 0.5)

    def y(v: float) -> float:
        return top + plot_h * (1 - v)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="Arial, sans-serif">',
        f'<rect width="{width}" height="{height}" fill="white"/>',
        f'<text x="{width/2}" y="30" text-anchor="middle" font-size="18" font-weight="bold">'
        f'P_succ לפי מודל (רווח וילסון 95%)</text>',
    ]
    for tick in (0, 0.25, 0.5, 0.75, 1.0):
        parts.append(
            f'<line x1="{left}" y1="{y(tick)}" x2="{width-right}" y2="{y(tick)}" stroke="#ddd"/>'
            f'<text x="{left-8}" y="{y(tick)+4}" text-anchor="end" font-size="12">{tick:.2f}</text>'
        )
    colors = ["#2563eb", "#dc2626", "#059669", "#7c3aed"]
    for i, s in enumerate(summaries):
        cx = left + slot * i + slot / 2
        p, (lo, hi) = s["p_succ"], s["wilson_95"]
        color = colors[i % len(colors)]
        parts.append(
            f'<rect x="{cx-bar_w/2}" y="{y(p)}" width="{bar_w}" height="{y(0)-y(p)}" fill="{color}"/>'
            f'<line x1="{cx}" y1="{y(lo)}" x2="{cx}" y2="{y(hi)}" stroke="black" stroke-width="2"/>'
            f'<line x1="{cx-14}" y1="{y(hi)}" x2="{cx+14}" y2="{y(hi)}" stroke="black" stroke-width="2"/>'
            f'<line x1="{cx-14}" y1="{y(lo)}" x2="{cx+14}" y2="{y(lo)}" stroke="black" stroke-width="2"/>'
            f'<text x="{cx}" y="{y(hi)-10}" text-anchor="middle" font-size="14" font-weight="bold">'
            f'{s["c"]}/{s["r"]} = {p:.3f}</text>'
            f'<text x="{cx}" y="{height-bottom+28}" text-anchor="middle" font-size="13">{s["model"]}</text>'
            f'<text x="{cx}" y="{height-bottom+48}" text-anchor="middle" font-size="11" fill="#555">'
            f'[{lo:.3f}, {hi:.3f}]</text>'
        )
    parts.append("</svg>")
    out = RESULTS / "p_succ.svg"
    out.write_text("\n".join(parts), encoding="utf-8")
    print(f"הגרף נשמר ב: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
