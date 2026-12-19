"""Plain-SVG figure from exp1_raw.csv (no matplotlib on this machine).
Panels: fall recall vs missing mass rho, one panel per training prevalence; lines per method."""
import csv, os
from statistics import mean

D = os.path.dirname(os.path.abspath(__file__))
rows = list(csv.DictReader(open(os.path.join(D, "exp1_raw.csv"))))
pis = ["native", "0.1", "0.03", "0.01"]
rhos = sorted({float(r["rho"]) for r in rows})
meths = [("fedavg", "FedAvg", "#4a6fa5"), ("reweight", "LocalReweight", "#999999"), ("sc", "SC-FedAvg", "#c0504d")]
PW, PH, M = 230, 190, 45
W = M + len(pis) * (PW + 20) + 10
svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{PH + 2 * M + 30}" font-family="Helvetica" font-size="11">',
       f'<rect width="100%" height="100%" fill="white"/>']
lo, hi = 0.0, 1.0
for i, pi in enumerate(pis):
    x0, y0 = M + i * (PW + 20), M
    X = lambda r: x0 + r / 0.8 * PW
    Y = lambda v: y0 + PH - (v - lo) / (hi - lo) * PH
    svg.append(f'<rect x="{x0}" y="{y0}" width="{PW}" height="{PH}" fill="none" stroke="#ccc"/>')
    svg.append(f'<text x="{x0 + PW / 2}" y="{y0 - 8}" text-anchor="middle">train fall prevalence = {"~0.42 (native)" if pi == "native" else pi}</text>')
    for v in [0, 0.25, 0.5, 0.75, 1.0]:
        svg.append(f'<line x1="{x0}" x2="{x0 + PW}" y1="{Y(v)}" y2="{Y(v)}" stroke="#eee"/>')
        if i == 0:
            svg.append(f'<text x="{x0 - 5}" y="{Y(v) + 4}" text-anchor="end">{v:.2f}</text>')
    for r in rhos:
        svg.append(f'<text x="{X(r)}" y="{y0 + PH + 14}" text-anchor="middle">{r:.1f}</text>')
    for key, _, col in meths:
        pts = [(X(r), Y(mean(float(q["recall"]) for q in rows
                            if q["pi_target"] == pi and float(q["rho"]) == r and q["method"] == key))) for r in rhos]
        svg.append(f'<polyline fill="none" stroke="{col}" stroke-width="2" points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in pts)}"/>')
        svg += [f'<circle cx="{a:.1f}" cy="{b:.1f}" r="2.5" fill="{col}"/>' for a, b in pts]
svg.append(f'<text x="{W / 2}" y="{M + PH + 32}" text-anchor="middle">missing mass rho (share of clients with all fall windows withheld)</text>')
svg.append(f'<text x="12" y="{M + PH / 2}" transform="rotate(-90 12 {M + PH / 2})" text-anchor="middle">fall recall (test, native prevalence)</text>')
for j, (_, lab, col) in enumerate(meths):
    lx = M + j * 140
    svg.append(f'<line x1="{lx}" x2="{lx + 20}" y1="{M + PH + 55}" y2="{M + PH + 55}" stroke="{col}" stroke-width="3"/>'
               f'<text x="{lx + 26}" y="{M + PH + 59}">{lab}</text>')
svg.append("</svg>")
open(os.path.join(D, "fig_recall_vs_rho.svg"), "w").write("\n".join(svg))
print("wrote fig_recall_vs_rho.svg")
