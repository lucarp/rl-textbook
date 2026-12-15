#!/usr/bin/env python3
"""Card 5, Figures 5.2 and 5.3: two toys of Field Guide Ch5, recomputed.
(Revise g2: the old two-panel Figure 5.2 is split. Figure 5.2 = the variances, placed in the actor
section that cites it; Figure 5.3 = the coin flip, in the overestimation section. Full width, so no
label collides with the true-value line.)  Usage: fig05_2.py 2   or   fig05_2.py 3

Left: single-sample variance of three estimators of d/dmu E[Q(a)], a = mu + sigma z, mu = 1,
sigma = 1, Q(a) = -(a - 3)^2 (FG 5.5.2-5.5.5). Exact Gaussian moments E[z^k] = 0, 1, 0, 3, 0, 15.
Right: the coin flip (FG 5.6.2, 5.6.6): two actions truly worth 5.0, each critic's error +-1,
fair and independent; average of the single max, the double estimate, the clipped double (min).
Prints the numbers and the SVG fragment.
"""
import itertools
from fractions import Fraction as Fr

# ---- left panel: exact variances via polynomial moments -------------------------------
MOM = {0: 1, 1: 0, 2: 1, 3: 0, 4: 3, 5: 0, 6: 15}


def poly_mul(p, q):
    r = {}
    for i, a in p.items():
        for j, b in q.items():
            r[i + j] = r.get(i + j, 0) + a * b
    return r


def mean(p):
    return sum(c * MOM[k] for k, c in p.items())


def var(p):
    return mean(poly_mul(p, p)) - mean(p) ** 2


score = {3: -1, 2: 4, 1: -4}          # Q(a) z = -(z - 2)^2 z
score_b = {3: -1, 2: 4, 1: 1}         # (Q(a) + 5) z, baseline b = -5
path = {0: 4, 1: -2}                  # dQ/da = 4 - 2 z
V = [var(score), var(score_b), var(path)]
assert [mean(score), mean(score_b), mean(path)] == [4, 4, 4]
print("variances", V, "ratio", V[0] / V[2], V[1] / V[2])

# ---- right panel: coin flip enumeration ------------------------------------------------
single, double, clipped = [], [], []
for eA1, eA2, eB1, eB2 in itertools.product([1, -1], repeat=4):
    qa = [5 + eA1, 5 + eA2]
    qb = [5 + eB1, 5 + eB2]
    single.append(max(qa))
    pick = 0 if qa[0] >= qa[1] else 1       # ties: both actions are worth 5 anyway
    double.append(qb[pick])
    clipped.append(min(qa[pick], qb[pick]))
avg = [float(sum(map(Fr, x)) / len(x)) for x in (single, double, clipped)]
print("coin flip", avg)

# ---- SVG ----------------------------------------------------------------------------------
import sys
F = 'font-family="Noto Sans"'


def fig52():
    """Horizontal bars: one sample's variance for the three estimators."""
    o = ['<svg viewBox="0 0 680 176" width="680" xmlns="http://www.w3.org/2000/svg">']
    x0, scale = 240, 360 / 87                 # 87 -> 360 px
    o.append(f'<text x="40" y="20" {F} font-size="12" font-weight="600" fill="#333">Noise in one gradient sample (variance)</text>')
    labels = [("score function", "Card 2&#8217;s push: needs log π"), ("+ baseline", "needs log π"),
              ("pathwise", "needs Q&#8217;s slope")]
    cols = ["#b04a4a", "#b0703a", "#4878a8"]
    ys = [48, 82, 116]
    for v, (l1, l2), c, yc in zip(V, labels, cols, ys):
        w = v * scale
        o.append(f'<text x="{x0 - 10}" y="{yc - 2}" {F} font-size="11" fill="#333" text-anchor="end">{l1}</text>')
        o.append(f'<text x="{x0 - 10}" y="{yc + 11}" {F} font-size="10" fill="#666" text-anchor="end">{l2}</text>')
        o.append(f'<rect x="{x0}" y="{yc - 10}" width="{w:.1f}" height="20" fill="{c}"/>')
        o.append(f'<text x="{x0 + w + 6:.1f}" y="{yc + 4}" {F} font-size="11" font-weight="600" fill="{c}">{v}</text>')
    ya = 134
    o.append(f'<line x1="{x0}" y1="32" x2="{x0}" y2="{ya}" stroke="#888" stroke-width="1"/>')
    o.append(f'<line x1="{x0}" y1="{ya}" x2="{x0 + 90 * scale:.1f}" y2="{ya}" stroke="#888" stroke-width="1"/>')
    for t in (0, 30, 60, 90):
        x = x0 + t * scale
        o.append(f'<line x1="{x:.1f}" y1="{ya}" x2="{x:.1f}" y2="{ya + 4}" stroke="#888" stroke-width="1"/>')
        o.append(f'<text x="{x:.1f}" y="{ya + 15}" {F} font-size="10" fill="#666" text-anchor="middle">{t}</text>')
    o.append(f'<text x="40" y="170" {F} font-size="10" fill="#666">All three average to the same true gradient; '
             f'the score function needs ≈ {round(V[0] / V[2])}× the samples of pathwise for the same noise.</text>')
    o.append("</svg>")
    return o


def fig53():
    """Dot plot: average target of one critic, double, clipped double on the coin flip."""
    o = ['<svg viewBox="0 0 680 182" width="680" xmlns="http://www.w3.org/2000/svg">']
    lx0, lx1, v0, v1 = 240, 660, 4.5, 5.75

    def X(v):
        return lx0 + (v - v0) / (v1 - v0) * (lx1 - lx0)

    o.append(f'<text x="40" y="20" {F} font-size="12" font-weight="600" fill="#333">The coin flip: two actions, both truly worth 5.0</text>')
    o.append(f'<text x="40" y="35" {F} font-size="10" fill="#666">each critic&#8217;s estimate of each action is off by +1 or −1, by a fair coin</text>')
    ly = 140
    o.append(f'<line x1="{lx0}" y1="{ly}" x2="{lx1}" y2="{ly}" stroke="#888" stroke-width="1"/>')
    for t in (4.5, 4.75, 5.0, 5.25, 5.5, 5.75):
        o.append(f'<line x1="{X(t):.1f}" y1="{ly}" x2="{X(t):.1f}" y2="{ly + 4}" stroke="#888" stroke-width="1"/>')
        o.append(f'<text x="{X(t):.1f}" y="{ly + 16}" {F} font-size="10" fill="#666" text-anchor="middle">{t:.2f}</text>')
    o.append(f'<line x1="{X(5.0):.1f}" y1="50" x2="{X(5.0):.1f}" y2="{ly}" stroke="#4a8a5c" stroke-width="1.5" stroke-dasharray="4 3"/>')
    o.append(f'<text x="{X(5.0) + 5:.1f}" y="52" {F} font-size="10" fill="#4a8a5c">true value 5.0</text>')
    rows = [("one critic: the max", avg[0], "#b04a4a", 68), ("double: pick with A, read B", avg[1], "#888888", 94),
            ("clipped double: min of A and B (TD3)", avg[2], "#4878a8", 120)]
    for lab, v, c, y in rows:
        o.append(f'<text x="{lx0 - 10}" y="{y + 4}" {F} font-size="10" fill="{c}" text-anchor="end">{lab}</text>')
        o.append(f'<line x1="{lx0}" y1="{y}" x2="{X(v):.1f}" y2="{y}" stroke="{c}" stroke-width="1" stroke-opacity="0.45"/>')
        o.append(f'<circle cx="{X(v):.1f}" cy="{y}" r="6" fill="{c}"/>')
        o.append(f'<text x="{X(v) + 10:.1f}" y="{y + 4}" {F} font-size="11" font-weight="600" fill="{c}">{v:.2f}</text>')
    o.append(f'<text x="40" y="176" {F} font-size="10" fill="#666">Each dot is the average target over all equally likely coin outcomes.</text>')
    o.append("</svg>")
    return o


print("\n".join(fig53() if sys.argv[1:] == ["3"] else fig52()))
