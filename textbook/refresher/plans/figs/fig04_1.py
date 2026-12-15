#!/usr/bin/env python3
"""Card 4, Figure 4.1: the three grasps (+ the phantom a4) re-weighted at four temperatures.

Shares are recomputed exactly as in plans/toy_numbers.py: new policy proportional to
data policy x exp(A / beta), data policy uniform over the three logged actions, a4 never logged.
Prints the SVG fragment to paste into r04-awr-awac.html.
"""
import math

A = [-1.0, 0.0, 2.0]
data = [1 / 3, 1 / 3, 1 / 3, 0.0]          # a4 (+60 deg wrist flex) has zero logged frames


def shares(beta):
    if beta == "bc":
        return [1 / 3, 1 / 3, 1 / 3, 0.0], ["1", "1", "1"]
    if beta == "greedy":
        return [0.0, 0.0, 1.0, 0.0], None
    w = [math.exp(a / beta) for a in A]
    un = [d * x for d, x in zip(data, w)] + [0.0 * math.exp(8 / beta)]   # a4: 0 frames x any weight
    z = sum(un)
    return [u / z for u in un], [f"{x:.2f}" for x in w]


panels = [("BC  (β → ∞)", "bc"), ("β = 5", 5), ("β = 1", 1), ("greedy  (β → 0)", "greedy")]
colors = ["#b04a4a", "#888888", "#4878a8"]
W, H = 680, 208
base_y, top_h = 168, 92                      # 100 % -> 92 px
bw, gap = 24, 9
pw = 4 * bw + 3 * gap                         # 123 px of bars per panel
x0s = [32 + k * 166 for k in range(4)]

out = [f'<svg viewBox="0 0 {W} {H}" width="{W}" xmlns="http://www.w3.org/2000/svg">']
F = 'font-family="Noto Sans"'
for (title, beta), x0 in zip(panels, x0s):
    p, w = shares(beta)
    cx = x0 + pw / 2
    out.append(f'<text x="{cx:.1f}" y="24" {F} font-size="12" font-weight="600" fill="#333" text-anchor="middle">{title}</text>')
    sub = "weights " + " / ".join(w) if w else "all weight on the best"
    if beta == "bc":
        sub = "every weight 1"
    out.append(f'<text x="{cx:.1f}" y="41" {F} font-size="10" fill="#666" text-anchor="middle">{sub}</text>')
    out.append(f'<line x1="{x0 - 6}" y1="{base_y}" x2="{x0 + pw + 6}" y2="{base_y}" stroke="#888" stroke-width="1"/>')
    for i in range(4):
        bx = x0 + i * (bw + gap)
        h = p[i] * top_h
        if i < 3:
            if h > 0:
                out.append(f'<rect x="{bx}" y="{base_y - h:.1f}" width="{bw}" height="{h:.1f}" fill="{colors[i]}"/>')
            lab = f"{100 * p[i]:.1f}%" if beta not in ("bc", "greedy") else f"{100 * p[i]:.0f}%"
            if beta == "bc":
                lab = "33%"
            out.append(f'<text x="{bx + bw / 2:.1f}" y="{base_y - h - 5:.1f}" {F} font-size="10" fill="{colors[i]}" text-anchor="middle">{lab}</text>')
        else:   # phantom a4: an empty dashed slot, share exactly 0
            # a flat 3-px dashed slot, so the structural zero reads as zero (revise g2)
            out.append(f'<rect x="{bx}" y="{base_y - 3}" width="{bw}" height="3" fill="none" stroke="#b04a4a" stroke-width="1" stroke-dasharray="3 2"/>')
            out.append(f'<text x="{bx + bw / 2:.1f}" y="{base_y - 8}" {F} font-size="10" fill="#b04a4a" text-anchor="middle">0</text>')
        out.append(f'<text x="{bx + bw / 2:.1f}" y="{base_y + 14}" {F} font-size="10" fill="#555" text-anchor="middle">a{i + 1}</text>')

# legend
leg = [("#b04a4a", "a1 close now, Â −1"), ("#888888", "a2 descend 1 cm, Â 0"),
       ("#4878a8", "a3 shift right, descend, Â +2")]
lx = 32
for c, t in leg:
    out.append(f'<rect x="{lx}" y="191" width="10" height="10" fill="{c}"/>')
    out.append(f'<text x="{lx + 15}" y="200" {F} font-size="10" fill="#333">{t}</text>')
    lx += 15 + int(len(t) * 5.6) + 14
out.append(f'<rect x="{lx}" y="191" width="10" height="10" fill="none" stroke="#b04a4a" stroke-dasharray="3 2"/>')
out.append(f'<text x="{lx + 15}" y="200" {F} font-size="10" fill="#333">a4 +60\u00b0 flex, never logged</text>')
out.append("</svg>")

for beta in (5, 1):
    print("<!-- check", beta, [f"{100 * x:.1f}" for x in shares(beta)[0]], "-->")
print("\n".join(out))
