#!/usr/bin/env python3
"""Layout for the two box-and-arrow diagrams of Cards 4 and 5 (no data plotted, only labels).

Figure 4.2: where AWR and AWAC get the advantage (the actor update is identical).
Figure 5.1: the grasp-approach Bellman toy of FG 5.2.2 with its converged Q values, which are
recomputed here (gamma = 0.9, grasp holds 80 %, slips 20 %): 0.976 / 0.878 / 0.790.
Usage: python3 fig_diagrams_r04_r05.py 4   or   ... 5
"""
import sys

F = 'font-family="Noto Sans"'


def box(x, y, w, h, lines, fill, stroke):
    o = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>']
    ys = [y + 21, y + 37, y + 51][: len(lines)]
    for k, (t, yy) in enumerate(zip(lines, ys)):
        wt = ' font-weight="600"' if k == 0 else ""
        sz = 11 if k == 0 else 10
        col = "#333" if k == 0 else "#555"
        o.append(f'<text x="{x + w / 2}" y="{yy}" {F} font-size="{sz}"{wt} fill="{col}" text-anchor="middle">{t}</text>')
    return o


def fig42():
    o = ['<svg viewBox="0 0 680 208" width="680" xmlns="http://www.w3.org/2000/svg">',
         '<defs><marker id="r04f2arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">'
         '<path d="M0,0 L8,4 L0,8 z" fill="#666"/></marker>'
         '<marker id="r04f2arro" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">'
         '<path d="M0,0 L8,4 L0,8 z" fill="#b0703a"/></marker></defs>']
    xs, bw, bh = [62, 218, 374, 530], 136, 56
    GREEN, GREY, BLUE1, BLUE2 = ("#eef6f0", "#4a8a5c"), ("#f4f4f4", "#888"), ("#eaf1f8", "#9db8d2"), ("#dde8f3", "#4878a8")
    rows = [
        (26, "AWR", [(["logged pile", "(o, a, return)"], GREEN),
                     (["Â = G − V", "Monte Carlo: how the", "data-maker did after"], GREY),
                     (["w = exp(Â / β)", "capped at 20"], BLUE1),
                     (["weighted BC", "Σ w · log π(a | o)"], BLUE2)]),
        # revise g2: columns line up with AWR's row (judge in column 2, weight in column 3)
        (110, "AWAC", [(["buffer", "logged + your own"], GREEN),
                       (["Â = Q(s,a) − avg Q", "Q critic, Bellman targets", "avg over a′ drawn from π"], GREY),
                       (["w = exp(Â / β)", "the same, capped at 20"], BLUE1),
                       (["the same weighted BC", "Σ w · log π(a | o)"], BLUE2)]),
    ]
    for y, name, boxes in rows:
        o.append(f'<text x="8" y="{y + bh / 2 + 4}" {F} font-size="12" font-weight="700" fill="#333">{name}</text>')
        for x, (lines, (fill, stroke)) in zip(xs, boxes):
            o += box(x, y, bw, bh, lines, fill, stroke)
        for x in xs[:-1]:
            o.append(f'<line x1="{x + bw + 2}" y1="{y + bh / 2}" x2="{x + bw + 18}" y2="{y + bh / 2}" stroke="#666" stroke-width="1.5" marker-end="url(#r04f2arr)"/>')
    cx = xs[3] + bw / 2
    o.append(f'<line x1="{cx}" y1="{26 + bh + 2}" x2="{cx}" y2="{110 - 2}" stroke="#888" stroke-width="1" stroke-dasharray="3 3"/>')
    o.append(f'<text x="{cx + 6}" y="100" {F} font-size="10" fill="#666">identical update</text>')
    jx = xs[1] + bw / 2
    o.append(f'<line x1="{jx}" y1="{26 + bh + 2}" x2="{jx}" y2="{86}" stroke="#888" stroke-width="1" stroke-dasharray="3 3"/>')
    o.append(f'<text x="{jx}" y="100" {F} font-size="10" fill="#666" text-anchor="middle">only the judge changes</text>')
    o.append(f'<line x1="{jx}" y1="{104}" x2="{jx}" y2="{110 - 2}" stroke="#888" stroke-width="1" stroke-dasharray="3 3"/>')
    # online loop (AWAC fine-tuning)
    y0, yl = 110 + bh, 182
    o.append(f'<path d="M{cx},{y0 + 2} L{cx},{yl} L{xs[0] + bw / 2},{yl} L{xs[0] + bw / 2},{y0 + 4}" fill="none" stroke="#b0703a" stroke-width="1.5" stroke-dasharray="5 3" marker-end="url(#r04f2arro)"/>')
    o.append(f'<text x="{(cx + xs[0] + bw / 2) / 2}" y="199" {F} font-size="10" fill="#b0703a" text-anchor="middle">AWAC only: act online, store what happens, keep training (offline → online)</text>')
    o.append("</svg>")
    return o


def fig51():
    g = 0.9
    q_grasp = 0.8 / (1 - 0.2 * g)
    q_adv = g * q_grasp
    q_back = g * q_adv
    BLUE = "#4878a8"   # revise g2: values in blue (orange is reserved for noise), each label names its (state, action)
    o = ['<svg viewBox="0 30 680 172" width="680" xmlns="http://www.w3.org/2000/svg">',
         '<defs><marker id="r05f1arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">'
         '<path d="M0,0 L8,4 L0,8 z" fill="#666"/></marker></defs>']
    o += box(30, 80, 140, 56, ["state A", "6 cm from the cube"], "#eaf1f8", "#9db8d2")
    o += box(290, 80, 140, 56, ["state B", "2 cm above the cube"], "#eaf1f8", "#9db8d2")
    o += box(550, 80, 110, 56, ["end", "cube held"], "#eef6f0", "#4a8a5c")

    def qlab(x, y, name, q):
        return [f'<text x="{x}" y="{y}" {F} font-size="10" fill="{BLUE}" text-anchor="middle">{name}</text>',
                f'<text x="{x}" y="{y + 13}" {F} font-size="11" font-weight="600" fill="{BLUE}" text-anchor="middle">= {q:.3f}</text>']
    # advance
    o.append('<line x1="172" y1="100" x2="286" y2="100" stroke="#666" stroke-width="1.5" marker-end="url(#r05f1arr)"/>')
    o.append(f'<text x="229" y="92" {F} font-size="10" fill="#333" text-anchor="middle">advance, r = 0</text>')
    o += qlab(229, 116, "Q(A, advance)", q_adv)
    # grasp holds
    o.append('<line x1="432" y1="100" x2="546" y2="100" stroke="#666" stroke-width="1.5" marker-end="url(#r05f1arr)"/>')
    o.append(f'<text x="489" y="92" {F} font-size="10" fill="#333" text-anchor="middle">grasp holds 80%, r = +1</text>')
    o += qlab(489, 116, "Q(B, grasp)", q_grasp)
    # slip loop
    o.append('<path d="M340,78 C340,34 400,34 400,74" fill="none" stroke="#666" stroke-width="1.5" marker-end="url(#r05f1arr)"/>')
    o.append(f'<text x="410" y="50" {F} font-size="10" fill="#333">grasp slips 20%, r = 0: still at B</text>')
    # back off
    o.append('<path d="M330,138 C330,190 100,190 100,142" fill="none" stroke="#666" stroke-width="1.5" marker-end="url(#r05f1arr)"/>')
    o.append(f'<text x="215" y="196" {F} font-size="10" fill="#333" text-anchor="middle">back off, r = 0</text>')
    o += qlab(215, 152, "Q(B, back off)", q_back)
    o.append("</svg>")
    return o


print("\n".join(fig42() if sys.argv[1:] == ["4"] else fig51()))
