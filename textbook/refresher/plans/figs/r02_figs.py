#!/usr/bin/env python3
"""Figures for Card 2 (r02-policy-gradients.html). Writes SVG fragments to plans/figs/out/.

Fig 2.1  the loaded die (FG 2.2.5-2.2.7): payouts $1/$2/$9, fair start, one round of pushes
         x(1 + 0.05 * payout), renormalize -> shares 0.292 / 0.306 / 0.403, mean $4.00 -> $4.53.
Fig 2.2  the three grasps (FG 4.4.2): each sampled action's log-probability is pushed in
         proportion to its advantage: a1 down by 1, a2 not at all, a3 up by 2.
"""
from pathlib import Path

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)
F = 'font-family="Noto Sans"'
BLUE, GREEN, ORANGE, RED, GREY, LIGHT = "#4878a8", "#4a8a5c", "#b0703a", "#b04a4a", "#888", "#d8dee5"


def t(x, y, s, size=11, fill="#333", anchor="middle", weight=None):
    w = f' font-weight="{weight}"' if weight else ""
    return f'<text x="{x:.1f}" y="{y:.1f}" {F} font-size="{size}" fill="{fill}" text-anchor="{anchor}"{w}>{s}</text>'


def varrow(x, y0, y1, col, width, head=12, hw=8):
    """vertical arrow from y0 to tip y1, polygon head (no markers)."""
    d = 1 if y1 > y0 else -1
    yb = y1 - d * head
    return (f'<line x1="{x}" y1="{y0:.1f}" x2="{x}" y2="{yb:.1f}" stroke="{col}" stroke-width="{width}"/>'
            f'<polygon points="{x - hw},{yb:.1f} {x + hw},{yb:.1f} {x},{y1:.1f}" fill="{col}"/>')


def die_numbers():
    pay = [1, 2, 9]
    w = [(1 / 3) * (1 + 0.05 * p) for p in pay]
    z = sum(w)
    new = [x / z for x in w]
    mean0 = sum(p / 3 for p in pay)
    mean1 = sum(p * q for p, q in zip(pay, new))
    assert [round(x, 3) for x in new] == [0.292, 0.306, 0.403], new
    assert round(mean0, 2) == 4.00 and round(mean1, 2) == 4.53, (mean0, mean1)
    return pay, new, mean0, mean1


def fig1():
    pay, new, m0, m1 = die_numbers()
    base, k = 196, 240.0           # px per unit of probability
    o = ['<svg viewBox="0 0 680 250" width="680" xmlns="http://www.w3.org/2000/svg">',
         '<defs><marker id="r02f1arr" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto">'
         '<path d="M0,0 L9,4.5 L0,9 z" fill="#888"/></marker></defs>']
    faces = ["A", "B", "C"]
    # panel 1: fair die
    o.append(t(120, 20, "before: a fair die", 12, "#333", weight="600"))
    o.append(f'<line x1="30" y1="{base}" x2="210" y2="{base}" stroke="#666" stroke-width="1"/>')
    for i in range(3):
        x = 45 + i * 56
        h = k / 3
        o.append(f'<rect x="{x}" y="{base - h:.1f}" width="40" height="{h:.1f}" fill="{LIGHT}" stroke="{GREY}" stroke-width="1"/>')
        o.append(t(x + 20, base - h - 6, "1/3", 11, "#555"))
        o.append(t(x + 20, base + 15, faces[i], 11, "#333", weight="600"))
        o.append(t(x + 20, base + 30, f"${pay[i]}", 11, "#666"))
    o.append(t(120, base + 50, "mean payout $4.00", 11, "#333"))
    # panel 2: pushes proportional to payout
    o.append(t(340, 20, "pushes, in proportion to payout", 12, "#333", weight="600"))
    o.append(f'<line x1="250" y1="{base}" x2="430" y2="{base}" stroke="#666" stroke-width="1"/>')
    unit = 13.0                     # px per dollar of payout
    for i in range(3):
        x = 285 + i * 56
        L = pay[i] * unit
        o.append(varrow(x, base - 2, base - 2 - L, BLUE, 5, head=9, hw=6))
        o.append(t(x, base - 4 - L - 14, f"+{pay[i]}", 11, BLUE))
        o.append(t(x, base + 15, faces[i], 11, "#333", weight="600"))
    o.append(t(340, base + 34, "every face is pushed up;", 10, "#666"))
    o.append(t(340, base + 48, "the shares must still sum to one", 10, "#666"))
    # panel 3: after renormalizing
    o.append(t(560, 20, "after one round", 12, "#333", weight="600"))
    o.append(f'<line x1="470" y1="{base}" x2="650" y2="{base}" stroke="#666" stroke-width="1"/>')
    for i in range(3):
        x = 485 + i * 56
        h = k * new[i]
        h0 = k / 3
        up = new[i] > 1 / 3
        col = BLUE if up else RED
        o.append(f'<rect x="{x}" y="{base - h:.1f}" width="40" height="{h:.1f}" fill="{col}" fill-opacity="0.75" stroke="{col}" stroke-width="1"/>')
        o.append(f'<line x1="{x - 4}" y1="{base - h0:.1f}" x2="{x + 44}" y2="{base - h0:.1f}" stroke="#555" stroke-width="1" stroke-dasharray="3 2"/>')
        o.append(t(x + 20, base - max(h, h0) - 6, f"{new[i]:.3f}", 11, col))
        o.append(t(x + 20, base + 15, faces[i], 11, "#333", weight="600"))
    o.append(t(560, base + 34, "dashed: the old 1/3", 10, "#666"))
    o.append(t(560, base + 50, "mean payout $4.53", 11, "#333"))
    # arrows between panels
    o.append(f'<line x1="214" y1="120" x2="244" y2="120" stroke="#888" stroke-width="1.5" marker-end="url(#r02f1arr)"/>')
    o.append(f'<line x1="434" y1="120" x2="464" y2="120" stroke="#888" stroke-width="1.5" marker-end="url(#r02f1arr)"/>')
    o.append("</svg>")
    return "\n".join(o), dict(new=[round(x, 3) for x in new], m0=round(m0, 2), m1=round(m1, 2))


def fig2():
    A = [-1.0, 0.0, 2.0]
    names = [("a1", "close now (misses)"), ("a2", "descend 1 cm"), ("a3", "shift right, then descend")]
    cols = [RED, GREY, BLUE]
    mid, unit = 104, 28.0           # y of the "no push" line, px per unit of advantage
    o = ['<svg viewBox="0 0 680 178" width="680" xmlns="http://www.w3.org/2000/svg">']
    o.append(t(340, 18, "each sampled action&#8217;s log-probability is pushed in proportion to its advantage", 12, "#333", weight="600"))
    o.append(f'<line x1="40" y1="{mid}" x2="640" y2="{mid}" stroke="{GREY}" stroke-width="1" stroke-dasharray="4 3"/>')
    o.append(t(44, mid - 6, "no push", 10, "#888", "start"))
    labs = {-1: "&#194; = &#8722;1: down by 1", 0: "&#194; = 0: no push of its own", 2: "&#194; = +2: up by 2"}
    for i in range(3):
        x = 150 + i * 190
        L = A[i] * unit
        if A[i] != 0:
            o.append(varrow(x, mid, mid - L, cols[i], 7, head=14, hw=10))
            ylab = mid - L / 2 + 4
        else:
            o.append(f'<circle cx="{x}" cy="{mid}" r="6" fill="{GREY}"/>')
            ylab = mid - 10
        o.append(t(x + 16, ylab, labs[int(A[i])], 12, cols[i] if A[i] else "#666", "start", "600"))
        o.append(t(x, 154, names[i][0], 12, "#333", weight="600"))
        o.append(t(x, 170, names[i][1], 11, "#555"))
    o.append("</svg>")
    return "\n".join(o)


if __name__ == "__main__":
    s, info = fig1()
    (OUT / "r02-f1.svg").write_text(s)
    (OUT / "r02-f2.svg").write_text(fig2())
    print("fig 2.1 numbers:", info)
