#!/usr/bin/env python3
"""Figures for Card 1 (r01-rl-problem.html). Writes SVG fragments to plans/figs/out/.

Fig 1.1  the agent-world loop (layout only, no data).
Fig 1.2  the book's 4-step gridworld (FG 1.2.4, 1.3.1): returns at gamma = 0.9 and the
         same-Q, opposite-advantage pair (A = +0.72 at the start, -0.8 near the goal).
"""
from pathlib import Path

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)
F = 'font-family="Noto Sans"'
BLUE, GREEN, ORANGE, RED, GREY, LIGHT = "#4878a8", "#4a8a5c", "#b0703a", "#b04a4a", "#888", "#d8dee5"


def t(x, y, s, size=11, fill="#333", anchor="middle", weight=None):
    w = f' font-weight="{weight}"' if weight else ""
    return f'<text x="{x:.1f}" y="{y:.1f}" {F} font-size="{size}" fill="{fill}" text-anchor="{anchor}"{w}>{s}</text>'


def sub(base, s):
    """letter with a subscript, as tspans (font >= 10 px)."""
    return f'{base}<tspan dy="3" font-size="10">{s}</tspan><tspan dy="-3"></tspan>'


# ---------------------------------------------------------------- Fig 1.1 the loop
def fig1():
    o = ['<svg viewBox="0 0 680 176" width="680" xmlns="http://www.w3.org/2000/svg">',
         '<defs><marker id="r01f1arr" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto">'
         '<path d="M0,0 L9,4.5 L0,9 z" fill="#666"/></marker></defs>']
    # agent
    o.append(f'<rect x="30" y="40" width="200" height="88" rx="8" fill="#eaf1f8" stroke="{BLUE}" stroke-width="1.5"/>')
    o.append(t(130, 66, "Agent", 13, "#17385c", weight="600"))
    o.append(t(130, 88, "the policy " + "&#960;(a | o)", 12, BLUE))
    o.append(t(130, 110, "a distribution: you sample", 10, "#666"))
    # world
    o.append(f'<rect x="450" y="40" width="200" height="88" rx="8" fill="#f4f5f7" stroke="{GREY}" stroke-width="1.5"/>')
    o.append(t(550, 66, "World", 13, "#333", weight="600"))
    o.append(t(550, 88, "the true state s (hidden)", 11, "#333"))
    o.append(t(550, 110, "physics, contact, noise", 10, "#666"))
    # action arrow (top)
    o.append('<line x1="232" y1="62" x2="446" y2="62" stroke="#666" stroke-width="1.6" marker-end="url(#r01f1arr)"/>')
    o.append(f'<text x="340" y="52" {F} font-size="12" fill="{BLUE}" text-anchor="middle">action {sub("a", "t")}</text>')
    o.append(t(340, 24, "rover: 2 wheel speeds &#183; SO-101: 6 joint targets", 10, "#666"))
    # observation + reward arrow (bottom)
    o.append('<line x1="448" y1="106" x2="234" y2="106" stroke="#666" stroke-width="1.6" marker-end="url(#r01f1arr)"/>')
    o.append(f'<text x="340" y="126" {F} font-size="12" fill="#333" text-anchor="middle">observation {sub("o", "t")}, '
             f'reward <tspan fill="{ORANGE}">r</tspan><tspan dy="3" font-size="10" fill="{ORANGE}">t</tspan><tspan dy="-3"></tspan></text>')
    o.append(t(340, 146, "rover: 15 numbers (swept sonar, dead-reckoned goal, last action), plus a shaped reward", 10, "#666"))
    o.append(t(340, 170, "one turn of this loop every 0.2 s on the rover; 30 per second on the SO-101", 11, "#17385c"))
    o.append("</svg>")
    return "\n".join(o)


# ---------------------------------------------------------------- Fig 1.2 gridworld returns + advantage
def fig2():
    gamma = 0.9
    r = [0, 0, -1, 10]
    G = [0.0] * 4
    acc = 0.0
    for k in reversed(range(4)):
        acc = r[k] + gamma * acc
        G[k] = acc
    Gs = [round(g, 2) for g in G]
    assert Gs == [6.48, 7.2, 8.0, 10.0], Gs
    V0, V2 = G[0], G[2]
    Q_detour = 0 + gamma * 8.0          # avoid the obstacle, land in a state worth 8.0
    Q_dawdle = 0 + gamma * 8.0          # waste a step next to the goal, stay in a state worth 8.0
    A0, A2 = Q_detour - V0, Q_dawdle - V2
    assert round(A0, 2) == 0.72 and round(A2, 2) == -0.8
    base, k = 176, 11.5                 # baseline y, px per unit of return
    o = ['<svg viewBox="0 0 680 232" width="680" xmlns="http://www.w3.org/2000/svg">']
    o.append(t(30, 20, "Returns at &#947; = 0.9 climb toward the goal", 12, "#333", "start", "600"))
    xs = [50, 120, 190, 260]
    labels = ["6.48", "7.2", "8.0", "10"]
    o.append(f'<line x1="36" y1="{base}" x2="318" y2="{base}" stroke="#666" stroke-width="1"/>')
    for i, (x, g) in enumerate(zip(xs, G)):
        h = g * k
        o.append(f'<rect x="{x}" y="{base - h:.1f}" width="46" height="{h:.1f}" fill="#9db8d2" stroke="{BLUE}" stroke-width="1"/>')
        o.append(t(x + 23, base - h - 6, labels[i], 11, BLUE))
        o.append(f'<text x="{x + 23}" y="{base + 15}" {F} font-size="11" fill="#333" text-anchor="middle">G<tspan dy="3" font-size="10">{i}</tspan></text>')
        rr = ["0", "0", "&#8722;1", "+10"][i]
        col = [GREY, GREY, RED, BLUE][i]
        o.append(t(x + 23, base + 46, rr, 11, col))
    o.append(t(36, base + 31, "reward at each step:", 10, "#666", "start"))
    # right panel: same Q, opposite advantage
    o.append(t(370, 20, "Same Q = 7.2, opposite advantage", 12, "#333", "start", "600"))
    o.append(f'<line x1="376" y1="{base}" x2="664" y2="{base}" stroke="#666" stroke-width="1"/>')
    groups = [(392, "start state", V0, Q_detour, A0, BLUE, "detour around the obstacle", "A = +0.72"),
              (534, "next to the goal", V2, Q_dawdle, A2, RED, "dawdle for one step", "A = &#8722;0.8")]
    for gx, name, V, Q, A, col, act, alab in groups:
        for j, (val, lab, fill, stroke) in enumerate([(V, "V", LIGHT, GREY), (Q, "Q", col, col)]):
            x = gx + j * 56
            h = val * k
            o.append(f'<rect x="{x}" y="{base - h:.1f}" width="44" height="{h:.1f}" fill="{fill}" stroke="{stroke}" '
                     f'stroke-width="1" fill-opacity="{0.85 if j else 1}"/>')
            vlab = f"{val:.2f}".rstrip("0").rstrip(".") if j == 0 else "7.2"
            if j == 0 and abs(val - 8.0) < 1e-9:
                vlab = "8.0"
            o.append(t(x + 22, base - h - 6, vlab, 11, "#555" if j == 0 else col))
            o.append(t(x + 22, base + 15, lab, 11, "#333"))
        o.append(t(gx + 50, base + 31, name, 10, "#666"))
        o.append(t(gx + 50, base + 46, act, 10, "#666"))
        o.append(t(gx + 50, 46, alab, 13, col, weight="600"))
    o.append("</svg>")
    return "\n".join(o), dict(G=Gs, A0=round(A0, 2), A2=round(A2, 2))


if __name__ == "__main__":
    (OUT / "r01-f1.svg").write_text(fig1())
    s, info = fig2()
    (OUT / "r01-f2.svg").write_text(s)
    print("fig 1.2 numbers:", info)
