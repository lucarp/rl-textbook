#!/usr/bin/env python3
"""Figures for Card 3 (r03-ppo-gae.html). Writes SVG fragments to plans/figs/out/.

Fig 3.1  PPO's clipped objective for one sample of the three grasps (eps = 0.2, old policy 1/3):
         a3 (A = +2) at ratio 1.14 -> 2.28 (pushing), 1.35 -> 2.40 (flat);
         a1 (A = -1) at ratio 0.90 -> -0.90 (pushing), 0.60 -> -0.80 (flat).
Fig 3.2  The GAE toy (FG 3.5.5): gamma 0.9, r = (0, 0, 1), V = (0.5, 0.6, 0.7, 0):
         A0 = 0.04 / 0.285 / 0.31 at lambda = 0 / 0.95 / 1, plus the curve over lambda.
"""
from pathlib import Path

OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)
F = 'font-family="Noto Sans"'
BLUE, GREEN, ORANGE, RED, GREY, LIGHT = "#4878a8", "#4a8a5c", "#b0703a", "#b04a4a", "#888", "#d8dee5"
EPS = 0.2


def t(x, y, s, size=11, fill="#333", anchor="middle", weight=None):
    w = f' font-weight="{weight}"' if weight else ""
    return f'<text x="{x:.1f}" y="{y:.1f}" {F} font-size="{size}" fill="{fill}" text-anchor="{anchor}"{w}>{s}</text>'


def clip_obj(r, A):
    return min(r * A, min(max(r, 1 - EPS), 1 + EPS) * A)


# ---------------------------------------------------------------- Fig 3.1
def fig1():
    # check the canonical numbers
    for new, A, want in [(0.45, 2, 2.40), (0.38, 2, 2.28), (0.20, -1, -0.80), (0.30, -1, -0.90)]:
        assert round(clip_obj(new * 3, A), 2) == want, (new, A, clip_obj(new * 3, A))
    o = ['<svg viewBox="0 0 680 220" width="680" xmlns="http://www.w3.org/2000/svg">']
    rlo, rhi = 0.4, 1.6
    panels = [
        dict(x0=58, x1=318, A=2.0, ylo=0.6, yhi=3.4, col=BLUE, name="a3, &#194; = +2 (better than expected)",
             ticks=[1.0, 2.0, 3.0], pts=[(1.14, "a3 at 0.38", "pushing"), (1.35, "a3 at 0.45", "flat")]),
        dict(x0=398, x1=658, A=-1.0, ylo=-1.7, yhi=-0.3, col=RED, name="a1, &#194; = &#8722;1 (worse than expected)",
             ticks=[-1.5, -1.0, -0.5], pts=[(0.90, "a1 at 0.30", "pushing"), (0.60, "a1 at 0.20", "flat")]),
    ]
    yt, yb = 38, 180
    for P in panels:
        x0, x1, A = P["x0"], P["x1"], P["A"]
        X = lambda r: x0 + (r - rlo) / (rhi - rlo) * (x1 - x0)
        Y = lambda v: yb - (v - P["ylo"]) / (P["yhi"] - P["ylo"]) * (yb - yt)
        o.append(t((x0 + x1) / 2, 18, P["name"], 12, P["col"], weight="600"))
        # window
        o.append(f'<rect x="{X(1 - EPS):.1f}" y="{yt}" width="{X(1 + EPS) - X(1 - EPS):.1f}" height="{yb - yt}" fill="#eef1f4"/>')
        o.append(t((X(1 - EPS) + X(1 + EPS)) / 2, yt + 12, "window", 10, "#888"))
        # axes
        o.append(f'<line x1="{x0}" y1="{yb}" x2="{x1}" y2="{yb}" stroke="#666" stroke-width="1"/>')
        o.append(f'<line x1="{x0}" y1="{yb}" x2="{x0}" y2="{yt - 4}" stroke="#666" stroke-width="1"/>')
        for r in (0.4, 0.8, 1.0, 1.2, 1.6):
            o.append(f'<line x1="{X(r):.1f}" y1="{yb}" x2="{X(r):.1f}" y2="{yb + 4}" stroke="#666" stroke-width="1"/>')
            o.append(t(X(r), yb + 16, f"{r:.1f}", 10, "#666"))
        o.append(t((x0 + x1) / 2, yb + 32, "ratio: new probability &#247; old", 10, "#666"))
        for v in P["ticks"]:
            o.append(f'<line x1="{x0 - 4}" y1="{Y(v):.1f}" x2="{x0}" y2="{Y(v):.1f}" stroke="#666" stroke-width="1"/>')
            lab = f"{v:+.1f}".replace("-", "&#8722;")
            o.append(t(x0 - 7, Y(v) + 3.5, lab, 10, "#666", "end"))
        # unclipped r*A (dashed) and clipped objective (solid)
        o.append(f'<line x1="{X(rlo):.1f}" y1="{Y(rlo * A):.1f}" x2="{X(rhi):.1f}" y2="{Y(rhi * A):.1f}" '
                 f'stroke="{GREY}" stroke-width="1.4" stroke-dasharray="5 4"/>')
        rs = [rlo + i * (rhi - rlo) / 240 for i in range(241)]
        pts = " ".join(f"{X(r):.1f},{Y(clip_obj(r, A)):.1f}" for r in rs)
        o.append(f'<polyline points="{pts}" fill="none" stroke="{P["col"]}" stroke-width="2.6"/>')
        # sample points
        for r, who, state in P["pts"]:
            v = clip_obj(r, A)
            flat = abs(v - r * A) > 1e-9
            o.append(f'<circle cx="{X(r):.1f}" cy="{Y(v):.1f}" r="4.5" fill="{P["col"] if flat else "#fff"}" stroke="{P["col"]}" stroke-width="1.8"/>')
            lab = f"{who}: {v:+.2f}".replace("-", "&#8722;")
            if A > 0:
                lx, ly, anc = (X(r) - 8, Y(v) - 10, "end") if not flat else (X(r) + 4, Y(v) + 20, "middle")
            else:
                lx, ly, anc = (X(r) + 8, Y(v) - 9, "start") if not flat else (X(0.43), Y(v) + 20, "start")
            if A < 0 and flat:     # two short lines, clear of the y axis and the descending line
                o.append(t(lx, ly, f"{who}:", 10, P["col"], anc))
                o.append(t(lx, ly + 13, f"{v:+.2f}, flat".replace("-", "&#8722;"), 10, P["col"], anc))
            else:
                o.append(t(lx, ly, lab + (", flat" if flat else ", pushing"), 10, P["col"], anc))
            if flat:   # the unclipped value, hollow grey
                o.append(f'<circle cx="{X(r):.1f}" cy="{Y(r * A):.1f}" r="3.5" fill="#fff" stroke="{GREY}" stroke-width="1.4"/>')
        if A > 0:
            o.append(t(X(1.42), Y(3.25), "unclipped", 10, "#888", "end"))
        else:
            o.append(t(X(1.25), Y(-1.47), "no floor:", 10, P["col"], "end"))
            o.append(t(X(1.25), Y(-1.47) + 13, "losses count in full", 10, P["col"], "end"))
    o.append("</svg>")
    return "\n".join(o)


# ---------------------------------------------------------------- Fig 3.2
def gae_A0(lam, gamma=0.9, r=(0, 0, 1), V=(0.5, 0.6, 0.7, 0.0)):
    d = [r[k] + gamma * V[k + 1] - V[k] for k in range(3)]
    A = 0.0
    for k in reversed(range(3)):
        A = d[k] + gamma * lam * A
    return A, d


def fig2():
    d = gae_A0(0)[1]
    assert [round(x, 2) for x in d] == [0.04, 0.03, 0.30], d
    vals = {lam: gae_A0(lam)[0] for lam in (0.0, 0.95, 1.0)}
    assert [round(vals[0.0], 3), round(vals[0.95], 3), round(vals[1.0], 3)] == [0.04, 0.285, 0.31], vals
    o = ['<svg viewBox="0 0 680 214" width="680" xmlns="http://www.w3.org/2000/svg">']
    # left: curve A0(lambda)
    x0, x1, yt, yb = 64, 318, 36, 150
    X = lambda l: x0 + l * (x1 - x0)
    Y = lambda v: yb - v / 0.35 * (yb - yt)
    o.append(t((x0 + x1) / 2, 18, "the first action&#8217;s advantage, as &#955; turns", 12, "#333", weight="600"))
    o.append(f'<line x1="{x0}" y1="{yb}" x2="{x1}" y2="{yb}" stroke="#666" stroke-width="1"/>')
    o.append(f'<line x1="{x0}" y1="{yb}" x2="{x0}" y2="{yt - 4}" stroke="#666" stroke-width="1"/>')
    for v in (0.0, 0.1, 0.2, 0.3):
        o.append(f'<line x1="{x0 - 4}" y1="{Y(v):.1f}" x2="{x0}" y2="{Y(v):.1f}" stroke="#666" stroke-width="1"/>')
        o.append(t(x0 - 7, Y(v) + 3.5, f"{v:.1f}", 10, "#666", "end"))
    for l in (0.0, 0.5, 1.0):
        o.append(f'<line x1="{X(l):.1f}" y1="{yb}" x2="{X(l):.1f}" y2="{yb + 4}" stroke="#666" stroke-width="1"/>')
        o.append(t(X(l), yb + 16, f"{l:.1f}" if l != 0.5 else "0.5", 10, "#666"))
    pts = " ".join(f"{X(i / 200):.1f},{Y(gae_A0(i / 200)[0]):.1f}" for i in range(201))
    o.append(f'<polyline points="{pts}" fill="none" stroke="{BLUE}" stroke-width="2.4"/>')
    labs = {0.0: ("0.04  TD", 8, -10, "start"), 0.95: ("0.285", -8, 1, "end"), 1.0: ("0.31  Monte Carlo", 7, 4, "start")}
    for lam, v in vals.items():
        o.append(f'<circle cx="{X(lam):.1f}" cy="{Y(v):.1f}" r="4.5" fill="{BLUE}"/>')
        s, dx, dy, anc = labs[lam]
        o.append(t(X(lam) + dx, Y(v) + dy, s, 11, BLUE, anc, "600"))
    o.append(t(x0, yb + 34, "&#8592; trust the critic", 10, "#666", "start"))
    o.append(t(x1, yb + 34, "trust the real rewards &#8594;", 10, "#666", "end"))
    o.append(t((x0 + x1) / 2, yb + 48, "&#955;", 12, "#333"))
    # right: stacked contributions at lambda = 0, 0.95, 1
    bx0, byb = 420, 150
    K = (yb - yt) / 0.35
    o.append(t(540, 18, "where the 0.285 comes from", 12, "#333", weight="600"))
    o.append(f'<line x1="{bx0 - 12}" y1="{byb}" x2="{bx0 + 220}" y2="{byb}" stroke="#666" stroke-width="1"/>')
    seg_cols = ["#b9c2cc", "#9db8d2", BLUE]
    for j, lam in enumerate((0.0, 0.95, 1.0)):
        x = bx0 + j * 74
        gl = 0.9 * lam
        parts = [d[0], gl * d[1], gl * gl * d[2]]
        y = byb
        for c, pv in zip(seg_cols, parts):
            h = pv * K
            if h > 0.05:
                o.append(f'<rect x="{x}" y="{y - h:.1f}" width="46" height="{h:.1f}" fill="{c}" stroke="#fff" stroke-width="0.8"/>')
            y -= h
        tot = sum(parts)
        o.append(t(x + 23, y - 6, {0.0: "0.04", 0.95: "0.285", 1.0: "0.31"}[lam], 11, BLUE, weight="600"))
        o.append(t(x + 23, byb + 16, f"&#955; = {lam:g}", 10, "#666"))
    for k, (c, s) in enumerate(zip(seg_cols, ["from &#948;&#8320;: this step", "from &#948;&#8321;, faded by &#947;&#955;",
                                              "from &#948;&#8322; (the success), faded twice"])):
        yy = byb + 32 + k * 14
        o.append(f'<rect x="{bx0 - 12}" y="{yy - 9}" width="10" height="10" fill="{c}"/>')
        o.append(t(bx0 + 4, yy, s, 10, "#555", "start"))
    o.append("</svg>")
    return "\n".join(o), {k: round(v, 4) for k, v in vals.items()}


if __name__ == "__main__":
    (OUT / "r03-f1.svg").write_text(fig1())
    s, info = fig2()
    (OUT / "r03-f2.svg").write_text(s)
    print("fig 3.2 numbers:", info)
