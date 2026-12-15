"""Generate the two SVG figures of r06 (SAC). Every plotted number is computed here."""
import math, sys
F = 'font-family="Noto Sans"'
def T(x, y, s, size=11, fill="#333", anchor="start", weight=None):
    w = f' font-weight="{weight}"' if weight else ""
    return f'<text x="{x:.1f}" y="{y:.1f}" {F} font-size="{size}" fill="{fill}" text-anchor="{anchor}"{w}>{s}</text>'
def R(x, y, w, h, fill, stroke=None, rx=0):
    st = f' stroke="{stroke}" stroke-width="1.2"' if stroke else ""
    r = f' rx="{rx}"' if rx else ""
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{fill}"{st}{r}/>'

BLUE, LBLUE, GREEN, ORANGE, RED, GREY, LGREY = "#4878a8", "#9db8d2", "#4a8a5c", "#b0703a", "#b04a4a", "#888", "#c3cad3"

def fig1():
    out = ['<svg viewBox="0 0 680 184" width="680" xmlns="http://www.w3.org/2000/svg">',
           '<defs><marker id="r06f1arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#666"/></marker></defs>']
    # left panel: flip-flop
    out.append(T(12, 20, "Two good approaches, near-equal values", 12, weight="600"))
    out.append(T(12, 38, "critic: left 0.80, right 0.82", 11, "#666"))
    a = 0.05
    wl, wr = math.exp(0.80 / a), math.exp(0.82 / a)
    pl = wl / (wl + wr)
    x0, W = 132, 180
    rows = [("deterministic actor", 0.0, 52), ("SAC, α = 0.05", pl, 88)]
    for lab, p, y in rows:
        out.append(T(12, y + 15, lab, 11))
        if p > 0:
            out.append(R(x0, y, W * p, 22, LBLUE))
            out.append(T(x0 + W * p / 2, y + 15, f"left {100*p:.0f}%", 10, "#17385c", "middle"))
        out.append(R(x0 + W * p, y, W * (1 - p), 22, BLUE))
        out.append(T(x0 + W * p + W * (1 - p) / 2, y + 15, f"right {100*(1-p):.0f}%", 10, "#fff", "middle"))
    out.append(T(12, 136, "If the errors flip, the top row swings to", 11, RED))
    out.append(T(12, 150, "100% left and never tests the right again.", 11, RED))
    out.append(T(12, 168, "The bottom row keeps testing both sides.", 11, BLUE))
    out.append('<line x1="332" y1="10" x2="332" y2="178" stroke="#d8dee5" stroke-width="1"/>')
    # right panel: corridor and room, alpha = 0.1
    al = 0.1
    room = 1 + al * math.log(3)
    corr = al * math.log(math.exp(1 / al) + 2)
    out.append(T(346, 20, "The corridor and the room (α = 0.1)", 12, weight="600"))
    sx, sy = 372, 100
    out.append(f'<circle cx="{sx}" cy="{sy}" r="11" fill="#fff" stroke="#666" stroke-width="1.5"/>')
    out.append(T(sx, sy + 28, "start", 10, "#666", "middle"))
    # corridor: narrow channel between two walls
    cx0, cx1 = 440, 556
    out.append(R(cx0, 38, cx1 - cx0, 26, "#f6f1ec"))
    out.append(f'<line x1="{cx0}" y1="38" x2="{cx1}" y2="38" stroke="#4b5866" stroke-width="3"/>')
    out.append(f'<line x1="{cx0}" y1="64" x2="{cx1}" y2="64" stroke="#4b5866" stroke-width="3"/>')
    out.append(T((cx0 + cx1) / 2, 55, "corridor", 11, "#333", "middle", "600"))
    out.append(T(cx0 + 4, 79, "1 of 3 actions reaches the goal", 10, "#666"))
    # room: wide box
    out.append(R(cx0, 104, cx1 - cx0, 48, "#eef4fa", BLUE, 4))
    out.append(T((cx0 + cx1) / 2, 125, "room", 11, "#333", "middle", "600"))
    out.append(T((cx0 + cx1) / 2, 142, "3 of 3 reach the goal", 10, "#666", "middle"))
    out.append(f'<line x1="{sx+10}" y1="{sy-6}" x2="{cx0-4}" y2="54" stroke="#666" stroke-width="1.5" marker-end="url(#r06f1arr)"/>')
    out.append(f'<line x1="{sx+10}" y1="{sy+6}" x2="{cx0-4}" y2="126" stroke="#666" stroke-width="1.5" marker-end="url(#r06f1arr)"/>')
    vx = 568
    out.append(T(vx, 46, "plain reward 1", 10, "#666"))
    out.append(T(vx, 62, f"soft {corr:.5f}", 11, ORANGE, weight="600"))
    out.append(T(vx, 122, "plain reward 1", 10, "#666"))
    out.append(T(vx, 138, f"soft {room:.3f}", 11, ORANGE, weight="600"))
    out.append(T(346, 174, f"Plain reward: a tie. Soft values: the room wins by {room-corr:.3f}.", 11, "#333"))
    out.append("</svg>")
    return "\n".join(out)

def fig2():
    Q = [-1.0, 0.0, 2.0]; al = 1.0
    w = [math.exp(q / al) for q in Q]; Z = sum(w); p = [x / Z for x in w]
    EQ = sum(a * b for a, b in zip(p, Q)); H = -sum(a * math.log(a) for a in p)
    rows = [("greedy (TD3's argmax)", [0, 0, 1], 2.0, 0.0),
            ("best policy, ∝ exp(Q/α)", p, EQ, al * H),
            ("uniform", [1/3, 1/3, 1/3], sum(Q) / 3, al * math.log(3))]
    cols = [RED, LGREY, BLUE]
    out = ['<svg viewBox="0 0 680 170" width="680" xmlns="http://www.w3.org/2000/svg">']
    out.append(T(10, 18, "The policy step on the three grasps, α = 1", 12, weight="600"))
    x0, W = 176, 280
    out.append(T(x0, 36, "share of each action", 10, "#666"))
    vx0, S = 488, 60.0
    out.append(T(vx0, 36, "soft value = expected Q + α × entropy", 10, "#666"))
    for i, (lab, pp, eq, ah) in enumerate(rows):
        y = 44 + i * 37
        out.append(T(10, y + 15, lab, 11))
        x = x0
        for k in range(3):
            if pp[k] <= 0: continue
            wd = W * pp[k]
            out.append(R(x, y, wd, 22, cols[k]))
            if wd > 60:
                tc = "#fff" if k != 1 else "#333"
                out.append(T(x + wd / 2, y + 15, f"a{k+1} {100*pp[k]:.1f}%", 10, tc, "middle"))
            x += wd
        if i == 1:
            out.append(T(x0, y + 32, f"a1 {100*pp[0]:.1f}%", 10, RED))
            out.append(T(x0 + 50, y + 32, f"a2 {100*pp[1]:.1f}%", 10, "#666"))
        out.append(R(vx0, y, S * eq, 22, GREY))
        if ah > 0:
            out.append(R(vx0 + S * eq, y, S * ah, 22, ORANGE))
        tot = eq + ah
        out.append(T(vx0 + S * tot + 6, y + 15, f"{tot:.3f}", 11, "#17385c" if i == 1 else "#333", weight="700" if i == 1 else None))
    out.append(f'<line x1="{vx0}" y1="42" x2="{vx0}" y2="148" stroke="#d8dee5" stroke-width="1"/>')
    ly = 164
    lx = 10
    for col, s in [(RED, "a1 close now (Q −1)"), (LGREY, "a2 descend 1 cm (Q 0)"), (BLUE, "a3 shift right, descend (Q +2)")]:
        out.append(R(lx, ly - 9, 10, 10, col)); out.append(T(lx + 14, ly, s, 10, "#444")); lx += 158
    out.append(R(vx0, ly - 9, 10, 10, GREY)); out.append(T(vx0 + 14, ly, "expected Q", 10, "#444"))
    out.append(R(vx0 + 86, ly - 9, 10, 10, ORANGE)); out.append(T(vx0 + 100, ly, "α × entropy", 10, "#444"))
    out.append("</svg>")
    return "\n".join(out)

if __name__ == "__main__":
    which = sys.argv[1]
    print({"1": fig1, "2": fig2}[which]())
