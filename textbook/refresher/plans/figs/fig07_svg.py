"""Generate the two SVG figures of r07 (RLPD). Every plotted number is computed here,
except the book's measured critic outputs in fig 2 left (FG 7.2.2: a random 2-layer ReLU
network, 256 wide, with and without LayerNorm), which are copied from the chapter."""
import math, sys
from fig06_svg import T, R, BLUE, GREEN, ORANGE, RED, GREY, LGREY
from fig07_numbers import emin

def fig1():
    D = 1913
    X0, X1, Y0, Y1 = 74, 620, 152, 40          # x: 0..60,000 online transitions; y: 0..256 frames
    xs = lambda n: X0 + (X1 - X0) * n / 60000
    ys = lambda f: Y0 - (Y0 - Y1) * f / 256
    out = ['<svg viewBox="0 0 680 196" width="680" xmlns="http://www.w3.org/2000/svg">']
    out.append(T(X0, 18, "Demo frames in each 256-sample batch (your 1,913 demo frames)", 12, weight="600"))
    out.append(f'<line x1="{X0}" y1="{Y0}" x2="{X1}" y2="{Y0}" stroke="#666" stroke-width="1"/>')
    out.append(f'<line x1="{X0}" y1="{Y0}" x2="{X0}" y2="{Y1-6}" stroke="#666" stroke-width="1"/>')
    for f in (0, 64, 128, 192, 256):
        y = ys(f)
        out.append(f'<line x1="{X0-4}" y1="{y:.1f}" x2="{X0}" y2="{y:.1f}" stroke="#666" stroke-width="1"/>')
        out.append(T(X0 - 7, y + 3.5, str(f), 10, "#666", "end"))
        if f:
            out.append(f'<line x1="{X0}" y1="{y:.1f}" x2="{X1}" y2="{y:.1f}" stroke="#d8dee5" stroke-width="0.8" stroke-dasharray="3 3"/>')
    for n in range(0, 60001, 10000):
        x = xs(n)
        out.append(f'<line x1="{x:.1f}" y1="{Y0}" x2="{x:.1f}" y2="{Y0+4}" stroke="#666" stroke-width="1"/>')
        out.append(T(x, Y0 + 16, "0" if n == 0 else f"{n//1000}k", 10, "#666", "middle"))
    out.append(T((X0 + X1) / 2, Y0 + 34, "online transitions collected →", 10, "#666", "middle"))
    out.append(f'<text x="20" y="{(Y0+Y1)/2:.1f}" font-family="Noto Sans" font-size="10" fill="#666" text-anchor="middle" transform="rotate(-90 20 {(Y0+Y1)/2:.1f})">demo frames per batch</text>')
    pts = " ".join(f"{xs(n):.1f},{ys(256*D/(D+n)):.1f}" for n in list(range(0, 4000, 100)) + list(range(4000, 60001, 500)))
    out.append(f'<polyline points="{pts}" fill="none" stroke="{RED}" stroke-width="2"/>')
    out.append(f'<line x1="{xs(0):.1f}" y1="{ys(128):.1f}" x2="{X1}" y2="{ys(128):.1f}" stroke="{GREEN}" stroke-width="2.5"/>')
    out.append(T(X1, ys(128) - 8, "two buffers, 128 + 128: always 128", 11, GREEN, "end", "600"))
    out.append(T(xs(21000), ys(52), "one buffer, sampled uniformly", 11, RED, weight="600"))
    for n, lab, dx, anchor in [(1913, None, 0, "start"), (10000, "41 at 10k", 8, "start"), (55824, "8.5 at 55,824 (the whole lift run)", 0, "end")]:
        f = 256 * D / (D + n)
        out.append(f'<circle cx="{xs(n):.1f}" cy="{ys(f):.1f}" r="3.5" fill="{RED}"/>')
        if lab:
            yy = ys(f) - 9 if n == 55824 else ys(f) - 4
            out.append(T(xs(n) + dx, yy, lab, 10, RED, anchor))
    out.append(T(xs(1913) + 7, ys(128) - 5, "128 at 1,913 online (equal sizes)", 10, RED))
    out.append("</svg>")
    return "\n".join(out)

def fig2():
    out = ['<svg viewBox="0 0 680 230" width="680" xmlns="http://www.w3.org/2000/svg">']
    # left: log-log |Q| vs input scale
    out.append(T(10, 18, "LayerNorm caps the runaway", 12, weight="600"))
    X0, X1, Y0 = 70, 296, 182          # x decades 1..1000; y decades 0.1..1000, 40 px per decade
    xs = lambda s: X0 + (X1 - X0) * math.log10(s) / 3
    ys = lambda q: Y0 - 32 * (math.log10(q) + 1)
    out.append(f'<line x1="{X0}" y1="{Y0}" x2="{X1}" y2="{Y0}" stroke="#666" stroke-width="1"/>')
    out.append(f'<line x1="{X0}" y1="{Y0}" x2="{X0}" y2="{ys(1000)-4:.1f}" stroke="#666" stroke-width="1"/>')
    for q, lab in [(0.1, "0.1"), (1, "1"), (10, "10"), (100, "100"), (1000, "1000")]:
        y = ys(q)
        out.append(f'<line x1="{X0-4}" y1="{y:.1f}" x2="{X0}" y2="{y:.1f}" stroke="#666" stroke-width="1"/>')
        out.append(T(X0 - 7, y + 3.5, lab, 10, "#666", "end"))
    for s in (1, 10, 100, 1000):
        x = xs(s)
        out.append(f'<line x1="{x:.1f}" y1="{Y0}" x2="{x:.1f}" y2="{Y0+4}" stroke="#666" stroke-width="1"/>')
        out.append(T(x, Y0 + 16, str(s), 10, "#666", "middle"))
    out.append(T((X0 + X1) / 2, Y0 + 32, "input scale, along one direction", 10, "#666", "middle"))
    out.append(f'<text x="18" y="{(Y0+ys(1000))/2:.1f}" font-family="Noto Sans" font-size="10" fill="#666" text-anchor="middle" transform="rotate(-90 18 {(Y0+ys(1000))/2:.1f})">size of the critic output |Q|</text>')
    plain = [0.10, 1.08, 11.0, 110.6]       # FG 7.2.2, values are negative; magnitudes plotted
    ln = [0.30, 0.22, 0.21, 0.21]
    for vals, col, lab, ly, la in [(plain, RED, "plain ReLU critic", ys(110.6) - 10, "end"), (ln, BLUE, "with LayerNorm", ys(0.30) - 10, "start")]:
        pts = " ".join(f"{xs(s):.1f},{ys(v):.1f}" for s, v in zip((1, 10, 100, 1000), vals))
        out.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2"/>')
        for s, v in zip((1, 10, 100, 1000), vals):
            out.append(f'<circle cx="{xs(s):.1f}" cy="{ys(v):.1f}" r="3" fill="{col}"/>')
    out.append(T(xs(1000) - 4, ys(110.6) - 10, "plain ReLU: 10× farther, 10× larger", 10, RED, "end", "600"))
    out.append(T(xs(1000) + 5, ys(110.6) + 4, "110.6", 10, RED))   # magnitude (cold29)
    out.append(T(xs(1000), ys(0.21) - 9, "LayerNorm: stays near 0.2", 10, BLUE, "end", "600"))
    out.append('<line x1="340" y1="10" x2="340" y2="226" stroke="#d8dee5" stroke-width="1"/>')
    # right: expected min of M critics, unbiased independent errors
    out.append(T(356, 18, "A min over more critics sits further below the truth", 12, weight="600"))
    BX0, BW, Z0, SC = 404, 26, 52, 80.0     # bars hang down from y = Z0; SC px per sigma_err
    out.append(f'<line x1="{BX0-8}" y1="{Z0}" x2="{BX0 + 10*BW}" y2="{Z0}" stroke="#666" stroke-width="1"/>')
    out.append(T(BX0 - 12, Z0 + 3.5, "0", 10, "#666", "end"))
    for v in (-0.5, -1.0, -1.5):
        y = Z0 - SC * v
        out.append(f'<line x1="{BX0-8}" y1="{y:.1f}" x2="{BX0 + 10*BW}" y2="{y:.1f}" stroke="#d8dee5" stroke-width="0.8" stroke-dasharray="3 3"/>')
        out.append(T(BX0 - 12, y + 3.5, f"−{abs(v):.1f}", 10, "#666", "end"))
    out.append(T(664, 42, "M = critics in the min", 10, "#666", "end"))
    # HORIZONTAL axis label: a rotated label made Paged.js slice this SVG across a page break in the
    # full build (verifier, 2026-12-15). Never rotate text in this panel.
    out.append(T(350, 42, "bias, in units of one critic’s error", 10, "#666", "start"))
    for M in range(1, 11):
        e = emin(M, n=40000)
        x = BX0 + (M - 1) * BW + 4
        col = BLUE if M == 2 else (RED if M == 10 else LGREY)
        if e < -1e-6:
            out.append(R(x, Z0, BW - 8, -SC * e, col))
        if M in (2, 10):
            out.append(T(x + (BW - 8) / 2, Z0 - SC * e + 12, f"{e:.2f}".replace("-", "\u2212"), 10, col, "middle", "600"))
        out.append(T(x + (BW - 8) / 2, 220, str(M), 10, "#666", "middle"))
    out.append(T(BX0 - 4, 189, "M = 2: RLPD’s random pair", 10, BLUE, weight="600"))
    out.append(T(BX0 - 4, 202, "(Card 5’s twin-critic min)", 10, BLUE))
    out.append(T(BX0 + 9 * BW + 14, 200, "min of all 10", 10, RED, "end", "600"))
    out.append("</svg>")
    return "\n".join(out)

if __name__ == "__main__":
    print({"1": fig1, "2": fig2}[sys.argv[1]]())
