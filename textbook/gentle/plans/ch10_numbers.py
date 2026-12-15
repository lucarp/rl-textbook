#!/usr/bin/env python3
"""Every number in the gentle Chapter 10 plan (plans/ch10.md): flow matching on the mug toy.
Run: python3 textbook/gentle/plans/ch10_numbers.py        (numpy + stdlib; about 30 s)

Model. Straight-line flow matching: point = (1 - u)*z + u*a, target arrow = a - z,
z ~ N(0, 1), a = one of the six canonical mug demos (GENTLE.md), equally likely.
A perfectly trained network outputs the weighted average arrow of all lines through
(point, u). The line to demo d passes through x at flow time u only if its draw was
(x - u*d)/(1 - u)  (the "needed draw"); its weight is the bell height exp(-draw^2/2)
(the draw's "plausibility", Chapter 9's word). Flow time u = 1 - (Chapter 8's noise level).
"""
import math
from math import erf, sqrt, exp, log, pi, sin, cos
from statistics import NormalDist
from decimal import Decimal, ROUND_HALF_UP
import numpy as np

D = np.array([-1.2, -1.0, -0.8, 0.8, 1.0, 1.2])            # binding: six demos
Phi = lambda x: 0.5 * (1 + erf(x / sqrt(2)))
phi = lambda z: exp(-z * z / 2) / sqrt(2 * pi)
r4 = lambda v: float(Decimal(str(v)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))
hr = lambda t: print("\n== " + t)


def probs(x, u, prior=None):
    nd = (x - u * D) / (1 - u)                               # needed draw per demo
    lw = -nd ** 2 / 2 + (np.log(prior) if prior is not None else 0)
    p = np.exp(lw - lw.max())
    return nd, p / p.sum()


def guess(x, u, prior=None):
    return float((probs(x, u, prior)[1] * D).sum())


def arrow(x, u, prior=None):                                 # what a perfect network outputs
    nd, p = probs(x, u, prior)
    return float((p * (D - nd)).sum())


def euler(z, K, prior=None, trace=False):
    x, rows = z, []
    for k in range(K):
        u = k / K; g = guess(x, u, prior); v = arrow(x, u, prior)
        rows.append((k + 1, u, x, g, v, v / K, x + v / K)); x += v / K
    return (x, rows) if trace else x


def zcross(K, level, prior=None):                            # z -> output is monotone in 1-D
    lo, hi = -6.0, 6.0
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if euler(mid, K, prior) < level else (lo, mid)
    return (lo + hi) / 2


def euler_vec(z, K, prior=None):                             # vectorised, for Monte Carlo
    x = z.copy()
    for k in range(K):
        u = k / K
        nd = (x[:, None] - u * D[None, :]) / (1 - u)
        lw = -nd ** 2 / 2 + (np.log(prior)[None, :] if prior is not None else 0)
        lw -= lw.max(axis=1, keepdims=True); p = np.exp(lw); p /= p.sum(axis=1, keepdims=True)
        x = x + (p * (D[None, :] - nd)).sum(axis=1) / K
    return x


def path(z, prior=None, n=2000, every=100):
    x, pts = z, [(0.0, z)]
    for k in range(n):
        x += arrow(x, k / n, prior) / n
        if (k + 1) % every == 0:
            pts.append(((k + 1) / n, x))
    return pts


hr("0. Canonical mug numbers (GENTLE.md)")
var = float(((D - D.mean()) ** 2).mean()); sd = sqrt(var)
print(f"mean {abs(D.mean()):.4f}; variance 6.16/6 = {var:.4f}; sd {sd:.4f}; "
      f"in mug 2*Phi({0.6/sd:.4f}) - 1 = 2*{Phi(0.6/sd):.4f} - 1 = {2*Phi(0.6/sd)-1:.4f} -> 44.6%")

hr("1. Section 10.1: two roads for the draw -0.5 and the demo +1.0 (x-axis = share of the demo)")
fd = lambda s: s * 1.0 + sqrt(max(0.0, 1 - s * s)) * (-0.5)   # Chapter 9: signal^2 + noise^2 = 1
ff = lambda s: s * 1.0 + (1 - s) * (-0.5)                    # Chapter 10: signal + noise = 1
for s in [0, 0.28, 0.6, 0.96, 1.0]:
    print(f"share {s:.2f}: Ch9 mix {s:.2f}*1.0 + {sqrt(1-s*s):.2f}*(-0.5) = {fd(s):+.3f} | "
          f"flow mix {s:.2f}*1.0 + {1-s:.2f}*(-0.5) = {ff(s):+.3f}")
y, ch = -0.5, [(0.0, -0.5)]
for k in range(3):
    s = k / 3; slope = 1.0 + 0.5 * s / sqrt(1 - s * s); y += slope / 3; ch.append(((k + 1) / 3, y))
    print(f"Ch9 road, big step {k+1}: direction read at share {s:.3f} = {slope:.4f}; lands {y:+.4f} "
          f"(road is at {fd((k+1)/3):+.4f})")
print(f"flow road, three big steps of 1/3 x 1.5 = 0.5: {[round(ff(s),3) for s in (0, 1/3, 2/3, 1)]}")

hr("2. Section 10.2: one training line, noise -0.5 -> right swing +1.0")
z0, a0 = -0.5, 1.0
for u in [0, 0.25, 0.5, 0.75, 1.0]:
    print(f"flow time {u:.2f}: {1-u:.2f} x (-0.5) + {u:.2f} x 1.0 = {(1-u)*z0:+.3f} + {u*a0:.3f} = {(1-u)*z0+u*a0:+.3f}")
print("each 0.25 of flow time moves the point 0.375; 0.375 / 0.25 = 1.5 = 1.0 - (-0.5)")
print(f"training step at flow time 0.5: point 0.25, target 1.5, output 1.1: gap {1.1-1.5:+.2f}, "
      f"loss {(1.1-1.5)**2:.2f}, gradient 2 x gap = {2*(1.1-1.5):+.2f}")
print(f"wrong try, regress demo from noise: for any draw the six demos are equally likely partners; "
      f"best single answer = their average = {D.mean():+.3f}")

hr("3. Section 10.3: squared error's best single answer is the average (targets 1.5 and -2.5)")
for c in [1.5, 0.0, -0.5, -1.0]:
    print(f"answer {c:+.1f}: (({c:+.1f} - 1.5)^2 + ({c:+.1f} + 2.5)^2) / 2 = {((c-1.5)**2+(c+2.5)**2)/2:.3f}")

hr("4. Section 10.3: six lines through the point 0.25 at flow time 0.5 (4-dp hand arithmetic)")
sw = sa = sd_ = 0.0
for d in D:
    nd = r4((0.25 - 0.5 * d) / 0.5); pl = r4(exp(-nd * nd / 2)); ar = r4(d - nd)
    pa, pdm = r4(pl * ar), r4(pl * d); sw += pl; sa += pa; sd_ += pdm
    print(f"demo {d:+.1f}: needed draw (0.25 - 0.5 x ({d:+.1f}))/0.5 = {nd:+.2f} | plausibility "
          f"exp(-{nd*nd:.2f}/2) = {pl:.4f} | arrow {d:+.1f} - ({nd:+.2f}) = {ar:+.2f} | "
          f"plaus x arrow {pa:+.4f} | plaus x demo {pdm:+.4f}")
sw, sa, sd_ = r4(sw), r4(sa), r4(sd_)
print(f"sums: plausibility {sw:.4f}; plaus x arrow {sa:+.4f}; plaus x demo {sd_:+.4f}")
print(f"average arrow {sa:+.4f}/{sw:.4f} = {r4(sa/sw):+.4f};  right share "
      f"(0.9560+0.8825+0.7827)/{sw:.4f} = {r4(2.6212/sw):.4f}")
g = r4(sd_ / sw)
print(f"guess {sd_:+.4f}/{sw:.4f} = {g:+.4f}; distance to go {g:+.4f} - 0.25 = {r4(g-0.25):+.4f}; "
      f"/ flow time left 0.5 = {r4((g-0.25)/0.5):+.4f}   (exact {arrow(0.25,0.5):+.4f})")
print(f"average pull on an output of 1.1 = 2 x (1.1 - {arrow(0.25,0.5):.4f}) = {2*(1.1-arrow(0.25,0.5)):+.4f} (pushes it down)")
print(f"at flow time 0, any point x: guess = average of demos = {guess(0.3,0.0):+.4f}; arrow = -x")

hr("5. Section 10.3: the averaged arrows carry noise to the demos (exact paths, 2000 tiny steps)")
print("sixth boundaries of the bell, Phi^-1(k/6):", [round(NormalDist().inv_cdf(k / 6), 4) for k in range(1, 6)])
for z in [-1.8, -1.2, -0.7, -0.5, -0.25, 0.3, 0.7, 1.2, 1.8]:
    p = path(z)
    print(f"draw {z:+.2f}: " + " ".join(f"{a:+.2f}" for u, a in p[::4]) + f"  (u = 0, .2, ..., 1) -> ends {p[-1][1]:+.3f}")
zz = np.random.default_rng(0).standard_normal(200_000)
aa = euler_vec(zz, 1000)
print("1000 tiny steps, share landing on each demo:", [round(float(np.mean(np.abs(aa - d) < 0.05)), 3) for d in D],
      f"; in mug {float(np.mean(np.abs(aa) < 0.6)):.4f}")

hr("6. Section 10.4: Chapter 8's draw +0.30, four Euler steps, read as arrows")
x, rows = euler(0.30, 4, trace=True)
for (k, u, xx, gg, v, mv, xn) in rows:
    print(f"step {k}: flow time {u:.2f} (Ch8 noise level {1-u:.2f}) | at {xx:+.4f} | guess {gg:+.4f} | "
          f"arrow ({gg:+.4f} - ({xx:+.4f}))/{1-u:.2f} = {v:+.4f} | move 0.25 x arrow = {mv:+.4f} | "
          f"Ch8 form (guess - at)/{4-k+1} = {(gg-xx)/(4-k+1):+.4f} | next {xn:+.4f}")
print(f"lands {x:+.4f}; exact path from +0.30 ends {path(0.30)[-1][1]:+.3f}")
x5, _ = euler(-0.5, 4, trace=True)
print(f"for the record, draw -0.5 with four steps lands {x5:+.4f}; its exact path ends {path(-0.5)[-1][1]:+.3f}")

hr("7. Section 10.4: how many steps keep samples out of the mug (exact; Monte Carlo check)")
zz = np.random.default_rng(0).standard_normal(1_000_000)
print(f"K=1: draw +0.30 -> {euler(0.30,1):+.4f}; draw -1.3 -> {euler(-1.3,1):+.4f}; every draw lands on 0.0 "
      f"(MC in mug {float(np.mean(np.abs(euler_vec(zz,1)) < 0.6)):.4f})")
for K in [2, 3, 4, 5, 10]:
    zc = zcross(K, 0.6)
    print(f"K={K}: draws with |z| < {zc:.4f} end in the mug: {100*(2*Phi(zc)-1):.2f}% "
          f"(MC {100*float(np.mean(np.abs(euler_vec(zz,K)) < 0.6)):.2f}%)")

hr("8. Section 10.5: scoring the action 0.869 (stretch accounting along the +0.30 run)")
x, prod, ls, w = 0.30, 1.0, 0.0, 0.01
for k in range(4):
    u = k / 4; e = 1e-6
    sl = (arrow(x + e, u) - arrow(x - e, u)) / (2 * e); s = 1 + sl / 4
    print(f"step {k+1}: at {x:+.4f} | slope of the arrow {sl:+.4f} | stretch 1 + 0.25 x slope = {s:.4f} | "
          f"log {log(s):+.4f} | interval width {w:.5f} -> {w*s:.5f}")
    prod *= s; ls += log(s); w *= s; x += arrow(x, u) / 4
print(f"total stretch {prod:.4f}; sum of logs {ls:+.4f}")
print(f"bell at the draw 0.30: {phi(0.30):.4f} (log {log(phi(0.30)):+.4f}); density at {x:.4f} = "
      f"{phi(0.30):.4f}/{prod:.4f} = {phi(0.30)/prod:.4f}; log = {log(phi(0.30)):+.4f} - ({ls:+.4f}) = {log(phi(0.30))-ls:+.4f}")
zz = np.random.default_rng(3).standard_normal(4_000_000); aa = euler_vec(zz, 4)
print(f"Monte Carlo: share of 4M samples within 0.005 of {x:.4f} / 0.01 = {float(np.mean(np.abs(aa-x) < 0.005))/0.01:.4f}")
print(f"contrast, Chapter 8's Gaussian at 0.869: -0.5 ln(2 pi x {var:.4f}) - 0.869^2/(2 x {var:.4f}) = "
      f"{-0.5*log(2*pi*var):.4f} {-(0.869**2)/(2*var):+.4f} = {-0.5*log(2*pi*var)-(0.869**2)/(2*var):.4f}")

hr("9. Section 10.5: the bill for one LeHome chunk (Field Guide 10.6.1 arithmetic)")
n = 30 * 12; lp = n * 10; chn = 5 * lp; mb = 256 * chn; ga = 5 * 256
print(f"30 x 12 = {n}; x 10 steps = {lp:,}; x 5 (old policy once + 4 epochs) = {chn:,}; "
      f"x 256 chunks = {mb:,}; Gaussian 5 x 256 = {ga:,}; ratio {mb//ga:,}")

hr("10. Section 10.6: weighted regression, ch13 plan's PROPOSED advantages, temperature 1")
A = np.array([-0.9, -0.2, 0.1, 0.6, 1.8, 0.3]); W = np.exp(A)
print("weights e^A:", " ".join(f"{d:+.1f}:{wi:.4f}" for d, wi in zip(D, W)), f"| sum {W.sum():.4f}")
print("data shares:", " ".join(f"{s:.3f}" for s in W / W.sum()), f"| right {W[3:].sum()/W.sum():.4f}")
zz = np.random.default_rng(5).standard_normal(400_000); aa = euler_vec(zz, 1000, W)
print("weighted flow, share landing on each demo:", [round(float(np.mean(np.abs(aa - d) < 0.05)), 3) for d in D],
      f"| right {1-Phi(zcross(1000,0.0,W)):.4f}")
for z in (-0.5, 0.30):
    print(f"draw {z:+.2f}: unweighted exact {path(z)[-1][1]:+.3f} -> weighted exact {path(z, W)[-1][1]:+.3f}")
print(f"weighted guess at flow time 0: {guess(0.0, 0.0, W):+.4f}")

hr("11. Figure coordinates")
px = lambda u: 70 + 520 * u; py = lambda a: 150 - 55 * a
P = lambda x0, s, a: (x0 + 240 * s, 230 - (a + 0.8) * 190 / 2.4)
print("g10f2 left road:", " ".join("%.0f,%.0f" % P(40, s, fd(s)) for s in np.linspace(0, 1, 21)))
print("g10f2 left chords:", " ".join("%.0f,%.0f" % P(40, s, a) for s, a in ch))
print("g10f2 left Ch9 level dots:", " ".join("%.0f,%.0f" % P(40, s, fd(s)) for s in (0.28, 0.6, 0.96)),
      "| target", "%.0f,%.1f" % P(40, 1, 1.0))
print("g10f2 right line + chord dots:", " ".join("%.0f,%.0f" % P(380, s, ff(s)) for s in (0, 1/3, 2/3, 1)))
print("g10f3/g10f4 mapping x = 70 + 520u, y = 150 - 55a; mug band y", py(0.6), "to", py(-0.6),
      "; demo y", [round(py(d), 1) for d in D])
nd = (0.25 - 0.5 * D) / 0.5; pl = np.exp(-nd ** 2 / 2)
for d, zz_, p in zip(D, nd, pl):
    print(f"g10f3 line draw {zz_:+.1f} -> demo {d:+.1f}: ({px(0):.0f},{py(zz_):.1f}) to ({px(1):.0f},{py(d):.1f}); "
          f"stroke {0.6+3*p:.1f}")
v = arrow(0.25, 0.5)
print(f"g10f3 crossing ({px(.5):.0f},{py(.25):.1f}); averaged arrow to ({px(.65):.0f},{py(.25+.15*v):.1f})")
for z in [-1.8, -1.2, -0.7, -0.5, -0.25, 0.3, 0.7, 1.2, 1.8]:
    print(f"g10f4 path {z:+.2f}: " + " ".join(f"{px(u):.0f},{py(a):.0f}" for u, a in path(z)))
print("g10f4 four-step chords from +0.30:", " ".join(f"{px(u):.0f},{py(a):.0f}" for (_, u, a, *_r) in rows),
      f"{px(1):.0f},{py(0.8691):.0f}")
print("g10f4 bell:", " ".join(f"{66-40*exp(-a*a/2):.0f},{py(a):.0f}" for a in np.arange(-2.2, 2.21, 0.2)),
      "| sixth ticks y", [round(py(NormalDist().inv_cdf(k / 6)), 1) for k in range(1, 6)])
q = lambda a: 130 - 45 * a
print("g10f5 left (x = 30 + 250u, y = 130 - 45a): one-step lines", [(30, round(q(z), 1), 280, 130) for z in (-1.8, -1.2, -0.5, 0.3, 0.7, 1.8)],
      "| mug band y", q(0.6), "to", q(-0.6), "| demo y", [round(q(d), 1) for d in D])
print("g10f5 right bars (baseline 220, 1.7 px per %):",
      [(K, f, round(220 - 1.7 * f, 1), round(1.7 * f, 1)) for K, f in
       [(1, 100.0), (2, 52.07), (3, 18.99), (4, 7.63), (5, 3.04), (10, 0.04)]], "| Gaussian y", round(220 - 1.7 * 44.6, 1))
print("g10f6 interval widths x 20000 px:", [round(wd * 20000) for wd in (0.01, 0.0075, 0.00612, 0.00834, 0.00283)])
