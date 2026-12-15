#!/usr/bin/env python3
"""Every number in the gentle Chapter 8 plan (plans/ch08.md), computed and checked.
Run: python3 textbook/gentle/plans/ch08_numbers.py      (numpy only; no scipy needed)

Canonical mug toy (GENTLE.md, Field Guide 8.2.3): six demos -1.2 -1.0 -0.8 +0.8 +1.0 +1.2,
mug body = band |a| < 0.6.

PROPOSED toy conventions for iterative refinement (for the unifier):
  noise level s runs 1 (pure noise) -> 0 (finished action), K equal steps: s = 1, (K-1)/K, ..., 1/K;
  noisy action x = (1 - s)*a + s*z  with z ~ N(0,1), a = one of the six demos, equally likely;
  a PERFECT network's guess a_hat(x, s) = weighted average of the demos, weight of demo a_i
      proportional to exp(-(x - (1 - s)*a_i)^2 / (2 s^2))   (at s = 1 all weights are 1/6);
  update: x <- x + (a_hat - x) / (steps left)  (= one Euler step of the straight-line flow, Ch10).
"""
from math import erf, sqrt, exp, log, pi
import numpy as np

Phi = lambda x: 0.5 * (1 + erf(x / sqrt(2)))          # standard normal CDF
phi = lambda x: exp(-x * x / 2) / sqrt(2 * pi)         # standard normal density
DEMOS = np.array([-1.2, -1.0, -0.8, 0.8, 1.0, 1.2])
hr = lambda t: print("\n=== " + t)

# ---------------------------------------------------------------- 1. one-sided world (8.1)
hr("1. Right swings only (8.1): the Gaussian works")
R = DEMOS[3:]
mR = R.mean(); vR = ((R - mR) ** 2).mean(); sR = sqrt(vR)
print(f"mean = (0.8 + 1.0 + 1.2)/3 = 3.0/3 = {mR:.4f}")
print(f"variance = (0.04 + 0.00 + 0.04)/3 = 0.08/3 = {vR:.4f};  sd = {sR:.4f}")
print(f"mug edge: (0.6 - 1.0)/{sR:.4f} = {(0.6 - mR)/sR:.3f} wobble-widths; P(a < 0.6) = {100*Phi((0.6 - mR)/sR):.2f}%")
for z in [1.0, -1.0]:
    print(f"KE1 one-sided: z = {z:+.1f} -> a = 1.0 + 0.163 x ({z:+.1f}) = {1.0 + 0.163*z:.4f}")

# ---------------------------------------------------------------- 2. two-sided fit (8.2)
hr("2. All six demos (8.2): canonical fit")
mu = DEMOS.mean(); sq = (DEMOS - mu) ** 2; var = sq.mean(); sd = sqrt(var)
print(f"sum = {abs(DEMOS.sum()):.4f} -> mean = {abs(mu):.4f}")
print(f"squared deviations {[round(float(v), 2) for v in sq]} sum {sq.sum():.2f}; variance = 6.16/6 = {var:.4f}; sd = {sd:.4f}")
e = 0.6 / sd
print(f"edge = 0.6/1.0132 = {e:.4f}; Phi({e:.4f}) = {Phi(e):.4f}; Phi(-{e:.4f}) = 1 - {Phi(e):.4f} = {1-Phi(e):.4f}")
print(f"in mug = {Phi(e):.4f} - {1-Phi(e):.4f} = 2 x 0.7231 - 1 = {2*0.7231-1:.4f} (exact {2*Phi(e)-1:.5f}) -> 44.6%")
print(f"safe   = 1 - 0.4462 = {1-0.4462:.4f}")
for z in [0.5, 1.0]:
    a = 1.0132 * z
    print(f"KE1 fitted: z = {z:+.1f} -> a = 0.0 + 1.0132 x {z:.1f} = {a:.4f}  in mug: {abs(a) < 0.6}")
print("single-guess loss table (average squared error over the six demos):")
for m in [0.0, 0.5, 1.0]:
    d2 = (DEMOS - m) ** 2
    print(f"  guess {m:+.1f}: " + " + ".join(f"{v:.2f}" for v in d2) + f" = {d2.sum():.2f}; /6 = {d2.mean():.4f}")
print("closed form 1.0267 + m^2 at m = 0, 0.5, 0.8, 1.0, 1.2:", [round(float(var + m * m), 4) for m in [0, .5, .8, 1, 1.2]])
for s in [1.0132, 2.0]:
    print(f"pitfall, sigma = {s}: in mug {100*(2*Phi(0.6/s)-1):.1f}%, beyond |a|>1.4 {100*2*(1-Phi(1.4/s)):.1f}%")

# ---------------------------------------------------------------- 3. chunks (8.3)
hr("3. Chunks (8.3)")
print("30 x 12 =", 30 * 12, "; 30 steps at 30 Hz =", 30 / 30, "s; at 20 Hz =", 30 / 20, "s; 2 x 2 x 2 =", 8)
print("latency illustration: 100 ms per query / 1000 ms of motion =", 100 / 1000)
for n in [2, 3, 30]:
    same = 2 * 0.5 ** n
    print(f"per-step bins, {n}-step chunk: one side throughout {100*same:.8f}%, switches side {100*(1-same):.8f}%")

# ---------------------------------------------------------------- 4. refinement (8.4-8.5)
def weights(x, s, D=DEMOS):
    if s >= 1.0:
        return np.ones(len(D)) / len(D)
    x = np.atleast_1d(x); Dm = D.reshape(len(D), -1)
    lw = -((x - (1 - s) * Dm) ** 2).sum(axis=1) / (2 * s * s)
    w = np.exp(lw - lw.max()); return w / w.sum()

def run(z, K, D=DEMOS):
    x = np.array(z, float); rows = []
    Dm = D.reshape(len(D), -1)
    for k in range(K):
        s = 1 - k / K; left = K - k
        w = weights(x, s, D); g = w @ Dm
        g = g if x.ndim else float(g[0])
        xn = x + (g - x) / left
        rows.append((k + 1, s, left, x, g, xn, w)); x = xn
    return x, rows

hr("4a. Worked example (8.5.1): z = +0.30, four steps")
for (st, s, left, x, g, xn, w) in run(0.30, 4)[1]:
    print(f"  step {st}: noise {s:.2f}  candidate {x:+.4f}  guess {g:+.4f}  right share {100*w[3:].sum():5.1f}%  "
          f"move ({g:+.4f} - {x:+.4f})/{left} = {(g-x)/left:+.4f}  -> {xn:+.4f}")
hr("4b. Second draw: z = -0.40, four steps")
for (st, s, left, x, g, xn, w) in run(-0.40, 4)[1]:
    print(f"  step {st}: candidate {x:+.4f}  guess {g:+.4f}  left share {100*w[:3].sum():5.1f}%  -> {xn:+.4f}")
hr("4c. One jump (K = 1): guess at noise 1 is the plain average")
for z in [0.30, -0.40]:
    print(f"  z = {z:+.2f}: {z:+.2f} + (0.000 - ({z:+.2f}))/1 = {run(z, 1)[0]:+.4f}")
hr("4d. Share of samples ending in the mug, perfect network (exact, via the z threshold)")
def final(z, K): return run(z, K)[0]
for K in [2, 3, 4, 5, 10]:
    lo, hi = 0.0, 6.0
    for _ in range(100):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if final(mid, K) < 0.6 else (lo, mid)
    print(f"  K = {K:2d}: draws with |z| < {lo:.4f} end in the mug -> {100*(2*Phi(lo)-1):.2f}%")
print("  K =  1: 100% (every draw ends at 0.0)")
hr("4e. Figure g08f7 paths (four steps) and K = 10 endpoints")
for z in [-1.6, -0.9, -0.4, 0.05, 0.3, 0.9, 1.6]:
    xs = [z] + [r[5] for r in run(z, 4)[1]]
    print(f"  z = {z:+.2f}: " + " ".join(f"{v:+.3f}" for v in xs) + f"   (ten steps: {final(z, 10):+.3f})")
hr("4f. Figure g08f6: the two machines")
for z in [-1.5, -1.0, -0.5, -0.1, 0.1, 0.5, 1.0, 1.5]:
    print(f"  z = {z:+.1f}: Gaussian machine {1.0132*z:+.3f} | ten-step machine {final(z, 10):+.3f}")
hr("4g. Two-step chunk (8.5): draws that start as chimeras end coupled")
D2 = np.array([[d, d] for d in DEMOS])
for z in [[-0.50, 0.70], [0.30, -0.20]]:
    out, rows = run(z, 4, D2)
    path = " -> ".join(f"({r[3][0]:+.3f},{r[3][1]:+.3f})" for r in rows)
    print(f"  z = ({z[0]:+.2f},{z[1]:+.2f}): {path} -> ({out[0]:+.3f},{out[1]:+.3f})")
rng = np.random.default_rng(1)
Z = rng.normal(size=(5000, 2))
F = np.array([run(z, 4, D2)[0] for z in Z])
print(f"  5,000 draws, four steps: chunks whose two steps are on opposite sides = {100*np.mean(np.sign(F[:,0]) != np.sign(F[:,1])):.2f}%")

# ---------------------------------------------------------------- 5. the price (8.6)
hr("5. Scoring (8.6)")
for a in [1.0, 0.0]:
    w_ = a / 1.0132
    lp = -0.5 * w_ * w_ - log(1.0132) - 0.5 * log(2 * pi)
    print(f"  Gaussian, a = {a}: distance {w_:.3f} widths; -0.5 x {w_:.3f}^2 = {-0.5*w_*w_:.3f}; "
          f"-ln(1.0132) = {-log(1.0132):.3f}; -0.5 ln(2 pi) = {-0.5*log(2*pi):.3f}; log-density {lp:.3f}; density {exp(lp):.3f}")
print(f"  ratio density(0.0)/density(1.0) = {exp(-0.5*log(2*pi)-log(1.0132)) / exp(-0.5/1.0132**2 - log(1.0132) - 0.5*log(2*pi)):.2f}")
x = 0.30; total = 1.0; h = 1e-6
for k in range(4):
    s = 1 - k / 4; left = 4 - k
    f = lambda y: y + (float(weights(y, s) @ DEMOS) - y) / left
    st = (f(x + h) - f(x - h)) / (2 * h); total *= st
    print(f"  four-step machine, step {k+1}: stretch {st:.3f}"); x = f(x)
print(f"  product = {total:.3f}; density of output {x:.3f} = phi(0.3)/{total:.3f} = {phi(0.3):.4f}/{total:.3f} = {phi(0.3)/total:.3f}")
