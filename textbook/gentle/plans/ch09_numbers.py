#!/usr/bin/env python3
"""Every number in the gentle Chapter 9 plan (diffusion on the mug toy). Pure numpy + stdlib.
Run: python3 ch09_numbers.py"""
import math
from statistics import NormalDist
import numpy as np

DEMOS = np.array([-1.2, -1.0, -0.8, 0.8, 1.0, 1.2])          # canonical mug demos (GENTLE.md)
LEVELS = {"pure": (0.0, 1.0), "heavy": (0.28, 0.96),           # PROPOSED toy levels:
          "medium": (0.6, 0.8), "light": (0.96, 0.28)}         # (signal share, noise share), s^2+n^2=1
nd = NormalDist()

def ideal(x, s, n):
    """Best possible guess of the clean action (posterior mean, equal demo weights)."""
    d = (x - s * DEMOS) / n                  # the draw each demo would have needed
    p = np.exp(-d * d / 2)                   # plausibility of that draw
    return float((p * DEMOS).sum() / p.sum())

def table(x, s, n, nd_=3):
    d = (x - s * DEMOS) / n; p = np.exp(-d * d / 2); w = p / p.sum()
    print(f"   noisy {x}, signal {s}, noise {n}")
    print("   demo | sits at | needed draw | plausibility | weight")
    for a, dd, pp, ww in zip(DEMOS, d, p, w):
        print(f"   {a:+.1f} | {s*a:+.3f}  | {dd:+.3f}      | {pp:.{nd_+1}f}       | {ww:.3f}")
    print(f"   sum plaus {p.sum():.4f}; left share {w[:3].sum():.4f}; right share {w[3:].sum():.4f}")
    g = float((w * DEMOS).sum()); e = float((w * d).sum())
    print(f"   best clean guess {g:+.4f}; best noise guess (weighted needed draws) {e:+.4f}; "
          f"check (x - s*g)/n = {(x - s*g)/n:+.4f}")
    return g

def cos_abar(t): return math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
N = 100
betas = np.array([min(1 - cos_abar((i + 1) / N) / cos_abar(i / N), 0.999) for i in range(N)])
ABAR = np.concatenate([[1.0], np.cumprod(1 - betas)])         # ABAR[k], k = 0..100

def ideal_vec(x, s, n):
    d = (x[:, None] - s * DEMOS[None, :]) / n
    lp = -d * d / 2; lp -= lp.max(axis=1, keepdims=True); p = np.exp(lp)
    return (p * DEMOS).sum(1) / p.sum(1)

def levels_for(K): return [round(100 - i * 100 / K) for i in range(K)] + [0]

def ddim_cos(z, K):
    x = z.copy(); lv = levels_for(K)
    for k, k2 in zip(lv[:-1], lv[1:]):
        s, n = math.sqrt(ABAR[k]), math.sqrt(1 - ABAR[k]); s2, n2 = math.sqrt(ABAR[k2]), math.sqrt(1 - ABAR[k2])
        g = ideal_vec(x, s, n); e = (x - s * g) / n; x = s2 * g + n2 * e
    return x

def toy_trace(x, fresh=None):
    """pure -> medium -> light -> clean. fresh=None: DDIM rule. fresh=[z1,z2]: DDPM rule."""
    path = [(0.0, 1.0), (0.6, 0.8), (0.96, 0.28), (1.0, 0.0)]; out = []
    for i, ((s, n), (s2, n2)) in enumerate(zip(path[:-1], path[1:])):
        g = ideal(x, s, n); e = (x - s * g) / n
        if fresh is None or n2 == 0:
            x2 = s2 * g + n2 * e; keep, fr, z = n2, 0.0, 0.0
        else:
            r = 0.0 if s == 0 else (n2 / s2) / (n / s)
            keep, fr, z = n2 * r, n2 * math.sqrt(1 - r * r), fresh[i]
            x2 = s2 * g + keep * e + fr * z
        out.append((x, g, e, keep, fr, x2)); x = x2
    return x, out

print("== 1. Canonical mug numbers")
mu = DEMOS.mean(); var = ((DEMOS - mu) ** 2).mean()
print(f"   mean {abs(mu):.4f}; variance {var:.4f}; sd {math.sqrt(var):.4f}; "
      f"in-mug mass 2*Phi(0.5922)-1 = 2*{nd.cdf(0.6/math.sqrt(var)):.4f}-1 = {2*nd.cdf(0.6/math.sqrt(var))-1:.4f}")

print("\n== 2. Schedules")
print(f"   cosine (squaredcos_cap_v2), 100 levels: abar_50 {ABAR[50]:.4f}; signal {math.sqrt(ABAR[50]):.4f}; noise {math.sqrt(1-ABAR[50]):.4f}; abar_100 {ABAR[100]:.2e}")
for s in (0.96, 0.6, 0.28):
    k = int(np.argmin(np.abs(np.sqrt(ABAR) - s)))
    print(f"   toy signal share {s}: nearest cosine level {k} (signal {math.sqrt(ABAR[k]):.4f}, noise {math.sqrt(1-ABAR[k]):.4f})")
bl = np.linspace(1e-4, 0.02, 1000); al = np.cumprod(1 - bl)
print(f"   linear 1000 levels: abar_100 {al[99]:.4f}, abar_500 {al[499]:.4f} (noise share {math.sqrt(1-al[499]):.4f}), abar_1000 {al[999]:.5f}")

print("\n== 3. Forward mix of the demo +1.0 with the draw -0.5, and spread per level")
for nm, (s, n) in LEVELS.items():
    print(f"   {nm:6s}: {s}*1.0 + {n}*(-0.5) = {s:.3f} {n*-0.5:+.3f} = {s - 0.5*n:+.3f};  "
          f"spread sqrt({s*s:.4f}*{var:.4f} + {n*n:.4f}) = {math.sqrt(s*s*var + n*n):.4f}")
print(f"   same noisy value from demo -1.0 and draw +1.0 at medium: 0.6*(-1.0) + 0.8*1.0 = {0.6*-1+0.8*1:.3f}")
print(f"   standard draw: P(|z|<1) {2*nd.cdf(1)-1:.3f}, P(|z|<2) {2*nd.cdf(2)-1:.3f}")

print("\n== 4. Training example: input 0.2 at medium, label -0.5, half-trained output -0.3")
print(f"   loss (-0.5 - (-0.3))^2 = (-0.2)^2 = {(-0.5+0.3)**2:.4f}")
print(f"   noise -> clean conversion: (0.2 - 0.8*(-0.5))/0.6 = (0.2 + 0.4)/0.6 = {(0.2+0.4)/0.6:.4f}")
g = table(0.2, 0.6, 0.8)

print("\n== 5. Best-guess table (noisy value -> best clean guess)")
xs = [-1.0, -0.5, -0.2, 0.0, 0.2, 0.5, 1.0]
print("   level   " + " ".join(f"{x:+6.1f}" for x in xs))
for nm, (s, n) in LEVELS.items():
    print(f"   {nm:6s}  " + " ".join(f"{ideal(x, s, n):+6.3f}" for x in xs))
rng = np.random.default_rng(1)
for nm, (s, n) in LEVELS.items():
    a0 = rng.choice(DEMOS, 200000); x = s * a0 + n * rng.standard_normal(200000)
    print(f"   {nm:6s}: share of best guesses inside the mug {100*np.mean(np.abs(ideal_vec(x, s, n)) < 0.6):.1f}%")

print("\n== 6. One jump (ask once at pure noise)")
print("   " + ", ".join(f"start {x:+.1f} -> {abs(ideal(x, 0.0, 1.0)):.3f}" for x in (-1.3, 0.5, 2.0)))

print("\n== 7. Three-step trace from start 0.5, DDIM rule (re-mix with the implied noise)")
out, rows = toy_trace(0.5)
for i, (x, g, e, keep, fr, x2) in enumerate(rows, 1):
    print(f"   step {i}: sample {x:+.4f} | guess {g:+.4f} | implied noise {e:+.4f} | next sample {x2:+.4f}")
print("   step 2 table:"); table(0.4, 0.6, 0.8)
print("   step 3 table:"); table(0.409, 0.96, 0.28, nd_=5)
print(f"   start -0.4 -> {toy_trace(-0.4)[0]:+.4f}")
zz = np.linspace(-0.5, 0.5, 20001); o = np.array([toy_trace(float(z))[0] for z in zz])
print(f"   three toy steps: starts that still end in the mug: |start| < {zz[np.abs(o) < 0.6].max():.3f}")

print("\n== 8. Same start, DDPM rule, fresh draws (-0.5, +0.5)")
out, rows = toy_trace(0.5, fresh=[-0.5, 0.5])
for i, (x, g, e, keep, fr, x2) in enumerate(rows, 1):
    print(f"   step {i}: sample {x:+.4f} | guess {g:+.4f} | keep {keep:.4f} x implied {e:+.4f} | fresh {fr:.4f} | next {x2:+.4f}")
k = 50; s, n = math.sqrt(ABAR[k]), math.sqrt(1 - ABAR[k]); s2, n2 = math.sqrt(ABAR[k-1]), math.sqrt(1 - ABAR[k-1])
r = (n2 / s2) / (n / s)
print(f"   100-level DDPM step 50->49: keep {n2*r:.4f} of implied noise, fresh {n2*math.sqrt(1-r*r):.4f}")

print("\n== 9. Step-count sweep: DDIM, ideal denoiser, cosine 100 levels, start ~ N(0,1) (quadrature)")
zg = np.linspace(-6, 6, 120001); wz = np.exp(-zg ** 2 / 2); wz /= wz.sum()
for K in (1, 2, 3, 4, 5, 10, 20, 100):
    o = ddim_cos(zg, K)
    print(f"   {K:3d} steps: in mug {100*float((wz*(np.abs(o)<0.6)).sum()):6.2f}% | "
          f"mean distance to nearest demo {float((wz*np.min(np.abs(o[:,None]-DEMOS[None,:]),1)).sum()):.3f} | "
          f"start 0.5 -> {ddim_cos(np.array([0.5]), K)[0]:+.4f}")
print(f"   right share at 10 steps {float((wz*(ddim_cos(zg,10)>0)).sum()):.3f}")

print("\n== 10. Score at light noise for sample 0.409 (deeper box)")
g = ideal(0.409, 0.96, 0.28); e = (0.409 - 0.96 * g) / 0.28
print(f"   implied noise {e:+.3f}; minus implied noise / noise share = {-e/0.28:+.2f}")

print("\n== 11. Two noisings = one mix (deeper box): (0.8, 0.6) then shrink 0.75 + new draw")
d = math.sqrt(1 - 0.75 ** 2)
print(f"   new-draw share {d:.4f}; combined signal 0.75*0.8 = {0.75*0.8:.2f}; combined noise sqrt(0.75^2*0.6^2 + {d*d:.4f}) = {math.sqrt(0.5625*0.36 + d*d):.3f}")

print("\n== 12. Curved path: demo +1.0, fixed draw 0.5, as the shares move")
print("   " + " -> ".join(f"{s*1.0 + n*0.5:.3f}" for s, n in [(0,1),(0.28,0.96),(0.6,0.8),(0.96,0.28),(1,0)])
      + f"; peak {math.sqrt(1.25):.3f}; straight line 0.500 -> 0.667 -> 0.833 -> 1.000")

print("\n== 13. Timing")
print(f"   30 Hz budget {1000/30:.1f} ms vs 100 ms -> {100/(1000/30):.1f}x over; chunk 16 at 10 Hz = 1.6 s; run 8 = 0.8 s; "
      f"0.1/0.8 = {0.1/0.8:.3f}; per denoiser call 100/10 = 10 ms")
print(f"   LeHome chunk 30 x 12 = {30*12} numbers = 1 s at 30 Hz; rig actor 60-73 Hz = {1000/73:.1f}-{1000/60:.1f} ms per call")
