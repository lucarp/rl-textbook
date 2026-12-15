#!/usr/bin/env python3
"""UNIFIED.md canonical numbers for the gentle edition (Chapters 8-13), recomputed in one place.
Run: python3 textbook/gentle/plans/unified_numbers.py      (numpy + stdlib, about 1 minute)

Every number that more than one chapter uses is printed here, plus every number UNIFIED.md
changes. Section labels U0..U12 are the labels UNIFIED.md cites.

Two mixes, both binding:
  * straight-line mix (Ch8, Ch10, Ch11, Ch12, Ch13):  point = (1 - u) z + u a,  u = flow time
    (Ch8 says "noise level" = 1 - u, in words only).  A perfect network's arrow = (guess - point)/(1 - u).
  * diffusion (variance-preserving) mix (Ch9 only):   noisy = signal * a + noise * z, signal^2 + noise^2 = 1.
In both, a demo's "needed draw" = (point - signal share x demo) / noise share and its
"plausibility" = exp(-needed draw^2 / 2); the guess is the plausibility-weighted demo average.
"""
import math
from math import erf, sqrt, exp, log, pi
from statistics import NormalDist
from decimal import Decimal, ROUND_HALF_UP
import numpy as np

D = np.array([-1.2, -1.0, -0.8, 0.8, 1.0, 1.2])            # canonical six demos (GENTLE.md)
LEFT, RIGHT = D[:3], D[3:]
ND = NormalDist()
Phi = ND.cdf
phi = lambda z: exp(-z * z / 2) / sqrt(2 * pi)
q4 = lambda v: Decimal(str(v)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
hr = lambda t: print("\n== " + t)

# ---------------------------------------------------------------- straight-line perfect network
def post(x, u, S=D, prior=None):
    """weights of the demos in S for a point x at flow time u (u=0: prior or equal)."""
    S = np.asarray(S, float)
    lp = np.log(prior) if prior is not None else np.zeros(len(S))
    if u == 0:
        w = np.exp(lp - lp.max()); return w / w.sum()
    nd = (x - u * S) / (1 - u)
    lw = -nd * nd / 2 + lp; w = np.exp(lw - lw.max()); return w / w.sum()

def guess(x, u, S=D, prior=None): return float(post(x, u, S, prior) @ np.asarray(S, float))
def arrow(x, u, S=D, prior=None): return (guess(x, u, S, prior) - x) / (1 - u)

def v_vec(x, u, S, prior=None):
    S = np.asarray(S, float)
    lp = np.log(prior) if prior is not None else np.zeros(len(S))
    if u == 0:
        w = np.exp(lp - lp.max()); w /= w.sum(); return (w @ S) - x
    nd = (x[:, None] - u * S[None, :]) / (1 - u)
    lw = -nd * nd / 2 + lp[None, :]; lw -= lw.max(1, keepdims=True); w = np.exp(lw); w /= w.sum(1, keepdims=True)
    return ((w * S[None, :]).sum(1) - x) / (1 - u)

def run(z, steps, S=D, prior=None, g=None, S_good=None):
    """Euler steps. g=None: plain flow on S. g given: guided v_none + g (v_good - v_none)."""
    x = np.atleast_1d(np.asarray(z, float)).copy()
    for k in range(steps):
        u = k / steps
        if g is None: v = v_vec(x, u, S, prior)
        else:
            vn = v_vec(x, u, D); vg = v_vec(x, u, S_good); v = vn + g * (vg - vn)
        x = x + v / steps
    return x if x.size > 1 else float(x[0])

def zcross(steps, level, **kw):          # 1-D map draw -> landing is increasing; bisection
    lo, hi = -7.0, 7.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if run(mid, steps, **kw) < level else (lo, mid)
    return (lo + hi) / 2

QZ = np.array([ND.inv_cdf((i + 0.5) / 4000) for i in range(4000)])   # deterministic quantile draws

# ================================================================ U0 canonical
hr("U0. Canonical mug (GENTLE.md)")
var = float(((D - D.mean()) ** 2).mean()); sd = sqrt(var)
print(f"demos {[float(v) for v in D]}; mean {abs(D.mean()):.4f}; variance 6.16/6 = {var:.4f}; sd {sd:.4f}")
print(f"in mug: 2*Phi({0.6/sd:.4f}) - 1 = 2*{Phi(0.6/sd):.4f} - 1 = {2*Phi(0.6/sd)-1:.5f} -> 44.6%; clears {1-(2*Phi(0.6/sd)-1):.4f}")

# ================================================================ U1 Chapter 8
hr("U1. Chapter 8: refinement machine on the straight-line mix (guess, move 1/steps-left of the gap)")
for z0 in (0.30, -0.40):
    x = z0; line = []
    for k in range(4):
        u = k / 4; g_ = guess(x, u); w = post(x, u); left = 4 - k
        xn = x + (g_ - x) / left
        line.append(f"s{k+1}: at {x:+.4f} guess {g_:+.4f} right-share {100*w[3:].sum():.1f}% -> {xn:+.4f}")
        x = xn
    print(f"draw {z0:+.2f}, 4 steps: " + " | ".join(line))
print(f"draw +0.30: 10 steps -> {run(0.30,10):+.4f}; exact path (2000 steps) -> {run(0.30,2000):+.4f}")
print("in-mug share by number of steps (exact, via the draw threshold):")
STRAIGHT = {}
for K in (2, 3, 4, 5, 10):
    zc = zcross(K, 0.6); STRAIGHT[K] = 100 * (2 * Phi(zc) - 1)
    print(f"   {K:2d} steps: |draw| < {zc:.4f} -> {STRAIGHT[K]:.2f}%")
STRAIGHT[1] = 100.0
for a in (1.0, 0.0):
    w_ = a / sd; lp = -0.5 * w_ * w_ - log(sd) - 0.5 * log(2 * pi)
    print(f"Gaussian score at a = {a}: log-density {lp:.3f}, density {exp(lp):.3f}")

# ================================================================ U2 Chapter 9
hr("U2. Chapter 9: diffusion (variance-preserving) mix")
LEVELS = {"pure": (0.0, 1.0), "heavy": (0.28, 0.96), "medium": (0.6, 0.8), "light": (0.96, 0.28)}
def vp_guess(x, s, n, S=D):
    d = (x - s * S) / n; p = np.exp(-d * d / 2); return float((p * S).sum() / p.sum())
for nm, (s, n) in LEVELS.items():
    if nm != "pure": print(f"   {nm:6s}: {s}*1.0 + {n}*(-0.5) = {s - 0.5*n:+.3f}")
x, s, n = 0.2, 0.6, 0.8
d = (x - s * D) / n; p = np.exp(-d * d / 2)
print("   training example at medium: noisy 0.2, label -0.5, output -0.3, loss", round((-0.5 + 0.3) ** 2, 4))
print("   plausibilities at 0.2/medium:", " ".join(f"{v:.4f}" for v in p), f"sum {p.sum():.4f}; guess {float((p*D).sum()/p.sum()):+.4f}")
# exact share of best guesses inside the mug at each level (quadrature over the noisy input)
xg = np.linspace(-6, 6, 60001)
for nm, (s, n) in LEVELS.items():
    if s == 0: print(f"   {nm:6s}: guess always 0.0 -> 100.0% inside the mug"); continue
    dens = sum(np.exp(-((xg - s * a) / n) ** 2 / 2) / n for a in D); dens /= dens.sum()
    dd = (xg[:, None] - s * D[None, :]) / n; pp = np.exp(-dd * dd / 2); gg = (pp * D).sum(1) / pp.sum(1)
    print(f"   {nm:6s}: share of best guesses inside the mug (exact) {100*float((dens*(np.abs(gg)<0.6)).sum()):.1f}%")
def toy_trace(x, fresh=None):
    path = [(0.0, 1.0), (0.6, 0.8), (0.96, 0.28), (1.0, 0.0)]; rows = []
    for i, ((s, n), (s2, n2)) in enumerate(zip(path[:-1], path[1:])):
        g_ = vp_guess(x, s, n); e = (x - s * g_) / n
        if fresh is None or n2 == 0: x2 = s2 * g_ + n2 * e
        else:
            r = 0.0 if s == 0 else (n2 / s2) / (n / s)
            x2 = s2 * g_ + n2 * r * e + n2 * sqrt(1 - r * r) * fresh[i]
        rows.append((x, g_, e, x2)); x = x2
    return x, rows
for xx, (s, n), lab in ((0.24, (0.6, 0.8), "medium"), (0.2496, (0.96, 0.28), "light")):
    d = (xx - s * D) / n; p = np.exp(-d * d / 2)
    print(f"   table at {xx} ({lab}): needed draws " + " ".join(f"{v:+.3f}" for v in d) + " | plausibilities " +
          " ".join(f"{v:.4f}" for v in p) + f" | sum {p.sum():.4f}; right share {p[3:].sum()/p.sum():.4f}; guess {float((p*D).sum()/p.sum()):+.4f}")
for st in (0.30, 0.5):
    out, rows = toy_trace(st)
    print(f"   three-call trace from {st:+.2f} (pure->medium->light->clean): " +
          " | ".join(f"at {a:+.4f} guess {g_:+.4f} implied noise {e:+.4f} -> {b:+.4f}" for a, g_, e, b in rows))
    outp, rowsp = toy_trace(st, fresh=[-0.5, 0.5])
    print(f"      DDPM with fresh draws (-0.5, +0.5) from {st:+.2f}: " + " -> ".join(f"{a:+.4f}" for a, *_ in rowsp) + f" -> {outp:+.4f}")
print(f"   second start -0.4 -> {toy_trace(-0.4)[0]:+.4f}")
zz = np.linspace(-0.6, 0.6, 24001); oo = np.array([toy_trace(float(z))[0] for z in zz])
print(f"   three-call trace: starts with |start| < {zz[np.abs(oo) < 0.6].max():.3f} still end in the mug")
def cos_abar(t): return math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
betas = np.array([min(1 - cos_abar((i + 1) / 100) / cos_abar(i / 100), 0.999) for i in range(100)])
ABAR = np.concatenate([[1.0], np.cumprod(1 - betas)])
def ddim(z, K):
    x = np.array(z, float); lv = [round(100 - i * 100 / K) for i in range(K)] + [0]
    for k, k2 in zip(lv[:-1], lv[1:]):
        s, n = sqrt(ABAR[k]), sqrt(1 - ABAR[k]); s2, n2 = sqrt(ABAR[k2]), sqrt(1 - ABAR[k2])
        dd = (x[:, None] - s * D[None, :]) / n; lp = -dd * dd / 2; lp -= lp.max(1, keepdims=True); pp = np.exp(lp)
        g_ = (pp * D).sum(1) / pp.sum(1); e = (x - s * g_) / n; x = s2 * g_ + n2 * e
    return x
print(f"   cosine-100 level 50: alpha-bar {ABAR[50]:.4f}; signal {sqrt(ABAR[50]):.4f}; noise {sqrt(1-ABAR[50]):.4f}")
zg = np.linspace(-6, 6, 120001); wz = np.exp(-zg ** 2 / 2); wz /= wz.sum()
DIFF = {}
for K in (1, 2, 3, 4, 5, 10, 20):
    o = ddim(zg, K); DIFF[K] = 100 * float((wz * (np.abs(o) < 0.6)).sum())
    print(f"   DDIM {K:2d} steps: in mug {DIFF[K]:6.2f}% | start 0.5 -> {ddim([0.5],K)[0]:+.4f} | start 0.30 -> {ddim([0.30],K)[0]:+.4f}")
print("   the diffusion road of the training pair (draw -0.5, demo +1.0) vs a straight road, by signal share:")
for s in (0.0, 0.28, 0.6, 0.96, 1.0):
    print(f"      signal share {s:.2f}: diffusion road {s - 0.5*sqrt(1-s*s):+.3f} | straight road {-0.5 + 1.5*s:+.3f}")

# ================================================================ U3 Chapter 10
hr("U3. Chapter 10: the canonical training line and the six lines through its midpoint")
for u in (0, 0.25, 0.5, 0.75, 1.0):
    print(f"   flow time {u:.2f}: point {(1-u)*-0.5 + u*1.0:+.3f}")
print(f"   training step at flow time 0.5: point 0.25, target 1.5, output 1.1 -> loss {(1.1-1.5)**2:.2f}, slope {2*(1.1-1.5):+.2f}")
nd = (0.25 - 0.5 * D) / 0.5; pl = np.exp(-nd * nd / 2)
print("   six lines through 0.25 at u 0.5: needed draws", " ".join(f"{v:+.2f}" for v in nd),
      "| plausibilities", " ".join(f"{v:.4f}" for v in pl), f"| sum {pl.sum():.4f}")
print(f"   averaged arrow {arrow(0.25,0.5):+.4f}; guess {guess(0.25,0.5):+.4f}; right share {post(0.25,0.5)[3:].sum():.4f}")
print("   exact landings (2000 steps):", " ".join(f"{z:+.2f}->{run(z,2000):+.3f}" for z in (-1.8,-1.2,-0.7,-0.5,-0.25,0.3,0.7,1.2,1.8)))
print("   sixth boundaries:", [round(ND.inv_cdf(k / 6), 4) for k in range(1, 6)])
x = 0.30; prod = 1.0; lsum = 0.0
for k in range(4):
    u = k / 4; e = 1e-6; sl = (arrow(x + e, u) - arrow(x - e, u)) / (2 * e); st = 1 + sl / 4
    print(f"   +0.30 step {k+1}: at {x:+.4f} arrow {arrow(x,u):+.4f} slope {sl:+.4f} stretch {st:.4f}")
    prod *= st; lsum += log(st); x += arrow(x, u) / 4
print(f"   lands {x:+.4f}; total stretch {prod:.4f}; density {phi(0.3)/prod:.4f}; log-density {log(phi(0.3))-lsum:+.4f}")
print(f"   draw -0.5, four steps -> {run(-0.5,4):+.4f}; exact -> {run(-0.5,2000):+.4f}")
print("   straight road vs diffusion road, share of samples ending in the mug (perfect network):")
for K in (1, 2, 3, 4, 5, 10):
    print(f"      {K:2d} steps: straight {STRAIGHT[K]:6.2f}%   diffusion (cosine, DDIM) {DIFF[K]:6.2f}%")
hr("U3b. The log-probability bill (one LeHome chunk), with SB3's default 10 epochs")
n = 30 * 12; lp = n * 10; ep = 10
print(f"   {n} numbers x 10 steps = {lp:,} backward passes per log-probability")
print(f"   PPO: once when collected + once per epoch = {1+ep} per chunk per update -> {(1+ep)*lp:,} passes; a Gaussian: {1+ep} formula evaluations")
print(f"   sampling one chunk: 10 network calls")
hr("U3c. Weighted regression preview (10.6): critic scores of the six demos, temperature 1 (LeHome's)")
A_B = np.array([-0.9, -0.2, 0.1, 0.6, 1.8, 0.3]); W1 = np.exp(A_B / 1.0)
print("   weights", " ".join(f"{v:.2f}" for v in W1), f"sum {W1.sum():.2f}; shares", " ".join(f"{100*v:.1f}%" for v in W1 / W1.sum()),
      f"; right {100*W1[3:].sum()/W1.sum():.1f}%")
print(f"   weighted flow right share (exact) {100*(1-Phi(zcross(2000,0.0,prior=W1))):.1f}%")
for z in (-0.5, 0.30):
    print(f"   draw {z:+.2f}: unweighted -> {run(z,2000):+.3f}; weighted -> {run(z,2000,prior=W1):+.3f}")

# ================================================================ U4 Chapter 11
hr("U4. Chapter 11: words pick the mode; pi0.5 loss and heads on the canonical line")
for lab, S in (("no instruction", D), ("'left'", LEFT)):
    print(f"   +0.30, ten steps, {lab}: first arrow {arrow(0.30,0.0,S):+.2f}; lands {run(0.30,10,S):+.4f}; exact {run(0.30,2000,S):+.4f}")
zl = zcross(10, -0.6); zr = zcross(10, 0.6); z0 = zcross(10, 0.0)
print(f"   ten steps, no instruction (exact): left {100*Phi(zl):.2f}%  in mug {100*(Phi(zr)-Phi(zl)):.2f}%  right {100*(1-Phi(zr)):.2f}%")
print(f"   ten steps, 'left': every draw lands left of the mug: max landing {run(7.0,10,LEFT):+.3f}")
print(f"   perfect arrows at point 0.25, u 0.5: none {arrow(0.25,0.5):+.4f}; 'right' {arrow(0.25,0.5,RIGHT):+.4f}")
Lflow = (1.1 - 1.5) ** 2; Ltext = -log(0.6)
print(f"   L_flow (Section 10.2's line, 'go around the right of the mug') = {Lflow:.2f}; L_text = -ln 0.6 = {Ltext:.3f}")
print(f"   L_post = {Ltext:.3f} + 10 x {Lflow:.2f} = {Ltext+10*Lflow:.3f}; actions' share {100*10*Lflow/(Ltext+10*Lflow):.1f}%"
      f" (without the 10: {Ltext+Lflow:.3f}, {100*Lflow/(Ltext+Lflow):.1f}%)")
ps = 0.5; bce = -log(ps); out = 0.2; mse = (out - (1 - ps)) ** 2
print(f"   success head guess {ps} (Pool A: 3 of 6 attempts clear); targets: clears 1 - 0.5 = +0.5, hits 0 - 0.5 = -0.5")
print(f"   BCE(clear) = -ln 0.5 = {bce:.3f}; chunk head says {out} for -1.0 -> MSE ({out} - 0.5)^2 = {mse:.2f}")
print(f"   without detach: slope wrt success guess 2({out} - 1 + {ps}) = {2*(out-1+ps):+.2f}; loss zero at guess {1-out:.1f}")
print(f"   with detach: slope wrt chunk output 2({out} - 0.5) = {2*(out-0.5):+.2f}")
tot = Lflow + 0.05 * bce + 0.1 * mse; tot1 = Lflow + bce + mse
print(f"   heads loss: {Lflow:.2f} + 0.05 x {bce:.3f} + 0.1 x {mse:.2f} = {Lflow:.3f} + {0.05*bce:.3f} + {0.1*mse:.3f} = {tot:.3f}; actions {100*Lflow/tot:.1f}%")
print(f"   all weights 1: {Lflow:.2f} + {bce:.3f} + {mse:.2f} = {tot1:.3f}; actions {100*Lflow/tot1:.1f}%")

# ================================================================ U5 Chapter 12 (Pool A)
hr("U5. Chapter 12: Pool A, 'six attempts on the arm' (success = clears the band, |a| >= 0.6)")
PA = np.array([-1.0, -0.5, 0.2, 0.4, 0.8, 1.0]); R = (np.abs(PA) >= 0.6).astype(float)
base = R.mean(); AA = R - base
print(f"   attempts {[float(v) for v in PA]}; rewards {[int(v) for v in R]}; usual outcome {base}; advantages {[float(v) for v in AA]}")
for T in (math.inf, 2, 1, 0.5, 0.25):
    w = np.ones(6) if T == math.inf else np.exp(AA / T); sh = w / w.sum()
    print(f"   temperature {T}: weights succ {w[0]:.4f} fail {w[1]:.4f}; share each succ {100*sh[0]:.2f}% each fail {100*sh[1]:.2f}%; successes {100*sh[R==1].sum():.1f}%")
w = np.exp(AA / 0.5); sh = w / w.sum()
print(f"   temperature 0.5: sum {w.sum():.4f}; 1,000 draws -> {1000*sh[0]:.0f} per success, {1000*sh[1]:.0f} per failure; loudness ratio {w[0]/w[1]:.3f}")
def bell(a, m): return exp(-(a - m) ** 2 / (2 * var)) / (sd * sqrt(2 * pi))
h = [bell(0.8, m) for m in (0.0, 0.2, 0.4)]
print(f"   PPO on a = +0.8 (advantage +0.5), sd {sd:.4f}: heights {h[0]:.4f} {h[1]:.4f} {h[2]:.4f}; ratios {h[1]/h[0]:.3f} {h[2]/h[0]:.3f}")
print(f"   scores: step 1 min({0.5*h[1]/h[0]:.3f}, {0.5*min(h[1]/h[0],1.2):.3f}); step 2 min({0.5*h[2]/h[0]:.3f}, {0.5*1.2:.3f})")
lo, hi = 0.0, 0.4
for _ in range(80):
    mid = (lo + hi) / 2; lo, hi = (mid, hi) if bell(0.8, mid) / h[0] < 1.2 else (lo, mid)
print(f"   ratio reaches 1.2 at mean {lo:.4f}; log-heights {log(h[0]):.4f} {log(h[1]):.4f} diff {log(h[1])-log(h[0]):.4f}")
print(f"   log wobble +-0.7 -> ratio {exp(-0.7):.3f} to {exp(0.7):.3f}; span / window = {(exp(0.7)-exp(-0.7))/0.4:.1f}x")
print(f"   LeHome sampler cap e^4 = {exp(4):.2f}; 40 min / 30 s = {40*60//30} episodes per checkpoint; x0.98 halves after {log(0.5)/log(0.98):.1f} rounds")
for a, adv, o in ((0.8, 0.5, 1.0), (0.4, -0.5, 0.6)):
    pt = 0.5 * -0.5 + 0.5 * a; tg = a + 0.5; wgt = exp(adv / 0.5); miss = o - tg
    print(f"   weighted flow step, attempt {a:+.1f} (adv {adv:+.1f}), draw -0.5, u 0.5: point {pt:+.2f}, target {tg:.1f}, output {o}, "
          f"miss {miss:+.1f}, squared {miss**2:.2f}, weight {wgt:.4f}, weighted {wgt*miss**2:.4f}, slope {2*wgt*miss:+.3f}")

# ================================================================ U6 Chapter 13 (Pool B)
hr("U6. Chapter 13: Pool B, 'the six demonstrations, scored by a critic'")
print(f"   scores {[float(v) for v in A_B]}; mean {A_B.mean():+.4f}")
for T in (0.5, 1.0, 2.0):
    w = np.exp(A_B / T); sh = w / w.sum()
    print(f"   AWR temperature {T}: sum {w.sum():.4f}; shares " + " ".join(f"{100*v:.2f}%" for v in sh) +
          f"; two not-good {100*sh[:2].sum():.1f}%; right {100*sh[3:].sum():.1f}%")
cut = float(np.percentile(A_B, 30)); tags = A_B > cut
print(f"   30th-percentile cut {cut:+.4f}; tags {['good' if t else 'not good' for t in tags]}")
pgR, pgL = tags[3:].mean(), tags[:3].mean()
print(f"   counting: right {pgR:.4f} x 0.5 = {0.5*pgR:.4f}; left {pgL:.4f} x 0.5 = {0.5*pgL:.4f}; P(right|good) = {pgR/(pgR+pgL):.4f}")
print(f"   median cut {np.percentile(A_B,50):+.4f}; drift +0.3: zero cut tags {[int(v) for v in (A_B+0.3>0)]}, percentile cut {np.percentile(A_B+0.3,30):+.4f}")
G = D[tags]; mg, sg = G.mean(), G.std()
print(f"   one Gaussian on the good four: mean {mg:.4f} sd {sg:.4f} in mug {100*(Phi((0.6-mg)/sg)-Phi((-0.6-mg)/sg)):.1f}%")
for nm, S in (("none", D), ("good", G), ("not good", D[~tags])):
    print(f"   perfect arrow at 0.25, u 0.5 [{nm}]: {arrow(0.25,0.5,S):+.4f}")
for nm, S in (("no tag", D), ("good", G)):
    x = q4(-0.5); line = []
    for k, (u, num, den) in enumerate(((0.0, 1, 4), (0.25, 1, 3), (0.5, 1, 2), (0.75, 1, 1))):
        gs = q4(guess(float(x), u, S)); gap = gs - x; mv = q4(gap * num / den); xn = x + mv
        line.append(f"at {x:+.4f} guess {gs:+.4f} gap {gap:+.4f} move {mv:+.4f} -> {xn:+.4f}"); x = xn
    print(f"   draw -0.5, four steps, {nm} (4 dp, halves up): " + " | ".join(line))
print(f"   draw -0.5, 400 steps: none {run(-0.5,400):+.4f}, good {run(-0.5,400,S=G):+.4f}")
for g in (0, 1, 2, 3, 5, 7):
    e = run(QZ, 400, g=g, S_good=G)
    near = D[np.argmin(np.abs(e[:, None] - D[None, :]), axis=1)]
    print(f"   dial g={g}: counting right {100/(1+3.0**-g):.2f}% | flow right {100*np.mean(e>0):.2f}% | per demo " +
          " ".join(f"{100*np.mean(near==d):.1f}" for d in D) + f" | draw -0.5, four steps -> {run(-0.5,4,g=g,S_good=G):+.4f}")
