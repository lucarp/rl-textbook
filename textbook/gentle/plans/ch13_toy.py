"""Chapter 13 (gentle) - every toy number, computed and checked.
Mug toy canonical numbers from GENTLE.md; advantages PROPOSED (full-edition Ch13's six numbers mapped onto the six demos)."""
import numpy as np
from math import erf, sqrt
from statistics import NormalDist
N = NormalDist(); Phi = lambda x: 0.5*(1+erf(x/sqrt(2)))

demos = np.array([-1.2, -1.0, -0.8, +0.8, +1.0, +1.2])     # canonical
A     = np.array([-0.9, -0.2, +0.1, +0.6, +1.8, +0.3])     # PROPOSED
print("== 0. canonical check: Gaussian mean %.4f sd %.4f in-mug %.4f" %
      (demos.mean(), demos.std(), Phi(0.6/demos.std())-Phi(-0.6/demos.std())))
print("   mean advantage %.4f" % A.mean())

print("== 1. AWR shares (13.1)")
for T in (0.5, 1.0, 2.0):
    w = np.exp(A/T); s = w/w.sum()
    print(f"T={T}: " + "  ".join(f"{a:+.1f}:exp({x/T:+.1f})={wi:.4f}->{si:.4f}" for a,x,wi,si in zip(demos,A,w,s)))
    print(f"   sum={w.sum():.4f} top={s.max():.4f} worst={s.min():.4f} two-not-good={s[0]+s[1]:.4f} right={s[3:].sum():.4f} left={s[:3].sum():.4f}")
w = np.minimum(np.exp(A/0.5), 20); print("   cap 20 (Peng) top share %.4f" % (w.max()/w.sum()))

print("== 2. tags at the 30th-percentile cut, and Bayes counting (13.2, 13.4)")
cut30 = np.percentile(A, 30); tags = A > cut30
print("   sorted", np.sort(A), " index 0.3*5 =", 0.3*5, " cut =", round(cut30,4))
print("   tags", ["good" if t else "not good" for t in tags])
PgR = tags[3:].mean(); PgL = tags[:3].mean(); PR = PL = 0.5
num_R, num_L = PgR*PR, PgL*PL
print(f"   P(good|right)={PgR:.4f} P(good|left)={PgL:.4f}; right {PgR}*0.5={num_R:.4f} left {PgL:.4f}*0.5={num_L:.4f};"
      f" total {num_R+num_L:.4f}; P(right|good)={num_R/(num_R+num_L):.4f} P(left|good)={num_L/(num_R+num_L):.4f}")
good = demos[tags]; m = good.mean(); sd = good.std()
print(f"   single Gaussian fit to the good four: mean {m:.4f} sd {sd:.4f} in-mug {Phi((0.6-m)/sd)-Phi((-0.6-m)/sd):.4f}")
print("   random-tag (collapse) toy: 2 of 3 good per side -> P(right|good) = %.4f" % ((2/3*0.5)/(2/3*0.5+2/3*0.5)))
cut50 = np.percentile(A, 50); t50 = A > cut50
print(f"   median cut {cut50:.4f}: tags {t50.astype(int)}; right share among good {(demos[t50]>0).mean():.4f}")
for sh in (0.3,):
    B = A+sh; print(f"   critic drifts +{sh}: zero-cut tags {(B>0).astype(int)}  30th-pct cut {np.percentile(B,30):+.4f} tags {(B>np.percentile(B,30)).astype(int)}")
for start, base in (("easy", 0.9), ("hard", 0.2)):
    print(f"   {start} mug: success adv {1-base:+.1f}, failure adv {0-base:+.1f}")

print("== 3. flow policy with tags (13.3)")
z, u, a_good, a_bad = -0.5, 0.3, 0.8, -1.2
for a in (a_good, a_bad):
    au = (1-u)*z + u*a; print(f"   train a={a:+.1f}: noisy={(1-u)*z:+.4f}{u*a:+.4f}={au:+.4f} target={a-z:+.4f}")
print("   loss if network says 1.0: %.4f" % ((1.0-1.3)**2))
for a, zz in ((0.8, -1.0), (-1.2, 1.0)):
    print(f"   collision pair u=0.5: a={a:+.1f} z={zz:+.1f} noisy={(0.5*zz+0.5*a):+.4f} target={a-zz:+.4f}")
S_none, S_good, S_bad = demos, demos[tags], demos[~tags]
def guess(x, u, S):
    if u == 0: return S.mean()
    l = -(x-u*S)**2/(2*(1-u)**2); w = np.exp(l-l.max()); return (w*S).sum()/w.sum()
def vel(x, u, S): return (guess(x, u, S)-x)/(1-u)
for nm, S in (("none", S_none), ("good", S_good), ("not good", S_bad)):
    print(f"   ideal at noisy -0.1, u=0.5 [{nm}]: guess {guess(-0.1,0.5,S):+.4f} velocity {vel(-0.1,0.5,S):+.4f}")
def run(z, g, K, verbose=False):
    x = z
    for k in range(K):
        u = k/K; vn, vg = vel(x,u,S_none), vel(x,u,S_good); v = vn + g*(vg-vn); xn = x + v/K
        if verbose: print(f"      u={u:.3f} x={x:+.4f} v_none={vn:+.4f} v_good={vg:+.4f} v={v:+.4f} -> {xn:+.4f}")
        x = xn
    return x
print("   z=-0.4, K=3, no tag (g=0):"); run(-0.4, 0, 3, True)
print("   z=-0.4, K=3, good   (g=1):"); run(-0.4, 1, 3, True)
print("   z=-0.4 fine (K=400): none %+.4f  good %+.4f" % (run(-0.4,0,400), run(-0.4,1,400)))
print("   noise slices: none splits at z=%.4f, good splits at z=%.4f" % (N.inv_cdf(0.5), N.inv_cdf(0.25)))

print("== 4. the dial (13.5)")
qs = (np.arange(2000)+0.5)/2000; zs = np.array([N.inv_cdf(q) for q in qs])
for g in (0, 1, 2, 3, 5, 7):
    e = np.array([run(zz, g, 400) for zz in zs])
    near = demos[np.argmin(np.abs(e[:, None]-demos[None, :]), axis=1)]
    sh = [(near == d).mean() for d in demos]
    print(f"   g={g}: counting left 0.5*(1/3)^{g}={0.5*(1/3)**g:.4f} right share {1/(1+3.0**-g):.4f} | flow right {(e>0).mean():.4f} "
          f"in-mug {((e>-0.6)&(e<0.6)).mean():.4f} per-demo " + " ".join(f"{s:.3f}" for s in sh) + f" | z=-0.4,K=3 -> {run(-0.4,g,3):+.4f}")
print("   step-1 mix at z=-0.4, g=2: 0.40 + 2*(0.95-0.40) = %.4f" % (0.40 + 2*(0.95-0.40)))

print("== 5. rig: 641/911 = %.4f" % (641/911))

print("== 6. hand table at printed precision (3 decimals), z=-0.4, K=3")
r3 = lambda x: round(x, 3)
for nm, S in (("no tag", S_none), ("good", S_good)):
    x = -0.4
    for k, u in enumerate((0.0, 1/3, 2/3)):
        gs = r3(guess(x, u, S)); gap = r3(gs - x); denom = {0: "1", 1: "2/3", 2: "1/3"}[k]
        v = r3(gap / (1-u)); step = r3(v/3); xn = r3(x + step)
        print(f"   {nm:6s} step {k+1}: where {x:+.3f} guess {gs:+.3f} gap {gap:+.3f} velocity = gap / {denom} = {v:+.3f}"
              f"  move = velocity / 3 = {step:+.3f}  next = {xn:+.3f}")
        x = xn

print("== 7. hand table at 4 decimals; with K=3 each move is 1/3, 1/2, then all of the gap to the guess")
r4 = lambda x: round(x, 4)
for nm, S in (("no tag", S_none), ("good", S_good)):
    x = -0.4
    for k, (u, frac, fs) in enumerate(((0.0, 1/3, "1/3"), (1/3, 1/2, "1/2"), (2/3, 1.0, "all"))):
        gs = r4(guess(x, u, S)); gap = r4(gs - x); mv = r4(gap*frac); xn = r4(x + mv)
        vel_ = r4(gap/(1-u))
        exact_ok = abs((x + mv) - xn) < 1e-9 and abs((gs - x) - gap) < 1e-9
        print(f"   {nm:6s} step {k+1}: where {x:+.4f} guess {gs:+.4f} gap {gap:+.4f} (velocity {vel_:+.4f}) move {fs} of gap = {mv:+.4f} next {xn:+.4f}  exact-at-4dp={exact_ok}")
        x = xn

print("== 8. ALIGNED WITH GENTLE CH10 (plans/ch10_numbers.py): its training line, its collision pair, four Euler steps")
# Ch10 training step: demo +1.0, draw -0.5, flow time 0.5 -> point 0.25, target 1.5, output 1.1
for a, zz, tag in ((1.0, -0.5, "good"), (-1.0, 1.5, "not good")):
    pt = 0.5*zz + 0.5*a
    print(f"   demo {a:+.1f} ({tag}), draw {zz:+.1f}, flow time 0.5: point = 0.5 x ({zz:+.1f}) + 0.5 x ({a:+.1f}) = {0.5*zz:+.2f} {0.5*a:+.2f} = {pt:+.2f}; target {a:+.1f} - ({zz:+.1f}) = {a-zz:+.1f}")
print("   output 1.1 on the first: loss (1.1 - 1.5)^2 = %.2f ; no-tag best single answer for targets 1.5 and -2.5 = %.1f" % ((1.1-1.5)**2, (1.5-2.5)/2))
for nm, S in (("none", S_none), ("good", S_good), ("not good", S_bad)):
    print(f"   perfect network at point 0.25, flow time 0.5 [{nm}]: guess {guess(0.25,0.5,S):+.4f} arrow {vel(0.25,0.5,S):+.4f}")
for z0 in (-0.5, -0.4):
    for nm, S in (("no tag", S_none), ("good", S_good)):
        x = z0; line = []
        for k, (u, frac, fs) in enumerate(((0.0, 1/4, "1/4"), (0.25, 1/3, "1/3"), (0.5, 1/2, "1/2"), (0.75, 1.0, "all"))):
            gs = r4(guess(x, u, S)); gap = r4(gs - x); mv = r4(gap*frac); xn = r4(x + mv)
            ok = abs((x+mv)-xn) < 1e-9 and abs((gs-x)-gap) < 1e-9
            line.append(f"s{k+1}: at {x:+.4f} guess {gs:+.4f} gap {gap:+.4f} move {fs}={mv:+.4f} -> {xn:+.4f}{'' if ok else ' (!)'}")
            x = xn
        print(f"   draw {z0:+.1f}, 4 steps, {nm}: " + " | ".join(line))
    print(f"   draw {z0:+.1f}, 400 steps: none {run(z0,0,400):+.4f}  good {run(z0,1,400):+.4f}")
for g in (0, 1, 2, 3, 7):
    print(f"   dial g={g}: draw -0.5, 4 steps -> {run(-0.5,g,4):+.4f}")
print("   step-1 arrows at draw -0.5: none %+.4f good %+.4f ; g=2 mix %+.4f" % (vel(-0.5,0,S_none), vel(-0.5,0,S_good), vel(-0.5,0,S_none)+2*(vel(-0.5,0,S_good)-vel(-0.5,0,S_none))))
for g in (0, 1, 2):
    e = np.array([run(zz, g, 4) for zz in zs]); print(f"   dial g={g}, 4 steps over 2000 draws: right share {(e>0).mean():.4f}, in mug {((e>-0.6)&(e<0.6)).mean():.4f}")

print("== 9. figure g13f4 coordinates for draw -0.5 (x = 80 + 520u, y = 150 - 90a)")
fx = lambda u: round(80 + 520*u, 1); fy = lambda a: round(150 - 90*a, 1)
for nm, pts in (("no tag 4-step", [(0,-0.5),(0.25,-0.3750),(0.5,-0.3062),(0.75,-0.4212),(1,-0.9090)]),
                ("good 4-step",   [(0,-0.5),(0.25,-0.2375),(0.5,-0.0013),(0.75,0.2323),(1,0.8583)])):
    print("  ", nm, [(fx(u), fy(a)) for u, a in pts])
for nm, S, g in (("no tag fine", S_none, 0), ("good fine", S_good, 1)):
    x = -0.5; K = 400; out = [(fx(0), fy(x))]
    for k in range(K):
        u = k/K; vn, vg = vel(x,u,S_none), vel(x,u,S_good); x = x + (vn + g*(vg-vn))/K
        if (k+1) % 40 == 0: out.append((fx((k+1)/K), fy(x)))
    print("  ", nm, out)

print("== 10. FINAL hand table: draw -0.5, four steps, Decimal ROUND_HALF_UP at 4 dp (same rule as ch10_numbers.py)")
from decimal import Decimal, ROUND_HALF_UP
q = lambda v: Decimal(str(v)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
for nm, S in (("no tag", S_none), ("good", S_good)):
    x = q(-0.5)
    for k, (u, num, den, fs) in enumerate(((0.0,1,4,"1/4"), (0.25,1,3,"1/3"), (0.5,1,2,"1/2"), (0.75,1,1,"all"))):
        gs = q(guess(float(x), u, S)); gap = gs - x
        exact = gap*num/den; mv = q(exact); xn = x + mv
        tie = "" if exact == mv else f" (exact {exact.normalize()} -> rounds to {mv})"
        print(f"   {nm:6s} step {k+1}: at {x:+.4f} guess {gs:+.4f} gap {gap:+.4f} move {fs} = {mv:+.4f}{tie} next {xn:+.4f}")
        x = xn
