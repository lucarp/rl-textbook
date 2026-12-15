#!/usr/bin/env python3
"""Canonical numbers for the refresher. They are the BOOK's own toys, recomputed, so every
card triggers the reader's memory of the chapter. Cards must use these values only.

Thread toy = Ch4's "three grasps" (Field Guide 4.4.2), reused by Ch6 (6.4): the gripper is 3 cm
above a cube, slightly left. 300 logged frames, 100 per action (so the data's policy is uniform):
  a1 close now (misses)               A = -1
  a2 descend 1 cm                     A =  0
  a3 shift right, then descend        A = +2
"""
import math

names = ["a1 close now", "a2 descend 1 cm", "a3 shift right, then descend"]
A = [-1.0, 0.0, 2.0]
data = [1 / 3] * 3

def tilt(base, scores, temp):
    w = [math.exp(s / temp) for s in scores]
    un = [b * x for b, x in zip(base, w)]
    z = sum(un)
    return w, [u / z for u in un]

print("== Thread toy: the three grasps (FG 4.4.2), A =", A, ", data policy uniform")
print("-- Policy gradient (Card 2): each action's push is proportional to A: a1 -1 (down), a2 0, a3 +2 (up)")
print("-- PPO clip (Card 3), eps = 0.2, old policy uniform 1/3:")
for label, i, new in [("a3 rises to 0.45", 2, 0.45), ("a3 rises to 0.38", 2, 0.38), ("a1 falls to 0.20", 0, 0.20), ("a1 falls to 0.30", 0, 0.30)]:
    r = new / (1 / 3)
    unc, clp = r * A[i], min(max(r, 0.8), 1.2) * A[i]
    obj = min(unc, clp)
    print(f"   {label}: ratio {r:.2f}, r*A {unc:+.2f}, clipped {clp:+.2f} -> objective {obj:+.2f} "
          f"({'flat: the push stops' if obj != unc else 'still pushing'})")
print("-- AWR (Card 4): new policy ∝ data policy × exp(A/beta)")
for beta in (0.5, 1, 2, 5):
    w, p = tilt(data, A, beta)
    print(f"   beta={beta}: weights {[round(x, 3) for x in w]} -> {[f'{100*x:.1f}%' for x in p]}")
print("   greedy (beta -> 0): 100% a3;  BC (beta -> inf): 33.3% each")
print("-- SAC policy step (Card 6): target ∝ exp(Q/alpha) on a uniform base; Q = (-1, 0, +2) (FG 6.4)")
for alpha in (0.5, 1, 5):
    w, p = tilt([1 / 3] * 3, A, alpha)
    V = sum(pi * (q - alpha * math.log(pi)) for pi, q in zip(p, A))
    print(f"   alpha={alpha}: {[f'{100*x:.1f}%' for x in p]}  soft value {V:.3f}")
print("   same numbers as AWR at beta = alpha ONLY because this data policy is uniform")
print("   soft value (alpha=1): greedy 2.000, uniform", round(sum((1/3)*(q - math.log(1/3)) for q in A), 3))
print("-- TD3 / deterministic actor (Card 5): argmax -> a3 with probability 1")

print("\n== FG 6.1.3: left 0.80 vs right 0.82, deterministic actor -> 100% right (flips if errors flip)")
w, p = tilt([0.5, 0.5], [0.80, 0.82], 0.05)
print(f"   Boltzmann alpha=0.05: left {100*p[0]:.1f}%, right {100*p[1]:.1f}%")

print("\n== FG 5.2.2 Bellman toy, gamma = 0.9: grasp holds 80% (+1, ends), slips 20% (back to s_B)")
qB = 0.8 / (1 - 0.9 * 0.2)       # Q(s_B, grasp) = 0.8*1 + 0.2*0.9*Q(s_B, grasp)
qA = 0.9 * qB                     # Q(s_A, advance) = 0 + 0.9 * max Q(s_B, .)
qBback = 0.9 * qA                 # Q(s_B, back off) = 0 + 0.9 * Q(s_A, advance)
print(f"   Q(s_B, grasp) = 0.8/0.82 = {qB:.3f};  Q(s_A, advance) = {qA:.3f};  Q(s_B, back off) = {qBback:.3f}")

print("\n== FG 5.6 coin flip: two actions both truly worth 5.0, each estimate off by +1 or -1 (fair coin)")
import itertools
mx = []; dbl = []; clipped = []
for e1 in itertools.product([-1, 1], repeat=2):          # critic 1 errors for actions (x, y)
    for e2 in itertools.product([-1, 1], repeat=2):      # critic 2 errors
        q1 = [5 + e for e in e1]; q2 = [5 + e for e in e2]
        i = max(range(2), key=lambda k: (q1[k], -k))
        mx.append(max(q1)); dbl.append(q2[i]); clipped.append(min(q1[i], q2[i]))
print(f"   average max of one critic {sum(mx)/len(mx):.2f};  double (pick with 1, read 2) {sum(dbl)/len(dbl):.2f};"
      f"  clipped double (min) {sum(clipped)/len(clipped):.2f}")

print("\n== FG 3.5.5 GAE toy: gamma = 0.9, r = (0, 0, 1), V = (0.5, 0.6, 0.7, 0)")
g, r, V = 0.9, [0, 0, 1], [0.5, 0.6, 0.7, 0.0]
d = [r[t] + g * V[t + 1] - V[t] for t in range(3)]
print("   TD errors", [round(x, 3) for x in d])
for lam in (0, 0.95, 1):
    a0 = sum(((g * lam) ** k) * d[k] for k in range(3))
    print(f"   lambda={lam}: A_0 = {a0:.4f}")
print("   Monte Carlo check: G_0 =", round(g * g * 1, 3), "- V_0 =", round(g * g - 0.5, 3))

print("\n== FG 2.2.7 loaded die: payouts A $1, B $2, C $9, fair start; one round x(1 + 0.05*payout)")
pay = [1, 2, 9]; p = [1 / 3] * 3
un = [pi * (1 + 0.05 * x) for pi, x in zip(p, pay)]
z = sum(un); p2 = [u / z for u in un]
print("   new shares", [round(x, 3) for x in p2], " mean $%.2f -> $%.2f" % (sum(a * b for a, b in zip(p, pay)), sum(a * b for a, b in zip(p2, pay))))

print("\n== FG 3.1 / 5.1 rover ratio toy: mean 0.30, sigma 0.10, stored action 0.36; mean drifts to 0.16")
def npdf(x, m, s): return math.exp(-0.5 * ((x - m) / s) ** 2) / (s * math.sqrt(2 * math.pi))
print(f"   ratio = {npdf(0.36, 0.16, 0.10) / npdf(0.36, 0.30, 0.10):.3f}")
