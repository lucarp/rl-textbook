"""Numbers plotted in r06 (SAC) figures. Recomputes the book's toys (FG 6.1.3, 6.2.4, 6.4.1)."""
import math
# Fig 6.1 left: left 0.80 vs right 0.82, Boltzmann at alpha = 0.05
a = 0.05
wl, wr = math.exp(0.80 / a), math.exp(0.82 / a)
print("Boltzmann a=0.05: left %.1f%%  right %.1f%%" % (100 * wl / (wl + wr), 100 * wr / (wl + wr)))
# Fig 6.1 right: corridor and room, alpha = 0.1; 3 actions, terminal next step
a = 0.1
room = 1 + a * math.log(3)
corr = a * math.log(math.exp(1 / a) + 2 * math.exp(0))       # soft max over (1, 0, 0)
print("room soft value %.3f   corridor soft value %.5f   gap %.3f" % (room, corr, room - corr))
# Fig 6.2: three grasps, Q = (-1, 0, 2), alpha = 1
Q = [-1.0, 0.0, 2.0]; a = 1.0
w = [math.exp(q / a) for q in Q]; Z = sum(w); p = [x / Z for x in w]
EQ = sum(pi * q for pi, q in zip(p, Q)); H = -sum(pi * math.log(pi) for pi in p)
print("SAC a=1: %s  E[Q] %.4f  H %.4f  V %.4f  (a log Z %.4f)" % (["%.1f%%" % (100 * x) for x in p], EQ, H, EQ + a * H, a * math.log(Z)))
print("greedy: E[Q] 2.0000 H 0 V 2.000;  uniform: E[Q] %.4f H %.4f V %.4f" % (sum(Q) / 3, math.log(3), sum(Q) / 3 + math.log(3)))
