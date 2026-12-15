# ch11 gentle plan: every derived number. Run: python3 ch11_all.py
import math
import numpy as np

Z0 = 0.30     # PROPOSED noise draw for this chapter (= gentle Ch8's first worked draw +0.30)
NET = -1.0    # PROPOSED half-trained network output in the L_flow example

# ---------- 1. Attention over three tokens (not the mug: the mug has no sequence) ----------
names = ["mug patch", "table patch", "word 'left'"]
K = np.array([[2.0, 0.0], [0.0, 0.0], [0.0, 2.0]])     # keys   [obstacle, direction]
V = np.array([[1.0, 0.0], [0.0, 0.0], [0.0, -1.0]])    # values [obstacle, direction]
q = np.array([1.0, 2.0])                               # the action token's query
dk = 2
raw = K @ q; sc = raw / math.sqrt(dk); ex = np.exp(sc); w = ex / ex.sum(); out = w @ V
print("1. ATTENTION  sqrt(2) = %.4f" % math.sqrt(dk))
for n, r, s, e, ww in zip(names, raw, sc, ex, w):
    print("   %-12s score %.0f  /1.414 = %.3f  e^x = %.3f  weight = %.3f" % (n, r, s, e, ww))
print("   sum e^x = %.3f ; output = (%.3f, %.3f)" % (ex.sum(), out[0], out[1]))
print("   plain average: weights 0.333 each -> output (%.3f, %.3f); 'left' louder by %.2fx" % (1/3, -1/3, w[2] / (1/3)))
print("   one word among 256 patches + 1 + itself, plain average share = 1/258 = %.4f" % (1/258))
q2 = np.array([1.5, 1.0]); s2 = (K @ q2) / math.sqrt(dk); w2 = np.exp(s2) / np.exp(s2).sum()
print("   new query (1.5, 1.0), same keys/values -> scores", np.round(s2, 3), "weights", np.round(w2, 3), "output", np.round(w2 @ V, 3))

# ---------- 2. Tokens, FLOPs, timing, memory (LeHome-configured model) ----------
img = 3 * (224 // 14) ** 2; prefix_tok = img + 1 + 12 + 1 + 1; suffix_tok = 30 + 1
vis = 2 * 0.4e9 * 768; trunk = 2 * 2.0e9 * prefix_tok; prefix = vis + trunk
xp = 2 * 0.3e9 * suffix_tok; loop = 10 * xp; dec = prefix + loop
print("\n2. TOKENS  %d image + 1 query + 12 state + 1 garment + 1 advantage = %d ; suffix %d" % (img, prefix_tok, suffix_tok))
print("   FLOPs  vision %.3f + trunk %.3f = prefix %.3f TFLOP ; expert pass %.4f ; 10 passes %.3f ; decision %.3f" % (vis/1e12, trunk/1e12, prefix/1e12, xp/1e12, loop/1e12, dec/1e12))
print("   loop/prefix = %.2f%%  loop/decision = %.2f%%  (full chapter: 0.19/3.74 = %.2f%%)" % (100*loop/prefix, 100*loop/dec, 100*0.19/3.74))
nc = 10 * (prefix + xp)
print("   no cache (re-run prefix each step): %.2f TFLOP = %.1fx" % (nc/1e12, nc/dec))
g = prefix + 6 * loop
print("   guidance x 3 candidates (6 loops): %.3f TFLOP (+%.1f%%); loop share %.1f%% ; no-cache equivalent %.1f TFLOP" % (g/1e12, 100*(g/dec-1), 100*6*loop/g, 60*(prefix+xp)/1e12))
print("   at 6 Hz: %.1f TFLOP/s plain, %.1f TFLOP/s with guidance+3" % (6*dec/1e12, 6*g/1e12))
print("   execute 5 of 30 at 30 Hz: %.3f s -> re-query %.0f Hz ; 25 discarded ; one action %.1f ms" % (5/30, 30/5, 1000/30))
for ms in (5, 10):
    print("   actions as words: 360 x %d ms = %.1f s = %.1fx the 0.167 s budget" % (ms, 360*ms/1000, (360*ms/1000)/(5/30)))
print("   memory: 3.3e9 x 2 B = %.1f GB ; x 16 B = %.1f GB ; KV cache 2x18x783x256x2 B = %.1f MB" % (3.3e9*2/1e9, 3.3e9*16/1e9, 2*18*783*256*2/1e6))
print("   frame heads: 2048 x 27 = %d weights (%.4f%% of 3.3B) ; keypoints 5+5+7+4 = %d" % (2048*27, 100*2048*27/3.3e9, 5+5+7+4))
print("   rig: 3.3e9 / 5,796,873 = %.0fx ; frozen ResNet-10 = %d ; trainable %d" % (3.3e9/5796873, 5796873-891081, 891081+234498))
print("   pi*0.6 total 4 + 0.86 + 0.67 = %.2f B" % (4 + 0.86 + 0.67))

# ---------- 3. Mug: language picks the mode (ideal flow of the six demos) ----------
LEFT = np.array([-1.2, -1.0, -0.8]); ALL = np.array([-1.2, -1.0, -0.8, 0.8, 1.0, 1.2])
def ideal_v(x, u, demos):                      # exact velocity, interpolant (1-u) z + u a
    s = 1 - u; lg = -((x - u * demos) ** 2) / (2 * s * s); ww = np.exp(lg - lg.max()); ww /= ww.sum()
    return float(np.sum(ww * (demos - x)) / s)
print("\n3. MUG FLOW from noise %+.2f, 10 Euler steps, velocities rounded to 2 decimals" % Z0)
print("   step |  u  | no instruction: a, v -> a'   | 'left': a, v -> a'")
aN = aL = Z0
pathN, pathL = [aN], [aL]
for k in range(10):
    u = k / 10
    vN = round(ideal_v(aN, u, ALL), 2); vL = round(ideal_v(aL, u, LEFT), 2)
    nN = round(aN + 0.1 * vN, 3); nL = round(aL + 0.1 * vL, 3)
    print("   %4d | %.1f | %+.3f  %+.2f -> %+.3f      | %+.3f  %+.2f -> %+.3f" % (k+1, u, aN, vN, nN, aL, vL, nL))
    aN, aL = nN, nL; pathN.append(aN); pathL.append(aL)
print("   first-step check: mean(all) - %.1f = %+.1f ; mean(left) - %.1f = %+.1f" % (Z0, ALL.mean() + 0.0 - Z0, Z0, LEFT.mean() - Z0))
def euler(z, demos, Ksteps=10):
    a = z
    for k in range(Ksteps): a = a + ideal_v(a, k / Ksteps, demos) / Ksteps
    return a
print("   unrounded 10-step: none %+.4f, left %+.4f ; fine ODE (2000 steps): none %+.4f, left %+.4f" % (euler(Z0, ALL), euler(Z0, LEFT), euler(Z0, ALL, 2000), euler(Z0, LEFT, 2000)))
rng = np.random.default_rng(0); Zs = rng.standard_normal(20000)
for lab, d in (("no instruction", ALL), ("'left'", LEFT)):
    e = np.array([euler(z, d) for z in Zs])
    print("   20,000 draws, %-14s: left %.1f%%  right %.1f%%  in mug %.2f%%" % (lab, 100*np.mean(e < -0.6), 100*np.mean(e > 0.6), 100*np.mean(abs(e) <= 0.6)))
X = lambda a: 80 + (a + 1.6) * (540 / 3.2); Y = lambda u: 280 - u * 230
print("   f5 gray polyline:", " ".join("%.1f,%.1f" % (X(a), Y(k/10)) for k, a in enumerate(pathN)))
print("   f5 blue polyline:", " ".join("%.1f,%.1f" % (X(a), Y(k/10)) for k, a in enumerate(pathL)))

# ---------- 4. Losses on the mug ----------
a_demo, u = -1.0, 0.5
au = (1-u)*Z0 + u*a_demo; tgt = a_demo - Z0; Lflow = (NET - tgt) ** 2; Ltext = -math.log(0.6)
print("\n4. LOSSES  noisy point (0.5)(%.1f) + (0.5)(-1.0) = %.2f + %.2f = %.2f ; target -1.0 - %.1f = %.2f" % (Z0, (1-u)*Z0, u*a_demo, au, Z0, tgt))
print("   L_flow = (%.1f - (%.1f))^2 = (%.1f)^2 = %.2f ; L_text = -ln 0.6 = %.3f" % (NET, tgt, NET - tgt, Lflow, Ltext))
print("   L_post = %.3f + 10 x %.2f = %.3f ; flow share %.1f%% (without x10: %.3f, %.1f%%)" % (Ltext, Lflow, Ltext + 10*Lflow, 100*10*Lflow/(Ltext+10*Lflow), Ltext + Lflow, 100*Lflow/(Ltext+Lflow)))
print("   ideal velocity at (%.2f, 0.5): 'left' %.2f ; no instruction %.2f" % (au, ideal_v(au, 0.5, LEFT), ideal_v(au, 0.5, ALL)))
p = round(1 - 0.4462, 3); bce = -math.log(p)
print("   success guess %.3f ; residual targets: 1 - %.3f = %+.3f (a=-1.0) ; 0 - %.3f = %+.3f (a=-0.3)" % (p, p, 1-p, p, -p))
r = 0.2; mse = (r - (1-p)) ** 2
print("   BCE(y=1) = -ln %.3f = %.3f ; chunk MSE = (0.2 - %.3f)^2 = (%.3f)^2 = %.4f" % (p, bce, 1-p, r-(1-p), mse))
print("   no detach: slope wrt success guess = 2(0.2 - 1 + %.3f) = %+.3f -> guess pushed up; loss zero at guess %.2f" % (p, 2*(r-1+p), 1-r))
print("   with detach: slope wrt chunk output = 2(0.2 - %.3f) = %+.3f -> chunk output pushed up toward %.3f" % (1-p, 2*(r-(1-p)), 1-p))
tot = Lflow + 0.05*bce + 0.1*mse
print("   key eq 3 on the mug: %.3f + 0.05 x %.3f + 0.1 x %.4f = %.3f + %.3f + %.3f = %.3f ; flow share %.1f%%" % (Lflow, bce, mse, Lflow, 0.05*bce, 0.1*mse, tot, 100*Lflow/tot))
print("   all weights 1 (pitfall): %.3f + %.3f + %.3f = %.3f ; flow share %.1f%%" % (Lflow, bce, mse, Lflow + bce + mse, 100*Lflow/(Lflow+bce+mse)))

# ---------- 5. Deeper box: the square root ----------
rng = np.random.default_rng(1); mu, ms = [], []
for _ in range(200):
    qq = rng.standard_normal(256); KK = rng.standard_normal((783, 256)); s = KK @ qq
    for sc_, st in ((1.0, mu), (16.0, ms)):
        x = s / sc_; e = np.exp(x - x.max()); st.append((e / e.sum()).max())
print("\n5. SQRT  256-wide random dot products: spread ~ sqrt(256) = 16 ; largest of 783 weights: unscaled %.2f, scaled %.3f" % (np.mean(mu), np.mean(ms)))
