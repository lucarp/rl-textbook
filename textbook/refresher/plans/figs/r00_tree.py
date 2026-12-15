#!/usr/bin/env python3
"""Card 0, Figure 0.1: the family tree.

Layout (all coordinates computed here, printed as one SVG):
  - the problem (Card 1) on the left feeds three branches;
  - policy gradients: a row along the top, left to right;
  - learning from a fixed log: a column in the middle, top to bottom;
  - off-policy actor-critic: a row along the bottom, left to right.
The log column runs perpendicular to the off-policy row, so the three dashed cousin
links (AWR ~ SAC, Q critic -> AWAC, prior data -> RLPD) never cross each other.
Every label is measured in Noto Sans against the room it has.

Run: python3 r00_tree.py > out/r00_f1.svg   (prints width checks to stderr)
"""
import sys
from PIL import ImageFont

R = "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"
B = "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"


def tw(text, size, bold=False):
    f = ImageFont.truetype(B if bold else R, int(size * 10))
    return f.getlength(text) / 10


checks = []


def check(text, size, bold, avail):
    checks.append((tw(text, size, bold), avail, text))


W, H = 700, 414
F = 'font-family="Noto Sans"'
BLUE, BLUE_F = "#4878a8", "#eaf1f8"
GREEN, GREEN_F = "#4a8a5c", "#eef6f0"
GREY, GREY_F = "#666", "#f4f4f4"
COUSIN = "#b0703a"
out = [f'<svg viewBox="0 0 {W} {H}" width="{W}" xmlns="http://www.w3.org/2000/svg">',
       '<defs>'
       f'<marker id="r00fb" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="{BLUE}"/></marker>'
       f'<marker id="r00fg" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="{GREEN}"/></marker>'
       f'<marker id="r00fk" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="{GREY}"/></marker>'
       f'<marker id="r00fo" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="{COUSIN}"/></marker>'
       '</defs>']


def text(x, y, s, size=10, fill="#555", anchor="start", bold=False, italic=False):
    extra = (' font-weight="700"' if bold else '') + (' font-style="italic"' if italic else '')
    out.append(f'<text x="{x:.1f}" y="{y:.1f}" {F} font-size="{size}" fill="{fill}" text-anchor="{anchor}"{extra}>{s}</text>')


def node(x, y, w, h, name, tag, stroke, fill):
    out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w}" height="{h}" rx="6" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>')
    text(x + w / 2, y + 15, name, 11.5, "#222", "middle", bold=True)
    text(x + w / 2, y + 28, tag, 10, "#666", "middle")
    check(name, 11.5, True, w - 8)
    check(tag, 10, False, w - 8)


def arrow(x1, y1, x2, y2, color, marker):
    out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="1.6" marker-end="url(#{marker})"/>')


def poly(points, color, marker=None, dashed=False, width=1.6):
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    dash = ' stroke-dasharray="5 4"' if dashed else ''
    mk = f' marker-end="url(#{marker})"' if marker else ''
    out.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="{width}"{dash}{mk}/>')


NH = 34                     # node height

# ---------------------------------------------------------------- the problem
PX, PY, PW, PH = 8, 104, 104, 74
out.append(f'<rect x="{PX}" y="{PY}" width="{PW}" height="{PH}" rx="6" fill="#ffffff" stroke="#333" stroke-width="1.8"/>')
pcx = PX + PW / 2
text(pcx, PY + 17, "The problem", 12, "#222", "middle", bold=True)
text(pcx, PY + 30, "Card 1", 10, "#666", "middle")
for i, s in enumerate(["act, get a late", "score, find what", "earned it"]):
    text(pcx, PY + 46 + 12 * i, s, 10, "#333", "middle")
    check(s, 10, False, PW - 8)
check("The problem", 12, True, PW - 8)

# ---------------------------------------------------------------- policy gradients: top row
X0, X1 = 126, 692
pg = [("REINFORCE", "Card 2"), ("actor-critic", "Card 2"), ("TRPO", "Card 3"), ("PPO + GAE", "Card 3")]
pw_ = 112
pgap = (X1 - X0 - len(pg) * pw_) / (len(pg) - 1)
PGY = 26
pg_x = [X0 + i * (pw_ + pgap) for i in range(len(pg))]
for (n, t), x in zip(pg, pg_x):
    node(x, PGY, pw_, NH, n, t, BLUE, BLUE_F)
pg_lab = [["noisy returns:", "subtract a learned V"],
          ["one big step wrecks", "the policy: a trust region"],
          ["a trust region is costly:", "clip the ratio; GAE’s λ"]]
for i in range(len(pg) - 1):
    xa, xb = pg_x[i] + pw_, pg_x[i + 1]
    arrow(xa + 2, PGY + NH / 2, xb - 2, PGY + NH / 2, BLUE, "r00fb")
    cx = (xa + xb) / 2
    for j, s in enumerate(pg_lab[i]):
        text(cx, PGY + NH + 15 + 12 * j, s, 10, "#555", "middle")
        check(s, 10, False, pw_ + pgap - 6)
# header: the branch name plus what it fixed
hdr = "Policy gradients"
text(X0, 16, hdr, 11.5, BLUE, bold=True)
sub = "the reward has no gradient, so push up log π of what went well"
text(X0 + tw(hdr, 11.5, True) + 8, 16, sub, 10, "#555")
check(sub, 10, False, X1 - X0 - tw(hdr, 11.5, True) - 8)
# feed: up from the problem box, then right into REINFORCE
poly([(pcx, PY), (pcx, PGY + NH / 2), (X0 - 2, PGY + NH / 2)], BLUE, "r00fb")

# ---------------------------------------------------------------- learning from a fixed log: middle column
LX, LW = 322, 110
LY = [112, 180, 248]
lg = [("BC", "Card 4"), ("AWR", "Card 4"), ("AWAC", "Card 4")]
for (n, t), y in zip(lg, LY):
    node(LX, y, LW, NH, n, t, GREEN, GREEN_F)
lcx = LX + LW / 2
lg_lab = [["copies the fumbles too:", "weight by exp(Â/β)"],
          ["Â is one episode’s luck:", "take Â from a Q critic"]]
for i in range(len(lg) - 1):
    ya, yb = LY[i] + NH, LY[i + 1]
    arrow(lcx, ya + 2, lcx, yb - 2, GREEN, "r00fg")
    for j, s in enumerate(lg_lab[i]):
        text(lcx - 9, ya + 14 + 12 * j, s, 10, "#555", "end")
        checks.append((tw(s, 10), lcx - 9 - 228, s + "  [must start right of x=228]"))
# feed: right from the problem box into BC
fy = LY[0] + NH / 2
arrow(PX + PW, fy, LX - 2, fy, GREEN, "r00fg")
text(PX + PW + 8, fy - 17, "Learning from a fixed log", 11.5, GREEN, bold=True)
text(PX + PW + 8, fy - 5, "no robot time: learn from the recording", 10, "#555")
check("Learning from a fixed log", 11.5, True, LX - PX - PW - 12)
check("no robot time: learn from the recording", 10, False, LX - PX - PW - 12)

# ---------------------------------------------------------------- off-policy: bottom row
op = [("Q from transitions", "Card 5"), ("DDPG", "Card 5"), ("TD3", "Card 5"), ("SAC", "Card 6"), ("RLPD", "Card 7")]
ows = [114, 92, 92, 92, 92]          # the first name is the longest
ogap = (X1 - X0 - sum(ows)) / (len(op) - 1)
OY = 330
op_x = [X0 + sum(ows[:i]) + i * ogap for i in range(len(op))]
for (n, t), x, w_ in zip(op, op_x, ows):
    node(x, OY, w_, NH, n, t, GREY, GREY_F)
op_lab = [["continuous actions:", "an actor climbs Q"],
          ["Q’s errors lean up:", "twin critics, target", "smoothing, delay"],
          ["borrowed noise and", "flip-flops: pay α", "per nat of entropy"],
          ["hours of robot time:", "half of each batch", "from prior data"]]
for i in range(len(op) - 1):
    xa, xb = op_x[i] + ows[i], op_x[i + 1]
    ow = min(ows[i], ows[i + 1])
    arrow(xa + 2, OY + NH / 2, xb - 2, OY + NH / 2, GREY, "r00fk")
    cx = (xa + xb) / 2
    for j, s in enumerate(op_lab[i]):
        text(cx, OY + NH + 15 + 12 * j, s, 10, "#555", "middle")
        check(s, 10, False, ow + ogap - 6)
# feed: down from the problem box, then right into Q
poly([(pcx, PY + PH), (pcx, OY + NH / 2), (X0 - 2, OY + NH / 2)], GREY, "r00fk")
oh = ["Off-policy actor-critic", "PPO throws its data away:", "learn Q from every", "transition you store"]
OHX, OHY = pcx + 8, 204
text(OHX, OHY, oh[0], 11.5, "#333", bold=True)
check(oh[0], 11.5, True, 222 - OHX)
for j, s in enumerate(oh[1:]):
    text(OHX, OHY + 14 + 12 * j, s, 10, "#555")
    check(s, 10, False, 222 - OHX)

# ---------------------------------------------------------------- dashed cousins (orange, dashed)
# (b) the Q critic -> AWAC: up from Q's top, right into AWAC's left side
qcx = op_x[0] + ows[0] / 2
by = LY[2] + NH / 2
poly([(qcx, OY), (qcx, by), (LX - 2, by)], COUSIN, "r00fo", dashed=True)
for j, s in enumerate(["AWAC’s judge is", "this branch’s Q critic"]):
    text(qcx + 8, by + 16 + 12 * j, s, 10, COUSIN, italic=True)
    check(s, 10, False, LX - qcx - 12)
rcx = op_x[4] + ows[4] / 2
# (a) AWR ~ SAC: right from AWR, down into SAC (no arrowhead: cousins, not parent and child)
scx = op_x[3] + ows[3] / 2
ay = LY[1] + NH / 2
poly([(LX + LW, ay), (scx, ay), (scx, OY)], COUSIN, None, dashed=True)
for j, s in enumerate(["cousins: AWR’s exp(Â/β) and", "SAC’s exp(Q/α) tilt the same way"]):
    text(LX + LW + 10, ay - 18 + 12 * j, s, 10, COUSIN, italic=True)
    check(s, 10, False, rcx - LX - LW - 16)
# (c) the log -> RLPD: right from BC, down into RLPD
rcx = op_x[4] + ows[4] / 2
cy = LY[0] + NH / 2
poly([(LX + LW, cy), (rcx, cy), (rcx, OY - 2)], COUSIN, "r00fo", dashed=True)
for j, s in enumerate(["RLPD = SAC + prior data:", "a log like this one"]):
    text(LX + LW + 10, cy - 18 + 12 * j, s, 10, COUSIN, italic=True)
    check(s, 10, False, rcx - LX - LW - 14)

out.append("</svg>")
print("\n".join(out))
for w_, avail, s in checks:
    flag = "OK " if w_ <= avail else "TOO WIDE"
    print(f"{w_:6.1f} / {avail:6.1f}  {flag}  {s}", file=sys.stderr)
print(f"PG gap {pgap:.1f}, OP gap {ogap:.1f}", file=sys.stderr)
