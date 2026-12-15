#!/usr/bin/env python3
"""Card 8, Figure 8.1: which method when? A chain of questions about your situation.

Same visual grammar as Figure 9.1 (questions left, answers right, "no" falls down).
Order of the questions: the policy class first (it overrides everything, as in Gentle Fig 12.7),
then the data you have, then the robot, then the simulator. Geometry only; no data plotted.
Label widths are measured in Noto Sans and printed to stderr.

Run: python3 r08_when.py > out/r08_f1.svg
"""
import sys
from PIL import ImageFont

R = "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"
B = "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"


def tw(text, size, bold=False):
    return ImageFont.truetype(B if bold else R, int(size * 10)).getlength(text) / 10


STEP, H, TOP = 54, 40, 44
QX, QW, AX, AW = 10, 300, 386, 300
FONT = 'font-family="Noto Sans"'
BLUE = ("#eaf1f8", "#4878a8")
GREEN = ("#eef6f0", "#4a8a5c")
GREY = ("#f4f4f4", "#888")
PART3 = ("#eef6f0", "#4a8a5c", 2.2)   # green: learning from data; thicker: it overrides the rest
rows = [  # question, answer title, answer line, colours
    ("Is the policy a diffusion or flow model?", "Weighting (AWR) or conditioning (RECAP)",
     "Part III: Gentle §12.3 and Chapter 13", PART3),
    ("Only a log, and no robot time?", "AWR, or AWAC",
     "Card 4; AWAC can go online later", GREEN),
    ("A real robot, with demos and interventions?", "RLPD-style SAC: LeRobot HIL-SERL",
     "Card 7: half of each batch from prior data", GREEN),
    ("Cheap simulation, many envs in parallel?", "PPO",
     "Card 3: SB3 on a few CPU envs, rsl_rl on thousands", BLUE),
]
fall = ("Otherwise: one env, and steps are dear", "SAC, or TD3",
        "Cards 5 and 6: reuse every step, more compute each", GREY)

checks = []
out = ['<defs><marker id="r08f1arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">'
       '<path d="M0,0 L8,4 L0,8 z" fill="#666"/></marker></defs>']
cx = QX + QW / 2
start = "What is your situation?"
sw = tw(start, 11.5, True) + 28
out.append(f'<rect x="{cx - sw / 2:.1f}" y="6" width="{sw:.1f}" height="24" rx="12" fill="#fff" stroke="#666" stroke-width="1.2"/>')
out.append(f'<text x="{cx:.1f}" y="22.5" {FONT} font-size="11.5" fill="#333" text-anchor="middle" font-weight="700">{start}</text>')
out.append(f'<line x1="{cx:.1f}" y1="30.0" x2="{cx:.1f}" y2="{TOP - 2:.1f}" stroke="#666" stroke-width="1.5" marker-end="url(#r08f1arr)"/>')


def answer(y, title, line, colours):
    fill, stroke = colours[:2]
    sw = colours[2] if len(colours) > 2 else 1.5
    out.append(f'<rect x="{AX}" y="{y}" width="{AW}" height="{H}" rx="6" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')
    out.append(f'<text x="{AX + 12:.1f}" y="{y + 16:.1f}" {FONT} font-size="12" fill="#222" font-weight="700">{title}</text>')
    out.append(f'<text x="{AX + 12:.1f}" y="{y + 31:.1f}" {FONT} font-size="10.5" fill="#555">{line}</text>')
    checks.append((tw(title, 12, True), AW - 24, title))
    checks.append((tw(line, 10.5), AW - 24, line))


def arrow_right(y, label):
    mid = y + H / 2
    out.append(f'<line x1="{QX + QW:.1f}" y1="{mid:.1f}" x2="{AX - 2:.1f}" y2="{mid:.1f}" stroke="#666" stroke-width="1.5" marker-end="url(#r08f1arr)"/>')
    out.append(f'<text x="{(QX + QW + AX) / 2:.1f}" y="{mid - 6:.1f}" {FONT} font-size="10.5" fill="#666" text-anchor="middle">{label}</text>')


for i, (q, t, l, col) in enumerate(rows):
    y = TOP + i * STEP
    out.append(f'<rect x="{QX}" y="{y}" width="{QW}" height="{H}" rx="6" fill="#ffffff" stroke="#888" stroke-width="1.5"/>')
    out.append(f'<text x="{cx:.1f}" y="{y + 24:.1f}" {FONT} font-size="11.5" fill="#333" text-anchor="middle">{q}</text>')
    checks.append((tw(q, 11.5), QW - 16, q))
    arrow_right(y, "yes")
    answer(y, t, l, col)
    ny = y + STEP
    out.append(f'<line x1="{cx:.1f}" y1="{y + H:.1f}" x2="{cx:.1f}" y2="{ny - 2:.1f}" stroke="#666" stroke-width="1.5" marker-end="url(#r08f1arr)"/>')
    out.append(f'<text x="{cx + 8:.1f}" y="{ny - 5:.1f}" {FONT} font-size="10.5" fill="#666">no</text>')

y = TOP + len(rows) * STEP          # the fall-through
q, t, l, col = fall
out.append(f'<rect x="{QX}" y="{y}" width="{QW}" height="{H}" rx="6" fill="#ffffff" stroke="#888" stroke-width="1.5" stroke-dasharray="4 3"/>')
out.append(f'<text x="{cx:.1f}" y="{y + 24:.1f}" {FONT} font-size="11.5" fill="#333" text-anchor="middle">{q}</text>')
checks.append((tw(q, 11.5), QW - 16, q))
arrow_right(y, "then")
answer(y, t, l, col)

height = y + H + 6
W = AX + AW + 4
print(f'<svg viewBox="0 0 {W} {height}" width="{W}" xmlns="http://www.w3.org/2000/svg">')
print("\n".join(out))
print("</svg>")
for w_, avail, s in checks:
    print(f"{w_:6.1f} / {avail:6.1f}  {'OK ' if w_ <= avail else 'TOO WIDE'}  {s}", file=sys.stderr)
print(f"size {W} x {height}", file=sys.stderr)
