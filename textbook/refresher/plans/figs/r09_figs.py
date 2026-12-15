#!/usr/bin/env python3
"""Figure 9.1 for refresher card r09 (libraries): a decision flow, situation -> library.

No data is plotted; the script only lays out the boxes and checks, with the real
Noto Sans metrics, that every label fits inside its box. Prints the SVG and writes
plans/figs/out/r09_fig1.svg.
"""
from pathlib import Path

from PIL import ImageFont

REG = "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"
BOLD = "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"


def width(text, size, bold=False):
    return ImageFont.truetype(BOLD if bold else REG, size).getlength(text)


W = 680
LX, LW = 14, 292          # left column: the questions
RX, RW = 384, 282         # right column: the picks
TOP, STEP, BH = 52, 66, 46
PAD = 12

BLUE, GREEN, GREY = "#4878a8", "#4a8a5c", "#888"
FILL = {BLUE: "#eaf1f8", GREEN: "#eef6f0", GREY: "#f4f5f7"}

questions = [
    "Reading to remember how a method works?",
    "A real arm, with a human stepping in?",
    "Logs first, then going online?",
    "Thousands of GPU envs in Isaac Lab?",
]
picks = [  # (title, subtitle, colour)
    ("CleanRL · CORL · your lab files", "one algorithm per file: read, don’t depend", GREY),
    ("LeRobot: learner + actor", "SAC, half of each batch from prior data", GREEN),
    ("d3rlpy, in its own venv", "IQL or AWAC offline, then fit_online", GREEN),
    ("rsl_rl, through Isaac Lab", "PPO; rl_games when you want SAC", BLUE),
]
default = ("SB3: PPO, SAC, TD3", "one env on a CPU, like your rover", BLUE)
jax = ("SBX", "the same SB3 code, on JAX", BLUE)

out = []
a = out.append
a(f'<svg viewBox="0 0 {W} {{H}}" width="{W}" xmlns="http://www.w3.org/2000/svg">')
a('<defs><marker id="r09f1arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">'
  '<path d="M0,0 L8,4 L0,8 z" fill="#666"/></marker></defs>')


def text(x, y, s, size=11, fill="#333", anchor="start", bold=False):
    fw = ' font-weight="700"' if bold else ""
    a(f'<text x="{x:.1f}" y="{y:.1f}" font-family="Noto Sans" font-size="{size}" fill="{fill}" '
      f'text-anchor="{anchor}"{fw}>{s}</text>')


def box(x, y, w, h, stroke, fill):
    a(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>')


def arrow(x1, y1, x2, y2):
    a(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#666" stroke-width="1.5" '
      f'marker-end="url(#r09f1arr)"/>')


def fits(s, size, bold, room, where):
    w = width(s, size, bold)
    assert w <= room, f"{where}: '{s}' is {w:.0f}px > {room}px"
    return w


def pick_box(x, y, title, sub, colour):
    box(x, y, RW, BH, colour, FILL[colour])
    fits(title, 12, True, RW - 2 * PAD, "pick title")
    fits(sub, 10.5, False, RW - 2 * PAD, "pick sub")
    text(x + PAD, y + 19, title, 12, "#222", bold=True)
    text(x + PAD, y + 36, sub, 10.5, "#555")


# start pill
start = "What are you doing?"
sw = fits(start, 11.5, True, LW, "start") + 28
cx = LX + LW / 2
a(f'<rect x="{cx - sw / 2:.1f}" y="8" width="{sw:.1f}" height="24" rx="12" fill="#fff" stroke="#666" stroke-width="1.2"/>')
text(cx, 24.5, start, 11.5, "#333", "middle", bold=True)
arrow(cx, 32, cx, TOP - 2)

for i, (q, (t, s, c)) in enumerate(zip(questions, picks)):
    y = TOP + i * STEP
    box(LX, y, LW, BH, GREY, "#ffffff")
    fits(q, 11.5, False, LW - 2 * PAD, "question")
    text(cx, y + BH / 2 + 4, q, 11.5, "#333", "middle")
    ym = y + BH / 2
    arrow(LX + LW, ym, RX - 2, ym)
    text((LX + LW + RX) / 2, ym - 6, "yes", 10.5, "#666", "middle")
    pick_box(RX, y, t, s, c)
    # "no" goes down to the next row
    arrow(cx, y + BH, cx, y + STEP - 2)
    text(cx + 8, y + BH + 14, "no", 10.5, "#666")

y = TOP + len(questions) * STEP
# default: SB3, drawn as a pick box in the left column
box(LX, y, LW, BH, default[2], FILL[default[2]])
fits(default[0], 12, True, LW - 2 * PAD, "default title")
fits(default[1], 10.5, False, LW - 2 * PAD, "default sub")
text(LX + PAD, y + 19, default[0], 12, "#222", bold=True)
text(LX + PAD, y + 36, default[1], 10.5, "#555")
ym = y + BH / 2
arrow(LX + LW, ym, RX - 2, ym)
text((LX + LW + RX) / 2, ym - 6, "faster?", 10.5, "#666", "middle")
pick_box(RX, y, *jax)

H = y + BH + 10
svg = "\n".join(out).replace("{H}", str(H)) + "\n</svg>"
assert H <= 420, H
Path(__file__).with_name("out").mkdir(exist_ok=True)
Path(__file__).with_name("out").joinpath("r09_fig1.svg").write_text(svg)
print(svg)
