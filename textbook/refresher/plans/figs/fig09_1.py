"""Figure 9.1 (Card 9): the library decision chain, compact layout.

Prints the <svg> for r09-libraries.html. Geometry only; no data is plotted.
Label widths were checked with fig09_1_widths.py (Noto Sans metrics).
"""
STEP, H, TOP = 58, 42, 46          # row pitch, box height, y of the first row
QX, QW, AX, AW = 14, 292, 384, 282  # question box and answer box x / width
FONT = 'font-family="Noto Sans"'
rows = [  # (question, answer title, answer line, fill, stroke)
    ("Reading an algorithm’s code, line by line?", "CleanRL · CORL · your lab files",
     "one algorithm per file: read it, don’t build on it", "#e9ecf0", "#888"),
    ("A real arm, with a human stepping in?", "LeRobot: learner + actor",
     "SAC, half of each batch from prior data", "#eef6f0", "#4a8a5c"),
    ("Logs first, then going online?", "d3rlpy, in its own venv",
     "AWAC or IQL offline, then fit_online", "#eef6f0", "#4a8a5c"),
    ("Thousands of GPU envs in Isaac Lab?", "rsl_rl, through Isaac Lab",
     "PPO; rl_games when you want SAC", "#eaf1f8", "#4878a8"),
]
out = []
cx = QX + QW / 2
out.append('<defs><marker id="r09f1arr" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">'
           '<path d="M0,0 L8,4 L0,8 z" fill="#666"/></marker></defs>')
out.append(f'<rect x="87.1" y="6" width="145.8" height="24" rx="12" fill="#fff" stroke="#666" stroke-width="1.2"/>')
out.append(f'<text x="{cx:.1f}" y="22.5" {FONT} font-size="11.5" fill="#333" text-anchor="middle" font-weight="700">What are you doing?</text>')
out.append(f'<line x1="{cx:.1f}" y1="30.0" x2="{cx:.1f}" y2="{TOP - 2:.1f}" stroke="#666" stroke-width="1.5" marker-end="url(#r09f1arr)"/>')

def answer(y, title, line, fill, stroke):
    out.append(f'<rect x="{AX}" y="{y}" width="{AW}" height="{H}" rx="6" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>')
    out.append(f'<text x="{AX + 12:.1f}" y="{y + 17:.1f}" {FONT} font-size="12" fill="#222" text-anchor="start" font-weight="700">{title}</text>')
    out.append(f'<text x="{AX + 12:.1f}" y="{y + 33:.1f}" {FONT} font-size="10.5" fill="#555" text-anchor="start">{line}</text>')

def arrow_right(y, label):
    mid = y + H / 2
    out.append(f'<line x1="{QX + QW:.1f}" y1="{mid:.1f}" x2="{AX - 2:.1f}" y2="{mid:.1f}" stroke="#666" stroke-width="1.5" marker-end="url(#r09f1arr)"/>')
    out.append(f'<text x="{(QX + QW + AX) / 2:.1f}" y="{mid - 6:.1f}" {FONT} font-size="10.5" fill="#666" text-anchor="middle">{label}</text>')

for i, (q, t, l, fill, stroke) in enumerate(rows):
    y = TOP + i * STEP
    out.append(f'<rect x="{QX}" y="{y}" width="{QW}" height="{H}" rx="6" fill="#ffffff" stroke="#888" stroke-width="1.5"/>')
    out.append(f'<text x="{cx:.1f}" y="{y + 25:.1f}" {FONT} font-size="11.5" fill="#333" text-anchor="middle">{q}</text>')
    arrow_right(y, "yes")
    answer(y, t, l, fill, stroke)
    ny = y + STEP
    out.append(f'<line x1="{cx:.1f}" y1="{y + H:.1f}" x2="{cx:.1f}" y2="{ny - 2:.1f}" stroke="#666" stroke-width="1.5" marker-end="url(#r09f1arr)"/>')
    out.append(f'<text x="{cx + 8:.1f}" y="{ny - 5:.1f}" {FONT} font-size="10.5" fill="#666" text-anchor="start">no</text>')

y = TOP + len(rows) * STEP   # the fall-through: SB3, then SBX
out.append(f'<rect x="{QX}" y="{y}" width="{QW}" height="{H}" rx="6" fill="#eaf1f8" stroke="#4878a8" stroke-width="1.5"/>')
out.append(f'<text x="{QX + 12:.1f}" y="{y + 17:.1f}" {FONT} font-size="12" fill="#222" text-anchor="start" font-weight="700">SB3: PPO, SAC, TD3</text>')
out.append(f'<text x="{QX + 12:.1f}" y="{y + 33:.1f}" {FONT} font-size="10.5" fill="#555" text-anchor="start">a few CPU envs, like your rover’s 8</text>')
arrow_right(y, "faster?")
answer(y, "SBX", "the same SB3 code on JAX, for SAC or TD3", "#eaf1f8", "#4878a8")
height = y + H + 6
print(f'<svg viewBox="0 0 680 {height}" width="680" xmlns="http://www.w3.org/2000/svg">')
print("\n".join(out))
print("</svg>")
