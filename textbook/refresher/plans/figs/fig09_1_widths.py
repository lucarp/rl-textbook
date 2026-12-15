"""Figure 9.1: measure label widths (Noto Sans) against the box space they sit in."""
from PIL import ImageFont
R = "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"
B = "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"
def w(text, size, bold=False):
    f = ImageFont.truetype(B if bold else R, size * 10)   # measure at 10x for precision
    return f.getlength(text) / 10
# (text, font size, bold, available width): question boxes are 292 wide (centered), answer boxes 282 wide from x+12
checks = [
    ("Reading an algorithm’s code, line by line?", 11.5, False, 292 - 16),
    ("A real arm, with a human stepping in?", 11.5, False, 292 - 16),
    ("one algorithm per file: read it, don’t build on it", 10.5, False, 282 - 24),
    ("one file per algorithm: read it, don’t build on it", 10.5, False, 282 - 24),
    ("AWAC or IQL offline, then fit_online", 10.5, False, 282 - 24),
    ("a few CPU envs, like your rover’s 8", 10.5, False, 292 - 24),
    ("the same SB3 code on JAX, for SAC or TD3", 10.5, False, 282 - 24),
    ("CleanRL · CORL · your lab files", 12, True, 282 - 24),
]
for t, s, b, avail in checks:
    print(f"{w(t, s, b):6.1f} / {avail:5.1f}  {'OK ' if w(t, s, b) <= avail else 'TOO WIDE'}  {t}")
