"""Replace <!--SVG:name--> placeholders (or an existing <svg> right after the marker comment)
in a refresher card with the generated SVG files. Usage: insert_svgs.py card.html svgdir"""
import re, sys
from pathlib import Path
card, d = Path(sys.argv[1]), Path(sys.argv[2])
s = card.read_text(encoding="utf-8")
for m in re.findall(r"<!--SVG:(\w+)-->", s):
    svg = (d / f"{m}.svg").read_text(encoding="utf-8").strip()
    # replace marker plus any svg already following it
    s = re.sub(rf"<!--SVG:{m}-->\s*(<svg\b.*?</svg>)?", lambda _: f"<!--SVG:{m}-->\n{svg}", s, count=1, flags=re.S)
card.write_text(s, encoding="utf-8")
print("inserted into", card)
