#!/usr/bin/env python3
"""Paste computed SVG figures (plans/figs/out/<name>.svg) into a refresher card.

A card marks each figure with an HTML comment <!--FIG:<name>--> right after <figure>.
Re-running replaces the SVG that follows the marker, so figures can be regenerated.

Usage: python3 inject.py ../../r01-rl-problem.html
"""
import re
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent / "out"


def main(path: str) -> None:
    p = Path(path)
    src = p.read_text()

    def repl(m):
        name = m.group(2)
        svg = (OUT / f"{name}.svg").read_text().strip()
        return f"<figure><!--FIG:{name}-->\n{svg}"

    new, n = re.subn(r"(<figure>)?<!--FIG:([\w-]+)-->(\s*<svg\b.*?</svg>)?", repl, src, flags=re.S)
    p.write_text(new)
    print(f"{p.name}: {n} figure(s) injected")


if __name__ == "__main__":
    for a in sys.argv[1:]:
        main(a)
