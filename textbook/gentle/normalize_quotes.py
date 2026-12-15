#!/usr/bin/env python3
"""Normalize straight quotes to typographic ones in the gentle edition's prose.

Touches only HTML text nodes. Skips tags and attributes, <pre>, <code>, <script>, <style>, and
TeX segments (\\(...\\), \\[...\\]) so primes and code stay intact. Opening vs closing is decided
from the previous visible character, tracked across inline tags.

Usage: python3 normalize_quotes.py [--dry] files...
"""
import re
import sys
from pathlib import Path

SKIP_BLOCK = re.compile(r"<(pre|code|script|style)\b.*?</\1>", re.S)
TOKEN = re.compile(r"(<[^>]+>)")
TEX = re.compile(r"(\\\(.*?\\\)|\\\[.*?\\\])", re.S)
OPENERS = set(" \t\n([{—–-/ ")


def convert_text(t: str, prev: str):
    out = []
    for i, ch in enumerate(t):
        before = out[-1] if out else prev
        if ch == "'":
            nxt = t[i + 1] if i + 1 < len(t) else ""
            if before.isalnum() or before in ".,;:!?%)":
                out.append("’")          # apostrophe or closing single
            elif before in OPENERS or before == "":
                # opening single quote, unless it is an elision like 'em or '90s
                out.append("‘" if nxt.isalpha() else "’")
            else:
                out.append("’")
        elif ch == '"':
            out.append("“" if (before in OPENERS or before == "") else "”")
        else:
            out.append(ch)
    s = "".join(out)
    return s, (s[-1] if s else prev)


def normalize(src: str):
    # protect skip blocks
    keep = []

    def stash(m):
        keep.append(m.group(0))
        return f"\x00{len(keep) - 1}\x00"

    work = SKIP_BLOCK.sub(stash, src)
    parts = TOKEN.split(work)
    prev = " "
    changed = 0
    for i, part in enumerate(parts):
        if not part or part.startswith("<"):
            continue
        # split out TeX and stash markers; convert only plain prose pieces
        pieces = re.split(r"(\\\(.*?\\\)|\\\[.*?\\\]|\x00\d+\x00)", part, flags=re.S)
        for j, pc in enumerate(pieces):
            if not pc:
                continue
            if pc.startswith("\\(") or pc.startswith("\\[") or pc.startswith("\x00"):
                prev = "x"
                continue
            new, prev = convert_text(pc, prev)
            if new != pc:
                changed += sum(1 for a, b in zip(pc, new) if a != b)
                pieces[j] = new
        parts[i] = "".join(pieces)
    out = "".join(parts)
    out = re.sub(r"\x00(\d+)\x00", lambda m: keep[int(m.group(1))], out)
    return out, changed


def main():
    dry = "--dry" in sys.argv
    for f in [a for a in sys.argv[1:] if not a.startswith("--")]:
        p = Path(f)
        src = p.read_text()
        out, n = normalize(src)
        # sanity: tags must be byte-identical
        assert TOKEN.findall(src) == TOKEN.findall(out), f"tag mismatch in {f}"
        print(f"{p.name}: {n} quote(s) converted")
        if not dry and n:
            p.write_text(out)


if __name__ == "__main__":
    main()
