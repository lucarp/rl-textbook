#!/usr/bin/env python3
"""Measure a refresher card against REFRESHER.md's budgets and mechanics.

Usage: python3 check_refresher.py [files...]      (default: all refresher/r*.html)
       python3 check_refresher.py --json [files...]

Two profiles:
  * algorithm cards r01-r07: full card structure (breath line, symbols line, rover box,
    train box, recall box, Field Guide line, takeaway per h2) and tight budgets;
  * other cards (r00 map, r08 side by side, r09 libraries, r10 bridge + cheat sheet):
    hygiene checks only, with their own word ranges.
Reuses the gentle edition's helpers (TeX hygiene, box bodies, sentence metrics).
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gentle"))
from check_gentle import (TEX_INLINE, TEX_DISPLAY, HIDDEN_ALGEBRA, strip_blocks,  # noqa: E402
                          text_of, sentences, boxes_with_bodies)

ALGO = {f"r0{i}" for i in range(1, 8)}
WORDS = {  # (min, max) prose words
    "r00": (300, 900), "r08": (700, 1800), "r09": (1400, 3200), "r10": (500, 1600),
}
ALGO_WORDS = (900, 1700)
BOX_CAP = {"recall": 170, "train": 140, "rover": 130, "jargon": 150, "plain": 130,
           "pitfall": 120, "deeper": 150, "reminder": 120, "rig": 120}


def check(path: Path, all_ids: Counter):
    src = path.read_text()
    m = re.match(r"(r\d\d)", path.name)
    rr = m.group(1) if m else "r??"
    algo = rr in ALGO
    v = []

    inline = TEX_INLINE.findall(src)
    display = TEX_DISPLAY.findall(src)
    keyeq = src.count('class="key-eq"')
    figs = len(re.findall(r"<svg\b", src))
    tables = len(re.findall(r"<table\b", src))
    boxes = Counter(re.findall(r'class="box ([a-z]+)', src))
    words = len(text_of(strip_blocks(src)).split())

    if not re.search(rf'<section class="chapter" id="{rr}"', src):
        v.append(f'missing <section class="chapter" id="{rr}">')
    if algo:
        if 'class="breath"' not in src:
            v.append('missing <p class="breath"> one-breath summary under the h1')
        if 'class="symbols"' not in src:
            v.append('missing <p class="symbols"> line')
        for need in ("rover", "train", "recall", "pitfall"):
            if need not in boxes:
                v.append(f"missing box class '{need}'")
        if 'class="fieldguide"' not in src:
            v.append('missing <p class="fieldguide"> pointer line')
        for sec in re.split(r"(?=<h2\b)", src)[1:]:
            title = text_of(re.search(r"<h2[^>]*>(.*?)</h2>", sec, re.S).group(1)).strip()
            if 'class="takeaway"' not in sec:
                v.append(f"h2 section without takeaway: {title[:60]}")
        lo, hi = ALGO_WORDS
        if len(inline) > 40:
            v.append(f"inline TeX {len(inline)} > cap 40 (target <= 25)")
        if len(display) > 4:
            v.append(f"display TeX {len(display)} > cap 4")
        if keyeq > 2:
            v.append(f"key equations {keyeq} > cap 2")
        if figs < 2:
            v.append(f"figures {figs} < 2")
        if sum(boxes.values()) > 8:
            v.append(f"{sum(boxes.values())} boxes > cap 8")
    else:
        lo, hi = WORDS.get(rr, (300, 3500))
        if len(inline) > 60:
            v.append(f"inline TeX {len(inline)} > cap 60")
    if words < lo:
        v.append(f"prose words {words} < {lo}")
    if words > hi:
        v.append(f"prose words {words} > {hi}")

    for cls, body in boxes_with_bodies(src):
        n = len(text_of(TEX_INLINE.sub(" X ", re.sub(r"<pre.*?</pre>", " ", body, flags=re.S))).split())
        cap = BOX_CAP.get(cls, 130)
        if n > cap + 15:
            v.append(f"box '{cls}' ~{n} words > {cap}: {text_of(body).strip()[:50]}")
    if re.search(r'<(?!svg|text|rect|line|path|circle|g\b|tspan|polygon|polyline|ellipse|marker)[a-z0-9]+\s[^>]*\bstyle="', src):
        v.append("inline style= attribute on an HTML element (Paged.js may hide it)")

    for seg in inline + display:
        if "\\color" in seg:
            v.append("\\color used in TeX (not available offline)")
        if "<" in seg or ">" in seg or "&lt;" in seg or "&gt;" in seg:
            v.append(f"raw angle bracket in TeX: {seg.strip()[:50]}")
        if re.search(r"[^\x00-\x7f]", seg):
            v.append(f"non-ASCII glyph inside TeX: {seg.strip()[:50]}")
    nums = [seg.strip() for seg in inline if re.search(r"^\s*-?\d+(\.\d+)?\s*$", seg)]
    if nums:
        v.append(f"{len(nums)} plain number(s) typeset as inline TeX: {', '.join(nums[:4])}")
    for pat in HIDDEN_ALGEBRA:
        for mm in re.finditer(pat, src, re.I):
            ctx = text_of(src[max(0, mm.start() - 60): mm.end() + 40]).replace("\n", " ")
            v.append(f"hidden-algebra phrase '{pat}': …{ctx.strip()[:90]}…")

    for svg in re.findall(r"<svg\b.*?</svg>", src, flags=re.S):
        vb = re.search(r'viewBox="\s*[-\d.]+\s+[-\d.]+\s+([\d.]+)\s+([\d.]+)', svg)
        if not vb:
            v.append("svg without viewBox")
        else:
            w, h = float(vb.group(1)), float(vb.group(2))
            if w > 700:
                v.append(f"svg viewBox width {w} > 700")
            if h > 420:
                v.append(f"svg viewBox height {h} > 420")
        for i in re.findall(r'\bid="([^"]+)"', svg):
            if not i.startswith(f"{rr}f"):
                v.append(f"svg id '{i}' not prefixed {rr}f")
    for i in re.findall(r'\bid="([^"]+)"', src):
        all_ids[i] += 1

    long_par, long_sent = [], 0
    for p in re.findall(r"<p(?:\s[^>]*)?>(.*?)</p>", strip_blocks(src), flags=re.S):
        ss = sentences(text_of(p))
        if len(ss) > 4:
            long_par.append(text_of(p).strip()[:70])
        long_sent += sum(1 for s in ss if len(s.split()) > 30)
    if long_par:
        v.append(f"{len(long_par)} paragraph(s) with > 4 sentences, e.g. '{long_par[0]}…'")
    if long_sent > 6:
        v.append(f"{long_sent} sentences longer than 30 words (cap 6)")

    return {"file": path.name, "prose_words": words, "inline_tex": len(inline),
            "display_tex": len(display), "key_eq": keyeq, "figures": figs, "tables": tables,
            "boxes": dict(boxes), "long_sentences": long_sent, "violations": v}


def main():
    as_json = "--json" in sys.argv
    files = [Path(a) for a in sys.argv[1:] if not a.startswith("--")]
    every = sorted(HERE.glob("r[0-9][0-9]*.html"))
    files = files or every
    all_ids = Counter()
    results = {f.name: check(f, all_ids) for f in every}
    out = []
    for f in files:
        r = results.get(f.name) or check(f, Counter())
        for d in [i for i, c in all_ids.items() if c > 1 and re.search(rf'\bid="{re.escape(i)}"', f.read_text())]:
            r["violations"].append(f"id '{d}' used more than once in the refresher")
        out.append(r)
    if as_json:
        print(json.dumps(out, indent=1))
        return
    total = 0
    for r in out:
        total += r["prose_words"]
        print(f"== {r['file']}: {r['prose_words']} words | inline TeX {r['inline_tex']} | display "
              f"{r['display_tex']} | key-eq {r['key_eq']} | figs {r['figures']} | tables {r['tables']} | "
              f"boxes {r['boxes']}")
        for x in r["violations"]:
            print("   -", x)
        if not r["violations"]:
            print("   (no violations)")
    print(f"total prose words: {total}")


if __name__ == "__main__":
    main()
