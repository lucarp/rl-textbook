#!/usr/bin/env python3
"""Measure a gentle-edition chapter against GENTLE.md's budgets and mechanics.

Usage: python3 check_gentle.py [files...]        (default: all gentle/ch*.html)
       python3 check_gentle.py --json [files...]

Reports, per chapter: prose words, inline/display TeX, key equations, figures, boxes by class,
takeaways per <h2>, and a list of rule violations (hard caps, SVG id prefixes, ids duplicated
across the edition, \\color, raw < or > inside TeX, non-ASCII inside TeX, viewBox widths, long
paragraphs and sentences, hidden algebra phrases, required sections).
"""
import html as htmllib
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent

TEX_INLINE = re.compile(r"\\\((.*?)\\\)", re.S)
TEX_DISPLAY = re.compile(r"\\\[(.*?)\\\]", re.S)
HIDDEN_ALGEBRA = [r"⟹", r"\\implies", r"\\Rightarrow", r"rearranging gives", r"solving gives",
                  r"it follows that", r"after some algebra", r"one can show", r"it is easy to see"]


def strip_blocks(s: str) -> str:
    s = re.sub(r"<svg.*?</svg>", " ", s, flags=re.S)
    s = re.sub(r"<pre.*?</pre>", " ", s, flags=re.S)
    s = TEX_DISPLAY.sub(" ", s)
    s = TEX_INLINE.sub(" X ", s)        # an inline symbol counts as one word
    return s


def text_of(s: str) -> str:
    return htmllib.unescape(re.sub(r"<[^>]+>", " ", s))


def sentences(t: str):
    t = re.sub(r"\s+", " ", t).strip()
    if not t:
        return []
    # split on . ! ? followed by space + capital/quote/digit; good enough for prose metrics
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"“(])", t)
    return [p for p in parts if len(p.split()) > 0]


def boxes_with_bodies(src: str):
    """(class, inner html) for every <div class="box X">, matching nested divs by depth."""
    out = []
    for m in re.finditer(r'<div class="box ([a-z]+)"[^>]*>', src):
        depth, i = 1, m.end()
        for t in re.finditer(r"<(/?)div\b[^>]*>", src[i:]):
            depth += -1 if t.group(1) else 1
            if depth == 0:
                out.append((m.group(1), src[i:i + t.start()]))
                break
    return out


def check(path: Path, all_ids: Counter):
    src = path.read_text()
    m = re.search(r"ch(\d\d)", path.name)
    nn = m.group(1) if m else "??"
    v = []  # violations

    inline = TEX_INLINE.findall(src)
    display = TEX_DISPLAY.findall(src)
    keyeq = src.count('class="key-eq"')
    figs = len(re.findall(r"<svg\b", src))
    boxes = Counter(re.findall(r'class="box ([a-z]+)', src))
    prose = text_of(strip_blocks(src))
    words = len(prose.split())

    # required structure
    h2s = re.findall(r"<h2[^>]*>(.*?)</h2>", src, flags=re.S)
    if not re.search(r"chapter in one page", src, re.I):
        v.append("missing opening section 'The chapter in one page'")
    if not re.search(r'class="symbols"', src):
        v.append("missing <p class=\"symbols\"> line in the opening")
    if "checkpoint" not in boxes:
        v.append("missing checkpoint box")
    if not re.search(r"When you open the papers", src):
        v.append("missing 'When you open the papers and the code' box")
    if not re.search(r"Go deeper", src):
        v.append("missing 'Go deeper' paragraph")
    for need in ("lehome", "rig", "pitfall", "plain", "jargon"):
        if need not in boxes:
            v.append(f"missing box class '{need}'")
    if not re.search(r"\bmug\b", text_of(src), re.I):
        v.append("mug toy never mentioned")

    # takeaways: one per h2 section
    sections = re.split(r"(?=<h2\b)", src)[1:]
    for sec in sections:
        title = text_of(re.search(r"<h2[^>]*>(.*?)</h2>", sec, re.S).group(1)).strip()
        if 'class="takeaway"' not in sec:
            v.append(f"h2 section without takeaway: {title[:60]}")

    # budgets
    if len(inline) > 90:
        v.append(f"inline TeX {len(inline)} > hard cap 90 (target <= 60)")
    if len(display) > 8:
        v.append(f"display TeX {len(display)} > cap 8")
    if keyeq > 3:
        v.append(f"key equations {keyeq} > cap 3")
    nbox = sum(boxes.values())
    if nbox > 14:
        v.append(f"{nbox} boxes > cap 14 (EDITOR E2; 10-12 ideal)")
    for cls, body in boxes_with_bodies(src):
        n = len(text_of(TEX_INLINE.sub(" X ", body)).split())
        cap = {"deeper": 150, "jargon": 180, "checkpoint": 150, "plain": 150}.get(cls, 120)
        if n > cap + 15:
            v.append(f"box '{cls}' ~{n} words > {cap} (EDITOR E2): {text_of(body).strip()[:50]}")
    if re.search(r'<(?!svg|text|rect|line|path|circle|g\b|tspan|polygon|polyline|ellipse|marker)[a-z0-9]+\s[^>]*\bstyle="', src):
        v.append("inline style= attribute on an HTML element (EDITOR E8)")
    if figs < 5:
        v.append(f"figures {figs} < 5")
    if words < 4500:
        v.append(f"prose words {words} < 4500 (under-writing)")
    if words > 6500:
        v.append(f"prose words {words} > 6500")

    # TeX hygiene
    for seg in inline + display:
        if "\\color" in seg:
            v.append("\\color used in TeX (not available offline)")
        if "<" in seg or ">" in seg or "&lt;" in seg or "&gt;" in seg:
            v.append(f"raw angle bracket in TeX: {seg.strip()[:50]}")
        if re.search(r"[^\x00-\x7f]", seg):
            v.append(f"non-ASCII glyph inside TeX: {seg.strip()[:50]}")
    nums = [seg.strip() for seg in inline if re.search(r"^\s*-?\d+(\.\d+)?\s*$", seg)]
    if nums:
        v.append(f"{len(nums)} plain number(s) typeset as inline TeX (write as text): {', '.join(nums[:4])}")

    # hidden algebra
    for pat in HIDDEN_ALGEBRA:
        for mm in re.finditer(pat, src, re.I):
            ctx = text_of(src[max(0, mm.start() - 60): mm.end() + 40]).replace("\n", " ")
            v.append(f"hidden-algebra phrase '{pat}': …{ctx.strip()[:100]}…")

    # SVG ids and widths
    for svg in re.findall(r"<svg\b.*?</svg>", src, flags=re.S):
        vb = re.search(r'viewBox="\s*[-\d.]+\s+[-\d.]+\s+([\d.]+)\s+([\d.]+)', svg)
        if not vb:
            v.append("svg without viewBox")
        else:
            w, h = float(vb.group(1)), float(vb.group(2))
            if w > 700:
                v.append(f"svg viewBox width {w} > 700")
            if h > 420:
                v.append(f"svg viewBox height {h} > 420 (STYLE asks <= 320; tolerate to 420)")
        for i in re.findall(r'\bid="([^"]+)"', svg):
            if not i.startswith(f"g{nn}f"):
                v.append(f"svg id '{i}' not prefixed g{nn}f")
    for i in re.findall(r'\bid="([^"]+)"', src):
        all_ids[i] += 1

    # paragraph and sentence length (main-line <p>, not inside boxes' titles)
    long_par, long_sent = [], 0
    for p in re.findall(r"<p(?:\s[^>]*)?>(.*?)</p>", strip_blocks(src), flags=re.S):
        t = text_of(p)
        ss = sentences(t)
        if len(ss) > 4:
            long_par.append(t.strip()[:70])
        long_sent += sum(1 for s in ss if len(s.split()) > 30)
    if long_par:
        v.append(f"{len(long_par)} paragraph(s) with > 4 sentences, e.g. '{long_par[0]}…'")
    if long_sent > 15:
        v.append(f"{long_sent} sentences longer than 30 words (habit target: rare)")

    return {
        "file": path.name, "prose_words": words, "inline_tex": len(inline),
        "inline_per_100w": round(100 * len(inline) / max(words, 1), 2),
        "display_tex": len(display), "key_eq": keyeq, "figures": figs,
        "h2": len(h2s), "boxes": dict(boxes), "long_sentences": long_sent,
        "violations": v,
    }


def main():
    as_json = "--json" in sys.argv
    files = [Path(a) for a in sys.argv[1:] if not a.startswith("--")]
    every = sorted(HERE.glob("ch*.html"))
    if not files:
        files = every
    # ids are counted across the whole edition, so duplicates between files are caught
    all_ids = Counter()
    results = {f.name: check(f, all_ids) for f in every}
    out = []
    for f in files:
        r = results.get(f.name) or check(f, Counter())
        dups = [i for i, c in all_ids.items() if c > 1 and re.search(rf'\bid="{re.escape(i)}"', f.read_text())]
        for d in dups:
            r["violations"].append(f"id '{d}' used more than once in the edition")
        out.append(r)
    if as_json:
        print(json.dumps(out, indent=1))
        return
    for r in out:
        print(f"== {r['file']}: {r['prose_words']} words | inline TeX {r['inline_tex']} "
              f"({r['inline_per_100w']}/100w) | display {r['display_tex']} | key-eq {r['key_eq']} | "
              f"figs {r['figures']} | h2 {r['h2']} | boxes {r['boxes']}")
        for x in r["violations"]:
            print("   -", x)
        if not r["violations"]:
            print("   (no violations)")


if __name__ == "__main__":
    main()
