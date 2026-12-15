#!/usr/bin/env python3
"""Build the Part I-II refresher (textbook/refresher/) into its own PDF.

Usage:
  python3 build_refresher.py                    -> textbook/rl-field-guide-part1-2-refresher.pdf
  python3 build_refresher.py --html-only        -> only build/refresher-book.html
  python3 build_refresher.py --only r03 [--out X.pdf] [--port N]
        renders one card standalone (no cover/TOC) to X.pdf (default build/refresher-r03.pdf).
        Each --only render uses Chrome port 9400 + card number unless --port is given,
        so several cards can render in parallel.

Reuses the full edition's pipeline (build.HEAD: CSS, MathJax, Paged.js) plus the gentle
edition's extra styles (build_gentle.EXTRA_CSS), and adds the refresher's own boxes.
"""
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build          # noqa: E402
import build_gentle   # noqa: E402

ROOT = build.ROOT
SRC = ROOT / "refresher"

CARDS = [
    "r00-map.html",
    "r01-rl-problem.html",
    "r02-policy-gradients.html",
    "r03-ppo-gae.html",
    "r04-awr-awac.html",
    "r05-offpolicy-td3.html",
    "r06-sac.html",
    "r07-rlpd.html",
    "r08-side-by-side.html",
    "r09-libraries.html",
    "r10-bridge-cheatsheet.html",
]

REFRESHER_CSS = """<style>
/* ---------- refresher additions ---------- */
/* What you saw on your rover: verified lab numbers */
.box.rover { border-color: #c6d3e3; border-left: 3px solid #4878a8; background: #f2f6fb; }
.box.rover .box-title { color: #2c5583; }
/* Train it: library + snippet */
.box.train { border-color: #d9d2bd; border-left: 3px solid #8a7a3a; background: #faf8f1; }
.box.train .box-title { color: #6b5d22; }
.box.train pre { margin: 0.4em 0 0.2em 0; font-size: 8.3pt; }
/* Recall check: questions, answers in small print */
.box.recall { border-color: #cfc8dc; background: #f7f5fb; }
.box.recall .box-title { color: #4c3f6b; }
.box.recall ol { margin: 0.25em 0 0.1em 1.2em; padding: 0; }
.box.recall li { margin: 0.3em 0; }
.box.recall .ans { display: block; font-size: 8.7pt; color: #5d6670; margin-top: 0.1em; }
/* one-line card summary under the h1 */
p.breath { font-family: "Noto Sans", sans-serif; font-size: 11.2pt; line-height: 1.45; color: #17385c;
           border-left: 4px solid #4878a8; padding: 4px 0 4px 12px; margin: 0.4em 0 0.9em 0; text-align: left; }
/* comparison / library tables: may break between rows */
table.tbl.compare { font-size: 8.4pt; width: 100%; break-inside: auto; margin: 0.7em 0; }
table.tbl.compare tr { break-inside: avoid; }
/* short tables that must not split: Paged.js does not repeat <thead> on the next page */
table.tbl.compare.keep { break-inside: avoid; }
table.tbl.compare th, table.tbl.compare td { padding: 3px 6px; text-align: left; }
/* cheat sheet: compact */
.cheat table.tbl { font-size: 8.2pt; width: 100%; }
.cheat table.tbl td, .cheat table.tbl th { padding: 3px 6px; text-align: left; }
/* inline SVGs: atomic blocks, never sliced at a page break (Figure 7.2 was) */
figure svg { display: block; margin: 0 auto; break-inside: avoid; page-break-inside: avoid; }
p.fieldguide { font-family: "Noto Sans", sans-serif; font-size: 8.8pt; color: #4b5866; text-align: left; }
</style>
"""


def head(standalone: bool) -> str:
    extra = build_gentle.EXTRA_CSS + REFRESHER_CSS
    if standalone:
        extra += "<style>section.chapter { break-before: auto; }</style>\n"
    h = build.HEAD.replace("</head>", extra + "</head>", 1)
    return h.replace("<title>Reinforcement Learning for Real Robots</title>",
                     "<title>PPO, SAC and Friends, Remembered</title>", 1)


def main() -> None:
    only = build_gentle.arg("--only")
    if only:
        matches = [c for c in CARDS if c.startswith(only)]
        if not matches:
            sys.exit(f"no card matches {only!r}")
        src = SRC / matches[0]
        if not src.exists():
            sys.exit(f"missing {src}")
        out_pdf = Path(build_gentle.arg("--out", str(ROOT / "build" / f"refresher-{only}.pdf"))).resolve()
        out_html = ROOT / "build" / f"refresher-tmp-{out_pdf.stem}.html"
        out_html.write_text(head(True) + src.read_text() + "\n" + build.FOOT)
        num = int(re.sub(r"\D", "", only) or 0)
        build_gentle.render(out_html, out_pdf, int(build_gentle.arg("--port", 9400 + num)))
        out_html.unlink(missing_ok=True)
        return

    parts = [head(False)]
    fm = SRC / "frontmatter.html"
    if fm.exists():
        parts.append(fm.read_text())
    missing = []
    for name in CARDS:
        p = SRC / name
        if p.exists():
            parts.append(f"\n<!-- ===== refresher/{name} ===== -->\n" + p.read_text())
        else:
            missing.append(name)
    parts.append(build.FOOT)
    out = ROOT / "build" / "refresher-book.html"
    out.write_text("\n".join(parts))
    print(f"wrote {out} ({out.stat().st_size} bytes)")
    if missing:
        print("MISSING cards:", ", ".join(missing))
    if "--html-only" in sys.argv:
        return
    os.environ["RENDER_OUTLINE"] = "1"   # PDF bookmarks from the headings (render.js)
    build_gentle.render(out, ROOT / "rl-field-guide-part1-2-refresher.pdf", 9291)


if __name__ == "__main__":
    main()
