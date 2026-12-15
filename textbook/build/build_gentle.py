#!/usr/bin/env python3
"""Build the gentle edition of Part III (textbook/gentle/) into its own PDF.

Usage:
  python3 build_gentle.py                       -> textbook/rl-field-guide-part3-gentle.pdf
  python3 build_gentle.py --html-only           -> only build/gentle-book.html
  python3 build_gentle.py --only ch09 [--out X.pdf]
        renders one chapter standalone (no cover/TOC) to X.pdf
        (default: build/gentle-ch09.pdf). Each --only render uses its own Chrome
        port (9300 + chapter number, or --port N), so several chapters can render in
        parallel; two renders of the SAME chapter at once need different --port and --out.

Reuses the full edition's CSS, MathJax and Paged.js pipeline (build.HEAD) and adds the
gentle edition's extra styles: larger type, reminder/deeper boxes, takeaways, calc blocks.
"""
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build  # noqa: E402  (HEAD, FOOT, ROOT; importing does not run its main())

ROOT = build.ROOT                      # textbook/
GENTLE = ROOT / "gentle"

CHAPTERS = [
    "ch08-why-gaussian-fails.html",
    "ch09-diffusion.html",
    "ch10-flow-matching.html",
    "ch11-vla.html",
    "ch12-ppo-vs-vla.html",
    "ch13-recap.html",
    "appendix-bridge.html",
]

EXTRA_CSS = """<style>
/* ---------- gentle edition overrides ---------- */
html { font-size: 10.9pt; line-height: 1.52; }
p { margin: 0.55em 0; }
h2 { margin-top: 1.4em; }
p.symbols { font-family: "Noto Sans", sans-serif; font-size: 8.8pt; color: #4b5866;
            background: #f4f7f9; border-radius: 3px; padding: 4px 9px; text-align: left; }
p.takeaway { font-family: "Noto Sans", sans-serif; font-size: 9.6pt; color: #17385c;
             border-top: 1px solid #d5dee8; padding-top: 5px; margin-top: 0.9em;
             text-align: left; break-before: avoid; }
p.takeaway::before { content: "In one line \\2192\\00a0"; font-weight: 700; color: #4878a8; }
/* Quick reminder: re-teaches an idea from Chapters 1-7 at the point of use */
.box.reminder { border: 1px solid #c9d9cc; border-left: 3px solid #4a8a5c; background: #f3f8f4; }
.box.reminder .box-title { color: #2e6b40; }
/* If you want the why: optional, skippable */
.box.deeper { border: 1px dashed #b9c2cc; background: #fafbfc; font-size: 9.2pt; color: #333; }
.box.deeper .box-title { color: #66727f; }
.box.deeper .opt-tag { font-weight: 400; text-transform: none; letter-spacing: 0;
                       color: #8a96a3; margin-left: 0.6em; }
.box.lehome { border-color: #e2c9b3; background: #fbf4ee; }
.box.lehome .box-title { color: #8a5426; }
pre.calc { font-family: "Noto Mono", "DejaVu Sans Mono", monospace; font-size: 8.9pt; line-height: 1.45;
           background: #fbfaf5; border: none; border-left: 3px solid #b0703a; border-radius: 0 4px 4px 0;
           padding: 6px 12px; margin: 0.8em 0; white-space: pre-wrap; break-inside: avoid; }
.key-eq { padding: 4px 12px; }
.gentle-intro p { text-align: left; }
section.toc-break { break-before: page; }
/* bridge appendix: dense reference tables, allowed to break between rows */
table.tbl.bridge { font-size: 8.1pt; width: 100%; break-inside: auto; margin: 0.6em 0; }
table.tbl.bridge tr { break-inside: avoid; }
table.tbl.bridge th, table.tbl.bridge td { padding: 2.5px 6px; }
table.tbl.bridge td { text-align: left; }
</style>
"""


def head(standalone: bool) -> str:
    extra = EXTRA_CSS
    if standalone:
        extra += "<style>section.chapter { break-before: auto; }</style>\n"
    h = build.HEAD.replace("</head>", extra + "</head>", 1)
    return h.replace("<title>Reinforcement Learning for Real Robots</title>",
                     "<title>Generative Policies, Gently</title>", 1)


def render(html_path: Path, pdf_path: Path, port: int) -> None:
    env = dict(os.environ, RENDER_PORT=str(port))
    subprocess.run(["node", str(ROOT / "build" / "render.js"), str(html_path), str(pdf_path)],
                   check=True, timeout=660, env=env)
    info = subprocess.run(["pdfinfo", str(pdf_path)], capture_output=True, text=True).stdout
    pages = [l for l in info.splitlines() if l.startswith("Pages")]
    print(f"rendered {pdf_path} — {pages[0] if pages else '?'}")


def arg(flag, default=None):
    if flag in sys.argv:
        return sys.argv[sys.argv.index(flag) + 1]
    return default


def main() -> None:
    only = arg("--only")
    if only:
        matches = [c for c in CHAPTERS if c.startswith(only)]
        if not matches:
            sys.exit(f"no chapter matches {only!r}")
        name = matches[0]
        src = GENTLE / name
        if not src.exists():
            sys.exit(f"missing {src}")
        out_pdf = Path(arg("--out", str(ROOT / "build" / f"gentle-{only}.pdf"))).resolve()
        # intermediate HTML must live in build/ for ../assets/; name it after the output so
        # parallel renders of the same chapter (different --out) never share a file
        out_html = ROOT / "build" / f"gentle-tmp-{out_pdf.stem}.html"
        out_html.write_text(head(True) + src.read_text() + "\n" + build.FOOT)
        num = int(re.sub(r"\D", "", only) or 0)
        render(out_html, out_pdf, int(arg("--port", 9300 + num)))
        out_html.unlink(missing_ok=True)
        return

    parts = [head(False)]
    fm = GENTLE / "frontmatter.html"
    if fm.exists():
        parts.append(fm.read_text())
    missing = []
    for name in CHAPTERS:
        p = GENTLE / name
        if p.exists():
            parts.append(f"\n<!-- ===== gentle/{name} ===== -->\n" + p.read_text())
        else:
            missing.append(name)
    parts.append(build.FOOT)
    out = ROOT / "build" / "gentle-book.html"
    out.write_text("\n".join(parts))
    print(f"wrote {out} ({out.stat().st_size} bytes)")
    if missing:
        print("MISSING chapters:", ", ".join(missing))
    if "--html-only" in sys.argv:
        return
    render(out, ROOT / "rl-field-guide-part3-gentle.pdf", 9290)


if __name__ == "__main__":
    main()
