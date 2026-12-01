#!/usr/bin/env python3
"""Render paper/paper.md to paper/AP_Research_Submission.pdf via headless Chrome.

Requires Google Chrome (macOS install path below), PyMuPDF (`fitz`), and the
vendored MathJax bundle at .build_pdf/mj/tex-svg.js. Run from anywhere:

    python3 .build_pdf/build.py
"""
import html
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MD = os.path.join(ROOT, "paper", "paper.md")
OUT_HTML = os.path.join(HERE, "paper.html")
TMP_PDF = os.path.join(HERE, "paper_raw.pdf")
FINAL_PDF = os.path.join(ROOT, "paper", "AP_Research_Submission.pdf")

src = open(MD, encoding="utf-8").read()
lines = src.split("\n")
title = lines[0].lstrip("#").strip()
title_html = html.escape(title).replace(
    "Hall-Thruster", '<span style="white-space:nowrap">Hall-Thruster</span>'
)

body_before_refs = src.split("## 7. References")[0]
word_count = len(body_before_refs.split())


def portfolio_word_count(text):
    """College Board body count: abstract, tables, figures and references excluded."""
    body = text.split("## 7. References")[0]
    lines = body.split("\n")
    kept = []
    skip_abstract = False
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("**Abstract.**"):
            skip_abstract = True
            i += 1
            continue
        if skip_abstract:
            if line.startswith("## 1."):
                skip_abstract = False
            else:
                i += 1
                continue
        if (
            line.startswith("![")
            or line.strip().startswith("*Figure")
            or line.startswith("|")
            or line.startswith("$$")
        ):
            i += 1
            continue
        if line.startswith("**Table"):
            while i < len(lines) and lines[i].strip():
                i += 1
            continue
        if line.startswith("#"):
            line = line.lstrip("#").strip()
        kept.append(line)
        i += 1
    return len(" ".join(kept).split())


portfolio_count = portfolio_word_count(src)

MATH_RE = re.compile(r"\$(.+?)\$")


def fmt_text(s):
    s = html.escape(s, quote=False)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", s)
    return s


def inline(s):
    parts, pos = [], 0
    for m in MATH_RE.finditer(s):
        parts.append(fmt_text(s[pos:m.start()]))
        parts.append(r"\(" + m.group(1) + r"\)")
        pos = m.end()
    parts.append(fmt_text(s[pos:]))
    out = "".join(parts)
    # Keep short phrases from splitting across a page break.
    for phrase in ("capture inside 577,000 km", "Towers et al., 2024"):
        out = out.replace(phrase, phrase.replace(" ", "\u00a0"))
    return out


def is_special(line):
    return (
        not line.strip()
        or line.startswith("#")
        or line.startswith("|")
        or line.startswith("$$")
        or line.startswith("- ")
        or line.startswith("![")
    )


blocks = []
in_refs = False
i = 1
while i < len(lines):
    line = lines[i]
    if not line.strip():
        i += 1
        continue
    if line.startswith("## "):
        heading = line[3:].strip()
        in_refs = heading.startswith("7.")
        attrs = ' class="newpage"' if in_refs else ""
        blocks.append(f"<h2{attrs}>{inline(heading)}</h2>")
        i += 1
        continue
    if line.startswith("### "):
        blocks.append(f"<h3>{inline(line[4:].strip())}</h3>")
        i += 1
        continue
    if line.startswith("$$"):
        m = re.match(r"\$\$(.+?)\$\$\s*$", line.strip())
        tex = m.group(1)
        num = None
        nm = re.search(r"\\qquad\s*\((\d+)\)\s*$", tex)
        if nm:
            num = nm.group(1)
            tex = tex[: nm.start()].rstrip()
        no = f'<span class="no">({num})</span>' if num else ""
        blocks.append(f'<div class="eq"><div class="body">\\[{tex}\\]</div>{no}</div>')
        i += 1
        continue
    if line.startswith("!"):
        m = re.match(r"!\[(.*?)\]\((.*?)\)", line.strip())
        alt, path = m.group(1), m.group(2)
        img = os.path.normpath(os.path.join(ROOT, "paper", path))
        caption = ""
        j = i + 1
        while j < len(lines) and not lines[j].strip():
            j += 1
        if j < len(lines) and lines[j].strip().startswith("*Figure"):
            cap = lines[j].strip()
            if cap.startswith("*") and not cap.startswith("**"):
                cap = cap[1:]
            if cap.endswith("*"):
                cap = cap[:-1]
            caption = f"<figcaption>{inline(cap)}</figcaption>"
            i = j + 1
        else:
            i += 1
        blocks.append(
            f'<figure><img src="file://{img}" alt="{html.escape(alt)}">{caption}</figure>'
        )
        continue
    if line.startswith("|"):
        tbl = []
        while i < len(lines) and lines[i].startswith("|"):
            tbl.append(lines[i].strip())
            i += 1
        rows = [[c.strip() for c in r.strip().strip("|").split("|")] for r in tbl]
        sep = rows[1]
        aligns = []
        for c in sep:
            c = c.strip()
            if c.startswith(":") and c.endswith(":"):
                aligns.append("center")
            elif c.endswith(":"):
                aligns.append("right")
            else:
                aligns.append("left")
        head, body = rows[0], rows[2:]
        th = "".join(
            f'<th style="text-align:{a}">{inline(c)}</th>' for c, a in zip(head, aligns)
        )
        trs = []
        for r in body:
            tds = "".join(
                f'<td style="text-align:{a}">{inline(c)}</td>' for c, a in zip(r, aligns)
            )
            trs.append(f"<tr>{tds}</tr>")
        cls = "data wide" if len(head) >= 7 else "data"
        if len(body) > 18:
            cls += " long"
        blocks.append(
            f'<table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{"".join(trs)}</tbody></table>'
        )
        continue
    if line.startswith("- "):
        items = []
        while i < len(lines) and lines[i].startswith("- "):
            items.append(f"<li>{inline(lines[i][2:].strip())}</li>")
            i += 1
        blocks.append(f"<ul>{''.join(items)}</ul>")
        continue
    para = []
    while i < len(lines) and not is_special(lines[i]):
        para.append(lines[i].strip())
        i += 1
    text = " ".join(para)
    cls = ' class="tcap"' if text.startswith("**Table") else (' class="ref"' if in_refs else "")
    blocks.append(f"<p{cls}>{inline(text)}</p>")

CSS = """
@page { size: Letter; margin: 1in; }
* { box-sizing: border-box; }
body { font-family: "Times New Roman", Times, serif; font-size: 12pt; line-height: 24pt;
       color: #000; margin: 0; -webkit-print-color-adjust: exact; }
p { margin: 0; text-align: left; }
h2, h3 { font-size: 12pt; line-height: 24pt; font-weight: bold; margin: 0; break-after: avoid; }
h2 { margin-top: 12pt; }
h3 { margin-top: 0; }
.newpage { break-before: page; }
p.tcap { font-weight: bold; margin-top: 4pt; break-after: avoid; }
p.ref { margin-left: 0.5in; text-indent: -0.5in; break-inside: avoid; }
table.data { width: 100%; border-collapse: collapse; font-size: 10pt; line-height: 13pt;
             margin: 2pt 0 10pt; break-inside: avoid; }
table.data th, table.data td { padding: 2.5pt 4pt; vertical-align: top; }
table.data thead th { border-top: 1pt solid #000; border-bottom: 0.75pt solid #000; }
table.data.wide { font-size: 9pt; line-height: 12pt; }
table.data.wide th, table.data.wide td { padding: 2pt 3pt; }
table.data.wide thead th { white-space: nowrap; }
table.data.long { break-inside: auto; }
table.data tbody tr:last-child td { border-bottom: 1pt solid #000; }
figure { margin: 8pt 0 10pt; break-inside: avoid; }
figure img { width: 97%; display: block; margin: 0 auto; }
figcaption { font-style: italic; font-size: 11pt; line-height: 15pt; text-align: left;
             margin-top: 5pt; }
.eq { position: relative; margin: 4pt 0; break-inside: avoid; }
.eq .body { text-align: center; }
.eq .no { position: absolute; right: 0; top: 50%; transform: translateY(-50%); }
ul { margin: 0; padding-left: 0.35in; }
li { margin: 0; }
code { font-family: "Courier New", monospace; font-size: 10pt; }
.titlepage { break-after: page; text-align: center; padding-top: 2.2in; }
.titlepage .t { font-size: 15pt; line-height: 21pt; font-weight: bold; margin: 0 auto; }
.titlepage .meta { margin-top: 2.2in; font-size: 12pt; line-height: 24pt; }
sup, sub { line-height: 0; }
"""

HTML = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>{CSS}</style>
<script>
window.MathJax = {{
  tex: {{ inlineMath: [['\\\\(', '\\\\)']], displayMath: [['\\\\[', '\\\\]']] }},
  svg: {{ fontCache: 'local' }},
  options: {{ enableMenu: false }}
}};
</script>
<script src="file://{os.path.join(HERE, 'mj', 'tex-svg.js')}"></script>
</head><body>
<section class="titlepage">
  <div class="t">{title_html}</div>
  <div class="meta">AP Research<br>May 2027<br>Word count: {portfolio_count:,}</div>
</section>
{os.linesep.join(blocks)}
</body></html>
"""

open(OUT_HTML, "w", encoding="utf-8").write(HTML)
print("word count:", word_count)
print("portfolio word count:", portfolio_count)

chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
profile = os.path.join(HERE, "chrome-profile")
cmd = [
    chrome,
    "--headless=new",
    "--disable-gpu",
    "--no-pdf-header-footer",
    "--run-all-compositor-stages-before-draw",
    "--virtual-time-budget=60000",
    f"--user-data-dir={profile}",
    f"--print-to-pdf={TMP_PDF}",
    "file://" + OUT_HTML,
]
subprocess.run(cmd, check=True)
if not os.path.exists(TMP_PDF):
    sys.exit("Chrome produced no PDF")

import fitz  # noqa: E402  (PyMuPDF, system python)

doc = fitz.open(TMP_PDF)
total = doc.page_count
for idx, page in enumerate(doc):
    label = f"Page {idx + 1} of {total}"
    size = 10
    width = fitz.get_text_length(label, fontname="times-roman", fontsize=size)
    page.insert_text(
        ((612 - width) / 2, 750), label, fontname="times-roman", fontsize=size
    )
doc.set_metadata({"title": title, "author": "", "subject": "AP Research", "producer": "Chrome"})
doc.save(FINAL_PDF, garbage=4, deflate=True)
doc.close()
print("wrote", FINAL_PDF, "pages", total)
