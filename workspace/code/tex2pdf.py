"""Render a restricted LaTeX subset (as written for this paper) to PDF with ReportLab.

Supports: \\title, abstract, \\section/\\subsection/\\paragraph, itemize/enumerate,
table (booktabs tabular), figure (\\includegraphics), \\cite (numbered by first use),
\\label/\\ref, inline math (common macros), \\textbf/\\emph/\\texttt, thebibliography from refs.bib.
usage: tex2pdf.py paper.tex refs.bib figdir out.pdf
"""
import re, sys, os
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER, TA_LEFT
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image,
                                KeepTogether, ListFlowable, ListItem)
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

tex_path, bib_path, figdir, out = sys.argv[1:5]
src = open(tex_path, encoding="utf-8").read()
src = re.sub(r"(?<!\\)%.*", "", src)

# fonts with unicode coverage
FD = "C:/Windows/Fonts/"
try:
    pdfmetrics.registerFont(TTFont("Serif", FD + "times.ttf"))
    pdfmetrics.registerFont(TTFont("Serif-B", FD + "timesbd.ttf"))
    pdfmetrics.registerFont(TTFont("Serif-I", FD + "timesi.ttf"))
    pdfmetrics.registerFont(TTFont("Serif-BI", FD + "timesbi.ttf"))
    pdfmetrics.registerFont(TTFont("Mono", FD + "consola.ttf"))
    from reportlab.pdfbase.pdfmetrics import registerFontFamily
    registerFontFamily("Serif", normal="Serif", bold="Serif-B", italic="Serif-I", boldItalic="Serif-BI")
    F, FB, MONO = "Serif", "Serif-B", "Mono"
except Exception:
    F, FB, MONO = "Times-Roman", "Times-Bold", "Courier"

ST = {
    "title": ParagraphStyle("t", fontName=FB, fontSize=16, leading=20, alignment=TA_CENTER, spaceAfter=6),
    "author": ParagraphStyle("a", fontName=F, fontSize=10.5, alignment=TA_CENTER, spaceAfter=12),
    "abs": ParagraphStyle("ab", fontName=F, fontSize=9.5, leading=12.5, alignment=TA_JUSTIFY, leftIndent=1 * cm, rightIndent=1 * cm, spaceAfter=4),
    "absh": ParagraphStyle("abh", fontName=FB, fontSize=10.5, alignment=TA_CENTER, spaceAfter=4),
    "h1": ParagraphStyle("h1", fontName=FB, fontSize=12.5, leading=15, spaceBefore=12, spaceAfter=5),
    "h2": ParagraphStyle("h2", fontName=FB, fontSize=11, leading=13.5, spaceBefore=8, spaceAfter=3),
    "body": ParagraphStyle("b", fontName=F, fontSize=10.5, leading=13.8, alignment=TA_JUSTIFY, spaceAfter=6),
    "cap": ParagraphStyle("c", fontName=F, fontSize=9, leading=11.5, alignment=TA_JUSTIFY, spaceBefore=3, spaceAfter=10),
    "cell": ParagraphStyle("ce", fontName=F, fontSize=8.2, leading=10, alignment=TA_CENTER),
    "cellL": ParagraphStyle("cl", fontName=F, fontSize=8.2, leading=10, alignment=TA_LEFT),
    "ref": ParagraphStyle("r", fontName=F, fontSize=9, leading=11.2, leftIndent=0.7 * cm, firstLineIndent=-0.7 * cm, spaceAfter=2),
}

# ---------- bib ----------
bib = {}
for m in re.finditer(r"@\w+\{([^,]+),(.*?)\n\}", open(bib_path, encoding="utf-8").read(), re.S):
    f = dict((k.lower(), v.strip()) for k, v in re.findall(r"(\w+)\s*=\s*\{((?:[^{}]|\{[^{}]*\})*)\}", m.group(2)))
    bib[m.group(1).strip()] = f

# ---------- labels / cites ----------
labels, counters = {}, {"section": 0, "subsection": 0, "figure": 0, "table": 0, "equation": 0}
body = src[src.index("\\begin{document}") + 16: src.index("\\end{document}")]
sec = sub = 0
for m in re.finditer(r"\\(section|subsection)\*?\{|\\begin\{(figure|table|equation)\*?\}|\\label\{([^}]+)\}", body):
    if m.group(1) == "section":
        sec += 1; sub = 0; cur = str(sec)
    elif m.group(1) == "subsection":
        sub += 1; cur = f"{sec}.{sub}"
    elif m.group(2):
        counters[m.group(2)] += 1; cur = str(counters[m.group(2)])
    else:
        labels[m.group(3)] = cur
cite_order = []
for m in re.finditer(r"\\cite[pt]?\{([^}]+)\}", body):
    for k in m.group(1).split(","):
        k = k.strip()
        if k not in cite_order:
            cite_order.append(k)
cnum = {k: i + 1 for i, k in enumerate(cite_order)}

MATH = [(r"\\times", "×"), (r"\\pm", "±"), (r"\\le(q)?\b", "≤"), (r"\\ge(q)?\b", "≥"), (r"\\approx", "≈"),
        (r"\\to\b", "→"), (r"\\in\b", "∈"), (r"\\sum", "Σ"), (r"\\beta", "β"), (r"\\alpha", "α"), (r"\\chi", "χ"),
        (r"\\Delta", "Δ"), (r"\\mu", "μ"), (r"\\sigma", "σ"), (r"\\rho", "ρ"), (r"\\cdot", "·"), (r"\\ldots", "…"),
        (r"\\mathcal\{S\}", "𝒮"), (r"\\lvert|\\rvert|\\mid", "|"), (r"\\neq", "≠"), (r"\\infty", "∞"),
        (r"\\log", "log"), (r"\\min", "min"), (r"\\max", "max"), (r"\\left|\\right", ""), (r"\\quad", "  "),
        (r"\\,|\\;|\\!", " "), (r"\\hat\{(\w)\}", r"\1̂"), (r"\\bar\{(\w)\}", r"\1̄")]


def math(s):
    for a, b in MATH:
        s = re.sub(a, b, s)
    s = re.sub(r"\\(?:mathrm|text|operatorname|mathbf|textrm)\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", s)
    s = re.sub(r"_\{([^{}]*)\}", r"<sub>\1</sub>", s); s = re.sub(r"_(\w)", r"<sub>\1</sub>", s)
    s = re.sub(r"\^\{([^{}]*)\}", r"<super>\1</super>", s); s = re.sub(r"\^(\w|\S)", r"<super>\1</super>", s)
    s = s.replace("{", "").replace("}", "")
    return f"<i>{s}</i>" if re.search(r"[A-Za-z]", re.sub(r"<[^>]+>|log|min|max|AUC|SBR", "", s)) and len(s) < 6 else s


def inline(t):
    t = t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    t = t.replace("\\&amp;", "&amp;")
    t = re.sub(r"\$([^$]+)\$", lambda m: math(m.group(1).replace("&lt;", "<").replace("&gt;", ">")), t)
    t = re.sub(r"\\cite[pt]?\{([^}]+)\}", lambda m: "[" + ", ".join(str(cnum[k.strip()]) for k in m.group(1).split(",")) + "]", t)
    t = re.sub(r"\\(?:ref|cref|autoref)\{([^}]+)\}", lambda m: labels.get(m.group(1), "??"), t)
    t = re.sub(r"\\label\{[^}]+\}", "", t)
    for _ in range(3):
        t = re.sub(r"\\textbf\{([^{}]*)\}", r"<b>\1</b>", t)
        t = re.sub(r"\\(?:emph|textit)\{([^{}]*)\}", r"<i>\1</i>", t)
        t = re.sub(r"\\texttt\{([^{}]*)\}", rf'<font face="{MONO}">\1</font>', t)
        t = re.sub(r"\\textsc\{([^{}]*)\}", r"\1", t)
        t = re.sub(r"\\url\{([^{}]*)\}", r"\1", t)
    t = t.replace("~", " ").replace("``", "“").replace("''", "”").replace("---", "—").replace("--", "–")
    t = t.replace("\\%", "%").replace("\\_", "_").replace("\\#", "#").replace("\\ ", " ").replace("\\\\", " ")
    t = re.sub(r"\\(?:noindent|centering|small|footnotesize|scriptsize|hline|toprule|midrule|bottomrule)\b", "", t)
    t = t.replace("{", "").replace("}", "")
    return re.sub(r"\s+", " ", t).strip()


story = []
title = re.search(r"\\title\{(.*?)\}\s*\n", src, re.S).group(1)
story.append(Paragraph(inline(title), ST["title"]))
au = re.search(r"\\author\{(.*?)\}\s*\n", src, re.S)
story.append(Paragraph(inline(au.group(1)) if au else "", ST["author"]))

# tokenise body into blocks
pos = 0
blk = re.compile(r"\\begin\{(abstract|itemize|enumerate|table\*?|figure\*?|equation\*?)\}(.*?)\\end\{\1\}|\\(section|subsection)\*?\{([^}]*)\}|\\paragraph\{([^}]*)\}|\\bibliography\{[^}]*\}|\\maketitle|\\bibliographystyle\{[^}]*\}", re.S)


def paras(text):
    for p in re.split(r"\n\s*\n", text):
        if p.strip():
            story.append(Paragraph(inline(p), ST["body"]))


def table(content):
    cap = re.search(r"\\caption\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}", content)
    tab = re.search(r"\\begin\{tabular\}\{[^}]*\}(.*?)\\end\{tabular\}", content, re.S).group(1)
    rows, rules = [], []
    for line in re.split(r"\\\\", tab):
        if re.search(r"\\(toprule|midrule|bottomrule)", line):
            rules.append(len(rows))
        line = re.sub(r"\\(toprule|midrule|bottomrule|cmidrule\(?\w*\)?\{[^}]*\})", "", line).strip()
        if not line:
            continue
        cells = [c.strip() for c in re.split(r"(?<!\\)&", line)]
        out = []
        for i, c in enumerate(cells):
            mc = re.match(r"\\multicolumn\{(\d+)\}\{[^}]*\}\{(.*)\}$", c)
            if mc:
                out.append(Paragraph(inline(mc.group(2)), ST["cell"])); out += [""] * (int(mc.group(1)) - 1)
            else:
                out.append(Paragraph(inline(c), ST["cellL"] if i == 0 else ST["cell"]))
        rows.append(out)
    n = max(len(r) for r in rows); rows = [r + [""] * (n - len(r)) for r in rows]
    W = 17 * cm; first = 3.4 * cm if n > 4 else 5 * cm
    t = Table(rows, colWidths=[first] + [(W - first) / (n - 1)] * (n - 1), repeatRows=1)
    sty = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]
    for r in rules:
        sty.append(("LINEABOVE", (0, min(r, len(rows) - 1)), (-1, min(r, len(rows) - 1)), 0.8 if r in (0,) else 0.5, colors.black)) if r < len(rows) else \
            sty.append(("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black))
    t.setStyle(TableStyle(sty))
    lab = re.search(r"\\label\{([^}]+)\}", content)
    items = []
    if cap:
        items.append(Paragraph(f"<b>Table {labels.get(lab.group(1), '')}.</b> " + inline(cap.group(1)), ST["cap"]))
    items.append(t); items.append(Spacer(1, 8))
    story.append(KeepTogether(items))


def figure(content):
    g = re.search(r"\\includegraphics(?:\[([^\]]*)\])?\{([^}]+)\}", content)
    cap = re.search(r"\\caption\{((?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*)\}", content)
    lab = re.search(r"\\label\{([^}]+)\}", content)
    f = g.group(2); f = f if os.path.exists(f) else os.path.join(figdir, os.path.basename(f))
    frac = re.search(r"([\d.]+)\\(?:linewidth|textwidth)", g.group(1) or "")
    w = 17 * cm * (float(frac.group(1)) if frac else 1.0)
    from reportlab.lib.utils import ImageReader
    iw, ih = ImageReader(f).getSize()
    items = [Image(f, width=w, height=w * ih / iw)]
    if cap:
        items.append(Paragraph(f"<b>Figure {labels.get(lab.group(1), '') if lab else ''}.</b> " + inline(cap.group(1)), ST["cap"]))
    story.append(KeepTogether(items))


sec = sub = 0
for m in blk.finditer(body):
    paras(body[pos:m.start()]); pos = m.end()
    if m.group(1) == "abstract":
        story.append(Paragraph("Abstract", ST["absh"]))
        for p in re.split(r"\n\s*\n", m.group(2)):
            if p.strip():
                story.append(Paragraph(inline(p), ST["abs"]))
        story.append(Spacer(1, 8))
    elif m.group(1) in ("itemize", "enumerate"):
        items = [i for i in re.split(r"\\item\s*", m.group(2)) if i.strip()]
        story.append(ListFlowable([ListItem(Paragraph(inline(i), ST["body"]), leftIndent=14) for i in items],
                                  bulletType="bullet" if m.group(1) == "itemize" else "1", start=None if m.group(1) == "itemize" else 1,
                                  bulletFontSize=7 if m.group(1) == "itemize" else 10, leftIndent=14))
    elif m.group(1) and m.group(1).startswith("table"):
        table(m.group(2))
    elif m.group(1) and m.group(1).startswith("figure"):
        figure(m.group(2))
    elif m.group(1) and m.group(1).startswith("equation"):
        lab = re.search(r"\\label\{([^}]+)\}", m.group(2))
        eq = re.sub(r"\\label\{[^}]+\}", "", m.group(2))
        story.append(Paragraph(inline("$" + eq.strip() + "$") + (f"     ({labels[lab.group(1)]})" if lab else ""),
                               ParagraphStyle("eq", parent=ST["body"], alignment=TA_CENTER)))
    elif m.group(3) == "section":
        sec += 1; sub = 0; story.append(Paragraph(f"{sec}&nbsp;&nbsp;{inline(m.group(4))}", ST["h1"]))
    elif m.group(3) == "subsection":
        sub += 1; story.append(Paragraph(f"{sec}.{sub}&nbsp;&nbsp;{inline(m.group(4))}", ST["h2"]))
    elif m.group(5):
        nxt = re.search(r"\n\s*\n", body[pos:])
        end = pos + (nxt.start() if nxt else len(body) - pos)
        story.append(Paragraph(f"<b>{inline(m.group(5))}</b> " + inline(body[pos:end]), ST["body"])); pos = end
    elif m.group(0).startswith("\\bibliography{"):
        story.append(Paragraph("References", ST["h1"]))
        for k in cite_order:
            b = bib.get(k, {})
            aus = [a.strip() for a in b.get("author", "").split(" and ")]
            aus = [(a.split(",")[1].strip()[:1] + ". " + a.split(",")[0]) if "," in a else a for a in aus]
            astr = ", ".join(aus[:6]) + (", et al." if len(aus) > 6 else "")
            ven = b.get("journal") or b.get("booktitle") or b.get("howpublished") or b.get("publisher", "")
            extra = "".join([f", {b['volume']}" if b.get("volume") else "", f"({b['number']})" if b.get("number") else "",
                             f":{b['pages']}" if b.get("pages") else ""])
            doi = f". doi:{b['doi']}" if b.get("doi") else ""
            story.append(Paragraph(f"[{cnum[k]}] {inline(astr)}. {inline(b.get('title', k))}. <i>{inline(ven)}</i>{extra}, {b.get('year', '')}{doi}.", ST["ref"]))
paras(body[pos:])


def page(c, d):
    c.setFont(F, 8); c.setFillColor(colors.grey)
    c.drawCentredString(A4[0] / 2, 1.2 * cm, str(d.page))


SimpleDocTemplate(out, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
                  title=inline(title)).build(story, onFirstPage=page, onLaterPages=page)
print("wrote", out, "citations:", len(cite_order), "missing bib:", [k for k in cite_order if k not in bib])
