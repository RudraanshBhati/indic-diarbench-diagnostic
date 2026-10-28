"""Build the paper as a Word file in Springer LNCS/LNAI layout.

    # October submission (double-blind), hand-built LNCS layout:
    .venv-ml/Scripts/python.exe scripts/manuscript_lncs/build.py
    # Camera-ready revision on Springer's own Word template:
    .venv-ml/Scripts/python.exe scripts/manuscript_lncs/build.py \
        --content content_camera.py --template springer_base.docx --out Camera_Ready.docx

Figures first: `make_fig.py`. Page count and PDF: `check_pages.ps1 -Name <file>`.
Close the document in Word before running.

Two layouts, one text API (`content*.py` calls TITLE, H, P, TABLE, FIGURE, ...):

* **Template mode** (`--template`): the body is written into
  `springer_base.docx`, made from Springer's splnproc1703.docm by
  `make_template_base.py`, and every element takes the template's own named
  style — papertitle, author, address, abstract, keywords, heading1/heading2
  (numbered automatically by the template), p1a for first paragraphs and Normal
  after, bulletitem, equation, tablecaption, image, figurecaption, and
  referenceitem (numbered automatically). Running heads are removed, as the
  AIST-2026 guidelines require.
* **Hand-built mode** (no `--template`): the October submission's layout,
  reproducing the LNCS specification by direct formatting.

Citations are written `[@key]` and numbered in order of first use; with a
dict passed to REFERENCES the build fails on any reference that is cited but
missing or listed but never cited. Numbers are literals; their authority is
`reports/*.csv` and `CLAUDE.md`.
"""
import argparse
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Mm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
FIG = ROOT / "reports" / "figures"
OUT = ROOT / "MIKE2026_submission.docx"
FONT = "Times New Roman"
TEXT_WIDTH = Mm(122)

doc = None
TEMPLATE = False
_counter = {"h1": 0, "h2": 0, "table": 0, "fig": 0, "eq": 0, "ref": 0}
_first = {"flag": True}  # the paragraph after a heading, table or figure is not indented
MARKUP = re.compile(r"(\*\*.+?\*\*|\*.+?\*|\^.+?\^)")
CITE = re.compile(r"\[(@[\w-]+(?:\s*,\s*@[\w-]+)*)\]")
_cited: list[str] = []


# --------------------------------------------------------------------------- #
# Document set-up
# --------------------------------------------------------------------------- #

def _set_font(style, size, bold=False, italic=False):
    style.font.name = FONT
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.italic = italic
    style.font.color.rgb = RGBColor(0, 0, 0)
    fonts = style.element.get_or_add_rPr().get_or_add_rFonts()
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        fonts.set(qn(attr), FONT)
    # The default template points headings at a theme font, which wins over the name.
    for attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        fonts.attrib.pop(qn(attr), None)


def init_document(template: Path | None):
    global doc, TEMPLATE
    if template is not None:
        TEMPLATE = True
        doc = Document(str(template))
        body = doc.element.body
        for child in list(body):
            if child.tag != qn("w:sectPr"):
                body.remove(child)
        return
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Mm(210), Mm(297)
    sec.left_margin = sec.right_margin = Mm(44)
    sec.top_margin = sec.bottom_margin = Mm(52)
    normal = doc.styles["Normal"]
    _set_font(normal, 10)
    normal.paragraph_format.space_before = normal.paragraph_format.space_after = Pt(0)
    normal.paragraph_format.line_spacing_rule = WD_LINE_SPACING.AT_LEAST
    normal.paragraph_format.line_spacing = Pt(12)
    for name, size, before, after in (("Heading 1", 12, 18, 12), ("Heading 2", 10, 18, 12)):
        s = doc.styles[name]
        _set_font(s, size, bold=True)
        s.paragraph_format.space_before, s.paragraph_format.space_after = Pt(before), Pt(after)
        s.paragraph_format.keep_with_next = True
        s.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    hyph = OxmlElement("w:autoHyphenation")
    hyph.set(qn("w:val"), "true")
    doc.settings.element.append(hyph)


# --------------------------------------------------------------------------- #
# Text helpers
# --------------------------------------------------------------------------- #

def _numbers(keys: list[str]) -> str:
    nums = []
    for k in keys:
        if k not in _cited:
            _cited.append(k)
        nums.append(_cited.index(k) + 1)
    nums = sorted(set(nums))
    out, i = [], 0
    while i < len(nums):  # [3, 4, 5] -> [3–5]
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        out.append(f"{nums[i]}–{nums[j]}" if j - i >= 2 else ", ".join(map(str, nums[i:j + 1])))
        i = j + 1
    return "[" + ", ".join(out) + "]"


def _cite(text: str) -> str:
    return CITE.sub(lambda m: _numbers([k.strip()[1:] for k in m.group(1).split(",")]), text)


def _runs(p, text, size=None):
    """`**bold**`, `*italic*` and `^superscript^` are the only markup the text uses."""
    text = _cite(text)
    for part in MARKUP.split(text):
        if not part:
            continue
        if part.startswith("**"):
            r = p.add_run(part[2:-2])
            r.bold = True
        elif part.startswith("^"):
            r = p.add_run(part[1:-1])
            r.font.superscript = True
        elif part.startswith("*"):
            r = p.add_run(part[1:-1])
            r.italic = True
        else:
            r = p.add_run(part)
        if size:
            r.font.size = Pt(size)
    return p


def _para(style=None):
    p = doc.add_paragraph()
    if TEMPLATE and style:
        p.style = doc.styles[style]
    return p


def _small(p, before=0, after=0):
    p.paragraph_format.line_spacing = Pt(11)
    p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(before), Pt(after)
    return p


def _no_numbering(p):
    """Switch a numbered style's list numbering off for one paragraph (numId 0)."""
    ppr = p._p.get_or_add_pPr()
    num = OxmlElement("w:numPr")
    for tag, val in (("w:ilvl", "0"), ("w:numId", "0")):
        el = OxmlElement(tag)
        el.set(qn("w:val"), val)
        num.append(el)
    ppr.append(num)


# --------------------------------------------------------------------------- #
# The text API used by content*.py
# --------------------------------------------------------------------------- #

def TITLE(text):
    if TEMPLATE:
        _runs(_para("papertitle"), text)
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing = Pt(17)
    p.paragraph_format.space_after = Pt(20)
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(14)


def AUTHORS(names, address):
    """``address`` lines are separated by newlines; ``^1^`` marks a superscript."""
    if TEMPLATE:
        _runs(_para("author"), names)
        for line in address.split("\n"):
            _runs(_para("address"), line)
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(10)
    _runs(p, names)
    p = _small(doc.add_paragraph(), after=20)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _runs(p, address.replace("^", ""), size=9)


def ABSTRACT(text, keywords):
    if TEMPLATE:
        p = _para("abstract")
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.first_line_indent = Pt(0)
        _runs(p, f"**Abstract.** {text}")
        _runs(_para("keywords"), f"**Keywords:** {', '.join(keywords)}.")
        return
    for label, body, after in (("Abstract.", text, 11),
                               ("Keywords:", " · ".join(keywords), 0)):
        p = _small(doc.add_paragraph(), after=after)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = p.paragraph_format.right_indent = Cm(1)
        _runs(p, f"**{label}** {body}", size=9)


def H(text, level=1):
    if level == 1:
        _counter["h1"] += 1
        _counter["h2"] = 0
        num = f"{_counter['h1']}"
    else:
        _counter["h2"] += 1
        num = f"{_counter['h1']}.{_counter['h2']}"
    if TEMPLATE:  # the template numbers heading1/heading2 itself
        _runs(_para("heading1" if level == 1 else "heading2"), text)
    else:
        doc.add_heading(f"{num} {text}", level=level)
    _first["flag"] = True


def P(text):
    if TEMPLATE:
        p = _para("p1a" if _first["flag"] else "Normal")
    else:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        if not _first["flag"]:
            p.paragraph_format.first_line_indent = Cm(0.4)
    _first["flag"] = False
    return _runs(p, text)


def BULLET(text):
    if TEMPLATE:
        p = _para("bulletitem")
        p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(2)
        return _runs(p, text)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Cm(0.4)
    p.paragraph_format.first_line_indent = Cm(-0.4)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(0.4))
    return _runs(p, "•\t" + text)


def EQUATION(text):
    _counter["eq"] += 1
    p = _para("equation")
    if not TEMPLATE:
        p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(6)
        p.paragraph_format.tab_stops.add_tab_stop(TEXT_WIDTH // 2, WD_TAB_ALIGNMENT.CENTER)
        p.paragraph_format.tab_stops.add_tab_stop(TEXT_WIDTH, WD_TAB_ALIGNMENT.RIGHT)
    _runs(p, f"\t{text}\t({_counter['eq']})")
    _first["flag"] = True


def _rule(cell, edge):
    borders = cell._tc.get_or_add_tcPr().find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        cell._tc.get_or_add_tcPr().append(borders)
    el = OxmlElement(f"w:{edge}")
    for k, v in (("w:val", "single"), ("w:sz", "6"), ("w:space", "0"), ("w:color", "000000")):
        el.set(qn(k), v)
    borders.append(el)


def TABLE(caption, header, rows, widths):
    """Caption above, 9 pt, horizontal rules only. `widths` in mm, summing to <= 122."""
    _counter["table"] += 1
    if TEMPLATE:
        c = _para("tablecaption")
    else:
        c = _small(doc.add_paragraph(), before=12, after=6)
        c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    c.paragraph_format.keep_with_next = True
    _runs(c, f"**Table {_counter['table']}.** {caption}", size=None if TEMPLATE else 9)
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    # Word's default 1.9 mm cell padding wraps every narrow numeric column.
    mar = OxmlElement("w:tblCellMar")
    for side in ("left", "right"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:w"), "57")
        el.set(qn("w:type"), "dxa")
        mar.append(el)
    t._tbl.tblPr.append(mar)
    for col, w in zip(t.columns, widths):
        col.width = Mm(w)
    for i, line in enumerate([header, *rows]):
        for j, v in enumerate(line):
            cell = t.rows[i].cells[j]
            p = _small(cell.paragraphs[0])
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.first_line_indent = Pt(0)
            # Word only honours widths set on every cell; and keeping each row with
            # the next stops the table from breaking across a page.
            cell.width = Mm(widths[j])
            p.paragraph_format.keep_with_next = i < len(rows)
            _runs(p, str(v), size=9)
            if i == 0:
                _rule(cell, "top")
                _rule(cell, "bottom")
            if i == len(rows):
                _rule(cell, "bottom")
    _small(doc.add_paragraph(), after=6)
    _first["flag"] = True
    return t


def FIGURE(stem, caption, alt):
    """Caption below. `alt` is the alternative text Springer asks for."""
    _counter["fig"] += 1
    if TEMPLATE:
        pic = _para("image")
        pic.add_run().add_picture(str(FIG / f"{stem}.png"), width=TEXT_WIDTH)
    else:
        doc.add_picture(str(FIG / f"{stem}.png"), width=TEXT_WIDTH)
        pic = doc.paragraphs[-1]
        pic.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pic.paragraph_format.space_before = Pt(12)
    pic.paragraph_format.keep_with_next = True
    pic._p.find(".//" + qn("wp:docPr")).set("descr", alt)
    if TEMPLATE:
        c = _para("figurecaption")
    else:
        c = _small(doc.add_paragraph(), before=6, after=12)
        c.alignment = WD_ALIGN_PARAGRAPH.CENTER
    _runs(c, f"**Fig. {_counter['fig']}.** {caption}", size=None if TEMPLATE else 9)
    _first["flag"] = True


def CREDIT(label, text):
    p = _para("p1a")
    if TEMPLATE:
        p.paragraph_format.space_before = Pt(12)
    else:
        _small(p, before=12)
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    _runs(p, f"**{label}** {text}", size=9)


def REFERENCES(entries):
    """A list (printed as given) or a {key: entry} dict (printed in citation order).

    With a dict, a key cited but missing, or listed but never cited, stops the
    build: reviewers check both, and a silent mismatch is easy to miss by eye.
    """
    if isinstance(entries, dict):
        missing = [k for k in _cited if k not in entries]
        unused = [k for k in entries if k not in _cited]
        if missing or unused:
            raise SystemExit(f"citations: missing {missing}, never cited {unused}")
        entries = [entries[k] for k in _cited]
    if TEMPLATE:
        h = _para("heading1")
        _no_numbering(h)
        h.add_run("References")
        for entry in entries:  # referenceitem numbers itself
            _runs(_para("referenceitem"), entry)
        return
    doc.add_heading("References", level=1)
    for entry in entries:
        _counter["ref"] += 1
        p = _small(doc.add_paragraph())
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if "http" in entry else WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Cm(0.6)
        p.paragraph_format.first_line_indent = Cm(-0.6)
        p.paragraph_format.tab_stops.add_tab_stop(Cm(0.6))
        _runs(p, f"{_counter['ref']}.\t{entry}", size=9)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--content", default="content.py",
                    help="content.py = the October submission; content_camera.py = the revision")
    ap.add_argument("--template", default=None,
                    help="springer_base.docx to write into Springer's own Word template")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    OUT = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    init_document(HERE / args.template if args.template else None)
    part = HERE / args.content
    ns = dict(globals())
    exec(compile(part.read_text(encoding="utf-8"), part.name, "exec"), ns)
    # The submission was double-blind; the camera-ready names its authors.
    meta_author = ns.get("META_AUTHOR", "Anonymous")
    doc.core_properties.author = meta_author
    doc.core_properties.last_modified_by = meta_author
    doc.core_properties.title = ns.get("META_TITLE", "MIKE 2026 submission")
    doc.core_properties.comments = ""
    doc.core_properties.subject = ""
    doc.core_properties.keywords = ""
    doc.save(str(OUT))
    words = sum(len(p.text.split()) for p in doc.paragraphs)
    print(f"wrote {OUT.name}: ~{words} words outside tables, {len(doc.tables)} tables"
          f"{' (Springer template)' if TEMPLATE else ''}")
