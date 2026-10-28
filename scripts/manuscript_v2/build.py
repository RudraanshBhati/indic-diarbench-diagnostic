"""Build the reframed manuscript (MIKE.docx outline) as a Word file in the repo root.

    .venv-ml/Scripts/python.exe scripts/manuscript_v2/build.py

Separate from `scripts/manuscript/`, which builds the earlier diagnostic paper
and is left untouched. Close the document in Word before running.

Numbers are literals, by the same decision as the first manuscript: a paper's
numbers are a fixed claim. Their authority is `reports/*.csv` and the REFRAME
section of `CLAUDE.md`; if those and this file disagree, this file is stale.
`sections_a.py` holds §1-§4, `sections_b.py` holds §5-§8 and the references.
"""
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "reports" / "figures"
OUT = ROOT / "Diarization_Errors_Downstream_Cost_DRAFT.docx"

doc = Document()

st = doc.styles["Normal"]
st.font.name = "Calibri"
st.font.size = Pt(10.5)
st.paragraph_format.space_after = Pt(6)
st.paragraph_format.line_spacing = 1.15
for name, size in (("Heading 1", 15), ("Heading 2", 12.5), ("Heading 3", 11)):
    s = doc.styles[name]
    s.font.name = "Calibri"
    s.font.size = Pt(size)
    s.font.bold = True
    s.font.color.rgb = RGBColor(0x1A, 0x1A, 0x1A)


def H(text, level=1):
    doc.add_heading(text, level=level)


def P(text, italic=False):
    p = doc.add_paragraph()
    p.add_run(text).italic = italic
    return p


def BULLET(text):
    return doc.add_paragraph(text, style="List Bullet")


def LEAD(label, text):
    """Paragraph whose first phrase is bold — used for named findings."""
    p = doc.add_paragraph()
    p.add_run(label).bold = True
    p.add_run(" " + text)
    return p


def TABLE(caption, header, rows, widths=None):
    """Captioned table. Caption above, as speech venues expect."""
    c = doc.add_paragraph()
    r = c.add_run(caption)
    r.bold = True
    r.font.size = Pt(9.5)
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Light Grid Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        cell = t.rows[0].cells[i]
        cell.text = ""
        run = cell.paragraphs[0].add_run(h)
        run.bold = True
        run.font.size = Pt(9.5)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            cells[i].paragraphs[0].add_run(str(v)).font.size = Pt(9.5)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Inches(w)
    doc.add_paragraph()
    return t


def FIGURE(stem, caption, width=6.0):
    path = FIG / f"{stem}.png"
    if path.exists():
        doc.add_picture(str(path), width=Inches(width))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    c = doc.add_paragraph()
    r = c.add_run(caption)
    r.italic = True
    r.font.size = Pt(9.5)


def NOTE(text):
    """A visible drafting note. Every one of these must be gone before submission."""
    p = doc.add_paragraph()
    r = p.add_run("[DRAFT NOTE] " + text)
    r.font.color.rgb = RGBColor(0xB0, 0x30, 0x30)
    r.font.size = Pt(9.5)
    return p


if __name__ == "__main__":
    here = Path(__file__).parent
    g = dict(globals())
    for part in ("sections_a.py", "sections_b.py"):
        exec(compile((here / part).read_text(encoding="utf-8"), part, "exec"), g)
    doc.save(str(OUT))
    words = sum(len(p.text.split()) for p in doc.paragraphs)
    print(f"wrote {OUT.name}: ~{words} words, {len(doc.tables)} tables")
