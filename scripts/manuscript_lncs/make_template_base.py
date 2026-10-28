"""Turn Springer's Word template (splnproc1703.docm) into a clean base for build.py.

    .venv-ml/Scripts/python.exe scripts/manuscript_lncs/make_template_base.py <path to splnproc1703.docm>

Writes `scripts/manuscript_lncs/springer_base.docx`: the template's styles,
numbering and page setup, with the macros, the custom ribbon, the sample chart
and the running-head parts removed, and the content type changed from
macro-enabled to an ordinary document so python-docx can open it. The sample
text is left in place; build.py clears the body before writing the paper.

The AIST-2026 guidelines ask for no headers, footers or page numbers in the
camera-ready file, which is why the running heads go.
"""
import re
import sys
import zipfile
from pathlib import Path

SRC = Path(sys.argv[1])
OUT = Path(__file__).with_name("springer_base.docx")
DROP = re.compile(r"^(customUI/|word/vbaProject\.bin|word/vbaData\.xml|word/charts/|"
                  r"word/_rels/vbaProject\.bin\.rels|word/header\d\.xml|word/_rels/header\d\.xml\.rels)")

with zipfile.ZipFile(SRC) as zin, zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        name = item.filename
        if DROP.match(name):
            continue
        data = zin.read(name)
        if name == "[Content_Types].xml":
            x = data.decode("utf-8")
            x = x.replace("application/vnd.ms-word.document.macroEnabled.main+xml",
                          "application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml")
            x = re.sub(r'<Override PartName="/(word/vbaData\.xml|word/charts/[^"]+|customUI/[^"]+|'
                       r'word/header\d\.xml)"[^>]*/>', "", x)
            data = x.encode("utf-8")
        elif name == "_rels/.rels":
            x = data.decode("utf-8")
            x = re.sub(r'<Relationship [^>]*customUI[^>]*/>', "", x)
            data = x.encode("utf-8")
        elif name == "word/_rels/document.xml.rels":
            x = data.decode("utf-8-sig")
            x = re.sub(r'\s*<Relationship [^>]*(vbaProject|/chart"|header\d\.xml|hyperlink)[^>]*/>', "", x)
            data = x.encode("utf-8")
        elif name == "word/document.xml":
            x = data.decode("utf-8")
            x = re.sub(r"<w:(headerReference|footerReference)\b[^>]*/>", "", x)
            x = x.replace("<w:titlePg/>", "")
            data = x.encode("utf-8")
        zout.writestr(item, data)
print("wrote", OUT)
