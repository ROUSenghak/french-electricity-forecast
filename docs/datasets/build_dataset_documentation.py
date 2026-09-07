"""Build the current four-layer guide and preserve the dated dataset dictionary.

Reads source code, saved reports and development Parquet metadata only. Does not run
the forecasting pipeline, read protected demand, or replace the legacy source PDF.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from xml.sax.saxutils import escape

import pyarrow.parquet as pq
from pypdf import PdfReader, PdfWriter
from pypdf.constants import PageLabelStyle
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Flowable,
    Frame,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LEGACY = HERE / "archive/project_dataset_documentation_2026-08-29.pdf"
OUTPUT = ROOT / "output/pdf/project_dataset_documentation.pdf"
TEMP = ROOT / "tmp/pdfs/dataset_validation"
NAVY = colors.HexColor("#17324D")
BLUE = colors.HexColor("#0072B2")
INK = colors.HexColor("#24323F")
MUTED = colors.HexColor("#526675")
PALE = colors.HexColor("#EFF5F8")
WIDTH = A4[0] - 48 * mm


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fonts():
    candidates = [
        Path("/System/Library/Fonts/Supplemental"),
        Path("/usr/share/fonts/truetype/dejavu"),
    ]
    for directory in candidates:
        if (directory / "Arial.ttf").exists():
            names = ["Arial.ttf", "Arial Bold.ttf", "Arial Italic.ttf"]
        elif (directory / "DejaVuSans.ttf").exists():
            names = ["DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans-Oblique.ttf"]
        else:
            continue
        for name, filename in zip(["Data", "Data-Bold", "Data-Italic"], names, strict=True):
            pdfmetrics.registerFont(TTFont(name, str(directory / filename)))
        pdfmetrics.registerFontFamily("Data", normal="Data", bold="Data-Bold", italic="Data-Italic")
        return
    raise RuntimeError("Install Arial or DejaVu Sans to render the dataset guide")


def inline(text):
    text = escape(text)
    text = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", text)
    return re.sub(r"`(.*?)`", r'<font name="Courier" size="8.7">\1</font>', text)


class Layers(Flowable):
    def __init__(self):
        super().__init__()
        self.width, self.height = WIDTH, 72

    def draw(self):
        labels = [
            "1. Schema<br/>and structure",
            "2. Data<br/>quality",
            "3. ML-specific<br/>checks",
            "4. Pipeline<br/>gates",
        ]
        width = (WIDTH - 30) / 4
        for i, text in enumerate(labels):
            x = i * (width + 10)
            self.canv.setFillColor(PALE)
            self.canv.setStrokeColor(BLUE)
            self.canv.roundRect(x, 13, width, 51, 4, fill=1, stroke=1)
            p = Paragraph(
                text,
                ParagraphStyle(
                    "diagram",
                    fontName="Data-Bold",
                    fontSize=10,
                    leading=14,
                    alignment=1,
                    textColor=NAVY,
                ),
            )
            _, height = p.wrap(width - 10, 45)
            p.drawOn(self.canv, x + 5, 13 + (51 - height) / 2)
            if i < 3:
                self.canv.line(x + width + 1, 38, x + width + 8, 38)
                self.canv.line(x + width + 5, 41, x + width + 8, 38)
                self.canv.line(x + width + 5, 35, x + width + 8, 38)


class Guide(BaseDocTemplate):
    def __init__(self, filename, date):
        super().__init__(
            str(filename),
            pagesize=A4,
            leftMargin=24 * mm,
            rightMargin=24 * mm,
            topMargin=24 * mm,
            bottomMargin=22 * mm,
            title="Dataset documentation: four layers of validation",
            author="Powercast project",
        )
        self.date = date
        self.heading_pages = []
        frame = Frame(
            self.leftMargin,
            self.bottomMargin,
            self.width,
            self.height,
            leftPadding=0,
            rightPadding=0,
            topPadding=0,
            bottomPadding=0,
        )
        self.addPageTemplates(PageTemplate(id="guide", frames=frame, onPage=self.decorate))

    def decorate(self, canvas, _doc):
        canvas.saveState()
        canvas.setFillColor(MUTED)
        canvas.setFont("Data", 8)
        canvas.drawString(24 * mm, A4[1] - 15 * mm, "POWERCAST / DATASET DOCUMENTATION")
        canvas.drawRightString(A4[0] - 24 * mm, A4[1] - 15 * mm, "CURRENT VALIDATION GUIDE")
        canvas.setStrokeColor(colors.HexColor("#CDD9E2"))
        canvas.line(24 * mm, A4[1] - 18 * mm, A4[0] - 24 * mm, A4[1] - 18 * mm)
        canvas.drawString(24 * mm, 12 * mm, f"Regional v2 guide / {self.date}")
        canvas.drawRightString(A4[0] - 24 * mm, 12 * mm, f"A-{self.page}")
        canvas.restoreState()

    def afterFlowable(self, flowable):
        if hasattr(flowable, "section_title"):
            title = flowable.section_title
            key = f"guide-{len(self.heading_pages)}"
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(title, key, level=0, closed=False)
            self.heading_pages.append({"title": title, "page": self.page})


def render_guide(markdown, snapshot):
    body = ParagraphStyle(
        "body",
        fontName="Data",
        fontSize=10.3,
        leading=14.2,
        textColor=INK,
        spaceAfter=7,
        allowWidows=0,
        allowOrphans=0,
    )
    h1 = ParagraphStyle(
        "h1",
        parent=body,
        fontName="Data-Bold",
        fontSize=18,
        leading=22,
        textColor=NAVY,
        spaceAfter=14,
        keepWithNext=True,
    )
    h2 = ParagraphStyle(
        "h2",
        parent=body,
        fontName="Data-Bold",
        fontSize=11.5,
        leading=15,
        textColor=BLUE,
        spaceBefore=9,
        spaceAfter=6,
        keepWithNext=True,
    )
    title = ParagraphStyle("title", parent=h1, fontSize=28, leading=34, spaceAfter=18)
    cell = ParagraphStyle("cell", parent=body, fontSize=9.2, leading=12.8, spaceAfter=0)
    story = [
        Spacer(1, 12 * mm),
        Paragraph("Dataset documentation", title),
        Paragraph("Four layers of validation", h1),
        Paragraph("French electricity demand forecasting / regional release v2", body),
        Spacer(1, 7 * mm),
        Layers(),
        Spacer(1, 5 * mm),
    ]
    cover = [
        "<b>Part A: current validation guide.</b> Concrete structural checks, data-quality "
        "rules, ML information constraints and pipeline gates, "
        "with failure actions and code/test evidence.",
        "<b>Part B: preserved dataset dictionary.</b> The original 25-page reference dated "
        "29 August 2026 follows unchanged. Its national and one-hour rules "
        "retain their historical scope.",
        "<b>Current regional contract.</b> Twelve regions; hourly UTC origins; horizons 1-24; "
        "mean hourly demand in MW; demand available through origin minus two hours.",
        "<b>Evidence boundary.</b> Implemented checks, recorded diagnostics "
        "and proposed improvements are distinguished. Passing data checks "
        "does not establish model accuracy or live availability.",
        f"<b>Snapshot.</b> {snapshot['captured_at_utc'][:19].replace('T', ' ')} UTC. "
        f"Repository commit {snapshot['git_commit'][:7]}. "
        + (
            "No regional v2 method freeze exists at capture; "
            "final scientific release evidence is pending."
            if not snapshot["freeze_present"]
            else "A freeze exists at capture; "
            "inspect the current release evidence for execution status."
        ),
    ]
    for paragraph in cover:
        story.extend([Paragraph(paragraph, body), Spacer(1, 3 * mm)])

    lines = markdown.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line.startswith("# "):
            story.append(PageBreak())
            heading = Paragraph(inline(line[2:]), h1)
            heading.section_title = line[2:]
            story.append(heading)
            i += 1
        elif line.startswith("## "):
            story.append(Paragraph(inline(line[3:]), h2))
            i += 1
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                parts = [p.strip() for p in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r"[-: ]+", p) for p in parts):
                    rows.append([Paragraph(inline(p), cell) for p in parts])
                i += 1
            table = Table(rows, colWidths=[WIDTH * 0.49, WIDTH * 0.51], repeatRows=1, hAlign="LEFT")
            table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), PALE),
                        ("LINEBELOW", (0, 0), (-1, 0), 0.6, BLUE),
                        ("LINEBELOW", (0, -1), (-1, -1), 0.4, colors.HexColor("#CDD9E2")),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                        ("LEFTPADDING", (0, 0), (-1, -1), 7),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                        ("TOPPADDING", (0, 0), (-1, -1), 7),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                    ]
                )
            )
            story.extend([table, Spacer(1, 8)])
        else:
            paragraph = [line]
            i += 1
            if not re.match(r"\d+\. ", line):
                while i < len(lines) and lines[i].strip() and not lines[i].startswith(("#", "|")):
                    paragraph.append(lines[i].strip())
                    i += 1
            story.append(Paragraph(inline(" ".join(paragraph)), body))
    path = TEMP / "validation_guide.pdf"
    document = Guide(path, snapshot["captured_at_utc"][:10])
    document.build(story)
    return path, document.heading_pages


def main():
    TEMP.mkdir(parents=True, exist_ok=True)
    fonts()
    markdown_path = HERE / "validation_layers.md"
    markdown = markdown_path.read_text()
    assert LEGACY.exists(), "Preserve the dated original dataset PDF before rebuilding"
    assert len(PdfReader(LEGACY).pages) == 25
    test_names = set()
    for path in (ROOT / "tests").rglob("test_*.py"):
        test_names.update(
            node.name
            for node in ast.walk(ast.parse(path.read_text()))
            if isinstance(node, ast.FunctionDef)
        )
    referenced = sorted(set(re.findall(r"`(test_\w+)`", markdown)))
    assert set(referenced) <= test_names, set(referenced) - test_names
    paths = [
        markdown_path,
        ROOT / "configs/regional_release_v2.yaml",
        ROOT / "artifacts/regional_release_v2/development_data.json",
        ROOT / "reports/regional_release_v2/development_exploration.json",
        ROOT / "reports/regional_release_v2/historical_aggregation_reconciliation.json",
        *sorted((ROOT / "src/powercast/v2").glob("*.py")),
        *sorted((ROOT / "tests/models").glob("test_*v2.py")),
    ]
    schemas = {}
    for relative in [
        "artifacts/regional_release_v2/development_hourly.parquet",
        "artifacts/regional_release_v2/features/h01.parquet",
    ]:
        parquet = pq.ParquetFile(ROOT / relative)
        schemas[relative] = {
            "rows": parquet.metadata.num_rows,
            "fields": [
                {"name": f.name, "type": str(f.type), "nullable": f.nullable}
                for f in parquet.schema_arrow
            ],
            "inspection": "Parquet metadata only; nullable is schema permission, not missing count",
        }
    snapshot = {
        "captured_at_utc": datetime.now(UTC).isoformat(),
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "freeze_present": (ROOT / "artifacts/regional_release_v2/freeze.json").exists(),
        "protected_targets_read": False,
        "raw_datasets_rebuilt": False,
        "referenced_test_functions_resolved": referenced,
        "schema_metadata": schemas,
        "legacy_pdf_sha256": digest(LEGACY),
        "sources_sha256": {str(p.relative_to(ROOT)): digest(p) for p in paths},
    }
    front, headings = render_guide(markdown, snapshot)
    front_reader, legacy_reader = PdfReader(front), PdfReader(LEGACY)
    n = len(front_reader.pages)
    writer = PdfWriter()
    writer.append(front_reader, outline_item="Part A - current four-layer validation guide")
    writer.append(
        legacy_reader, outline_item="Part B - historical dataset dictionary (29 Aug 2026)"
    )
    writer.set_page_label(0, n - 1, style=PageLabelStyle.DECIMAL, prefix="A-", start=1)
    writer.set_page_label(n, n + 24, style=PageLabelStyle.DECIMAL, prefix="B-", start=1)
    writer.add_metadata(
        {
            "/Title": "Project dataset documentation - four validation layers",
            "/Author": "Powercast project",
            "/Subject": "Current regional v2 validation guide with dated national dictionary",
        }
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT.with_suffix(".pdf.part")
    with temporary.open("wb") as stream:
        writer.write(stream)
    result = PdfReader(temporary)
    assert len(result.pages) == n + 25
    for i, page in enumerate(legacy_reader.pages):
        appended = result.pages[n + i]
        assert page.get_contents().get_data() == appended.get_contents().get_data()
        assert page.extract_text() == appended.extract_text()
        assert page.mediabox == appended.mediabox
        assert len(page.get("/Annots", [])) == len(appended.get("/Annots", []))
    temporary.replace(OUTPUT)
    snapshot.update(
        {
            "guide_pages": n,
            "appendix_pages": 25,
            "total_pages": n + 25,
            "guide_sections": headings,
            "legacy_page_content_preserved": True,
            "legacy_annotations_count_preserved": True,
            "output_pdf_sha256": digest(OUTPUT),
        }
    )
    (HERE / "validation_snapshot.json").write_text(json.dumps(snapshot, indent=2) + "\n")
    print(
        json.dumps(
            {
                "output": str(OUTPUT),
                "guide_pages": n,
                "total_pages": n + 25,
                "resolved_named_tests": len(referenced),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
