from __future__ import annotations

import json
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "output/pdf/project_dataset_documentation.pdf"

NAVY = colors.HexColor("#17324D")
BLUE = colors.HexColor("#2A6F97")
TEAL = colors.HexColor("#2A9D8F")
PALE = colors.HexColor("#EAF2F8")
PALE_TEAL = colors.HexColor("#E9F5F3")
GOLD = colors.HexColor("#E9C46A")
RED = colors.HexColor("#B23A48")
INK = colors.HexColor("#24323F")
MID = colors.HexColor("#5B6874")
GRID = colors.HexColor("#B9C5CF")
LIGHT = colors.HexColor("#F5F7F9")


def register_fonts() -> None:
    font_dir = Path("/System/Library/Fonts/Supplemental")
    pdfmetrics.registerFont(TTFont("DocSans", str(font_dir / "Arial.ttf")))
    pdfmetrics.registerFont(TTFont("DocSans-Bold", str(font_dir / "Arial Bold.ttf")))
    pdfmetrics.registerFont(TTFont("DocSans-Italic", str(font_dir / "Arial Italic.ttf")))


register_fonts()

styles = getSampleStyleSheet()
styles.add(
    ParagraphStyle(
        "DocTitle",
        fontName="DocSans-Bold",
        fontSize=27,
        leading=33,
        textColor=NAVY,
        alignment=TA_LEFT,
        spaceAfter=8 * mm,
    )
)
styles.add(
    ParagraphStyle(
        "DocSubtitle",
        fontName="DocSans",
        fontSize=12,
        leading=18,
        textColor=MID,
        spaceAfter=6 * mm,
    )
)
styles.add(
    ParagraphStyle(
        "H1x",
        fontName="DocSans-Bold",
        fontSize=17,
        leading=21,
        textColor=NAVY,
        spaceBefore=5 * mm,
        spaceAfter=3 * mm,
        keepWithNext=True,
    )
)
styles.add(
    ParagraphStyle(
        "H2x",
        fontName="DocSans-Bold",
        fontSize=12.5,
        leading=16,
        textColor=BLUE,
        spaceBefore=4 * mm,
        spaceAfter=2 * mm,
        keepWithNext=True,
    )
)
styles.add(
    ParagraphStyle(
        "H3x",
        fontName="DocSans-Bold",
        fontSize=10.5,
        leading=13,
        textColor=TEAL,
        spaceBefore=3 * mm,
        spaceAfter=1.5 * mm,
        keepWithNext=True,
    )
)
styles.add(
    ParagraphStyle(
        "Bodyx",
        fontName="DocSans",
        fontSize=8.7,
        leading=12.3,
        textColor=INK,
        spaceAfter=2.2 * mm,
    )
)
styles.add(
    ParagraphStyle(
        "Smallx",
        fontName="DocSans",
        fontSize=7.3,
        leading=9.3,
        textColor=INK,
    )
)
styles.add(
    ParagraphStyle(
        "Tinyx",
        fontName="DocSans",
        fontSize=6.3,
        leading=7.8,
        textColor=INK,
    )
)
styles.add(
    ParagraphStyle(
        "Callout",
        fontName="DocSans",
        fontSize=8.5,
        leading=12,
        textColor=NAVY,
        backColor=PALE,
        borderColor=BLUE,
        borderWidth=0.6,
        borderPadding=7,
        spaceBefore=2 * mm,
        spaceAfter=3 * mm,
    )
)
styles.add(
    ParagraphStyle(
        "Warning",
        fontName="DocSans",
        fontSize=8.5,
        leading=12,
        textColor=colors.HexColor("#6B2530"),
        backColor=colors.HexColor("#FCECEF"),
        borderColor=RED,
        borderWidth=0.6,
        borderPadding=7,
        spaceBefore=2 * mm,
        spaceAfter=3 * mm,
    )
)
styles.add(
    ParagraphStyle(
        "TableHead",
        fontName="DocSans-Bold",
        fontSize=6.7,
        leading=8.1,
        textColor=colors.white,
        alignment=TA_LEFT,
    )
)
styles.add(
    ParagraphStyle(
        "TableCell",
        fontName="DocSans",
        fontSize=6.4,
        leading=8.1,
        textColor=INK,
    )
)
styles.add(
    ParagraphStyle(
        "TableCellSmall",
        fontName="DocSans",
        fontSize=5.7,
        leading=7.0,
        textColor=INK,
    )
)
styles.add(
    ParagraphStyle(
        "Caption",
        fontName="DocSans-Italic",
        fontSize=7.2,
        leading=9,
        textColor=MID,
        spaceAfter=2 * mm,
    )
)


def P(text: object, style: str = "Bodyx") -> Paragraph:
    return Paragraph(escape(str(text)).replace("\n", "<br/>"), styles[style])


def rich(text: str, style: str = "Bodyx") -> Paragraph:
    return Paragraph(text, styles[style])


def heading(text: str, level: int) -> Paragraph:
    p = Paragraph(escape(text), styles[{1: "H1x", 2: "H2x", 3: "H3x"}[level]])
    p._toc_level = level - 1
    p._toc_text = text
    return p


def bullet(text: str) -> Paragraph:
    return Paragraph(f"&#8226;&nbsp; {escape(text)}", styles["Bodyx"])


def fmt_ts(value: object) -> str:
    if pd.isna(value):
        return "NULL"
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return str(value)


def doc_table(
    headers: list[str],
    rows: list[list[object]],
    widths: list[float],
    *,
    small: bool = False,
    align: dict[int, str] | None = None,
) -> Table:
    cell_style = "TableCellSmall" if small else "TableCell"
    data = [[P(x, "TableHead") for x in headers]]
    for row in rows:
        data.append([P("" if x is None else x, cell_style) for x in row])
    table = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT", splitByRow=1)
    commands: list[tuple] = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("GRID", (0, 0), (-1, -1), 0.35, GRID),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.2),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3.2),
        ("TOPPADDING", (0, 0), (-1, -1), 3.1),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.1),
    ]
    for row_idx in range(1, len(data)):
        if row_idx % 2 == 0:
            commands.append(("BACKGROUND", (0, row_idx), (-1, row_idx), LIGHT))
    for col, value in (align or {}).items():
        commands.append(("ALIGN", (col, 1), (col, -1), value))
    table.setStyle(TableStyle(commands))
    return table


class DocumentationDocTemplate(BaseDocTemplate):
    def __init__(self, filename: str):
        super().__init__(
            filename,
            pagesize=A4,
            rightMargin=17 * mm,
            leftMargin=17 * mm,
            topMargin=20 * mm,
            bottomMargin=17 * mm,
            title="Dataset Documentation - French Electricity Demand Forecasting Platform",
            author="Powercast project",
            subject="Verified dataset inventory, schemas, quality, lineage and feature semantics",
        )
        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="normal")
        self.addPageTemplates(PageTemplate(id="main", frames=frame, onPage=draw_page))

    def afterFlowable(self, flowable):
        if hasattr(flowable, "_toc_level"):
            key = f"toc-{self.seq.nextf('heading')}"
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(flowable._toc_text, key, level=flowable._toc_level, closed=False)
            self.notify("TOCEntry", (flowable._toc_level, flowable._toc_text, self.page, key))


def draw_page(canvas, doc) -> None:
    canvas.saveState()
    page = canvas.getPageNumber()
    if page > 1:
        canvas.setStrokeColor(colors.HexColor("#D5DEE5"))
        canvas.setLineWidth(0.4)
        canvas.line(doc.leftMargin, A4[1] - 13 * mm, A4[0] - doc.rightMargin, A4[1] - 13 * mm)
        canvas.setFont("DocSans", 7)
        canvas.setFillColor(MID)
        canvas.drawString(doc.leftMargin, A4[1] - 10.5 * mm, "FRENCH ELECTRICITY DEMAND FORECASTING PLATFORM")
        canvas.drawRightString(A4[0] - doc.rightMargin, A4[1] - 10.5 * mm, "DATASET REFERENCE")
        canvas.line(doc.leftMargin, 11 * mm, A4[0] - doc.rightMargin, 11 * mm)
        canvas.drawString(doc.leftMargin, 7.5 * mm, "Verified repository state - 29 August 2026")
        canvas.drawRightString(A4[0] - doc.rightMargin, 7.5 * mm, f"Page {page}")
    canvas.restoreState()


def schema_rows(df: pd.DataFrame, definitions: dict[str, tuple[str, str, str, str]]) -> list[list[str]]:
    out = []
    for col in df.columns:
        definition, unit, stage, notes = definitions.get(
            col,
            ("No project-specific definition found; see producer code.", "-", "derived", "[U] Definition incomplete."),
        )
        miss = int(df[col].isna().sum())
        out.append([col, str(df[col].dtype), unit, definition, stage, f"{miss:,}", notes])
    return out


def load_json(path: str) -> dict:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def add_schema(
    story: list,
    title: str,
    df: pd.DataFrame,
    definitions: dict[str, tuple[str, str, str, str]],
) -> None:
    story.append(heading(title, 3))
    story.append(
        doc_table(
            ["Variable", "Type", "Unit", "Definition / interpretation", "Stage", "Nulls", "Evidence / limitation"],
            schema_rows(df, definitions),
            [28 * mm, 21 * mm, 13 * mm, 52 * mm, 18 * mm, 12 * mm, 33 * mm],
            small=True,
        )
    )


def build_story() -> list:
    rte30 = pd.read_parquet(ROOT / "artifacts/rte/rte_load_30m.parquet")
    rteh = pd.read_parquet(ROOT / "artifacts/rte/load_hourly.parquet")
    stations = pd.read_parquet(ROOT / "artifacts/meteo/weather_station.parquet")
    weather_station = pd.read_parquet(ROOT / "artifacts/meteo/weather_hourly.parquet")
    weather_fr = pd.read_parquet(ROOT / "artifacts/meteo/weather_fr_hourly.parquet")
    calendar = pd.read_parquet(ROOT / "artifacts/calendar/calendar_day.parquet")
    features = pd.read_parquet(ROOT / "artifacts/features/feature_matrix_v1.parquet")
    provenance = pd.read_parquet(ROOT / "artifacts/features/feature_provenance_v1.parquet")
    case_rte = pd.read_parquet(ROOT / "artifacts/case_study_2026/rte_load_hourly.parquet")
    case_ws = pd.read_parquet(ROOT / "artifacts/case_study_2026/weather_station_hourly.parquet")
    case_wf = pd.read_parquet(ROOT / "artifacts/case_study_2026/weather_fr_hourly.parquet")
    case_join = pd.read_parquet(ROOT / "artifacts/case_study_2026/case_study_hourly.parquet")
    qrte = load_json("reports/rte_data_quality.json")
    qmet = load_json("reports/meteo_data_quality.json")
    qcal = load_json("reports/calendar_data_quality.json")
    qfeat = load_json("reports/feature_data_quality_v1.json")
    qcase = load_json("reports/case_study_2026_data_quality.json")

    story: list = []

    story.extend(
        [
            Spacer(1, 19 * mm),
            P("POWERCAST DATA REFERENCE", "Smallx"),
            Spacer(1, 4 * mm),
            P("Dataset Documentation", "DocTitle"),
            P("French Electricity Demand Forecasting Platform", "DocSubtitle"),
            Spacer(1, 8 * mm),
            Table(
                [[P("Verified scope", "TableHead"), P("Repository datasets, canonical tables, feature matrix and isolated 2026 case study", "TableCell")],
                 [P("Evidence date", "TableHead"), P("29 August 2026", "TableCell")],
                 [P("Canonical time", "TableHead"), P("UTC elapsed time; Europe/Paris only for civil-calendar interpretation", "TableCell")],
                 [P("Core archive", "TableHead"), P("2016-01-01 00:00 UTC through 2024-12-31 23:00 UTC", "TableCell")],
                 [P("Document status", "TableHead"), P("Reproducible reference generated from checked-in code, configs, metadata, reports and artifacts", "TableCell")]],
                colWidths=[38 * mm, 126 * mm],
                style=TableStyle([
                    ("BACKGROUND", (0, 0), (0, -1), NAVY),
                    ("GRID", (0, 0), (-1, -1), 0.5, GRID),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 7),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
                ]),
            ),
            Spacer(1, 12 * mm),
            rich(
                "<b>Purpose.</b> This document explains what the project data contains, how each persisted variable is produced, how datasets connect, and which limitations must be respected when reusing them. It is a data reference, not a modelling-results report.",
                "Callout",
            ),
            Spacer(1, 15 * mm),
            P("Prepared from the working repository and immutable source metadata. Definitions that are not demonstrable are explicitly marked as unresolved.", "Caption"),
            PageBreak(),
            heading("Table of contents", 1),
        ]
    )
    toc = TableOfContents()
    toc.levelStyles = [
        ParagraphStyle("TOC1", fontName="DocSans-Bold", fontSize=9.2, leading=13, textColor=NAVY, leftIndent=0, firstLineIndent=0, spaceBefore=2),
        ParagraphStyle("TOC2", fontName="DocSans", fontSize=8.2, leading=11, textColor=INK, leftIndent=12, firstLineIndent=0),
        ParagraphStyle("TOC3", fontName="DocSans", fontSize=7.4, leading=10, textColor=MID, leftIndent=25, firstLineIndent=0),
    ]
    story.extend([toc, PageBreak()])

    story.append(heading("1. Scope, evidence and notation", 1))
    story.append(P("The inventory covers every persisted source, intermediate and analytical dataset found under data/raw, artifacts and reports, plus PostgreSQL table definitions, feature contracts and notebook-only transformations. File counts include source sidecars where stated; row counts are computed from artifacts or recorded ingestion metadata."))
    story.append(heading("1.1 Evidence labels", 2))
    story.append(
        doc_table(
            ["Label", "Meaning", "Use in this document"],
            [
                ["[C] Confirmed", "Directly established by repository data, metadata, code, tests, SQL, configs or quality reports.", "Primary basis for counts, schemas, joins and transformations."],
                ["[P] Publisher-confirmed", "Defined by the official RTE, Météo-France, DINUM or Ministry source catalog/dictionary.", "Used for source-field meanings and quality codes."],
                ["[I] Inferred", "A transparent interpretation derived from code or observed values, but not explicitly defined by the publisher.", "Used sparingly and labelled."],
                ["[U] Unresolved", "The available repository and publisher material does not justify a precise definition.", "No invented definition is supplied."],
            ],
            [28 * mm, 75 * mm, 74 * mm],
        )
    )
    story.append(heading("1.2 Time and missing-value conventions", 2))
    for text in [
        "ts_utc denotes a timezone-aware UTC timestamp at the start of an elapsed-time interval.",
        "Europe/Paris is used only to obtain local hour, date, weekday, holiday state, UTC offset and daylight-saving status.",
        "NULL means unavailable or structurally inapplicable. The project does not impute target demand, load history or weather history in feature_spec_v1.",
        "Availability invariant: every predictor must satisfy available_timestamp(feature) <= forecast origin.",
        "Counts in feature_matrix_v1 are forecast rows, not unique target hours; each target hour appears at 24 forecast horizons.",
    ]:
        story.append(bullet(text))
    story.append(rich("<b>Important caution.</b> The PDF describes the repository snapshot inspected on 29 August 2026. Official upstream catalogs can change after the immutable snapshots were downloaded.", "Warning"))

    story.append(heading("2. Dataset portfolio", 1))
    portfolio = [
        ["RTE monthly raw archive", "Official quarter-hour eco2mix files", "315,648 rows; 37 columns", "2016-01-01 to local 2025-01-01 boundary", "data/raw/rte/"],
        ["RTE realized 30-minute", "Validated realized load and provenance", f"{len(rte30):,} x {len(rte30.columns)}", f"{fmt_ts(rte30.ts_utc.min())} to {fmt_ts(rte30.ts_utc.max())}", "artifacts/rte/rte_load_30m.parquet"],
        ["RTE canonical hourly", "Target Y_t", f"{len(rteh):,} x {len(rteh.columns)}", f"{fmt_ts(rteh.ts_utc.min())} to {fmt_ts(rteh.ts_utc.max())}", "artifacts/rte/load_hourly.parquet"],
        ["Météo-France raw archive", "Department-level hourly climatology", "14,637,692 source rows; about 214 columns/file", "Source resources span 2010-2024; project slices 2016-2024", "data/raw/meteo/"],
        ["Weather station registry", "Fixed eight-station dimension", f"{len(stations):,} x {len(stations.columns)}", "Static", "artifacts/meteo/weather_station.parquet"],
        ["Weather station-hour", "Station temperature grid", f"{len(weather_station):,} x {len(weather_station.columns)}", f"{fmt_ts(weather_station.ts_utc.min())} to {fmt_ts(weather_station.ts_utc.max())}", "artifacts/meteo/weather_hourly.parquet"],
        ["National weather-hour", "Median station temperature", f"{len(weather_fr):,} x {len(weather_fr.columns)}", f"{fmt_ts(weather_fr.ts_utc.min())} to {fmt_ts(weather_fr.ts_utc.max())}", "artifacts/meteo/weather_fr_hourly.parquet"],
        ["Calendar raw sources", "Public and school calendars", "10 holiday JSONs; 1 school JSON; 2 archived PDFs (+ sidecars)", "2016 through local 2025-01-01", "data/raw/calendar/"],
        ["Canonical calendar-day", "Local calendar indicators", f"{len(calendar):,} x {len(calendar.columns)}", f"{calendar.date_local.min()} to {calendar.date_local.max()}", "artifacts/calendar/calendar_day.parquet"],
        ["Feature matrix v1", "Leakage-controlled forecasting design matrix", f"{len(features):,} x {len(features.columns)}", "Target hours 2017-2024; horizons 1-24", "artifacts/features/feature_matrix_v1.parquet"],
        ["Feature provenance v1", "Feature source and availability registry", f"{len(provenance):,} x {len(provenance.columns)}", "Spec version 1.0", "artifacts/features/feature_provenance_v1.parquet"],
        ["2026 case-study raw", "Isolated RTE and weather snapshots", "2 RTE + 8 weather data files (+ sidecars); 1,946,276 weather source rows", "Inspected May-August 2026", "data/raw/case_study_2026/"],
        ["2026 joined case-study", "External descriptive load-weather panel", f"{len(case_join):,} x {len(case_join.columns)}", f"{fmt_ts(case_join.ts_utc.min())} to {fmt_ts(case_join.ts_utc.max())}", "artifacts/case_study_2026/case_study_hourly.parquet"],
    ]
    story.append(doc_table(["Dataset", "Purpose / grain", "Rows x columns", "Coverage", "Location"], portfolio, [32 * mm, 43 * mm, 31 * mm, 37 * mm, 34 * mm], small=True))
    story.append(P("Raw row counts are source-file rows, not necessarily rows used downstream. Météo-France raw resources contain all department stations and many variables; project normalization selects eight stations and temperature fields only."))

    story.append(heading("3. Lineage and dataset relationships", 1))
    lineage_rows = [
        ["Official publishers", "RTE eco2mix | Météo-France hourly climatology | DINUM holidays | Ministry school calendar"],
        ["down", "Immutable files + checksum/metadata sidecars in data/raw/"],
        ["Validated canonical", "RTE 30m -> load_hourly | weather_station + weather_hourly -> weather_fr_hourly | calendar_day"],
        ["down", "UTC target grid joined to Europe/Paris calendar date; weather/load histories governed by availability cutoffs"],
        ["Analytical", "feature_matrix_v1 + feature_provenance_v1 + resolved feature_spec_v1"],
        ["Separate branch", "2026 RTE/weather snapshots -> isolated case-study tables; prohibited from feature/model selection"],
    ]
    lin = Table([[P(a, "TableHead"), P(b, "TableCell") ] for a,b in lineage_rows], colWidths=[36 * mm, 137 * mm])
    lin.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), NAVY),
        ("BACKGROUND", (1, 0), (1, -1), PALE),
        ("GRID", (0, 0), (-1, -1), 0.6, GRID),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 7),
        ("RIGHTPADDING", (0, 0), (-1, -1), 7),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(lin)
    story.append(heading("3.1 Join keys and cardinality", 2))
    story.append(doc_table(
        ["Left", "Right", "Join rule", "Cardinality", "Unmatched / caution"],
        [
            ["weather_station", "weather_hourly", "station_id", "1-to-many; 78,912 hours per station", "100 station-hours have no temperature."],
            ["weather_hourly", "weather_fr_hourly", "Group by ts_utc", "Up to 8-to-1", "Doubtful values (QT=2) excluded; none observed in core archive."],
            ["load_hourly", "weather_fr_hourly", "ts_utc", "1-to-1 on full 78,912-hour grids", "No unmatched timestamps; load has 9 null targets."],
            ["load/weather UTC hour", "calendar_day", "Convert ts_utc to Europe/Paris then join date_local", "Many hours-to-1 local day", "DST days have 23 or 25 UTC hours; never join by UTC date."],
            ["origin", "feature target", "target_ts_utc = origin_ts_utc + horizon_hours", "24 rows per target hour", "Grain is origin + horizon, not target alone."],
            ["core archive", "2026 case study", "No analytical join", "Separated", "Case study cannot drive feature or model selection."],
        ],
        [31 * mm, 31 * mm, 52 * mm, 33 * mm, 30 * mm], small=True))

    story.append(PageBreak())
    story.append(heading("4. RTE electricity demand datasets", 1))
    story.append(heading("4.1 Official raw eco2mix archive", 2))
    story.append(P("[C/P] Source dataset: RTE / Open Data Réseaux Énergies, eco2mix-national-cons-def. The repository holds 108 monthly CSV files and 108 metadata sidecars for the requested archive, plus one one-day smoke extract and sidecar. Monthly files are semicolon-delimited UTF-8 CSVs with 37 official columns. SHA-256 values are stored and verified by the manifest logic."))
    story.append(doc_table(
        ["Property", "Verified value"],
        [
            ["Purpose", "Source for realized national French electricity demand; other production, forecast and exchange fields are archived but not used as predictors in feature_spec_v1."],
            ["Unit of observation", "One France-wide quarter-hour timestamp row. Realized consumption is normally populated only at :00 and :30."],
            ["Geography", "France (perimetre is validated as France)."],
            ["Rows", "315,648 monthly-source rows; 157,824 rows carry realized consumption."],
            ["Natural identifier", "Authoritative date_heure instant within a source file; raw source has DST-related duplicate UTC candidates."],
            ["Status", "nature values observed: Données définitives and Données consolidées."],
            ["Location", "data/raw/rte/; sidecars include URL, checksum, row count, columns and download metadata."],
        ], [42 * mm, 135 * mm]))
    story.append(heading("4.2 Raw RTE variable dictionary", 2))
    rte_raw = [
        ("perimetre", "National perimeter; validated as France.", "text", "category", "France", "[P/C] raw"),
        ("nature", "Publisher quality/vintage status.", "text", "category", "Données définitives; Données consolidées", "[C] raw"),
        ("date", "French local civil date label paired with heure.", "text/date", "date", "YYYY-MM-DD", "[C/I] raw; local semantics demonstrated by round-trip validation"),
        ("heure", "French local civil time label.", "text/time", "clock time", "00:00, 00:15, ...", "[C/I] raw; ambiguous/nonexistent DST labels require date_heure"),
        ("date_heure", "Authoritative offset-aware observation instant supplied by RTE.", "datetime", "instant", "ISO 8601 offset timestamp", "[C/P] raw; trusted for UTC"),
        ("consommation", "Realized French electricity consumption.", "numeric", "MW", "Normally present at :00 and :30", "[P/C] raw; target source"),
        ("prevision_j1", "RTE day-ahead forecast for the following day.", "numeric", "MW", "nullable", "[P] raw; archived, not used as predictor"),
        ("prevision_j", "RTE same-day forecast.", "numeric", "MW", "nullable", "[P] raw; archived, not used as predictor"),
        ("fioul", "Aggregate oil-fired generation.", "numeric", "MW", "nullable", "[P] raw; unused downstream"),
        ("charbon", "Aggregate coal-fired generation.", "numeric", "MW", "nullable", "[P] raw; unused downstream"),
        ("gaz", "Aggregate gas-fired generation.", "numeric", "MW", "nullable", "[P] raw; unused downstream"),
        ("nucleaire", "Nuclear generation.", "numeric", "MW", "nullable", "[P] raw; unused downstream"),
        ("eolien", "Wind generation.", "numeric", "MW", "nullable", "[P] raw; unused downstream"),
        ("solaire", "Solar generation.", "numeric", "MW", "nullable", "[P] raw; unused downstream"),
        ("hydraulique", "Aggregate hydroelectric generation.", "numeric", "MW", "nullable", "[P] raw; unused downstream"),
        ("pompage", "Power consumed by pumped-storage pumping.", "numeric", "MW", "nullable", "[P] raw; unused downstream"),
        ("bioenergies", "Aggregate bioenergy generation.", "numeric", "MW", "nullable", "[P] raw; unused downstream"),
        ("ech_physiques", "Physical exchange balance; negative means exporter, positive importer.", "numeric", "MW", "signed", "[P] raw; unused downstream"),
        ("taux_co2", "Estimated emissions generated by French electricity production.", "numeric", "gCO2/kWh", "nullable", "[P] raw; estimation, not demand emissions"),
        ("ech_comm_angleterre", "Commercial exchange with England; negative exporter, positive importer.", "numeric", "MW", "signed", "[P] raw"),
        ("ech_comm_espagne", "Commercial exchange with Spain; negative exporter, positive importer.", "numeric", "MW", "signed", "[P] raw"),
        ("ech_comm_italie", "Commercial exchange with Italy; negative exporter, positive importer.", "numeric", "MW", "signed", "[P] raw"),
        ("ech_comm_suisse", "Commercial exchange with Switzerland; negative exporter, positive importer.", "numeric", "MW", "signed", "[P] raw"),
        ("ech_comm_allemagne_belgique", "Commercial exchange with Germany/Belgium; negative exporter, positive importer.", "publisher field typed text", "MW", "signed/nullable", "[P] raw; publisher schema type is text"),
        ("fioul_tac", "Oil-fired combustion-turbine generation.", "numeric", "MW", "nullable", "[P] raw"),
        ("fioul_cogen", "Oil-fired cogeneration.", "numeric", "MW", "nullable", "[P] raw"),
        ("fioul_autres", "Other oil-fired generation.", "numeric", "MW", "nullable", "[P] raw"),
        ("gaz_tac", "Gas combustion-turbine generation.", "numeric", "MW", "nullable", "[P] raw"),
        ("gaz_cogen", "Gas cogeneration.", "publisher field typed text", "MW", "nullable", "[P] raw; publisher schema type is text"),
        ("gaz_ccg", "Combined-cycle gas generation.", "numeric", "MW", "nullable", "[P] raw"),
        ("gaz_autres", "Other gas-fired generation.", "numeric", "MW", "nullable", "[P] raw"),
        ("hydraulique_fil_eau_eclusee", "Run-of-river/lock hydro category (publisher label).", "numeric", "MW", "nullable", "[P] raw; no more precise project definition"),
        ("hydraulique_lacs", "Lake/reservoir hydro category (publisher label).", "numeric", "MW", "nullable", "[P] raw; no more precise project definition"),
        ("hydraulique_step_turbinage", "Pumped-storage hydro generation in turbine mode.", "numeric", "MW", "nullable", "[P] raw"),
        ("bioenergies_dechets", "Waste-fuelled bioenergy generation.", "numeric", "MW", "nullable", "[P] raw"),
        ("bioenergies_biomasse", "Biomass generation.", "numeric", "MW", "nullable", "[P] raw"),
        ("bioenergies_biogaz", "Biogas generation.", "numeric", "MW", "nullable", "[P] raw"),
    ]
    story.append(doc_table(["Variable", "Definition", "Type", "Unit", "Values / missingness", "Stage / evidence"], [list(x) for x in rte_raw], [29*mm, 59*mm, 26*mm, 18*mm, 25*mm, 20*mm], small=True))

    story.append(heading("4.3 Timestamp validation, filtering and DST handling", 2))
    for text in [
        "Parse date_heure as the candidate UTC instant; do not reconstruct the instant from local date + heure.",
        "Convert the candidate instant to Europe/Paris and require it to reproduce raw date and heure exactly.",
        "Retain realized rows only when consommation is present and minute is :00 or :30; source quarter-hours at :15/:45 do not contain realized consumption.",
        "Reject invalid perimeter, status, minute, negative consumption, duplicate canonical UTC instants or unresolved local-time mismatches.",
        "Do not edit raw files and do not invent or impute observations.",
    ]:
        story.append(bullet(text))
    story.append(P("[C] At each March transition from 2016 through 2024, RTE preserves four nonexistent local 02:xx rows. Their date_heure candidates collide with valid 03:xx instants and fail the Europe/Paris round-trip. All 36 quarter-hour rows (18 realized rows) are quarantined in reports/rte_quarantined_source_rows.csv. At each October transition, the source supplies only one repeated local-hour fold, causing two absent half-hours and one absent hourly target per year."))
    story.append(doc_table(
        ["Diagnostic dataset", "Grain / key", "Rows x columns", "Purpose"],
        [
            ["rte_dst_diagnostic.csv", "One inspected source record in transition windows", "396 x 9", "Compares raw date/hour/datetime/offset with parsed UTC and issue label."],
            ["rte_quarantined_source_rows.csv", "One rejected raw row", "36 x 8", "Preserves source provenance, candidate UTC and rejection reason."],
            ["rte_target_audit.html", "Human-readable audit", "HTML report", "Documents source evidence, DST diagnosis and target quality."],
        ], [48*mm, 47*mm, 31*mm, 51*mm]))

    rte30_defs = {
        "ts_utc": ("Accepted authoritative RTE instant converted to UTC.", "UTC timestamp", "cleaned", "[C] unique; no nulls"),
        "load_mw": ("Realized France-wide demand at the half-hour instant.", "MW", "cleaned", "[C] nonnegative; no nulls"),
        "source_status": ("Raw RTE nature value retained verbatim.", "category", "raw provenance", "[C] definitive or consolidated"),
        "source_date": ("Raw French local date label.", "date text", "raw provenance", "[C] retained for audit"),
        "source_hour": ("Raw French local time label.", "clock text", "raw provenance", "[C] retained for audit"),
        "source_datetime": ("Raw RTE date_heure text.", "ISO datetime text", "raw provenance", "[C] source-authoritative timestamp"),
        "source_file": ("Monthly CSV filename from which the row originated.", "filename", "provenance", "[C] lineage"),
    }
    add_schema(story, "4.4 Canonical realized half-hour schema", rte30, rte30_defs)
    story.append(P(f"[C] {len(rte30):,} rows; {rte30.ts_utc.nunique():,} unique instants; {int(rte30.load_mw.isna().sum()):,} missing loads. Consecutive spacing is 30 minutes except nine 90-minute October gaps. Status counts: {rte30.source_status.value_counts().to_dict()}."))

    rteh_defs = {
        "ts_utc": ("Start of the elapsed UTC hour.", "UTC timestamp", "derived key", "[C] complete hourly grid; primary key"),
        "load_mw": ("Mean of valid realized demand at ts_utc and ts_utc + 30 minutes; populated only when both exist.", "MW", "derived target", "[C] NULL for 9 incomplete source hours"),
        "observation_count": ("Number of valid half-hour realized observations in the UTC bin.", "count", "derived quality", "[C] 0 or 2 in artifact"),
        "target_quality_status": ("definitive/consolidated if both halves agree; mixed if they disagree; incomplete for one; missing for zero.", "category", "derived provenance", "[C] deterministic aggregation rule"),
    }
    add_schema(story, "4.5 Canonical hourly target schema", rteh, rteh_defs)
    story.append(rich("<b>Target definition:</b> Y<sub>t</sub> is the mean realized French electricity demand during UTC hour t, computed only from the two valid RTE half-hour observations at t:00 and t:30.", "Callout"))
    status = rteh.target_quality_status.value_counts(dropna=False).to_dict()
    obs = rteh.observation_count.value_counts().sort_index().to_dict()
    story.append(doc_table(["Quality metric", "Verified result"], [
        ["Rows", f"{len(rteh):,}"], ["Observed targets", f"{rteh.load_mw.notna().sum():,}"], ["Missing targets", f"{rteh.load_mw.isna().sum():,}"],
        ["Duplicate timestamps", str(len(rteh)-rteh.ts_utc.nunique())], ["Observation count distribution", str(obs)], ["Quality distribution", str(status)],
        ["First / last", f"{fmt_ts(rteh.ts_utc.min())} / {fmt_ts(rteh.ts_utc.max())}"],
    ], [58*mm,119*mm]))
    ex_rte = rteh[(rteh.ts_utc >= "2024-10-27") & (rteh.ts_utc <= "2024-10-27 03:00")]
    story.append(heading("4.6 Representative observations", 2))
    story.append(doc_table(["ts_utc", "load_mw", "count", "quality"], [[fmt_ts(r.ts_utc), "NULL" if pd.isna(r.load_mw) else f"{r.load_mw:.1f}", r.observation_count, r.target_quality_status] for r in ex_rte.itertuples()], [58*mm,35*mm,24*mm,60*mm]))
    story.append(P("The NULL row in this transition window is preserved on the canonical grid. It is excluded from fitting and metrics because the true observed target is unavailable."))
    final = rteh.iloc[-1]
    story.append(P(f"Boundary example: {fmt_ts(final.ts_utc)} has load {final.load_mw:,.1f} MW and status {final.target_quality_status}. Its half-hour records are labelled local 2025-01-01 00:00/00:30 Europe/Paris but correspond to 2024-12-31 23:00/23:30 UTC, so they correctly remain in the UTC archive."))

    story.append(PageBreak())
    story.append(heading("5. Météo-France weather datasets", 1))
    story.append(heading("5.1 Official raw hourly climatology", 2))
    story.append(P("[P/C] Source dataset: Météo-France Données climatologiques de base - horaires, distributed as department- and period-specific gzip CSV resources on data.gouv.fr. The project stores 16 data files (eight departments x two periods) and 16 metadata sidecars. The raw files contain all stations and all supplied hourly parameters for each resource; the project consumes only eight fields and selects one configured station per department."))
    story.append(doc_table(["Property", "Verified value"], [
        ["Raw rows", "14,637,692 across the 16 stored core resources."],
        ["Raw schema", "Approximately 214 semicolon-delimited columns per resource; publisher schema includes measurements and matching Q-prefixed quality fields."],
        ["Project period", "2016-01-01 00:00 UTC through 2024-12-31 23:00 UTC."],
        ["Raw geography", "Departments 13, 29, 31, 33, 59, 67, 69 and 75; each resource includes all department stations."],
        ["Canonical geography", "Eight fixed long-running stations distributed across continental France."],
        ["Timestamp", "AAAAMMJJHH is UTC for metropolitan France [P]."],
        ["License", "Licence Ouverte / Open Licence version 2.0."],
    ], [42*mm,135*mm]))
    met_raw = [
        ["NUM_POSTE", "Official station number on 8 digits.", "text", "identifier", "Selected against configured station_id.", "[P/C] raw"],
        ["NOM_USUEL", "Usual station name.", "text", "name", "Validated against configured expected name.", "[P/C] raw"],
        ["LAT", "Station latitude; negative south.", "numeric", "decimal degrees", "Expected fixed by station.", "[P/C] raw"],
        ["LON", "Station longitude; negative west of Greenwich.", "numeric", "decimal degrees", "Expected fixed by station.", "[P/C] raw"],
        ["ALTI", "Altitude at shelter foot, or rain gauge if no shelter.", "integer", "m", "Expected fixed by station.", "[P/C] raw"],
        ["AAAAMMJJHH", "Measurement date and hour; UTC in metropolitan resources.", "text/integer", "UTC hour", "YYYYMMDDHH", "[P] raw; parsed to ts_utc"],
        ["T", "Instantaneous air temperature under shelter.", "numeric", "degrees C, 0.1 precision", "nullable; accepted range -80 to 60", "[P/C] raw"],
        ["QT", "Quality code attached to T.", "integer", "code", "0 protected; 1 validated; 2 doubtful; 9 filtered", "[P] raw"],
    ]
    story.append(heading("5.2 Raw fields consumed by the project", 2))
    story.append(doc_table(["Variable", "Definition", "Type", "Unit", "Values / validation", "Evidence"], met_raw, [25*mm,54*mm,21*mm,21*mm,39*mm,17*mm], small=True))
    story.append(P("[C] All other raw columns are preserved only in immutable gzip source files and are not loaded into canonical project artifacts. Appendix A groups their names. Their detailed authoritative definitions remain the publisher's H_descriptif_champs.csv dictionary; this project does not redefine unused variables."))
    story.append(heading("5.3 Station selection", 2))
    station_rows=[]
    for r in stations.sort_values("station_id").itertuples():
        station_rows.append([r.station_id,r.station_name,f"{r.latitude:.6f}",f"{r.longitude:.6f}",r.altitude_m,r.department,r.geographic_role])
    story.append(doc_table(["station_id","Name","Latitude","Longitude","Alt. m","Dept.","Project geographic role"],station_rows,[25*mm,38*mm,22*mm,22*mm,15*mm,14*mm,41*mm],small=True))
    story.append(P("[I] Geographic-role labels are project descriptions, not official station classifications. The eight-station national summary is not area-weighted or population-weighted and should not be interpreted as an official national temperature index."))

    station_defs={
        "station_id":("Official eight-digit Météo-France station identifier.","identifier","cleaned dimension","[C/P] primary key"),
        "station_name":("Official usual station name.","text","cleaned dimension","[C/P] validated fixed metadata"),
        "latitude":("Station latitude.","decimal degrees","cleaned dimension","[C/P]"),
        "longitude":("Station longitude.","decimal degrees","cleaned dimension","[C/P]"),
        "altitude_m":("Station altitude.","m","cleaned dimension","[C/P]"),
        "department":("Department code used to select the raw resource.","code","project config","[C]"),
        "geographic_role":("Project qualitative geographic coverage label.","category","project config","[I] not publisher taxonomy"),
    }
    add_schema(story,"5.4 weather_station schema",stations,station_defs)
    ws_defs={
        "station_id":("Foreign key to weather_station.","identifier","cleaned key","[C] composite primary key with ts_utc"),
        "ts_utc":("Hourly measurement timestamp parsed from AAAAMMJJHH.","UTC timestamp","cleaned key","[C/P] full expected station grid"),
        "temperature_c":("Instantaneous sheltered air temperature T.","degrees C","cleaned measurement","[C/P] 100 null station-hours"),
        "temperature_quality_code":("Raw QT code attached to T.","code 0/1/2/9","raw provenance","[P] nullable when source observation absent"),
        "source_file":("Raw gzip resource filename associated with the configured station.","filename","provenance","[C] resource-level lineage; 0 nulls"),
        "temperature_quality_status":("Project text mapping of QT: protected, validated, doubtful, filtered.","category","derived label","[C/P] no status when QT missing"),
    }
    add_schema(story,"5.5 weather_hourly station-hour schema",weather_station,ws_defs)
    wf_defs={
        "ts_utc":("Start of canonical UTC hour.","UTC timestamp","derived key","[C] primary key; full grid"),
        "temperature_c":("Unweighted median of non-doubtful available station temperatures.","degrees C","derived measurement","[C] no null hours"),
        "station_count":("Number of non-doubtful non-null station temperatures used in median.","count","derived quality","[C] 6-8"),
        "reported_station_count":("Number of stations with non-null T before excluding doubtful values.","count","derived quality","[C]"),
        "doubtful_station_count":("Number of QT=2 temperatures excluded from the median.","count","derived quality","[C] zero in core artifact"),
    }
    add_schema(story,"5.6 weather_fr_hourly national schema",weather_fr,wf_defs)
    story.append(heading("5.7 Cleaning, aggregation and quality", 2))
    for text in [
        "Read only NUM_POSTE, NOM_USUEL, LAT, LON, ALTI, AAAAMMJJHH, T and QT from the wide raw archive.",
        "Select the eight configured station IDs; validate stable name/location/altitude and unique station-hour keys.",
        "Parse metropolitan AAAAMMJJHH directly as UTC; reindex each station to the full expected UTC hourly grid.",
        "Preserve missing T. Exclude QT=2 doubtful values from the national median; retain codes 0, 1 and 9.",
        "Aggregate by UTC hour as the unweighted median; retain reported, doubtful and usable station counts. Do not impute.",
    ]: story.append(bullet(text))
    story.append(doc_table(["Metric","Verified result"], [
        ["Station-hour rows",f"{len(weather_station):,}"], ["Duplicate station-hours","0"], ["Missing station temperatures","100"],
        ["Temperature-quality codes","1 validated: 631,196; 9 filtered: 1; NULL: 99"],
        ["National hours",f"{len(weather_fr):,}"], ["National missing temperatures","0"], ["Usable station count",str(weather_fr.station_count.value_counts().sort_index().to_dict())],
        ["Doubtful values excluded","0"], ["National imputation","none"],
    ],[65*mm,112*mm]))
    story.append(rich("<b>Nuance:</b> 99 station-hour rows lack both T and QT because the expected grid has no source observation. One additional Marignane row (2023-08-09 09:00 UTC) has T=NULL while QT=1. The quality code does not make a missing measurement usable.","Warning"))
    weather_ex=weather_fr.iloc[[0,1,-2,-1]]
    story.append(heading("5.8 Representative national observations", 2))
    story.append(doc_table(["ts_utc","temperature_c","used stations","reported","doubtful"],[[fmt_ts(r.ts_utc),f"{r.temperature_c:.2f}",r.station_count,r.reported_station_count,r.doubtful_station_count] for r in weather_ex.itertuples()],[58*mm,35*mm,28*mm,28*mm,28*mm]))

    story.append(PageBreak())
    story.append(heading("6. Calendar datasets", 1))
    story.append(heading("6.1 Raw source overview", 2))
    story.append(doc_table(["Source","Publisher","Raw structure","Coverage / role","Location"],[
        ["Public holidays API","Direction interministérielle du numérique (DINUM)","One JSON object per year: date -> holiday name","Metropolitan France, 2016-2025; 11 source entries/year","data/raw/calendar/jours-feries-metropole-YYYY.json"],
        ["School calendar export","Ministère de l'Éducation nationale","2,406 JSON records with academy/zone/population/interval fields","Current export supplies metropolitan data from 2017-2018 onward","data/raw/calendar/fr-en-calendrier-scolaire.json"],
        ["Archived calendars","Ministère de l'Éducation nationale","Two official PDF documents plus reviewed config transcription","Fills 2015-2016 and 2016-2017 school-year intervals","data/raw/calendar/*.pdf and configs/calendar.yaml"],
    ],[34*mm,39*mm,40*mm,34*mm,30*mm],small=True))
    story.append(heading("6.2 Raw calendar variable dictionary", 2))
    cal_raw=[
        ["public JSON key","Local calendar date.","date text","YYYY-MM-DD","Unique within year.","[C] raw"],
        ["public JSON value","Official public-holiday name.","text","name","11 entries in each downloaded year.","[C/P] raw"],
        ["description","School vacation/event description.","text","category","Used as interval name.","[C/P] raw"],
        ["population","Population to which interval applies.","text","category","Project includes '-' and 'Élèves'; excludes 218 teacher/other metropolitan rows.","[C] raw/filter"],
        ["start_date","Interval start instant.","offset datetime","instant","Must map to Europe/Paris midnight; local day inclusive.","[C/P] raw"],
        ["end_date","Morning return instant.","offset datetime","instant","Must map to Europe/Paris midnight; local day exclusive.","[C/P] raw"],
        ["location","Academy/location label.","text","category","Used in metropolitan filtering/consistency checks.","[C] raw"],
        ["zones","School-zone label.","text","Zone A/B/C","Grouping and deduplication key.","[C/P] raw"],
        ["annee_scolaire","School-year label.","text","year span","Used in interval consistency checks.","[C] raw"],
        ["archive config zones/name/start/end_exclusive/source_id","Reviewed transcription of early official PDF tables.","mixed","interval","27 zone-specific intervals; version controlled.","[C] transformed source"],
    ]
    story.append(doc_table(["Variable","Definition","Type","Unit/domain","Use / limitation","Evidence"],cal_raw,[31*mm,47*mm,21*mm,22*mm,39*mm,17*mm],small=True))
    cal_defs={
        "date_local":("Europe/Paris civil date.","local date","canonical key","[C] primary key; complete daily grid"),
        "is_public_holiday":("Whether date is an official metropolitan public holiday.","boolean","derived indicator","[C] 100 true"),
        "public_holiday_name":("Official holiday name when is_public_holiday is true.","text","cleaned source","[C] NULL on 3,189 ordinary days"),
        "is_school_holiday_zone_a":("Date lies in a selected pupil/universal Zone A interval.","boolean","derived indicator","[C] start inclusive, return date exclusive"),
        "is_school_holiday_zone_b":("Date lies in a selected pupil/universal Zone B interval.","boolean","derived indicator","[C] same semantics"),
        "is_school_holiday_zone_c":("Date lies in a selected pupil/universal Zone C interval.","boolean","derived indicator","[C] same semantics"),
    }
    add_schema(story,"6.3 calendar_day canonical schema",calendar,cal_defs)
    story.append(heading("6.4 Processing and quality", 2))
    for text in [
        "Construct a complete Europe/Paris daily grid from 2016-01-01 through 2025-01-01 inclusive. The extra local day is required by the final 2024 UTC hour.",
        "Map public-holiday JSON dates directly to the local grid.",
        "Filter school export to Zones A/B/C and populations '-' or 'Élèves'; confirm academy records sharing a zone interval have consistent dates before deduplication.",
        "Convert source instants to Europe/Paris and require local midnight. Mark start date inclusive and end/return date exclusive.",
        "Use 27 reviewed archived zone intervals from official PDFs for early school years; no inferred calendar dates and no imputation.",
    ]: story.append(bullet(text))
    story.append(doc_table(["Metric","Verified result"],[
        ["Canonical days",f"{len(calendar):,}"],["Duplicate dates","0"],["Missing expected dates","0"],["Public holidays","100"],
        ["Zone A/B/C holiday days",f"{calendar.is_school_holiday_zone_a.sum():,} / {calendar.is_school_holiday_zone_b.sum():,} / {calendar.is_school_holiday_zone_c.sum():,}"],
        ["All-three-zone days",f"{(calendar[[c for c in calendar.columns if c.startswith('is_school')]].all(axis=1)).sum():,}"],
        ["Canonical zone intervals","156"],
    ],[65*mm,112*mm]))
    cal_ex=calendar[calendar["is_public_holiday"]].tail(3)
    story.append(heading("6.5 Representative observations", 2))
    story.append(doc_table(list(cal_ex.columns), [[getattr(r,c) for c in cal_ex.columns] for r in cal_ex.itertuples()], [29*mm,23*mm,43*mm,27*mm,27*mm,27*mm], small=True))

    story.append(PageBreak())
    story.append(heading("7. Forecast information contract and feature datasets", 1))
    story.append(P("feature_spec_v1 is not merely a convenience table. It is a point-in-time contract: every feature row states a forecast origin, an elapsed UTC horizon and the latest timestamps at which its source information is considered available. Automated tests and the quality report verify that no feature availability timestamp exceeds its origin."))
    story.append(heading("7.1 Frozen forecast contract", 2))
    story.append(doc_table(["Contract item","Version 1.0 rule","Implication"],[
        ["Grain","(origin_ts_utc, horizon_hours), horizons 1-24","Primary key; target_ts_utc = origin + horizon."],
        ["Target interval","Start of elapsed UTC hour","DST never changes elapsed horizon length."],
        ["Load availability","Hour start + 1 hour","At origin, latest permitted load hour begins at origin - 1 hour."],
        ["Weather availability","Observation hour + 48 hours","Conservative project assumption because archive lacks publication timestamps."],
        ["Calendar availability","Known in advance","Join target instant to Europe/Paris civil date."],
        ["Training/evaluation target","Definitive and non-null only","Missing and consolidated targets remain stored but are ineligible."],
        ["Validation","Split on target_ts_utc; preprocessing fit on training targets only","Prevents temporal and preprocessing leakage."],
        ["2026 case study","Excluded from feature/model selection","External descriptive holdout branch."],
    ],[39*mm,72*mm,66*mm],small=True))
    story.append(rich("<b>Known operational limitation.</b> Historical real-time RTE vintages are not preserved. Historical load predictors use the later consolidated/definitive values as a proxy while enforcing a one-hour timestamp lag. This prevents temporal look-ahead by timestamp but cannot reproduce historical revisions exactly.","Warning"))
    story.append(heading("7.2 feature_matrix_v1 overview", 2))
    story.append(doc_table(["Property","Verified value"],[
        ["Purpose","Model-ready but unimputed, leakage-audited predictor/target matrix."],
        ["Rows x columns",f"{len(features):,} x {len(features.columns)} (43 predictor columns, 22 metadata columns)."],
        ["Primary key","origin_ts_utc + horizon_hours; 0 duplicates."],
        ["Targets",f"{features.target_ts_utc.nunique():,} unique hourly targets, each represented at 24 horizons."],
        ["Target coverage",f"{fmt_ts(features.target_ts_utc.min())} through {fmt_ts(features.target_ts_utc.max())}."],
        ["Origins",f"{fmt_ts(features.origin_ts_utc.min())} through {fmt_ts(features.origin_ts_utc.max())}."],
        ["Missing target rows","192 forecast rows = 8 unique missing target hours x 24 horizons."],
        ["Complete predictor rows",f"{qfeat['feature_completeness']['all_feature_values_present']:,}; incomplete predictor rows {qfeat['feature_completeness']['rows_with_any_missing_feature']:,}."],
        ["Availability violations","0 across every tested availability rule."],
        ["Location","artifacts/features/feature_matrix_v1.parquet; produced by src/powercast/features/builder.py."],
    ],[54*mm,123*mm]))

    story.append(heading("7.3 Predictor dictionary: forecast geometry and calendar", 2))
    feat_calendar=[
        ["horizon_hours","Elapsed hours from origin to target.","integer hours","1-24","origin/target geometry","[C]"],
        ["target_local_hour","Target hour after conversion to Europe/Paris.","integer","0-23","target_ts_utc","[C]"],
        ["target_weekday","Local weekday; Monday=0, Sunday=6.","integer","0-6","target local date","[C]"],
        ["target_month","Local calendar month.","integer","1-12","target local date","[C]"],
        ["target_day_of_year","Local ordinal day in year.","integer","1-366","target local date","[C]"],
        ["target_is_weekend","True for local Saturday/Sunday.","boolean","true/false","weekday","[C]"],
        ["target_is_public_holiday","Metropolitan public-holiday flag.","boolean","true/false","calendar_day","[C]"],
        ["target_school_holiday_zone_a","Zone A school-holiday flag.","boolean","true/false","calendar_day","[C]"],
        ["target_school_holiday_zone_b","Zone B school-holiday flag.","boolean","true/false","calendar_day","[C]"],
        ["target_school_holiday_zone_c","Zone C school-holiday flag.","boolean","true/false","calendar_day","[C]"],
        ["target_school_holiday_zone_count","Number of zones on holiday.","integer count","0-3","sum of three zone flags","[C]"],
        ["target_public_holiday_name","Official name or project sentinel for ordinary day.","category","names / no-holiday label","calendar_day","[C] no null"],
        ["target_hour_sin","Cyclic local-hour sine.","float","sin(2*pi*hour/24)","target_local_hour","[C] derived"],
        ["target_hour_cos","Cyclic local-hour cosine.","float","cos(2*pi*hour/24)","target_local_hour","[C] derived"],
        ["target_day_of_year_sin","Cyclic annual sine.","float","sin(2*pi*(doy-1)/365.2425)","target_day_of_year","[C] derived"],
        ["target_day_of_year_cos","Cyclic annual cosine.","float","cos(2*pi*(doy-1)/365.2425)","target_day_of_year","[C] derived"],
        ["target_utc_offset_hours","Europe/Paris offset from UTC at target.","float hours","1 or 2","timezone conversion","[C]"],
        ["target_is_dst","Whether target local instant is in daylight-saving time.","boolean","true/false","timezone conversion","[C]"],
    ]
    story.append(doc_table(["Feature","Definition","Type/unit","Formula/domain","Source","Evidence"],feat_calendar,[34*mm,50*mm,23*mm,31*mm,25*mm,14*mm],small=True))

    story.append(heading("7.4 Predictor dictionary: load history", 2))
    feat_load=[]
    for lag in [1,2,3,24,48,168,336]:
        feat_load.append([f"load_origin_lag_{lag}h_mw",f"Hourly load whose source hour starts {lag} h before origin.","MW",f"load(origin-{lag}h)","load_hourly","Available by origin under 1h lag; missing source remains null."])
    for lag in [24,48,168,336]:
        note="Unavailable at horizon 24 by construction" if lag==24 else "Availability flag recorded per row"
        feat_load.append([f"load_target_lag_{lag}h_mw",f"Hourly load {lag} h before target, masked unless source hour +1h <= origin.","MW",f"load(target-{lag}h)","load_hourly",note])
    for win,stats_ in [(3,["mean"]),(24,["mean","std","min","max"]),(168,["mean","std"])]:
        for st in stats_:
            dd="; sample SD ddof=1" if st=="std" else ""
            feat_load.append([f"load_roll_{win}h_{st}_mw",f"{st} over complete {win}-hour window ending at origin-1h.","MW",f"{st}[origin-{win}h, origin-1h]{dd}","load_hourly","Full window required; gaps propagate null."])
    feat_load.append(["load_change_origin_1h_vs_24h_mw","Difference between most recent permitted load and load 24h before origin.","MW","load(origin-1h) - load(origin-24h)","load_hourly","Null if either input is missing."])
    story.append(doc_table(["Feature","Definition","Unit","Formula","Source","Nullability / availability"],feat_load,[34*mm,50*mm,13*mm,32*mm,18*mm,30*mm],small=True))

    story.append(heading("7.5 Predictor dictionary: weather history and climatology", 2))
    feat_weather=[
        ["temperature_latest_available_c","National temperature at origin minus the 48-hour availability lag.","degrees C","T(origin-48h)","weather_fr_hourly","No core nulls; uses observed history only."],
        ["temperature_roll_24h_mean_c","Mean of complete 24h national-temperature window ending at weather cutoff.","degrees C","mean[T(origin-71h)...T(origin-48h)]","weather_fr_hourly","Full window; no future realized weather."],
        ["temperature_roll_24h_min_c","Minimum over same complete weather window.","degrees C","min window","weather_fr_hourly","No core nulls."],
        ["temperature_roll_24h_max_c","Maximum over same complete weather window.","degrees C","max window","weather_fr_hourly","No core nulls."],
        ["temperature_change_24h_c","Latest available temperature minus temperature 24h earlier.","degrees C","T(origin-48h)-T(origin-72h)","weather_fr_hourly","No core nulls."],
        ["temperature_climatology_c","Training-vintage mean temperature for target local month-day and hour.","degrees C","mean by local MM-DD/hour using only source before annual cutoff","weather_fr_hourly","1,728 null rows where earliest vintage lacks prior groups."],
    ]
    story.append(doc_table(["Feature","Definition","Unit","Formula","Source","Nullability / limitation"],feat_weather,[34*mm,49*mm,15*mm,35*mm,20*mm,24*mm],small=True))
    story.append(P("The climatology vintage is the target UTC year. Its source cutoff is the earliest origin for that target year minus the weather availability lag. This makes the statistic reproducible without learning from later weather."))

    story.append(heading("7.6 Matrix metadata dictionary", 2))
    meta_defs={
        "origin_ts_utc":"Forecast issue/origin hour; primary key component.",
        "target_ts_utc":"Target hour = origin + horizon_hours.",
        "target_load_mw":"Observed hourly target; never a predictor; null when source observation absent.",
        "target_observation_count":"Half-hour observations underlying target (0 or 2 in core).",
        "target_quality_status":"definitive, consolidated or missing for core modelling targets.",
        "target_local_date":"Europe/Paris civil date of target.",
        "target_local_month_day":"Local MM-DD grouping key for climatology.",
        "target_year_utc":"UTC calendar year of target, used for vintages/splits.",
        "target_period":"development_train_pool, validation_2021/2022/2023 or final_2024.",
        "target_is_fit_eligible":"True when target is definitive, non-null and in development period.",
        "target_is_evaluation_eligible":"True when target is definitive, non-null and in final_2024.",
        "weather_climatology_cutoff_ts_utc":"Latest source cutoff for the annual climatology vintage.",
        "load_history_cutoff_ts_utc":"Latest load source hour allowed at origin.",
        "weather_history_cutoff_ts_utc":"Latest observed weather hour allowed at origin.",
        "max_feature_available_ts_utc":"Maximum availability timestamp across row predictors; must be <= origin.",
        "load_target_lag_24h_is_available":"Whether 24h target-relative lag passes availability rule.",
        "load_target_lag_48h_is_available":"Whether 48h target-relative lag passes availability rule.",
        "load_target_lag_168h_is_available":"Whether 168h target-relative lag passes availability rule.",
        "load_target_lag_336h_is_available":"Whether 336h target-relative lag passes availability rule.",
        "all_feature_values_present":"True only if all 43 predictors are non-null.",
        "feature_spec_version":"Resolved feature specification version (1.0).",
        "forecast_contract_version":"Forecast-information contract version (1.0).",
    }
    meta_rows=[]
    for c in qfeat["metadata_columns"]:
        meta_rows.append([c,str(features[c].dtype),meta_defs[c],f"{int(features[c].isna().sum()):,}","metadata; excluded from predictor allowlist"])
    story.append(doc_table(["Column","Type","Definition","Nulls","Role"],meta_rows,[42*mm,22*mm,57*mm,14*mm,42*mm],small=True))

    story.append(heading("7.7 Feature provenance dataset", 2))
    prov_defs={
        "feature_name":("Exact predictor column name.","text","registry key","[C] unique"),
        "feature_group":("Feature family such as forecast_key, target_calendar, load_history, weather_history or weather_climatology.","category","derived metadata","[C]"),
        "source":("Canonical source dataset or deterministic timestamp geometry.","text","provenance","[C]"),
        "source_timestamp_rule":("Rule locating source observations relative to origin/target.","text","provenance","[C]"),
        "availability_rule":("Rule proving when source information is usable.","text","availability provenance","[C]"),
        "nullable_reason":("Expected reasons the predictor may be null.","text","quality metadata","[C]"),
        "operational":("Whether feature is allowed under the frozen operational contract.","boolean","contract metadata","[C] all true"),
    }
    add_schema(story,"7.7.1 feature_provenance_v1 schema",provenance,prov_defs)
    story.append(P(f"[C] The registry has {len(provenance)} rows, exactly one for each predictor. Group distribution: {provenance.feature_group.value_counts().to_dict()}. No provenance field is null."))

    story.append(heading("7.8 Missingness and leakage tests", 2))
    miss_rows=[]
    for name,vals in qfeat["feature_completeness"]["by_feature"].items():
        if vals["missing_rows"]:
            miss_rows.append([name,f"{vals['missing_rows']:,}",f"{vals['missing_percent']:.4f}%"])
    story.append(doc_table(["Predictor with nulls","Missing rows","Percent"],miss_rows,[91*mm,43*mm,43*mm],small=True))
    story.append(P("The dominant 70,128-row component of load_target_lag_24h_mw missingness is structural: at horizon 24 its source hour would not be available by origin. The additional 184 rows arise from missing historical loads. Rolling-window nulls expand around the nine RTE source gaps because full windows are required. Nulls remain explicit."))
    story.append(doc_table(["Automated assertion","Violations"],[[k,str(v)] for k,v in qfeat["availability"]["violations"].items()],[137*mm,40*mm]))
    story.append(rich("No predictor column contains target_load_mw or a direct target-derived value. Labels and eligibility fields are metadata and are not in the predictor allowlist.","Callout"))

    story.append(heading("7.9 Feature example", 2))
    ex=features[(features.horizon_hours==1) & features.target_load_mw.notna()].iloc[-1]
    exrows=[
        ["origin_ts_utc",fmt_ts(ex.origin_ts_utc)], ["horizon_hours",ex.horizon_hours], ["target_ts_utc",fmt_ts(ex.target_ts_utc)],
        ["target_load_mw",f"{ex.target_load_mw:,.1f}"], ["target_quality_status",ex.target_quality_status], ["target_local_hour",ex.target_local_hour],
        ["load_origin_lag_1h_mw",ex.load_origin_lag_1h_mw], ["temperature_latest_available_c",ex.temperature_latest_available_c],
        ["load_history_cutoff_ts_utc",fmt_ts(ex.load_history_cutoff_ts_utc)], ["weather_history_cutoff_ts_utc",fmt_ts(ex.weather_history_cutoff_ts_utc)],
        ["max_feature_available_ts_utc",fmt_ts(ex.max_feature_available_ts_utc)], ["all_feature_values_present",ex.all_feature_values_present],
    ]
    story.append(doc_table(["Field","Example value"],exrows,[75*mm,102*mm]))

    story.append(PageBreak())
    story.append(heading("8. Isolated 2026 heatwave case-study datasets", 1))
    story.append(P("This branch is a descriptive external case study, intentionally separated from the 2016-2024 benchmark. It must not be used to choose features, tune models or revise the historical evaluation protocol."))
    story.append(heading("8.1 Raw snapshots", 2))
    story.append(doc_table(["Raw dataset","Rows x columns","Observed source span","Status / role"],[
        ["eco2mix-national-cons-def snapshot","5,848 x 37","2026-05-01 00:00 to 2026-06-30 21:45 UTC","Consolidated; 2,924 realized rows."],
        ["eco2mix-national-tr snapshot","5,856 x 41","2026-06-30 22:00 to 2026-08-30 21:45 UTC","Real-time; later revision possible. Adds onshore/offshore wind and battery storage/discharge fields."],
        ["Eight Météo-France latest resources","1,946,276 rows total; about 214 columns each","Source resources inspected through 2026-08-30","Same raw field semantics as core weather; eight selected stations."],
    ],[49*mm,37*mm,52*mm,39*mm],small=True))
    story.append(heading("8.2 Persisted case-study tables", 2))
    story.append(doc_table(["Artifact","Rows x cols","Grain / key","Definition"],[
        ["rte_load_hourly.parquet",f"{len(case_rte):,} x {len(case_rte.columns)}","ts_utc","Strict two-half-hour mean; source_status retained in the original French source labels."],
        ["weather_station_hourly.parquet",f"{len(case_ws):,} x {len(case_ws.columns)}","station_id + ts_utc","Eight station observations on common analysis period."],
        ["weather_fr_hourly.parquet",f"{len(case_wf):,} x {len(case_wf.columns)}","ts_utc","Unweighted median and station quality counts."],
        ["case_study_hourly.parquet",f"{len(case_join):,} x {len(case_join.columns)}","ts_utc","One-to-one inner validated join of hourly load and national temperature."],
    ],[47*mm,31*mm,41*mm,58*mm]))
    case_defs={
        "ts_utc":("Common UTC hour.","UTC timestamp","join key","[C] unique"),
        "load_mw":("Strict mean of two RTE realized half-hours.","MW","derived target","[C] no nulls in common period"),
        "observation_count":("Valid RTE half-hours in bin.","count","quality","[C] always 2"),
        "source_status":("RTE source vintage label shared by both half-hours: Données consolidées or Données temps réel.","category","raw quality provenance","[C] 1,462 consolidated; 1,418 real-time"),
        "temperature_c":("Eight-station national median temperature.","degrees C","derived weather","[C] no nulls"),
        "station_count":("Non-doubtful station values used.","count","quality","[C] always 8"),
    }
    add_schema(story,"8.2.1 case_study_hourly schema",case_join,case_defs)
    story.append(doc_table(["Quality metric","Verified result"],[
        ["Common period","2026-05-01 00:00 UTC to 2026-08-29 00:00 UTC exclusive."],
        ["Hourly rows",f"{len(case_join):,}"],["Rows with load and weather",f"{case_join[['load_mw','temperature_c']].notna().all(axis=1).sum():,}"],
        ["Load source_status",str(case_rte.source_status.value_counts().to_dict())],["Weather station count",str(case_wf.station_count.value_counts().to_dict())],
        ["Partial-day handling","End is truncated to the last fully complete common day; partial source records after requested end are inspected but excluded."],
    ],[57*mm,120*mm]))

    story.append(heading("8.3 Notebook-only analytical variables", 2))
    notebook_vars=[
        ["ts_paris","ts_utc converted to Europe/Paris.","Timestamp conversion","Local plotting and day grouping."],
        ["date_local","Civil date from ts_paris.","date(ts_paris)","Daily aggregation key."],
        ["local_hour","Civil hour from ts_paris.","hour(ts_paris)","Intraday profiles."],
        ["month","Civil month from ts_paris.","month(ts_paris)","Summer subset."],
        ["complete_local_day","Whether local date has exactly 24 hourly rows.","count rows by local date == 24","Excludes 23/25-hour DST days from selected daily comparisons; analysis-specific, not canonical rule."],
        ["summer","June, July or August.","month in {6,7,8}","Descriptive subset."],
        ["historical temperature percentiles","95th, 97.5th and 99th percentiles from historical 2017-2023 hourly national T.","quantile(training-era weather)","Reference thresholds; not persisted."],
        ["temperature_bin","Two-degree-Celsius bins.","floor(T/2)*2 grouping","Descriptive load-temperature summaries."],
        ["daily mean load/temperature","Mean of hourly values by local date.","arithmetic daily mean","Descriptive daily relationship."],
        ["project_extreme_day","Historical daily mean T exceeds project 99th-percentile threshold.","boolean comparison","Project-defined, not an official heatwave classification."],
        ["temperature_7d_mean","Seven-day rolling daily mean temperature.","rolling mean over 7 daily means","Persistence visualization."],
        ["official heatwave period","Membership in configured Météo-France-described 2026 date intervals.","inclusive local date intervals","Kept distinct from project statistical extreme flag."],
    ]
    story.append(doc_table(["Variable","Definition","Transformation","Interpretation / limitation"],notebook_vars,[38*mm,58*mm,42*mm,39*mm],small=True))
    story.append(P("These variables are created inside notebooks/03_2026_heatwave_case_study.ipynb (generated by scripts/build_2026_case_study_notebook.py). They are not columns in the persisted case_study_hourly parquet and are not available to the benchmark model."))

    story.append(PageBreak())
    story.append(heading("9. Data-quality assessment and reuse risks", 1))
    risks=[
        ["RTE March DST source anomaly","High if ignored","36 invalid quarter-hours would duplicate real instants.","Quarantined by round-trip rule; canonical UTC unique.","Controlled"],
        ["RTE October DST omission","High","Two realized half-hours absent/year; 9 hourly targets missing.","Full grid retained, target NULL, no imputation, excluded from fit/metrics.","Known source limitation"],
        ["RTE target revisions","Medium-high","Consolidated/definitive values are later vintages; historical real-time vintage unavailable.","Status retained; one consolidated core target excluded from primary benchmark.","Known limitation"],
        ["Weather station sampling","Medium","Eight fixed stations do not represent population or area weighting.","National field explicitly named project median; station counts retained.","Interpret cautiously"],
        ["Weather publication timing","High for leakage","Archive supplies observation time, not point-in-time publication timestamps.","Conservative 48h availability lag; no future realized weather.","Assumption"],
        ["Weather missingness","Low","100 of 631,296 station-hours lack T; one has QT=1.","National median uses 6-8 stations and remains complete; no imputation.","Controlled"],
        ["School calendar early years","Medium","Current export does not cover first two school years.","Official PDFs archived; reviewed transcription version-controlled.","Manual transcription risk"],
        ["Feature structural nulls","High if mishandled","Horizon-24 target lag unavailable; load gaps propagate through full windows.","Explicit nulls, availability flags and complete-row flag; no filling.","Intentional"],
        ["2026 revisions/selection","High","Case load includes real-time and consolidated values and follows final evaluation era.","Separate artifacts; forbidden for feature/model selection.","Controlled by policy"],
    ]
    story.append(doc_table(["Issue","Severity","Why it matters","Current control","Classification"],risks,[33*mm,18*mm,42*mm,54*mm,30*mm],small=True))
    story.append(heading("9.1 Missingness policy", 2))
    story.append(doc_table(["Context","Policy"],[
        ["Canonical target timeline","Keep every expected UTC hour, including nine NULL October targets."],
        ["Training target","Exclude rows where target is NULL or quality is not definitive."],
        ["Evaluation metrics","Exclude target hours with unavailable truth or non-definitive quality from the primary benchmark."],
        ["Historical load predictors","Do not interpolate. Missing source hours and affected complete rolling windows remain NULL."],
        ["Weather predictors","Do not impute. Core national median is naturally complete from available stations; publication lag still applies."],
        ["Feature matrix","Retain incomplete rows and expose all_feature_values_present; downstream model policy must be explicit."],
    ],[52*mm,125*mm]))

    story.append(heading("10. Reproducibility and provenance", 1))
    story.append(heading("10.1 Processing stages", 2))
    stages=[
        ["1. Download","src/powercast/data/rte.py; meteo.py; calendar.py; case_study_2026.py","Immutable source bytes + metadata/checksum sidecars under data/raw/."],
        ["2. Normalize target","rte.py","Validated half-hour realized load, quarantine diagnostics, strict hourly target."],
        ["3. Normalize weather","meteo.py","Station dimension, full station-hour grid, national hourly median and quality counts."],
        ["4. Normalize calendar","calendar.py + configs/calendar.yaml","Complete local-date flags from APIs and archived official documents."],
        ["5. Persist database","postgres.py; meteo_postgres.py; calendar_postgres.py; sql/001-003","Idempotent PostgreSQL copies with typed keys/checks; parquet remains canonical artifact layer."],
        ["6. Freeze contract","src/powercast/features/contract.py; configs/forecast_contract.yaml","Availability assumptions, target policy, folds and readiness audit."],
        ["7. Build features","src/powercast/features/builder.py; configs/feature_spec_v1.yaml","Feature matrix, provenance registry, resolved spec and quality report."],
        ["8. Analyze","notebooks/01_data_quality.ipynb; 02_eda.ipynb","Reproducible QA/EDA; generated by scripts/build_eda_notebooks.py."],
        ["9. External case","case_study_2026.py; notebook 03","Separate 2026 descriptive data and notebook; no benchmark selection."],
    ]
    story.append(doc_table(["Stage","Producer / contract","Outputs"],stages,[32*mm,75*mm,70*mm],small=True))
    story.append(heading("10.2 PostgreSQL representations", 2))
    story.append(doc_table(["Table","Primary key","Important constraints","Parquet analogue"],[
        ["load_hourly","ts_utc TIMESTAMPTZ","load nullable; count 0-2; load non-null only for count=2; quality/count consistency","artifacts/rte/load_hourly.parquet"],
        ["weather_station","station_id TEXT","8-digit ID, validated coordinates","artifacts/meteo/weather_station.parquet"],
        ["weather_hourly","station_id + ts_utc","nullable T; allowed quality codes; station FK","artifacts/meteo/weather_hourly.parquet"],
        ["weather_fr_hourly","ts_utc TIMESTAMPTZ","station counts consistent; T iff usable station_count>0","artifacts/meteo/weather_fr_hourly.parquet"],
        ["calendar_day","date_local DATE","holiday/name consistency and non-null zone flags","artifacts/calendar/calendar_day.parquet"],
    ],[32*mm,38*mm,67*mm,40*mm],small=True))
    story.append(P("Database created_at columns record insertion time and do not replace source timestamps or raw-file provenance. PostgreSQL is a serving layer, never a replacement for immutable raw archives."))
    story.append(heading("10.3 Quality and manifest outputs", 2))
    story.append(doc_table(["Artifact","What it verifies"],[
        ["reports/rte_data_quality.json","Source counts, canonical counts, DST transitions, target gaps, statuses and boundaries."],
        ["reports/meteo_data_quality.json","Checksums, station coverage/ranges, quality codes, national counts and no-imputation rule."],
        ["reports/calendar_data_quality.json","Source record selection, interval semantics, complete local grid and holiday counts."],
        ["reports/feature_engineering_readiness.json","Canonical-input readiness, forecast key space, availability assumptions and folds."],
        ["reports/feature_data_quality_v1.json","Feature schema/counts, missingness, availability violations, hashes and target eligibility."],
        ["reports/case_study_2026_data_quality.json","Snapshot provenance, common analysis period, completeness and separation policy."],
        ["*.metadata.json sidecars","Source URL/resource ID, checksum, size, row/schema metadata and download context, depending on source."],
    ],[65*mm,112*mm]))

    story.append(heading("11. Role of each dataset in later analysis", 1))
    story.append(doc_table(["Dataset / variable family","Permitted role","Prohibited or cautious use"],[
        ["RTE load_hourly","Supervised target and lag/rolling history under the availability contract.","Do not impute missing targets; do not treat consolidated target as definitive; revision-vintage caveat."],
        ["weather_fr_hourly","Observed national temperature history and training-vintage climatology.","No future realized weather; not an official population-weighted national index."],
        ["weather_hourly + station dimension","QA, station coverage, and possible future spatial modelling after a new specification.","Not currently exposed as station-level predictors in feature_spec_v1."],
        ["calendar_day","Known-in-advance local calendar features at target time.","Join by Europe/Paris date, never raw UTC date."],
        ["feature_matrix_v1","Frozen input to later baselines/models, with eligibility and completeness flags.","Do not include metadata/label columns in predictors; preprocessing fit only on training folds."],
        ["2026 case study","External descriptive stress-test context after methodology is frozen.","No feature selection, tuning or benchmark evaluation."],
        ["Archived unused RTE/weather columns","Provenance and future research possibilities.","Not defined as current predictors; require a new leakage/availability assessment before use."],
    ],[51*mm,64*mm,62*mm],small=True))

    story.append(PageBreak())
    story.append(heading("Appendix A. Raw schema coverage", 1))
    story.append(heading("A.1 RTE", 2))
    story.append(P("All 37 raw RTE fields are defined in Section 4.2. The 2026 real-time snapshot contains the same base fields plus eolien_terrestre, eolien_offshore, stockage_batterie and destockage_batterie. [U] This document does not assign finer semantics beyond their publisher labels because they are unused in the current pipeline."))
    story.append(heading("A.2 Météo-France wide archive", 2))
    story.append(P("The stored resource schema is much wider than the project input schema. The groups below are based on the publisher field dictionary and observed headers. Q-prefixed fields are measurement-quality companions. Only the eight fields listed in Section 5.2 are read by project code."))
    met_groups=[
        ["Station/time","NUM_POSTE, NOM_USUEL, LAT, LON, ALTI, AAAAMMJJHH"],
        ["Precipitation","RR1, DRR1 and quality companions"],
        ["Wind","FF, DD, FXY, DXY, FXI, DXI, FXI2, DXI2, FXI3S, DXI3S and quality companions"],
        ["Temperature/soil","T, TD, TN, HTN, TX, HTX, T10, T20, T50, T100, TNSOL and quality companions"],
        ["Humidity","U, UN, HUN, UX, HUX, DHUMI40, DHUMI80 and quality companions"],
        ["Pressure","PSTAT, PMER, PMERMIN, GEOP and quality companions"],
        ["Clouds","N, NBAS, CL, CM, CH, N1/C1/B1 through N4/C4/B4 and quality companions"],
        ["Visibility/weather","VV, WW, W1, W2 and quality companions"],
        ["Ground/sea/snow","ETAT_SOL, NEIGETOT, TMER and related quality fields"],
        ["Radiation/sunshine","GLO, DIR, DIF, INFRAR, UV, UV_INDICE, INS, INS2 and quality companions"],
        ["Other/status","Resource-specific status and auxiliary measurement fields; exact definitions governed by official H_descriptif_champs.csv"],
    ]
    story.append(doc_table(["Field family","Observed examples / scope"],met_groups,[44*mm,133*mm]))
    story.append(rich("<b>Uncertainty boundary.</b> The raw Météo-France headers can evolve by resource release and contain variables the project never reads. This document intentionally does not invent semantics for unused or resource-specific fields; consult the official dictionary packaged by the publisher before extending ingestion.","Warning"))

    story.append(heading("Appendix B. Source references", 1))
    refs=[
        ["RTE consolidated/definitive eco2mix","https://odre.opendatasoft.com/explore/dataset/eco2mix-national-cons-def/"],
        ["RTE real-time eco2mix","https://odre.opendatasoft.com/explore/dataset/eco2mix-national-tr/"],
        ["Météo-France hourly climatology","https://www.data.gouv.fr/datasets/donnees-climatologiques-de-base-horaires"],
        ["Public holidays API","https://calendrier.api.gouv.fr/"],
        ["School calendar open data","https://data.education.gouv.fr/explore/dataset/fr-en-calendrier-scolaire/"],
        ["2015-2016 official calendar authority","https://www.legifrance.gouv.fr/jorf/id/JORFTEXT000030487062"],
        ["2016-2017 official calendar authority","https://www.legifrance.gouv.fr/jorf/id/JORFTEXT000028508429"],
        ["2026 heatwave source configured by project","https://education.meteofrance.fr/changement-climatique/changement-climatique-quel-impact-sur-les-vagues-de-chaleur"],
    ]
    story.append(doc_table(["Source","URL"],refs,[65*mm,112*mm],small=True))
    story.append(P("Publisher pages corroborate meanings and licenses, but reproducibility of the analyzed snapshot depends on the immutable repository files and their metadata/checksum sidecars."))

    story.append(heading("Appendix C. Verification summary", 1))
    checks=[
        ["RTE canonical UTC uniqueness",str(rteh.ts_utc.is_unique)],
        ["Weather national UTC uniqueness",str(weather_fr.ts_utc.is_unique)],
        ["Calendar local-date uniqueness",str(calendar.date_local.is_unique)],
        ["Feature primary-key duplicates",str(int(features.duplicated(["origin_ts_utc","horizon_hours"]).sum()))],
        ["Case-study UTC uniqueness",str(case_join.ts_utc.is_unique)],
        ["RTE raw checksum status",str(qrte.get("source",{}).get("checksums_verified", qrte.get("checksums_verified","see report")))],
        ["Météo raw checksum status",str(qmet["source"]["checksums_verified"])],
        ["Calendar checksum status",str(qcal["checksums_verified"])],
        ["Feature quality status",qfeat["status"]],
        ["Feature availability violations",str(sum(qfeat["availability"]["violations"].values()))],
        ["Core 2026 separation modified",str(qcase["separation"]["core_benchmark_modified"])],
    ]
    story.append(doc_table(["Check","Result"],checks,[112*mm,65*mm]))
    story.append(Spacer(1,8*mm))
    story.append(rich("<b>Bottom line.</b> The repository contains a complete, explicitly missing, UTC-aligned target timeline; an eight-station temperature history with source quality provenance; a complete Europe/Paris calendar; a frozen leakage-aware feature matrix; and a separate 2026 descriptive branch. Reuse is safe only when the availability, quality and missingness rules documented here are preserved.","Callout"))
    return story


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc = DocumentationDocTemplate(str(OUT))
    doc.multiBuild(build_story())
    pages = len(PdfReader(str(OUT)).pages)
    print(f"created={OUT}")
    print(f"pages={pages}")
    print(f"bytes={OUT.stat().st_size}")


if __name__ == "__main__":
    main()
