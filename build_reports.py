#!/usr/bin/env python3
"""Build the course design report and code documentation as PDFs."""

from __future__ import annotations

import csv
import json
import math
import shutil
from pathlib import Path
from typing import Any, Dict, List, Sequence

from reportlab.graphics.shapes import Circle, Drawing, Line, PolyLine, Rect, String
from reportlab.lib import colors
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    KeepTogether,
    NextPageTemplate,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

from src.data import LABEL_NAMES, SAMPLING_HZ, load_dataset

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "config.json"
METRICS_PATH = ROOT / "results" / "metrics.json"
CV_PATH = ROOT / "results" / "cv_results.csv"
PER_CLASS_PATH = ROOT / "results" / "per_class_metrics.csv"
IMPORTANCE_PATH = ROOT / "results" / "feature_importance.csv"
DATA_CSV = ROOT / "data" / "Epileptic Seizure Recognition.csv"
DOCS_DIR = ROOT / "docs"
REPORT_PATH = DOCS_DIR / "BMSP_Course_Design_Report.pdf"
README_PDF_PATH = DOCS_DIR / "BMSP_Code_Documentation_README.pdf"

NAVY = HexColor("#183A62")
TEAL = HexColor("#0F766E")
BLUE = HexColor("#1D4ED8")
RED = HexColor("#B91C1C")
ORANGE = HexColor("#C2410C")
PURPLE = HexColor("#6D28D9")
GRAY = HexColor("#5F6976")
LIGHT = HexColor("#F3F6F9")
PALE_BLUE = HexColor("#EDF4FA")
PALE_TEAL = HexColor("#EBF7F6")
GRID = HexColor("#C9D3DE")


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
METRICS = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
CV_ROWS = read_csv(CV_PATH)
PER_CLASS = read_csv(PER_CLASS_PATH)
IMPORTANCE = read_csv(IMPORTANCE_PATH)


styles = getSampleStyleSheet()
BODY = ParagraphStyle(
    "Body",
    parent=styles["BodyText"],
    fontName="Times-Roman",
    fontSize=10.2,
    leading=15.4,
    alignment=TA_JUSTIFY,
    firstLineIndent=18,
    spaceAfter=5.5,
)
BODY_NO_INDENT = ParagraphStyle("BodyNoIndent", parent=BODY, firstLineIndent=0)
ABSTRACT = ParagraphStyle(
    "Abstract", parent=BODY_NO_INDENT, leftIndent=18, rightIndent=18, fontSize=10.0, leading=15.5
)
H1 = ParagraphStyle(
    "H1",
    parent=styles["Heading1"],
    fontName="Times-Bold",
    fontSize=15,
    leading=19,
    textColor=HexColor("#111111"),
    spaceBefore=10,
    spaceAfter=7,
    keepWithNext=True,
)
H2 = ParagraphStyle(
    "H2",
    parent=styles["Heading2"],
    fontName="Times-Bold",
    fontSize=11.5,
    leading=15.5,
    textColor=HexColor("#111111"),
    spaceBefore=8,
    spaceAfter=4,
    keepWithNext=True,
)
CAPTION = ParagraphStyle(
    "Caption",
    parent=styles["BodyText"],
    fontName="Times-Italic",
    fontSize=8.5,
    leading=11.5,
    alignment=TA_CENTER,
    textColor=HexColor("#333333"),
    spaceBefore=3,
    spaceAfter=7,
)
TABLE_CAPTION = ParagraphStyle(
    "TableCaption",
    parent=styles["BodyText"],
    fontName="Times-Bold",
    fontSize=8.8,
    leading=11.5,
    alignment=TA_LEFT,
    textColor=HexColor("#111111"),
    spaceBefore=2,
    spaceAfter=3,
)
TABLE_TEXT = ParagraphStyle(
    "TableText",
    parent=styles["BodyText"],
    fontName="Times-Roman",
    fontSize=8.6,
    leading=11.0,
    textColor=HexColor("#111111"),
)
TABLE_HEADER = ParagraphStyle(
    "TableHeader",
    parent=TABLE_TEXT,
    fontName="Times-Bold",
    textColor=HexColor("#111111"),
    alignment=TA_CENTER,
)
TABLE_BOLD = ParagraphStyle(
    "TableBold",
    parent=TABLE_TEXT,
    fontName="Times-Roman",
    textColor=HexColor("#111111"),
)
REFERENCE = ParagraphStyle(
    "Reference",
    parent=BODY_NO_INDENT,
    fontSize=9.0,
    leading=12.5,
    alignment=TA_LEFT,
    leftIndent=18,
    firstLineIndent=-18,
    spaceAfter=3.5,
)
CODE = ParagraphStyle(
    "Code",
    parent=BODY_NO_INDENT,
    fontName="Courier",
    fontSize=8.2,
    leading=11.0,
    textColor=HexColor("#192A3A"),
    backColor=HexColor("#F4F6F8"),
    borderColor=HexColor("#D8DEE6"),
    borderWidth=0.4,
    borderPadding=5,
    spaceBefore=3,
    spaceAfter=7,
)


def P(text: str, style: ParagraphStyle = BODY) -> Paragraph:
    return Paragraph(text, style)


def make_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[Any]],
    widths: Sequence[float],
    caption: str | None = None,
) -> List[Any]:
    data = [[P(str(item), TABLE_HEADER) for item in headers]]
    for row in rows:
        data.append([P(str(item), TABLE_TEXT) for item in row])
    table = Table(
        data,
        colWidths=[width * cm for width in widths],
        repeatRows=0,
        hAlign="CENTER",
    )
    commands = [
        ("LINEABOVE", (0, 0), (-1, 0), 0.9, colors.HexColor("#111111")),
        ("LINEBELOW", (0, 0), (-1, 0), 0.55, colors.HexColor("#111111")),
        ("LINEBELOW", (0, -1), (-1, -1), 0.9, colors.HexColor("#111111")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (0, 0), (-1, 0), "CENTER"),
        ("ALIGN", (0, 1), (0, -1), "LEFT"),
        ("ALIGN", (1, 1), (-1, -1), "CENTER"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
    ]
    table.setStyle(TableStyle(commands))
    grouped: List[Any] = []
    if caption:
        grouped.append(P(caption, TABLE_CAPTION))
    grouped.append(table)
    return [KeepTogether(grouped), Spacer(1, 8)]


def figure(drawing: Drawing, caption: str) -> List[Any]:
    drawing.hAlign = "CENTER"
    return [drawing, P(caption, CAPTION)]


def draw_text(
    drawing: Drawing,
    x: float,
    y: float,
    value: str,
    size: float = 7.2,
    color: str = "#183A62",
    anchor: str = "middle",
    bold: bool = False,
) -> None:
    drawing.add(
        String(
            x,
            y,
            value,
            fontName="Helvetica-Bold" if bold else "Helvetica",
            fontSize=size,
            fillColor=HexColor(color),
            textAnchor=anchor,
        )
    )


def draw_box(
    drawing: Drawing,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    subtitle: str = "",
    fill: str = "#EDF4FA",
    stroke: str = "#183A62",
) -> None:
    drawing.add(
        Rect(
            x,
            y,
            w,
            h,
            fillColor=HexColor(fill),
            strokeColor=HexColor(stroke),
            strokeWidth=0.9,
        )
    )
    if subtitle:
        draw_text(drawing, x + w / 2, y + h * 0.66, title, 7.0, bold=True)
        draw_text(drawing, x + w / 2, y + h * 0.29, subtitle, 5.8, "#384A5D")
    else:
        draw_text(drawing, x + w / 2, y + h * 0.45, title, 6.8, bold=True)


def draw_arrow(
    drawing: Drawing, x1: float, y1: float, x2: float, y2: float, color: str = "#183A62"
) -> None:
    drawing.add(Line(x1, y1, x2, y2, strokeColor=HexColor(color), strokeWidth=0.9))
    angle = math.atan2(y2 - y1, x2 - x1)
    length = 5.0
    a1 = angle + math.radians(155)
    a2 = angle - math.radians(155)
    points = [
        x2,
        y2,
        x2 + length * math.cos(a1),
        y2 + length * math.sin(a1),
        x2 + length * math.cos(a2),
        y2 + length * math.sin(a2),
    ]
    from reportlab.graphics.shapes import Polygon

    drawing.add(Polygon(points, fillColor=HexColor(color), strokeColor=None))


def pipeline_drawing() -> Drawing:
    drawing = Drawing(16.0 * cm, 3.8 * cm)
    y, h = 48, 28
    boxes = [
        (4, 61, "Acquisition", "CSV + hash"),
        (78, 57, "Quality Check", "shape / NaN"),
        (148, 62, "32 Features", "time + spectrum"),
        (224, 67, "5-Fold CV", "train-only scaling"),
        (305, 72, "Evaluation", "metrics + figures"),
    ]
    for x, w, title, subtitle in boxes:
        draw_box(drawing, x, y, w, h, title, subtitle)
    for x1, x2 in [(65, 78), (135, 148), (210, 224), (291, 305)]:
        draw_arrow(drawing, x1, y + h / 2, x2, y + h / 2)
    draw_text(
        drawing,
        190,
        drawing.height - 12,
        "Reproducible EEG Seizure Classification Pipeline",
        7.2,
        "#183A62",
        bold=True,
    )
    draw_text(
        drawing,
        190,
        17,
        "Binary task: seizure vs. non-seizure    |    Five-class task: seizure, tumor, healthy, eyes open, eyes closed",
        5.9,
        "#4D5C6B",
    )
    return drawing


def bar_chart_drawing(
    labels: Sequence[str],
    values: Sequence[float],
    title: str,
    ylabel: str,
    width_cm: float = 15.5,
    height_cm: float = 6.5,
    color: HexColor = TEAL,
    value_fmt: str = "{:.0f}",
) -> Drawing:
    width, height = width_cm * cm, height_cm * cm
    drawing = Drawing(width, height)
    left, right, top, bottom = 48, 15, 35, 42
    plot_w, plot_h = width - left - right, height - top - bottom
    max_value = max(values)
    y_max = max_value * 1.16
    draw_text(drawing, width / 2, height - 15, title, 9.0, "#183A62", bold=True)
    for tick in [0, 0.25, 0.5, 0.75, 1.0]:
        value = y_max * tick
        y = top + plot_h * tick
        drawing.add(Line(left, y, width - right, y, strokeColor=HexColor("#DCE3EA"), strokeWidth=0.4))
        draw_text(drawing, left - 5, y - 2, f"{value:.0f}", 6.2, "#596675", "end")
    gap = 10
    bar_w = (plot_w - gap * (len(values) - 1)) / len(values)
    for index, (label, value) in enumerate(zip(labels, values)):
        x = left + index * (bar_w + gap)
        bar_h = plot_h * value / y_max
        y = top + bar_h
        drawing.add(Rect(x, top, bar_w, bar_h, fillColor=color, strokeColor=None))
        draw_text(drawing, x + bar_w / 2, y + 4, value_fmt.format(value), 6.3, "#183A62", bold=True)
        for line_index, line in enumerate(label.split(" | ")):
            draw_text(drawing, x + bar_w / 2, 14 - line_index * 9, line, 6.0, "#263B4D")
    drawing.add(
        String(
            10,
            top + plot_h / 2,
            ylabel,
            fontName="Helvetica",
            fontSize=6.6,
            fillColor=HexColor("#33495B"),
            textAnchor="middle",
        )
    )
    return drawing


def waveforms_drawing(signals, labels) -> Drawing:
    drawing = Drawing(15.5 * cm, 8.2 * cm)
    width, height = 15.5 * cm, 8.2 * cm
    left, right, top, bottom, gap = 75, 18, 28, 24, 10
    panel_h = (height - top - bottom - gap * 4) / 5
    plot_w = width - left - right
    colors_list = ["#B91C1C", "#C2410C", "#0F766E", "#1D4ED8", "#6D28D9"]
    draw_text(
        drawing, width / 2, height - 12, "Representative EEG Segments by Class", 9.0, "#183A62", bold=True
    )
    for row, label in enumerate([1, 2, 3, 4, 5]):
        indices = [i for i, value in enumerate(labels) if int(value) == label]
        value = signals[indices[0]].copy()
        value = (value - value.mean()) / (value.std() + 1e-12)
        y0 = bottom + (4 - row) * (panel_h + gap)
        mid = y0 + panel_h / 2
        amp = panel_h * 0.34
        drawing.add(
            Rect(left, y0, plot_w, panel_h, fillColor=HexColor("#F8FAFC"), strokeColor=HexColor("#DCE3EA"))
        )
        points = []
        for i, sample in enumerate(value):
            x = left + plot_w * i / (len(value) - 1)
            y = mid + amp * sample
            points.extend([x, y])
        drawing.add(PolyLine(points, strokeColor=HexColor(colors_list[row]), strokeWidth=0.9))
        draw_text(drawing, left - 6, mid - 2, LABEL_NAMES[label], 6.2, "#263B4D", "end", True)
    draw_text(
        drawing,
        left + plot_w / 2,
        8,
        "178 samples per segment; nominal duration 1.025 s at 173.61 Hz",
        6.0,
        "#596675",
    )
    return drawing


def model_comparison_drawing() -> Drawing:
    models = ["Gaussian NB", "LDA", "Linear SVM", "k-NN (k=7)", "Softmax"]
    keys = ["GaussianNB", "LDA", "LinearSVM", "KNN7", "SoftmaxRegression"]
    binary = [METRICS["experiments"]["binary"]["models"][key]["macro_f1_mean"] for key in keys]
    multi = [METRICS["experiments"]["five_class"]["models"][key]["macro_f1_mean"] for key in keys]
    drawing = Drawing(15.5 * cm, 7.0 * cm)
    width, height = 15.5 * cm, 7.0 * cm
    left, right, top, bottom = 46, 16, 38, 44
    plot_w, plot_h = width - left - right, height - top - bottom
    draw_text(drawing, width / 2, height - 14, "Mean Macro-F1 Across Five Stratified Folds", 9.0, "#183A62", bold=True)
    drawing.add(Rect(width - 176, height - 26, 8, 8, fillColor=TEAL, strokeColor=None))
    draw_text(drawing, width - 164, height - 25, "Binary", 6.2, "#263B4D", "start")
    drawing.add(Rect(width - 95, height - 26, 8, 8, fillColor=BLUE, strokeColor=None))
    draw_text(drawing, width - 83, height - 25, "Five-class", 6.2, "#263B4D", "start")
    for tick in [0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        y = top + plot_h * tick
        drawing.add(Line(left, y, width - right, y, strokeColor=HexColor("#DCE3EA"), strokeWidth=0.4))
        draw_text(drawing, left - 5, y - 2, f"{tick:.1f}", 6.0, "#596675", "end")
    group_w = plot_w / len(models)
    bar_w = min(26, group_w * 0.25)
    for index, model in enumerate(models):
        center = left + group_w * (index + 0.5)
        for offset, value, color in [(-bar_w * 0.58, binary[index], TEAL), (bar_w * 0.58, multi[index], BLUE)]:
            x = center + offset - bar_w / 2
            h = plot_h * value
            drawing.add(Rect(x, top, bar_w, h, fillColor=color, strokeColor=None))
            draw_text(drawing, x + bar_w / 2, top + h + 4, f"{value:.3f}", 5.8, "#183A62", bold=True)
        draw_text(drawing, center, 15, model, 6.2, "#263B4D")
    return drawing


def confusion_drawing(matrix: Sequence[Sequence[int]], labels: Sequence[str], title: str) -> Drawing:
    matrix = [list(row) for row in matrix]
    n = len(labels)
    cell = 34 if n == 2 else 42
    width = 105 + n * cell
    height = 28 + n * cell + 36
    drawing = Drawing(width, height)
    draw_text(drawing, width / 2, height - 12, title, 8.5, "#183A62", bold=True)
    max_value = max(max(row) for row in matrix)
    left, top = 92, 22
    for i in range(n):
        for j in range(n):
            value = matrix[i][j]
            intensity = value / max(max_value, 1)
            red = int(255 - 170 * intensity)
            green = int(255 - 92 * intensity)
            blue = int(255 - 52 * intensity)
            x = left + j * cell
            y = height - top - (i + 1) * cell
            drawing.add(
                Rect(
                    x,
                    y,
                    cell,
                    cell,
                    fillColor=colors.Color(red / 255, green / 255, blue / 255),
                    strokeColor=colors.white,
                    strokeWidth=1.2,
                )
            )
            text_color = "#FFFFFF" if intensity > 0.58 else "#14293D"
            draw_text(
                drawing,
                x + cell / 2,
                y + cell / 2 - 3,
                str(value),
                6.7 if n == 5 else 7.5,
                text_color,
                bold=True,
            )
    for i, label in enumerate(labels):
        y = height - top - (i + 0.5) * cell
        draw_text(drawing, left - 5, y - 2, label, 5.8, "#263B4D", "end")
        x = left + (i + 0.5) * cell
        draw_text(drawing, x, height - top - n * cell - 12, label, 5.8, "#263B4D")
    draw_text(drawing, left + n * cell / 2, 5, "Predicted label", 6.0, "#33495B")
    return drawing


def feature_importance_drawing() -> Drawing:
    rows = sorted(
        IMPORTANCE, key=lambda row: float(row["five_class_mean_abs_weight"]), reverse=True
    )[:10]
    drawing = Drawing(15.5 * cm, 7.2 * cm)
    width, height = 15.5 * cm, 7.2 * cm
    left, right, top, bottom = 98, 28, 32, 17
    plot_w, plot_h = width - left - right, height - top - bottom
    draw_text(
        drawing,
        width / 2,
        height - 14,
        "Top 10 Softmax Feature Weights (Five-Class Mean Absolute Coefficient)",
        8.5,
        "#183A62",
        bold=True,
    )
    max_value = max(float(row["five_class_mean_abs_weight"]) for row in rows) * 1.12
    row_h = plot_h / len(rows)
    for index, row in enumerate(rows):
        value = float(row["five_class_mean_abs_weight"])
        y = height - top - (index + 1) * row_h
        bar_h = row_h * 0.58
        draw_text(drawing, left - 5, y + bar_h * 0.35, row["feature"].replace("_", " "), 5.9, "#263B4D", "end")
        w = plot_w * value / max_value
        drawing.add(Rect(left, y + bar_h * 0.15, w, bar_h, fillColor=TEAL, strokeColor=None))
        draw_text(drawing, left + w + 4, y + bar_h * 0.30, f"{value:.3f}", 5.8, "#183A62", "start")
    return drawing


class ReportDoc(BaseDocTemplate):
    def __init__(
        self,
        filename: str,
        cover_title: str,
        short_title: str,
        document_label: str,
        **kwargs,
    ):
        super().__init__(
            filename,
            pagesize=A4,
            leftMargin=2.35 * cm,
            rightMargin=2.35 * cm,
            topMargin=2.35 * cm,
            bottomMargin=2.0 * cm,
            title=cover_title,
            author=CONFIG["student_name"],
            **kwargs,
        )
        self.cover_title = cover_title
        self.short_title = short_title
        self.document_label = document_label
        cover_frame = Frame(2.6 * cm, 2.0 * cm, A4[0] - 5.2 * cm, A4[1] - 4.0 * cm, id="cover")
        body_frame = Frame(2.35 * cm, 1.8 * cm, A4[0] - 4.7 * cm, A4[1] - 3.75 * cm, id="body")
        self.addPageTemplates(
            [
                PageTemplate(id="cover", frames=cover_frame, onPage=self.draw_cover),
                PageTemplate(id="body", frames=body_frame, onPage=self.draw_body),
            ]
        )

    def draw_cover(self, canvas, doc):
        canvas.saveState()
        canvas.setFillColor(HexColor("#111111"))
        canvas.setFont("Times-Bold", 14)
        canvas.drawCentredString(A4[0] / 2, A4[1] - 3.4 * cm, "Biomedical Signal Processing")
        canvas.setStrokeColor(HexColor("#111111"))
        canvas.setLineWidth(0.8)
        canvas.line(3.2 * cm, A4[1] - 3.75 * cm, A4[0] - 3.2 * cm, A4[1] - 3.75 * cm)
        canvas.setFont("Times-Bold", 27)
        canvas.drawCentredString(A4[0] / 2, A4[1] - 6.7 * cm, self.document_label)
        canvas.setFont("Times-Bold", 17)
        lines = self.cover_title.split(" | ")
        y = A4[1] - 8.7 * cm
        for line in lines:
            canvas.drawCentredString(A4[0] / 2, y, line)
            y -= 0.72 * cm
        canvas.setFont("Times-Roman", 11.5)
        fields = [
            ("Name", CONFIG["student_name"]),
            ("Student ID", CONFIG["student_id"]),
            ("Instructor", CONFIG["instructor"]),
            ("Date", CONFIG["date"]),
        ]
        y = A4[1] - 13.1 * cm
        for label, value in fields:
            canvas.setFont("Times-Bold", 10.5)
            canvas.drawRightString(A4[0] / 2 - 10, y, f"{label}:")
            canvas.setFont("Times-Roman", 10.5)
            canvas.drawString(A4[0] / 2 + 2, y, value)
            y -= 0.72 * cm
        canvas.restoreState()

    def draw_body(self, canvas, doc):
        canvas.saveState()
        canvas.setStrokeColor(HexColor("#D3DAE3"))
        canvas.setLineWidth(0.45)
        canvas.setFillColor(GRAY)
        canvas.setFont("Helvetica", 7.2)
        canvas.drawCentredString(
            A4[0] / 2,
            A4[1] - 1.25 * cm,
            f"{self.document_label}  |  {self.short_title}",
        )
        canvas.line(2.2 * cm, A4[1] - 1.43 * cm, A4[0] - 2.2 * cm, A4[1] - 1.43 * cm)
        canvas.setFont("Helvetica", 7.5)
        canvas.drawString(2.2 * cm, 1.05 * cm, f"{CONFIG['student_name']} ({CONFIG['student_id']})")
        canvas.drawRightString(A4[0] - 2.2 * cm, 1.05 * cm, f"Page {doc.page - 1}")
        canvas.restoreState()

    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph):
            name = getattr(flowable.style, "name", "")
            if name in ("H1", "H2"):
                level = 0 if name == "H1" else 1
                self.notify("TOCEntry", (level, flowable.getPlainText(), self.page - 1))


def build_document(
    filename: Path,
    cover_title: str,
    short_title: str,
    document_label: str,
    story: List[Any],
) -> None:
    filename.parent.mkdir(parents=True, exist_ok=True)
    doc = ReportDoc(
        str(filename),
        cover_title=cover_title,
        short_title=short_title,
        document_label=document_label,
    )
    doc.multiBuild(story)


def toc_story() -> List[Any]:
    toc = TableOfContents()
    toc.levelStyles = [
        ParagraphStyle(
            name="TOC0", fontName="Helvetica-Bold", fontSize=9.7, leading=14, spaceBefore=2
        ),
        ParagraphStyle(
            name="TOC1", fontName="Helvetica", fontSize=8.8, leading=12, leftIndent=14
        ),
    ]
    return [
        P("Contents", ParagraphStyle("TOCHeading", parent=H1, alignment=TA_LEFT, spaceBefore=0)),
        toc,
        PageBreak(),
    ]


def metrics_for(task: str, model_key: str) -> Dict[str, float]:
    return METRICS["experiments"][task]["models"][model_key]


def report_story() -> List[Any]:
    binary = METRICS["experiments"]["binary"]
    five = METRICS["experiments"]["five_class"]
    binary_best = binary["best_oof_metrics"]
    five_best = five["best_oof_metrics"]
    class_distribution = [
        METRICS["dataset"]["class_counts"][
            f"{label}:{LABEL_NAMES[label]}"
        ]
        for label in [1, 2, 3, 4, 5]
    ]

    story: List[Any] = [NextPageTemplate("body"), PageBreak()]
    story += [
        P("Abstract", ParagraphStyle("AbstractTitle", parent=H1, alignment=TA_CENTER, fontSize=16)),
        P(
            "This project evaluates a compact, interpretable feature-based pipeline for "
            "epileptic seizure recognition from single-channel EEG segments. The public "
            "Epileptic Seizure Recognition dataset contains 11,500 segments of 178 samples, "
            "equally divided across seizure, tumor-region, healthy-area, eyes-open, and "
            "eyes-closed states. Thirty-two time-domain, Hjorth, quarter-segment, and "
            "spectral features were extracted and standardized within each training fold. "
            "Gaussian Naive Bayes, linear discriminant analysis, a linear support vector "
            "machine, seven-neighbour k-NN, and multinomial softmax regression were compared with five-fold stratified "
            "cross-validation. In the primary binary task, k-NN achieved the highest mean "
            f"macro-F1 ({binary['models']['KNN7']['macro_f1_mean']:.3f}), with out-of-fold "
            f"accuracy {binary_best['accuracy']:.3f}, ROC-AUC {binary_best['roc_auc']:.3f}, "
            f"sensitivity {binary_best['sensitivity']:.3f}, and specificity "
            f"{binary_best['specificity']:.3f}. In the five-class task, k-NN and softmax "
            f"regression performed similarly (macro-F1 {five['models']['KNN7']['macro_f1_mean']:.3f} "
            f"versus {five['models']['SoftmaxRegression']['macro_f1_mean']:.3f}); seizure "
            "segments remained highly separable, whereas tumor and healthy states were most "
            "frequently confused. The results show that simple handcrafted EEG features can "
            "provide a strong, transparent baseline for seizure detection, while the absence "
            "of a verified subject identifier limits claims about unseen-patient generalization.",
            ABSTRACT,
        ),
        Spacer(1, 7),
        P(
            "<b>Index Terms—</b> EEG, epileptic seizure recognition, biomedical signal "
            "processing, Hjorth parameters, spectral features, cross-validation, reproducibility.",
            BODY_NO_INDENT,
        ),
        PageBreak(),
    ]
    story += toc_story()

    story += [
        P("1. Introduction", H1),
        P("Electroencephalography records the electrical activity of the brain with high temporal resolution and is widely used to investigate epilepsy. Visual review of long EEG recordings is time-consuming and depends on reviewer experience, which motivates automated methods that identify seizure-related patterns while remaining transparent enough to inspect. Deep networks can learn directly from waveforms, but their performance and interpretation are often difficult to reproduce on small tabular datasets. A feature-based pipeline offers a useful benchmark because every input variable, scaling step, model parameter, and evaluation decision can be stated explicitly."),
        P("This project addresses two related research questions. The primary question is whether a small set of amplitude, complexity, non-stationarity, and spectral features can distinguish seizure segments from non-seizure segments with high balanced performance. The secondary question is how the same pipeline behaves when the four non-seizure states are retained as separate classes. The second task is deliberately harder because tumor-region, healthy-area, eyes-open, and eyes-closed recordings share non-seizure morphology and are expected to overlap."),
        P("The contribution of the project is a fully reproducible workflow built from NumPy and pandas. It includes deterministic dataset acquisition, explicit feature definitions, fold-specific scaling, five classifiers, pooled out-of-fold predictions, confusion matrices, and code that regenerates both required PDF submissions. The evaluation emphasizes macro-F1 because each class should contribute equally, and it reports sensitivity and specificity so that false-negative and false-positive behavior can be interpreted separately."),
        P("2. Dataset and Exploratory Analysis", H1),
        P("2.1 Dataset Description", H2),
        P("The analysis uses the public Epileptic Seizure Recognition dataset distributed on Kaggle. Each row contains 178 consecutive EEG samples and one integer label from 1 to 5. At the commonly reported sampling rate of approximately 173.61 Hz, each segment represents approximately 1.025 seconds. Labels 1 through 5 correspond to seizure activity, tumor region, healthy brain area, eyes open, and eyes closed, respectively. The primary binary target maps label 1 to the positive class and labels 2-5 to the negative class. The CSV's 11,500 windows were produced by dividing 500 original recordings of approximately 23.6 s into 23 windows each, so 1.025 s is the window duration rather than the original recording duration."),
    ]
    story += make_table(
        ["Property", "Value"],
        [
            ["Segments", f"{METRICS['dataset']['n_segments']:,}"],
            ["Samples per segment", METRICS["dataset"]["n_samples_per_segment"]],
            ["Sampling frequency", "Approximately 173.61 Hz"],
            ["Window duration", f"{METRICS['dataset']['segment_duration_s']:.4f} s"],
            ["Classes", METRICS["dataset"]["n_classes"]],
            ["Segments per class", "2,300"],
            ["Missing values", METRICS["dataset"]["missing_values"]],
            ["Duplicate feature rows", METRICS["dataset"]["duplicate_feature_rows"]],
            ["CSV SHA-256", "5ac55c...c32a98b"],
        ],
        [5.0, 8.9],
        "Table 1. Dataset quality summary.",
    )
    story += [
        P("The data are complete and balanced: no feature value is missing, no feature row is duplicated, and every class contains 2,300 segments. All 11,500 segment identifiers are unique. The raw amplitude spans -1,885 to 2,047, with an overall mean of -7.72 and standard deviation of 164.59. The balanced design simplifies model comparison but differs from clinical screening, where seizure segments are much rarer than non-seizure segments."),
    ]
    story += figure(
        bar_chart_drawing(
            [f"{label}: {LABEL_NAMES[label].title()}" for label in [1, 2, 3, 4, 5]],
            class_distribution,
            "Class Distribution",
            "Segments",
            color=TEAL,
        ),
        "Figure 1. Equal distribution of the five target classes.",
    )
    story += [
        P("2.2 Signal Morphology and Class Differences", H2),
        P("Representative segments in Figure 2 show that the seizure class has visibly larger fluctuations and stronger sample-to-sample activity than the four non-seizure classes. The mean within-segment standard deviation is 302.62 for seizure segments and ranges from 38.42 to 60.46 for non-seizure segments. Mean line length follows the same pattern: 73.47 for seizure segments versus 8.56-19.92 for non-seizure classes. At the same time, seizure segments have lower Hjorth complexity (mean 1.90) than tumor and healthy segments (3.63 and 4.00), indicating that amplitude magnitude and normalized waveform complexity capture different aspects of the signal."),
    ]
    if DATA_CSV.exists():
        raw_signals, raw_labels, _, _ = load_dataset(DATA_CSV)
        story += figure(
            waveforms_drawing(raw_signals, raw_labels),
            "Figure 2. Representative normalized EEG segments from each class.",
        )
    story += make_table(
        ["Class", "Mean std", "Mean line length", "Mean Hjorth complexity", "Mean spectral entropy"],
        [
            ["Seizure", "302.62", "73.47", "1.90", "0.584"],
            ["Tumor region", "60.46", "9.22", "3.63", "0.530"],
            ["Healthy area", "47.65", "8.56", "4.00", "0.523"],
            ["Eyes open", "59.03", "19.92", "1.70", "0.647"],
            ["Eyes closed", "38.42", "12.24", "2.23", "0.680"],
        ],
        [2.9, 2.2, 2.6, 3.2, 3.2],
        "Table 2. Descriptive feature means by class.",
    )

    story += [
        P("3. Methods", H1),
        P("3.1 Processing Pipeline", H2),
        P("The processing pipeline is deterministic and fully contained in the repository. It first downloads the public archive when the CSV is absent, checks the expected 180-column tabular layout, separates segment identifiers, 178 signal samples, and labels, and confirms that all values are finite. It then extracts 32 features per segment, creates fixed stratified folds, fits a separate standardizer on each training fold, trains five classifiers, and writes out-of-fold predictions, metrics, and figures. No preprocessing statistic is estimated from validation or test observations. The supplied CSV already contains fixed-length windows; the original continuous recordings are unavailable, so band-pass filtering and artifact rejection cannot be applied independently."),
    ]
    story += figure(pipeline_drawing(), "Figure 3. Reproducible analysis pipeline.")
    story += [
        P("3.2 Feature Extraction", H2),
        P("The feature set was designed to cover four complementary signal properties while remaining small enough for direct inspection. Amplitude and distribution features summarize level and spread. Temporal complexity features describe oscillation and waveform change per sample. Quarter-segment means and standard deviations capture coarse non-stationarity within the 1.025-second window. Spectral features use the real FFT computed on the full 178-sample window without discarding any samples, with power evaluated over 0.5-45 Hz and normalized by the same in-band total for every segment. Wavelet energy features were not included in the current set and are listed as future work."),
    ]
    story += make_table(
        ["Feature family", "Variables", "Count"],
        [
            ["Amplitude and distribution", "mean, standard deviation, min, max, median, IQR, range, RMS, skewness, kurtosis", "10"],
            ["Temporal complexity", "zero-crossing rate, line length, Hjorth activity, mobility, complexity", "5"],
            ["Non-stationarity", "mean and standard deviation in each of four equal time quarters", "8"],
            ["Relative spectral power", "delta 0.5-4 Hz, theta 4-8 Hz, alpha 8-13 Hz, beta 13-30 Hz, gamma 30-45 Hz", "5"],
            ["Spectral shape", "centroid, bandwidth, normalized entropy, 95% spectral edge", "4"],
        ],
        [3.6, 8.1, 1.4],
        "Table 3. Definition of the 32 engineered features.",
    )
    story += [
        P("3.3 Classifiers", H2),
        P("Gaussian Naive Bayes provides a low-complexity probabilistic baseline. LDA estimates a shared regularized covariance matrix and class-specific means. A one-vs-rest linear support vector machine is trained with squared hinge loss, L2 regularization, and Adam updates. Seven-neighbour k-NN predicts from local distance structure in the standardized 32-dimensional space. Multinomial softmax regression learns a linear score for each class with an intercept, L2 penalty of 0.001, learning rate of 0.03, and 550 Adam updates on each training fold. The same models and hyperparameters are used for both the binary and five-class tasks."),
        P("3.4 Validation and Metrics", H2),
        P("A deterministic stratified five-fold split is generated from random seed 2026. Within every fold, the 80% training partition is used both to estimate feature means and standard deviations and to fit model parameters; the remaining 20% is transformed with the training statistics and used only for evaluation. Model selection is defined before examining results as the highest mean macro-F1 across the five folds. Pooled out-of-fold predictions are used for the final confusion matrices and per-class metrics."),
        P("Accuracy reports the overall fraction correct. Macro-F1 averages the F1 score of each class with equal weight. Weighted F1 weights each class by support. Balanced accuracy averages class recalls. For the binary task, sensitivity is seizure recall and specificity is non-seizure recall. ROC-AUC is computed from class probabilities; the five-class value is the unweighted mean of one-vs-rest areas."),

        P("4. Results", H1),
        P("4.1 Five-Fold Model Comparison", H2),
        P("Tables 4 and 5 summarize the five-fold mean and sample standard deviation of accuracy, macro-F1, and ROC-AUC. In the binary task, Gaussian Naive Bayes and LDA reached macro-F1 values of 0.942 and 0.947, respectively. The linear SVM and k-NN reached 0.9692 and 0.9694, followed by softmax regression at 0.9666. The three strongest models were therefore very similar, and k-NN achieved the highest mean macro-F1 by a narrow margin. Specifically, k-NN and Linear SVM differ by only 0.0002 in mean macro-F1, so this is a near tie; selecting k-NN is a rule-based decision rather than evidence of significant superiority."),
    ]
    keys = ["GaussianNB", "LDA", "LinearSVM", "KNN7", "SoftmaxRegression"]
    names = ["Gaussian NB", "LDA", "Linear SVM", "k-NN (k = 7)", "Softmax regression"]
    rows = []
    for name, key in zip(names, keys):
        item = metrics_for("binary", key)
        rows.append(
            [
                name,
                f"{item['accuracy_mean']:.4f} ± {item['accuracy_sd']:.4f}",
                f"{item['macro_f1_mean']:.4f} ± {item['macro_f1_sd']:.4f}",
                f"{item['roc_auc_mean']:.4f} ± {item['roc_auc_sd']:.4f}",
            ]
        )
    story += make_table(
        ["Model", "Accuracy", "Macro-F1", "ROC-AUC"],
        rows,
        [4.0, 3.5, 3.5, 3.2],
        "Table 4. Binary task: five-fold mean ± SD.",
    )
    story += [
        P("The five-class task is more difficult. Gaussian Naive Bayes reached a macro-F1 of 0.636, the one-vs-rest linear SVM reached 0.680, and LDA reached 0.699. k-NN and softmax regression were effectively tied, with macro-F1 values of 0.735 and 0.733; the difference is smaller than the fold-to-fold variability. k-NN is selected by the pre-specified macro-F1 rule, while softmax regression has the highest five-class ROC-AUC (0.941)."),
    ]
    rows = []
    for name, key in zip(names, keys):
        item = metrics_for("five_class", key)
        rows.append(
            [
                name,
                f"{item['accuracy_mean']:.4f} ± {item['accuracy_sd']:.4f}",
                f"{item['macro_f1_mean']:.4f} ± {item['macro_f1_sd']:.4f}",
                f"{item['roc_auc_mean']:.4f} ± {item['roc_auc_sd']:.4f}",
            ]
        )
    story += make_table(
        ["Model", "Accuracy", "Macro-F1", "ROC-AUC"],
        rows,
        [4.0, 3.5, 3.5, 3.2],
        "Table 5. Five-class task: five-fold mean ± SD.",
    )
    story += figure(model_comparison_drawing(), "Figure 4. Mean macro-F1 across folds for both tasks.")
    story += [
        P("4.2 Binary Classification Performance", H2),
        P(f"The pooled out-of-fold binary confusion matrix for k-NN contains 9,143 true-negative, 57 false-positive, 164 false-negative, and 2,136 true-positive predictions. Accuracy is {binary_best['accuracy']:.4f}, macro-F1 is {binary_best['macro_f1']:.4f}, balanced accuracy is {binary_best['balanced_accuracy']:.4f}, and ROC-AUC is {binary_best['roc_auc']:.4f}. Specificity is {binary_best['specificity']:.4f}, while sensitivity is {binary_best['sensitivity']:.4f}. The asymmetry shows that the model rarely flags a non-seizure segment as seizure, but misses 164 of 2,300 seizure segments."),
    ]
    story += figure(
        confusion_drawing(
            binary_best["confusion_matrix"], ["Non-seizure", "Seizure"], "Binary Out-of-Fold Confusion Matrix"
        ),
        "Figure 5. Pooled out-of-fold confusion matrix for the binary task.",
    )
    story += [
        P("4.3 Five-Class Performance and Error Structure", H2),
        P(f"The five-class k-NN model achieved accuracy {five_best['accuracy']:.4f}, macro-F1 0.735, and ROC-AUC {five_best['roc_auc']:.4f}. Seizure remained the strongest class with F1 0.958. Performance decreased for tumor region (F1 0.573) and healthy area (F1 0.603). Eyes-open and eyes-closed classes achieved F1 values of 0.798 and 0.742, respectively. The confusion matrix in Figure 6 shows that most errors are concentrated among the non-seizure states rather than between seizure and non-seizure categories."),
    ]
    story += figure(
        confusion_drawing(
            five_best["confusion_matrix"],
            ["Seizure", "Tumor", "Healthy", "Eyes open", "Eyes closed"],
            "Five-Class Out-of-Fold Confusion Matrix",
        ),
        "Figure 6. Pooled out-of-fold confusion matrix for the five-class task.",
    )
    per_class_rows = []
    for row in PER_CLASS:
        if row["task"] == "five_class":
            per_class_rows.append(
                [
                    row["class_name"],
                    f"{float(row['precision']):.4f}",
                    f"{float(row['recall']):.4f}",
                    f"{float(row['f1']):.4f}",
                    row["support"],
                ]
            )
    story += make_table(
        ["Class", "Precision", "Recall", "F1", "Support"],
        per_class_rows,
        [3.5, 2.6, 2.6, 2.6, 2.0],
        "Table 6. Five-class per-class out-of-fold metrics for k-NN.",
    )
    story += [
        P("4.4 Feature Associations", H2),
        P("Softmax coefficients are not causal effects because standardized features are correlated, but their magnitudes provide a concise description of which variables drive the linear decision boundaries. The largest five-class mean absolute coefficients correspond to Hjorth complexity, line length, spectral entropy, quarter-four standard deviation, and Hjorth activity. The binary signed weights are largest in magnitude for Hjorth activity, line length, and Hjorth complexity, matching the descriptive class differences in Table 2. Full numerical weights are written to results/feature_importance.csv."),
    ]
    story += figure(
        feature_importance_drawing(),
        "Figure 7. Largest mean absolute softmax coefficients in the five-class task.",
    )

    story += [
        P("5. Discussion", H1),
        P("The primary binary question is answered positively within the provided dataset: a 32-feature model reaches a macro-F1 of 0.969 and ROC-AUC of 0.993 under five-fold cross-validation. The result agrees with the broad finding in EEG literature that seizure activity produces large changes in amplitude, waveform activity, and spectral organization, and that simple features can be highly informative on curated segment-level benchmarks (Tzallas et al., 2009; Acharya et al., 2013). The feature summaries make the mechanism visible: seizure segments combine high amplitude and line length with lower normalized Hjorth complexity."),
        P("The five-class result provides a more realistic view of discrimination difficulty. Seizure segments remain easy to recognize, but tumor-region, healthy-area, eyes-open, and eyes-closed states overlap substantially. The largest confusion is between tumor and healthy states, which is plausible because both are non-seizure recordings without the strong amplitude pattern of seizure activity. Eyes-open and eyes-closed segments are better separated, reflecting differences in alpha-band power and waveform regularity, yet they still exchange 500 and 268 predictions in the two directions."),
        P("Model complexity does not translate directly into better performance here. Gaussian Naive Bayes is limited by its conditional-independence assumption and reaches the lowest macro-F1 in both tasks. LDA improves by estimating a shared covariance matrix. The linear SVM is strong in the binary task (macro-F1 0.969) but drops to 0.680 in the five-class task, where a separate one-vs-rest margin struggles to resolve overlapping non-seizure states. k-NN performs best by exploiting local similarity in standardized feature space, while softmax regression is within 0.002 macro-F1 in the five-class task and has the highest five-class ROC-AUC. Because the training set is modest and no GPU is needed, the near tie supports reporting several compact baselines rather than assuming that a more complex classifier is automatically superior."),
        P("5.1 Limitations and Clinical Interpretation", H2),
        P("The most important methodological limitation is the absence of a verified subject identifier in the Kaggle CSV. Segments from the same recording may therefore appear in both training and test folds, which can inflate performance relative to deployment on new patients. The data are also balanced and pre-segmented. Clinical seizure monitoring involves continuous signals, class imbalance, electrode artifacts, medication effects, age variation, and patient-specific seizure morphology. The pipeline also uses handcrafted features rather than learned temporal filters, and the softmax weights describe associations rather than causal mechanisms. Because the current evaluation uses a segment-level stratified split rather than a subject-independent split, it cannot support claims about generalization to unseen patients and does not constitute clinical validation."),
        P("5.2 Reproducibility and Ethics", H2),
        P("All feature equations, fold assignments, random seeds, model hyperparameters, and evaluation metrics are specified in the repository. The pipeline uses no hidden state, excludes the raw dataset from version control, and records its download URL and CSV hash. The data are public and de-identified; nevertheless, EEG can reveal sensitive health information, so any derived predictions should be handled with appropriate privacy and governance controls."),
        P("6. Reproducibility and Code Availability", H1),
        P("The complete source code, documentation, feature definitions, and result-generation scripts are available at the public GitHub repository listed in this section. The analysis entry point is run_pipeline.py. The repository also contains unit tests for feature shape, scaling, softmax normalization, metric calculation, and dataset presence. The two required PDF deliverables are generated by build_reports.py after the pipeline has produced results/metrics.json."),
        P(f"Repository URL: {CONFIG['github_url']}"),
        P("After cloning the repository, a reader can install the dependencies from requirements.txt, run python run_pipeline.py, and inspect the newly generated metrics.json, cross-validation table, predictions, SVGs, and PDFs. If the dataset CSV is already present, --no-download suppresses the network request."),
        P("7. Conclusion", H1),
        P("This project demonstrates that a small, interpretable EEG feature set can support accurate seizure versus non-seizure classification and moderately strong five-state classification on the public Epileptic Seizure Recognition benchmark. The binary model achieved 0.969 macro-F1 and 0.993 ROC-AUC, while the five-class model achieved 0.735 macro-F1 and 0.929 ROC-AUC. The contrast between tasks shows that seizure recognition is substantially easier than separating the underlying non-seizure conditions. Future work should obtain subject identifiers, evaluate subject-independent folds, add temporal and artifact features, and compare the handcrafted baseline with convolutional or recurrent models under the same reproducible protocol."),
        PageBreak(),
        P("References", H1),
    ]
    references = [
        "[1] R. G. Andrzejak, K. Lehnertz, F. Mormann, C. Rieke, P. David, and C. E. Elger, “Indications of nonlinear deterministic and finite-dimensional structures in time series of brain electrical activity,” Physical Review E, vol. 64, 061907, 2001.",
        "[2] A. T. Tzallas, M. G. Tsipouras, and D. I. Fotiadis, “Epileptic seizure detection in EEGs using time-frequency analysis,” IEEE Transactions on Information Technology in Biomedicine, vol. 13, no. 5, pp. 703-710, 2009.",
        "[3] U. R. Acharya, S. Vinitha Sree, G. Swapna, R. J. Martis, and J. S. Suri, “Automated EEG analysis of epilepsy: A review,” Knowledge-Based Systems, vol. 45, pp. 147-165, 2013.",
        "[4] B. Hjorth, “EEG analysis based on time domain properties,” Electroencephalography and Clinical Neurophysiology, vol. 29, no. 3, pp. 306-310, 1970.",
        "[5] Harun Shimanto, “Epileptic Seizure Recognition,” Kaggle dataset, https://www.kaggle.com/datasets/harunshimanto/epileptic-seizure-recognition.",
    ]
    story += [P(reference, REFERENCE) for reference in references]
    return story


def code_document_story() -> List[Any]:
    story: List[Any] = [NextPageTemplate("body"), PageBreak()]
    story += [
        P("Code Documentation and README", ParagraphStyle("DocTitle", parent=H1, alignment=TA_CENTER, fontSize=16)),
        P("This document explains how to install, run, verify, and regenerate the complete Biomedical Signal Processing course project. It is the PDF version of the repository README and is submitted together with the course design report. The project uses Python 3.12 with NumPy and pandas for analysis and ReportLab for PDF generation; it does not require scikit-learn, SciPy, Matplotlib, a GPU, or proprietary software.", BODY),
        PageBreak(),
    ]
    story += toc_story()
    story += [
        P("1. Project at a Glance", H1),
        P("The repository implements an interpretable EEG seizure recognition pipeline for the public Epileptic Seizure Recognition dataset. It evaluates a binary task, seizure versus non-seizure, and a five-class task containing seizure, tumor region, healthy area, eyes open, and eyes closed. The entry point is run_pipeline.py. Running it from the repository root downloads the dataset if necessary, extracts 32 features from each 178-sample EEG segment, executes five-fold stratified cross-validation for five classifiers, and writes all metrics and figures."),
        P("The two required submission PDFs are generated by build_reports.py after the pipeline finishes. The report PDF contains the methodology, results, discussion, and conclusion. This document contains installation and execution instructions, expected outputs, repository structure, verification commands, and troubleshooting guidance."),
        P(f"Repository URL: {CONFIG['github_url']}"),
        P("1.1 Assignment Compliance Checklist", H2),
    ]
    story += make_table(
        ["Requirement", "Implementation in this repository"],
        [
            ["One approved public dataset", "Epileptic Seizure Recognition EEG dataset (recommended dataset 3); download and validation in src/data.py"],
            ["Complete pipeline", "Acquisition, EDA, train-only standardization, 32-feature extraction, five classifiers, metrics, and figures"],
            ["Clear research question", "Binary seizure detection and five-state classification questions in README.md and the course report"],
            ["SVM or Random Forest baseline", "One-vs-rest Linear SVM with squared hinge loss is included in src/models.py"],
            ["Reproducible code and README", "Fixed seed 2026, pinned dependencies, unit tests, README, generated results, and one-command pipeline"],
            ["Work individually", "Single author: Runze Lin, student ID 2315103016"],
            ["Two all-English PDFs", "Course report and this code documentation, generated by build_reports.py"],
            ["GitHub link in report", "config.json injects github_url into the report reproducibility section"],
            ["No Word, Markdown, or HTML submission", "Only the two PDF files are submission artifacts; Markdown remains repository documentation"],
            ["Cover page", "Both PDFs include a first-page cover generated from config.json"],
        ],
        [4.2, 9.5],
        "Table D0. Evidence map for the course project requirements.",
    )
    story += [
        P("2. Repository Structure", H1),
    ]
    story.append(
        P(
            "bmsp-epileptic-seizure/\n"
            "├── run_pipeline.py\n"
            "├── build_reports.py\n"
            "├── config.json\n"
            "├── requirements.txt\n"
            "├── src/data.py\n"
            "├── src/features.py\n"
            "├── src/models.py\n"
            "├── src/visualize.py\n"
            "├── tests/test_pipeline.py\n"
            "├── results/\n"
            "├── figures/\n"
            "└── docs/",
            CODE,
        )
    )
    story += [
        P("run_pipeline.py is the reproducible analysis entry point. src/data.py manages download, CSV parsing, quality checks, and exploratory summaries. src/features.py implements the 32-feature extractor. src/models.py contains fold construction, scaling, five classifiers, and metric functions implemented with NumPy. src/visualize.py emits SVG charts without Matplotlib. build_reports.py reads results/metrics.json and creates the two PDF documents in docs/."),
        P("3. Environment and Installation", H1),
        P("Python 3.10 or newer is recommended; the submitted results were produced with Python 3.12, NumPy 2.x, and pandas 2.x. Create an isolated environment, activate it, and install the dependencies:"),
    ]
    story.append(
        P(
            "python -m venv .venv\n"
            "# Windows PowerShell\n"
            ".venv\\Scripts\\Activate.ps1\n"
            "# macOS or Linux\n"
            "source .venv/bin/activate\n\n"
            "pip install -r requirements.txt",
            CODE,
        )
    )
    story += [
        P("requirements.txt pins the minimum versions of numpy, pandas, and reportlab. ReportLab is needed only for regenerating PDF documents; the numerical pipeline itself depends only on NumPy and pandas."),
        P("4. Data Acquisition", H1),
        P("The pipeline uses the public Kaggle endpoint below:"),
    ]
    story.append(
        P(
            "https://www.kaggle.com/api/v1/datasets/download/"
            "harunshimanto/epileptic-seizure-recognition",
            CODE,
        )
    )
    story += [
        P("The archive is stored in data/ and extracted to data/Epileptic Seizure Recognition.csv. The expected CSV has 180 columns: one segment identifier, 178 EEG samples, and one label. The pipeline verifies the column count, converts the 178 sample columns to a floating-point matrix, and rejects the run if any non-finite values are present."),
    ]
    story += make_table(
        ["Check", "Expected result"],
        [
            ["Rows", "11,500"],
            ["Feature columns", "178"],
            ["Classes", "5, with 2,300 segments each"],
            ["Missing values", "0"],
            ["Duplicate feature rows", "0"],
            ["CSV SHA-256", "5ac55c71de5df20d2f47c39300c5b61df18ac5d1c40315e586310b794c32a98b"],
        ],
        [4.0, 9.7],
        "Table D1. Dataset integrity checks performed by the code.",
    )
    story += [
        P("The raw CSV and ZIP archive are excluded from Git by .gitignore. If the download endpoint is unavailable, download the dataset manually from the Kaggle page, place the CSV in data/, and run with --no-download."),
        P("5. Running the Pipeline", H1),
        P("From the repository root, run:"),
    ]
    story.append(P("python run_pipeline.py", CODE))
    story += [
        P("The default directories are data/, results/, and figures/. After the first download, the following command reproduces all reported results without network access:"),
        P("python run_pipeline.py --no-download", CODE),
        P("Optional directory arguments can be supplied when another output location is preferred:"),
        P(
            "python run_pipeline.py ^\n"
            "  --data-dir data ^\n"
            "  --results-dir results ^\n"
            "  --figures-dir figures",
            CODE,
        ),
        P("The full run takes approximately 12 seconds on the course machine (allow 10-15 seconds depending on CPU). For every fold and model, the console prints accuracy and macro-F1. A successful run ends with a message reporting the resolved results and figures directories and elapsed runtime."),
        P("6. Pipeline Components", H1),
        P("6.1 Data and Quality Control", H2),
        P("ensure_dataset() returns the CSV path and downloads the archive only when the CSV is absent. load_dataset() verifies the 180-column structure and returns the segment identifiers, raw feature matrix, and label vector. eda_summary() records row count, feature count, sampling frequency, class counts, missing values, duplicates, dynamic range, and SHA-256. write_eda_files() writes eda_summary.json and raw_sample_discriminability.csv."),
        P("6.2 Feature Extraction", H2),
        P("extract_features() operates on all rows at once using vectorized NumPy. It calculates ten amplitude features, five temporal-complexity features, eight quarter-segment features, five relative band powers, and four spectral-shape features. The FFT uses sampling frequency 173.61 Hz and evaluates 0.5-45 Hz. The feature dimension is checked against feature_names() before training."),
        P("6.3 Models and Evaluation", H2),
        P("make_stratified_folds() creates five deterministic folds with seed 2026. For each fold, StandardScaler fit and transform calls touch only the training partition. GaussianNB, LDA, LinearSVM, KNN7, and SoftmaxRegression are trained on the same scaled arrays. compute_metrics() returns confusion matrix, accuracy, macro-F1, weighted F1, balanced accuracy, ROC-AUC, per-class precision/recall/F1, and binary sensitivity/specificity. The best model is chosen solely from mean macro-F1 across folds."),
        P("6.4 Figures and Reports", H2),
        P("src/visualize.py writes class distribution, example waveform, model comparison, and confusion matrix SVGs using only string construction and NumPy calculations. build_reports.py reads config.json, metrics.json, cv_results.csv, per_class_metrics.csv, and feature_importance.csv. It renders vector figures with ReportLab and writes both final PDFs."),
        P("7. Output Files", H1),
    ]
    story += make_table(
        ["Path", "Contents"],
        [
            ["results/eda_summary.json", "Dataset quality summary and hash"],
            ["results/feature_summary.csv", "Mean, SD, minimum, maximum for 32 features"],
            ["results/cv_results.csv", "Fold-level metrics for every task and model"],
            ["results/metrics.json", "Complete experiment summary and aggregate metrics"],
            ["results/per_class_metrics.csv", "Precision, recall, F1, support by class"],
            ["results/classification_report.txt", "Readable out-of-fold report"],
            ["results/predictions_binary.csv", "Out-of-fold predictions and probabilities"],
            ["results/predictions_five_class.csv", "Out-of-fold predictions and probabilities"],
            ["results/feature_importance.csv", "Mean softmax coefficients"],
            ["figures/*.svg", "Class, waveform, comparison, and confusion figures"],
            ["docs/BMSP_Course_Design_Report.pdf", "Required course design report"],
            ["docs/BMSP_Code_Documentation_README.pdf", "This code documentation"],
        ],
        [6.2, 7.5],
        "Table D2. Generated project outputs.",
    )
    story += [
        P("8. Expected Results", H1),
        P("The following out-of-fold k-NN values verify that the pipeline is operating as reported. Small numerical differences are possible across BLAS or NumPy versions but should remain within rounding error."),
    ]
    story += make_table(
        ["Metric", "Binary", "Five-class"],
        [
            ["Accuracy", f"{METRICS['experiments']['binary']['best_oof_metrics']['accuracy']:.4f}", f"{METRICS['experiments']['five_class']['best_oof_metrics']['accuracy']:.4f}"],
            ["Macro-F1", f"{METRICS['experiments']['binary']['best_oof_metrics']['macro_f1']:.4f}", f"{METRICS['experiments']['five_class']['best_oof_metrics']['macro_f1']:.4f}"],
            ["ROC-AUC", f"{METRICS['experiments']['binary']['best_oof_metrics']['roc_auc']:.4f}", f"{METRICS['experiments']['five_class']['best_oof_metrics']['roc_auc']:.4f}"],
            ["Balanced accuracy", f"{METRICS['experiments']['binary']['best_oof_metrics']['balanced_accuracy']:.4f}", f"{METRICS['experiments']['five_class']['best_oof_metrics']['balanced_accuracy']:.4f}"],
            ["Sensitivity", f"{METRICS['experiments']['binary']['best_oof_metrics']['sensitivity']:.4f}", "Not applicable"],
            ["Specificity", f"{METRICS['experiments']['binary']['best_oof_metrics']['specificity']:.4f}", "Not applicable"],
        ],
        [4.6, 4.5, 4.5],
        "Table D3. Reference out-of-fold performance for k-NN (k = 7).",
    )
    story += [
        P("9. Verification and Tests", H1),
        P("Run the deterministic smoke tests with:"),
        P("python -m unittest discover -s tests -v", CODE),
        P("The seven tests check extracted feature shape and finiteness, train-only standardization, softmax probability normalization, perfect classification metrics, AUC ranking, Linear SVM cluster separation, and local dataset availability when the CSV is present. The tests do not retrain the full cross-validation pipeline."),
        P("10. Regenerating the Two PDF Deliverables", H1),
        P("Edit config.json so that github_url points to the final public repository. Then execute:"),
        P("python build_reports.py", CODE),
        P("The script re-reads metrics.json and writes BMSP_Course_Design_Report.pdf and BMSP_Code_Documentation_README.pdf in docs/. It also copies the two files to the parent outputs directory in the course workspace. Each PDF includes a first-page cover generated from config.json, and github_url is included in the report's reproducibility section."),
        P("11. Troubleshooting", H1),
        P("If the archive download returns an HTTP error, confirm network access or download the dataset manually from the Kaggle page. If the CSV has a different name, place it at data/Epileptic Seizure Recognition.csv. If a run is interrupted, keep the existing results or choose fresh --results-dir and --figures-dir paths. If PDF generation fails after installation, verify that reportlab is installed and run python -c \"import reportlab; print(reportlab.Version)\". The report builder does not require LaTeX, Word, or external image files."),
        P("12. Data Ethics, License, and Citation", H1),
        P("The dataset is public and de-identified, but EEG remains sensitive health data. The project is a course benchmark and is not suitable for clinical decision-making. Code is released under the MIT License. The dataset remains subject to the original provider's terms and should be cited together with the underlying EEG literature. Full references appear in README.md and in the course design report."),
        PageBreak(),
        P("Repository Checklist", H1),
    ]
    checks = [
        "The public GitHub repository contains code, README.md, requirement files, tests, figures, results, and two PDFs.",
        "config.json contains the final public repository URL before running build_reports.py.",
        "The raw dataset is excluded by .gitignore and is downloadable by run_pipeline.py.",
        "python run_pipeline.py --no-download reproduces metrics.json in about 10-15 seconds.",
        "python -m unittest discover -s tests -v passes.",
        "Both required PDF submissions are in docs/ and are uploaded from a desktop browser.",
    ]
    for index, item in enumerate(checks, 1):
        story.append(P(f"{index}. {item}", BODY_NO_INDENT))
    return story


def validate_pdf(path: Path) -> int | None:
    with path.open("rb") as handle:
        if handle.read(5) != b"%PDF-":
            raise RuntimeError(f"Invalid PDF header: {path}")
    try:
        from pypdf import PdfReader

        return len(PdfReader(str(path)).pages)
    except Exception:
        return None


def writable_target(preferred: Path) -> Path:
    candidates = [
        preferred,
        preferred.with_name(f"{preferred.stem}_Revised{preferred.suffix}"),
        preferred.with_name(f"{preferred.stem}_Final{preferred.suffix}"),
        preferred.with_name(f"{preferred.stem}_Final2{preferred.suffix}"),
    ]
    for candidate in candidates:
        try:
            with candidate.open("ab"):
                pass
            return candidate
        except PermissionError:
            continue
    raise PermissionError("All report output candidates are currently open.")


def main() -> None:
    report_target = writable_target(REPORT_PATH)
    readme_target = writable_target(README_PDF_PATH)
    build_document(
        report_target,
        cover_title=(
            "Interpretable Feature-Based EEG Classification | "
            "for Epileptic Seizure Detection"
        ),
        short_title="EEG Seizure Detection",
        document_label="Course Design Report",
        story=report_story(),
    )
    build_document(
        readme_target,
        cover_title=(
            "Reproducible EEG Seizure Recognition Project | "
            "Code Documentation and Execution Guide"
        ),
        short_title="Reproducible EEG Seizure Project",
        document_label="Code Documentation / README",
        story=code_document_story(),
    )
    for path in [report_target, readme_target]:
        pages = validate_pdf(path)
        print(f"Generated {path} ({path.stat().st_size / 1024:.1f} KB, {pages} pages)")
        destination = ROOT.parent / path.name
        try:
            shutil.copy2(path, destination)
        except PermissionError:
            destination = ROOT.parent / f"{path.stem}_Updated{path.suffix}"
            shutil.copy2(path, destination)
            print(f"Original file is open; wrote updated copy to {destination}")
    print("Both PDF deliverables passed file-header validation.")


if __name__ == "__main__":
    main()
