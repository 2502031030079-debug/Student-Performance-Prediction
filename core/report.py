"""Per-student PDF progress report (ReportLab)."""
from __future__ import annotations

import io
from datetime import datetime

import pandas as pd
from reportlab.graphics.shapes import Drawing, Line, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from . import APP_NAME
from .config import FEATURE_SPEC, FEATURES, LABELS, PASS_MARK

INDIGO = colors.HexColor("#4F46E5")
GREEN = colors.HexColor("#10B981")
RED = colors.HexColor("#EF4444")
AMBER = colors.HexColor("#F59E0B")
GREY = colors.HexColor("#6B7280")
RISK_COLOR = {"Low": GREEN, "Medium": AMBER, "High": RED}


def pct(p: float) -> str:
    return "<1%" if p < 0.01 else ">99%" if p > 0.99 else f"{p:.0%}"


def _fmt(name: str, value) -> str:
    spec = FEATURE_SPEC[name]
    if hasattr(spec, "unit"):
        return f"{float(value):g}{spec.unit if spec.unit in ('%', 'h', '/10') else (' ' + spec.unit if spec.unit else '')}"
    return str(value)


def _contribution_chart(contrib: pd.Series, width: float = 16 * cm) -> Drawing:
    top = contrib.head(8)
    row_h, label_w = 18, 150
    height = row_h * len(top) + 20
    d = Drawing(width, height)
    max_abs = max(float(top.abs().max()), 0.5)
    plot_w = width - label_w - 90
    zero_x = label_w + 45 + plot_w / 2
    d.add(Line(zero_x, 0, zero_x, height - 10, strokeColor=GREY, strokeWidth=0.5))
    for i, (name, v) in enumerate(top.items()):
        y = height - 20 - i * row_h
        bar_w = (abs(v) / max_abs) * (plot_w / 2)
        x = zero_x if v >= 0 else zero_x - bar_w
        d.add(Rect(x, y, bar_w, row_h - 6, fillColor=GREEN if v >= 0 else RED, strokeColor=None))
        d.add(String(label_w - 6, y + 3, LABELS[name], fontSize=8, textAnchor="end", fillColor=colors.black))
        tx = zero_x + bar_w + 4 if v >= 0 else zero_x - bar_w - 4
        d.add(String(tx, y + 3, f"{v:+.1f}", fontSize=8, textAnchor="start" if v >= 0 else "end", fillColor=GREY))
    return d


def student_report(name: str, code: str, features: dict, result: dict, contrib: pd.Series,
                   plan: pd.DataFrame, improved: dict, model_meta: dict) -> bytes:
    """Build a one-to-two page PDF report and return it as bytes."""
    buf = io.BytesIO()
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], textColor=INDIGO, fontSize=20, alignment=0, spaceAfter=2)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=INDIGO, fontSize=12.5, spaceBefore=10)
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.5, leading=13)
    small = ParagraphStyle("s", parent=body, fontSize=8, textColor=GREY)
    W = A4[0] - 4 * cm

    story = [Paragraph(f"{APP_NAME} · Student Performance Report", h1),
             Paragraph(f"Generated {datetime.now():%d %b %Y, %H:%M} · model v{model_meta.get('version', '-')} "
                       f"({model_meta.get('best_regressor')}, {model_meta.get('best_classifier')})", small),
             Spacer(1, 10)]

    risk = result["risk_level"]
    summary = Table([
        ["Student", "Student ID", "Predicted score", "Grade", "Result", "Pass probability", "Risk"],
        [name, code, f"{result['predicted_score']:.1f} / 100", result["predicted_grade"], result["predicted_result"],
         pct(result['pass_probability']), risk],
    ], colWidths=[3.2 * cm, 2.2 * cm, 2.6 * cm, 1.4 * cm, 1.6 * cm, 2.6 * cm, W - 13.6 * cm])
    summary.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), INDIGO), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"), ("FONTSIZE", (0, 1), (-1, 1), 10),
        ("TEXTCOLOR", (4, 1), (4, 1), GREEN if result["predicted_result"] == "Pass" else RED),
        ("TEXTCOLOR", (6, 1), (6, 1), RISK_COLOR[risk]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D1D5DB")),
        ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story += [summary, Spacer(1, 6),
              Paragraph(f"Pass mark is {PASS_MARK}. Risk: Low = pass probability 75% or more, Medium = 40-75%, "
                        "High = below 40%.", small)]

    story.append(Paragraph("Student profile", h2))
    rows = [["Factor", "Value", "Factor", "Value"]]
    pairs = [(LABELS[f], _fmt(f, features[f])) for f in FEATURES]
    for i in range(0, len(pairs), 2):
        a = pairs[i]
        b = pairs[i + 1] if i + 1 < len(pairs) else ("", "")
        rows.append([a[0], a[1], b[0], b[1]])
    prof = Table(rows, colWidths=[4.5 * cm, 3.5 * cm, 4.5 * cm, W - 12.5 * cm])
    prof.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EEF2FF")), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5), ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#E5E7EB")),
    ]))
    story.append(prof)

    story.append(Paragraph("Why this prediction?", h2))
    story.append(Paragraph("Marks each factor adds (green) or removes (red) compared with an average student.", small))
    story += [Spacer(1, 4), _contribution_chart(contrib, W)]

    story.append(Paragraph("Recommended action plan", h2))
    if plan.empty:
        story.append(Paragraph("No major changes needed: this student's habits are already strong.", body))
    else:
        rows = [["#", "Action", "Expected score gain", "Pass probability gain"]]
        for i, r in plan.iterrows():
            rows.append([str(i + 1), r["action"], f"+{r['score_gain']:.1f} marks", f"{r['probability_gain']:+.0%}"])
        t = Table(rows, colWidths=[0.8 * cm, 8 * cm, 3.6 * cm, W - 12.4 * cm])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), INDIGO), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 8.5),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F5F3FF")]),
            ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#E5E7EB")),
        ]))
        story += [t, Spacer(1, 6),
                  Paragraph(f"<b>If all actions are followed:</b> predicted score {improved['predicted_score']:.1f} "
                            f"(grade {improved['predicted_grade']}), pass probability {pct(improved['pass_probability'])}, "
                            f"risk {improved['risk_level']}.", body)]

    story += [Spacer(1, 14), Paragraph(
        "This report is produced by a machine-learning model trained on a synthetic dataset for educational "
        "purposes. Predictions are estimates that support, not replace, a teacher's professional judgement.", small)]

    SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.6 * cm,
                      bottomMargin=1.6 * cm, title=f"Report {code}").build(story)
    return buf.getvalue()
