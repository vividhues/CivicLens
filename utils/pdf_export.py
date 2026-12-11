"""PDF report generation"""

from __future__ import annotations

import io
from typing import Any
from xml.sax.saxutils import escape as _xml_escape

REPORTLAB_AVAILABLE = False
try:  # pragma: no cover
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import (
        SimpleDocTemplate,
        Paragraph,
        Spacer,
        Table,
        TableStyle,
        ListFlowable,
        ListItem,
    )
    from reportlab.lib import colors

    REPORTLAB_AVAILABLE = True
except Exception:  # pragma: no cover
    REPORTLAB_AVAILABLE = False


class PdfExportError(RuntimeError):
    """Raised PDF report"""


def _styles() -> dict[str, Any]:
    if not REPORTLAB_AVAILABLE:
        raise PdfExportError(
            "PDF export needs reportlab. Install it with: pip install reportlab "
            "(or install the complete requirements.txt file)."
        )
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("Title", parent=base["Title"], fontSize=17, spaceAfter=6),
        "h2": ParagraphStyle("H2", parent=base["Heading2"], fontSize=12.5, spaceBefore=12, spaceAfter=4),
        "h3": ParagraphStyle("H3", parent=base["Heading3"], fontSize=10.5, spaceBefore=8, spaceAfter=2),
        "body": ParagraphStyle("Body", parent=base["BodyText"], fontSize=9, leading=12.5, spaceAfter=4),
        "small": ParagraphStyle("Small", parent=base["BodyText"], fontSize=7.5, leading=9.5, textColor=colors.HexColor("#555555")),
        "bullet": ParagraphStyle("Bullet", parent=base["BodyText"], fontSize=9, leading=12, leftIndent=12, spaceAfter=2),
    }


def _pct(value: Any) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.1f}%"
    except (TypeError, ValueError):
        return "n/a"


def _num(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _e(value: Any) -> str:
    """e helper"""
    return _xml_escape(str(value if value is not None else ""))


def build_pdf_report(
    bundle: dict,
    report_text: str | None = None,
    meta: dict | None = None,
) -> bytes:
    """build pdf report"""
    if not REPORTLAB_AVAILABLE:
        raise PdfExportError(
            "PDF export needs reportlab. Install it with: pip install reportlab"
        )
    styles = _styles()
    dataset = bundle.get("dataset", {})
    sentiment = bundle.get("sentiment", {})
    emotion = bundle.get("emotion", {})
    constructiveness = bundle.get("constructiveness", {})
    topics = bundle.get("topics", []) or []
    temporal = bundle.get("temporal", {}) or {}
    coordination = bundle.get("coordination", {}) or {}
    clauses = bundle.get("clause_mapping", {}) or {}
    arguments = bundle.get("arguments", {}) or {}
    blindspots = bundle.get("blindspots", {}) or {}
    reference = bundle.get("reference_validation", {}) or {}
    warnings = bundle.get("warnings", []) or []

    story: list[Any] = []

    title_text = f"CivicLens Analytical Report — {dataset.get('name') or 'Uploaded feedback'}"
    story.append(Paragraph(_e(title_text), styles["title"]))
    story.append(Spacer(1, 4))
    generated = meta.get("generated_at") if meta else None
    story.append(
        Paragraph(
            f"<i>Generated {_e(generated or 'on demand')}. "
            "Figures come from the local analysis pipeline; any prose is a model-generated summary of that evidence.</i>",
            styles["small"],
        ),
    )
    story.append(Spacer(1, 8))

    # Dataset glance
    story.append(Paragraph("Dataset at a glance", styles["h2"]))
    glance_rows = [
        ["Rows uploaded", str(dataset.get("rows_uploaded", "n/a"))],
        ["Rows analysed", str(dataset.get("rows_analysed", "n/a"))],
        ["Text column", str(dataset.get("text_column") or "n/a")],
        ["Policy document", str(dataset.get("policy_document") or "—")],
        ["Historical comparison", str(dataset.get("historical_document") or "—")],
        ["Analysed at", str(dataset.get("analysed_at") or "n/a")],
    ]
    glance = Table([[Paragraph(f"<b>{k}</b>", styles["body"]), Paragraph(_e(v), styles["body"])] for k, v in glance_rows],
                   colWidths=[42 * mm, 120 * mm])
    glance.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f4f6f8")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.append(glance)
    story.append(Spacer(1, 8))

    def _bullets(items: list[str], style_name: str = "bullet") -> list[Any]:
        return [ListFlowable(
            [ListItem(Paragraph(_e(item), styles[style_name]), value="bullet") for item in items],
            bulletType="bullet",
            start="•",
            leftIndent=10,
        )]

    # What people saying
    story.append(Paragraph("What people are saying", styles["h2"]))
    sentiment_lines = []
    counts = sentiment.get("counts") or {}
    for label in ("positive", "neutral", "negative"):
        sentiment_lines.append(f"<b>{label.title()}:</b> {int(counts.get(label, 0))} ({_pct(sentiment.get('percentages', {}).get(label))})")
    story.append(Paragraph(" · ".join(sentiment_lines), styles["body"]))
    story.append(Paragraph(
        f"<b>Dominant sentiment:</b> {_e(str(sentiment.get('dominant', 'n/a')).title())} · "
        f"<b>Mean polarity:</b> {_num(sentiment.get('mean_polarity'), 3)}", styles["body"]))
    emotion_counts = emotion.get("counts") or {}
    if emotion_counts:
        ordered = sorted(emotion_counts.items(), key=lambda item: item[1], reverse=True)[:5]
        story.append(Paragraph("<b>Emotions (top):</b> " + ", ".join(f"{_e(k)} {v}" for k, v in ordered), styles["body"]))
    story.append(Spacer(1, 6))

    if topics:
        story.append(Paragraph("Main themes", styles["h3"]))
        topic_rows = [["Topic", "Comments", "Share", "Keywords"]]
        for topic in topics[:6]:
            topic_rows.append([
                str(topic.get("label", "Untitled theme")),
                str(topic.get("comments", 0)),
                _pct(topic.get("share_pct")),
                ", ".join(list(topic.get("keywords", []))[:5]) or "—",
            ])
        topic_table = Table(
            [[Paragraph(_e(c), styles["body"]) for c in row] for row in topic_rows],
            colWidths=[55 * mm, 22 * mm, 20 * mm, 65 * mm],
        )
        topic_table.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef2f5")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 2.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ]))
        story.append(topic_table)
    story.append(Spacer(1, 8))

    # Quality feedback
    story.append(Paragraph("Quality of the feedback", styles["h2"]))
    story.append(Paragraph(
        f"<b>Constructive share:</b> {_pct(constructiveness.get('constructive_pct'))} "
        f"({int(constructiveness.get('constructive_negative_comments', 0))} negative comments still constructive). "
        f"<b>Low-information share:</b> {_pct(constructiveness.get('low_information_pct'))}. "
        f"<b>Mean score:</b> {_num(constructiveness.get('mean_score'), 3)}. "
        f"<b>Backend:</b> {_e(constructiveness.get('backend', 'n/a'))}.", styles["body"]))
    story.append(Spacer(1, 8))

    # Clause mapping
    clause_items = clauses.get("clauses") or []
    if clause_items:
        story.append(Paragraph("Where the concern is concentrated (policy clauses)", styles["h2"]))
        clause_rows = [["Clause", "Title", "Comments", "Opposition %", "Constructive %", "Mean sim."]]
        for clause in clause_items[:8]:
            clause_rows.append([
                str(clause.get("clause_id", "")),
                str(clause.get("title", ""))[:40],
                str(clause.get("comments", 0)),
                _pct(clause.get("opposition_pct")),
                _pct(clause.get("constructive_pct")),
                _num(clause.get("mean_similarity"), 3),
            ])
        clause_table = Table(
            [[Paragraph(_e(c), styles["body"]) for c in row] for row in clause_rows],
            colWidths=[22 * mm, 45 * mm, 20 * mm, 24 * mm, 28 * mm, 22 * mm],
            repeatRows=1,
        )
        clause_table.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef2f5")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 2.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ]))
        story.append(clause_table)
        story.append(Spacer(1, 6))
        story.append(Paragraph(
            f"Clause mapping matched {_e(clauses.get('summary', {}).get('n_mapped', 'n/a'))} of "
            f"{_e(dataset.get('rows_analysed', 'n/a'))} analysed comments. Matches are semantic suggestions, not legal interpretations.",
            styles["small"]))
        story.append(Spacer(1, 8))

    # Coordination risk
    coord_summary = coordination.get("summary") or {}
    if coord_summary.get("n_clusters") is not None:
        story.append(Paragraph("Similarity and coordination-risk signals", styles["h2"]))
        story.append(Paragraph(
            f"<b>{int(coord_summary.get('n_clusters', 0))}</b> potential cluster(s); "
            f"<b>{int(coord_summary.get('flagged_comments', 0))}</b> comments "
            f"({_pct(coord_summary.get('pct_flagged'))}) sit in one. "
            f"Largest cluster: {int(coord_summary.get('largest_cluster', 0))}. "
            f"Elevated clusters: {int(coord_summary.get('elevated_clusters', 0))}. "
            f"Threshold: {coord_summary.get('threshold', 'n/a')}.", styles["body"]))
        story.append(Paragraph(
            "These are similarity patterns for human review. They do not prove coordination, automation, or bad intent.",
            styles["small"]))
        story.append(Spacer(1, 8))

    # Blind spots
    blindspot_items = blindspots.get("topics") or []
    if blindspot_items:
        story.append(Paragraph("Potential blind spots", styles["h2"]))
        story.append(Paragraph(f"Score construct: <i>{blindspots.get('formula', 'PBS = N × A × S × I')}</i>.", styles["small"]))
        story.append(Spacer(1, 3))
        for item in blindspot_items[:5]:
            story.append(Paragraph(
                f"<b>{_e(item.get('label', 'Untitled theme'))}</b> — "
                f"{item.get('comments', 0)} comments ({_pct(item.get('share_pct'))}); "
                f"score {_num(item.get('score'), 3)} · rarity {_num(item.get('rarity'), 2)} · "
                f"novelty {_num(item.get('novelty'), 2)} · specificity {_num(item.get('specificity'), 2)} · "
                f"impact {_num(item.get('impact'), 2)}.", styles["body"]))
            if item.get("review_question"):
                story.append(Paragraph(f"Review question: {_e(item['review_question'])}", styles["small"]))
        story.append(Paragraph("Rare does not automatically mean important. This is not representation analysis.", styles["small"]))
        story.append(Spacer(1, 8))

    if temporal:
        story.append(Paragraph("Over time", styles["h2"]))
        story.append(Paragraph(
            f"<b>Range:</b> {_e(temporal.get('date_start', 'n/a'))} to {_e(temporal.get('date_end', 'n/a'))} "
            f"({_e(temporal.get('span_days', 'n/a'))} days, {_e(temporal.get('frequency', 'n/a'))} buckets). "
            f"<b>Peak negative:</b> {_e(temporal.get('peak_negative_period', 'n/a'))} "
            f"({_pct(temporal.get('peak_negative_share'))}). "
            f"<b>Trend:</b> {_e(temporal.get('trend', 'n/a'))}. "
            f"<b>Change points:</b> {int(temporal.get('n_change_points', 0))}.", styles["body"]))
        story.append(Paragraph("A temporal association is not a causal explanation.", styles["small"]))
        story.append(Spacer(1, 8))

    if arguments.get("claims"):
        story.append(Paragraph("Stated claims and reasons", styles["h2"]))
        for claim in arguments.get("claims", [])[:6]:
            reasons = "; ".join(claim.get("example_reasons", [])[:2]) or "no explicit reason extracted"
            story.append(Paragraph(
                f"<b>{_e(claim.get('claim', ''))}</b> — {claim.get('comments', 0)} similar comments; "
                f"stance {_e(claim.get('dominant_stance', 'n/a'))}; reasons: {_e(reasons)}", styles["body"]))
        story.append(Spacer(1, 8))

    # Model-generated report
    if report_text:
        story.append(Paragraph("AI-generated summary", styles["h2"]))
        for block in [b.strip() for b in str(report_text).split("\n\n") if b.strip()]:
            story.append(Paragraph(_e(block), styles["body"]))
        story.append(Spacer(1, 8))

    if meta:
        story.append(Paragraph("Generation metadata", styles["h2"]))
        meta_rows = [
            ["Backend", str(meta.get("backend", "n/a"))],
            ["Model", str(meta.get("model", "n/a"))],
            ["Report type", str(meta.get("report_type", "n/a"))],
            ["Latency (s)", str(meta.get("latency_seconds", "n/a"))],
        ]
        if meta.get("usage"):
            meta_rows.append(["Tokens", str(meta.get("usage"))])
        meta_table = Table(
            [[Paragraph(f"<b>{_e(k)}</b>", styles["body"]), Paragraph(_e(v), styles["body"])] for k, v in meta_rows],
            colWidths=[42 * mm, 120 * mm],
        )
        meta_table.setStyle(TableStyle([
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f4f6f8")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 3),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ]))
        story.append(meta_table)
        story.append(Spacer(1, 8))

    # Warnings limitations
    if warnings:
        story.append(Paragraph("Method notes and warnings", styles["h2"]))
        story.extend(_bullets([str(w) for w in warnings[:8]]))
        story.append(Spacer(1, 6))
    story.append(Paragraph(
        "- The analysis covers only submitted feedback. It makes no claim about people who did not participate."
        " Sentiment and emotion are model outputs, not statements of policy preference."
        " Clause matches and argument structures are exploratory and should be spot-checked."
        " A temporal association is not a causal explanation.", styles["small"]))
    story.append(Spacer(1, 10))
    story.append(Paragraph(
        "<i>CivicLens is decision support. Human review remains responsible for interpretation.</i>",
        styles["small"]))

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title=title_text,
        author="CivicLens",
    )
    doc.build(story)
    return buffer.getvalue()
