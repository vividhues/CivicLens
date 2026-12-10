"""Deterministic offline report."""

from __future__ import annotations

from datetime import datetime


def _pct(value) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.1f}%"
    except (TypeError, ValueError):
        return "n/a"


def _num(value, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _counts_block(counts: dict | None) -> str:
    if not counts:
        return "_Not available._"
    labels = ["positive", "neutral", "negative"]
    parts = [f"**{label.title()}:** {int(counts.get(label, 0))}" for label in labels]
    return " · ".join(parts)


def _topic_lines(topics: list[dict], limit: int = 5) -> list[str]:
    lines = []
    for topic in topics[:limit]:
        sentiment = topic.get("sentiment") or {}
        lines.append(
            f"- **{topic.get('label', 'Untitled theme')}** — "
            f"{topic.get('comments', 0)} comments ({_pct(topic.get('share_pct'))}); "
            f"negative {_pct(sentiment.get('negative'))}; "
            f"keywords: {', '.join(topic.get('keywords', [])[:6]) or 'n/a'}"
        )
    return lines


def build_local_report(bundle: dict, report_type: str = "Executive briefing") -> str:
    dataset = bundle.get("dataset", {})
    sentiment = bundle.get("sentiment", {})
    emotion = bundle.get("emotion", {})
    constructiveness = bundle.get("constructiveness", {})
    topics = bundle.get("topics", [])
    temporal = bundle.get("temporal", {})
    coordination = bundle.get("coordination", {})
    clauses = bundle.get("clause_mapping", {})
    arguments = bundle.get("arguments", {})
    blindspots = bundle.get("blindspots", {})
    reference = bundle.get("reference_validation", {})
    warnings = bundle.get("warnings", [])
    generated = datetime.now().strftime("%d %b %Y, %H:%M")

    lines: list[str] = []
    lines.append(f"# {report_type}: {dataset.get('name') or 'Uploaded feedback'}")
    lines.append("")
    lines.append(
        f"*Offline evidence summary generated {generated}. No language model was used. "
        "Every figure below comes from the local analysis pipeline.*"
    )
    lines.append("")
    lines.append("## Dataset at a glance")
    lines.append("")
    lines.append(f"- Rows uploaded: **{dataset.get('rows_uploaded', 'n/a')}**")
    lines.append(f"- Rows analysed: **{dataset.get('rows_analysed', 'n/a')}**")
    lines.append(f"- Text column: `{dataset.get('text_column') or 'n/a'}`")
    if dataset.get("policy_document"):
        lines.append(f"- Policy document: **{dataset.get('policy_document')}**")
    if dataset.get("historical_document"):
        lines.append(f"- Historical comparison: **{dataset.get('historical_document')}**")
    lines.append("")
    lines.append("## What people are saying")
    lines.append("")
    lines.append(f"- Sentiment: {_counts_block(sentiment.get('counts'))}")
    lines.append(f"- Dominant sentiment: **{str(sentiment.get('dominant', 'n/a')).title()}**")
    lines.append(f"- Mean polarity (scale −1 to +1): **{_num(sentiment.get('mean_polarity'), 3)}**")
    emotion_counts = emotion.get("counts") or {}
    if emotion_counts:
        ordered = sorted(emotion_counts.items(), key=lambda item: item[1], reverse=True)
        emotion_text = ", ".join(f"{label} {count}" for label, count in ordered[:5])
        lines.append(f"- Emotions (top 5): {emotion_text}")
    lines.append("")
    if topics:
        lines.append("### Main themes")
        lines.append("")
        lines.extend(_topic_lines(topics))
        lines.append("")
    lines.append("## Quality of the feedback")
    lines.append("")
    lines.append(
        f"- Constructive share: **{_pct(constructiveness.get('constructive_pct'))}** "
        f"({constructiveness.get('constructive_negative_comments', 0)} negative comments were still constructive)"
    )
    lines.append(
        f"- Low-information share: **{_pct(constructiveness.get('low_information_pct'))}** "
        f"(mean score {_num(constructiveness.get('mean_score'), 3)})"
    )
    calibration = constructiveness.get("calibration") or {}
    if calibration.get("f1_macro") is not None:
        lines.append(
            f"- Seed-classifier calibration: macro F1 **{_num(calibration.get('f1_macro'), 3)}** "
            f"on {calibration.get('n', 'n/a')} seed examples ({calibration.get('folds', 'n/a')} folds). "
            "This is a teaching artefact, not a validated benchmark."
        )
    lines.append("")
    if clauses.get("clauses"):
        lines.append("## Where the concern is concentrated")
        lines.append("")
        for clause in clauses["clauses"][:6]:
            lines.append(
                f"- **Clause {clause.get('clause_id')} — {clause.get('title')}** — "
                f"{clause.get('comments', 0)} comments ({_pct(clause.get('share_pct'))}), "
                f"opposition/concern {_pct(clause.get('opposition_pct'))}, "
                f"constructive {_pct(clause.get('constructive_pct'))}."
            )
        lines.append("")
        lines.append(
            f"Clause mapping matched {clauses.get('summary', {}).get('n_mapped', 'n/a')} of "
            f"{dataset.get('rows_analysed', 'n/a')} comments. Matches are semantic suggestions, not legal interpretations."
        )
        lines.append("")
    if coordination.get("summary", {}).get("n_clusters") is not None:
        summary = coordination["summary"]
        lines.append("## Similarity and coordination-risk signals")
        lines.append("")
        lines.append(
            f"- {summary.get('n_clusters', 0)} potential cluster(s); "
            f"{summary.get('flagged_comments', 0)} comments ({_pct(summary.get('pct_flagged'))}) sit in one."
        )
        for cluster in coordination.get("clusters", [])[:5]:
            lines.append(
                f"- Cluster {cluster.get('cluster_id')}: {cluster.get('size')} comments, "
                f"mean similarity {_num(cluster.get('mean_similarity'), 3)}, "
                f"{cluster.get('unique_authors', 'n/a')} author(s), "
                f"time span {_num(cluster.get('time_span_hours'), 1)} h. "
                f"Shared terms: {', '.join(cluster.get('shared_terms', [])[:6]) or 'n/a'}."
            )
        lines.append("")
        lines.append(
            "These are patterns for human review. They do not prove coordination, automation, or bad intent."
        )
        lines.append("")
    if blindspots.get("topics"):
        lines.append("## Potential blind spots")
        lines.append("")
        lines.append(f"Score construct: `{blindspots.get('formula') or 'PBS = N × A × S × I'}`.")
        lines.append("")
        for item in blindspots["topics"][:5]:
            lines.append(
                f"- **{item.get('label')}** — {item.get('comments', 0)} comments "
                f"({_pct(item.get('share_pct'))}); score {_num(item.get('score'), 3)}; "
                f"rarity {_num(item.get('rarity'), 2)}, novelty {_num(item.get('novelty'), 2)}, "
                f"specificity {_num(item.get('specificity'), 2)}, impact {_num(item.get('impact'), 2)}."
            )
            if item.get("review_question"):
                lines.append(f"  - Review question: {item['review_question']}")
        lines.append("")
        lines.append("Rare does not automatically mean important. This is not representation analysis.")
        lines.append("")
    if temporal:
        lines.append("## Over time")
        lines.append("")
        lines.append(
            f"- Date range: {temporal.get('date_start', 'n/a')} to {temporal.get('date_end', 'n/a')} "
            f"({temporal.get('span_days', 'n/a')} days, {temporal.get('frequency', 'n/a')} buckets)"
        )
        lines.append(
            f"- Peak negative period: {temporal.get('peak_negative_period', 'n/a')} "
            f"({_pct(temporal.get('peak_negative_share'))} negative)"
        )
        lines.append(f"- Detected change points: {temporal.get('n_change_points', 0)}")
        lines.append("")
        lines.append("A temporal association is not a causal explanation.")
        lines.append("")
    if arguments.get("claims"):
        lines.append("## Stated claims and reasons")
        lines.append("")
        for claim in arguments["claims"][:5]:
            reasons = "; ".join(claim.get("example_reasons", [])[:2]) or "no explicit reason extracted"
            lines.append(
                f"- **{claim.get('claim')}** — {claim.get('comments', 0)} similar comments; "
                f"stance {claim.get('dominant_stance', 'n/a')}; reasons: {reasons}"
            )
        lines.append("")
    if reference:
        lines.append("## Agreement with supplied labels")
        lines.append("")
        lines.append(
            f"The `{reference.get('backend')}` backend agrees with the dataset's own sentiment labels on "
            f"**{reference.get('n_labelled')}** rows ({reference.get('evaluation', 'agreement')}): "
            f"accuracy {_num(reference.get('accuracy'), 3)}, macro F1 {_num(reference.get('f1_macro'), 3)}. "
            "This measures out-of-sample label agreement, not independent human accuracy."
        )
        lines.append("")
    lines.append("## Limitations and human review questions")
    lines.append("")
    lines.append(
        "- The analysis covers only submitted feedback. It makes no claim about people who did not participate."
    )
    lines.append("- Sentiment and emotion are model outputs, not statements of policy preference.")
    lines.append("- Clause matches and argument structures are exploratory and should be spot-checked.")
    if warnings:
        for warning in warnings[:8]:
            lines.append(f"- {warning}")
    lines.append("")
    lines.append("Suggested review questions:")
    lines.append("")
    lines.append("1. Do the surfaced clause concerns match the text of the policy?")
    lines.append("2. Are the largest similarity clusters legitimate repetition, campaigning, or something else?")
    lines.append("3. Which low-frequency concerns deserve a closer read, regardless of their score?")
    lines.append("4. Which findings would change if the sentiment backend were replaced?")
    lines.append("")
    lines.append("---")
    lines.append("*CivicLens is decision support. Human review remains responsible for interpretation.*")
    return "\n".join(lines)
