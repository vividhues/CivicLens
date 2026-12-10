"""Topic discovery temporal."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ui.components import (
    comment_block,
    download_frame,
    empty_state,
    metric_row,
    note,
    page_heading,
    plot,
    section,
    temporal_chart,
    topic_sentiment_chart,
)
from utils.state import get_results


def _render_themes(df: pd.DataFrame, topics, summary: dict) -> None:
    info = list(topics.topic_info) if topics is not None else []
    if not info:
        empty_state(
            "No themes were discovered",
            "Topic discovery needs at least a few usable comments. Increase the dataset size or check the text column.",
            icon="◫",
        )
        return
    plot(topic_sentiment_chart(info), height=430, key="topics_sentiment_chart")
    table = pd.DataFrame(
        [
            {
                "Theme": item.get("label"),
                "Comments": item.get("size"),
                "Share %": item.get("share"),
                "Negative %": (item.get("sentiment") or {}).get("negative", 0),
                "Neutral %": (item.get("sentiment") or {}).get("neutral", 0),
                "Positive %": (item.get("sentiment") or {}).get("positive", 0),
                "Top keywords": ", ".join(item.get("keywords", [])[:7]),
            }
            for item in info
        ]
    )
    st.dataframe(table, width="stretch", height=320)
    download_frame(table, "civiclens_topics.csv", "Download theme summary", key="download_topic_summary")

    labels = {int(item["id"]): item.get("label", f"Theme {item['id']}") for item in info}
    options = list(labels.keys())
    if options:
        section("Inspect a theme")
        selected = st.selectbox(
            "Theme",
            options,
            format_func=lambda value: labels.get(value, str(value)),
            key="topic_detail_select",
        )
        subset = df[df["topic_id"] == selected] if "topic_id" in df.columns else df.iloc[0:0]
        item = next((entry for entry in info if int(entry["id"]) == int(selected)), {})
        c1, c2, c3 = st.columns(3)
        c1.metric("Comments", f"{len(subset):,}")
        c2.metric("Negative share", f"{(item.get('sentiment') or {}).get('negative', 0):.1f}%")
        c3.metric("Mean topic probability", f"{item.get('mean_probability', 0):.2f}")
        st.caption("Keywords: " + ", ".join(item.get("keywords", [])[:10]))
        for _, row in subset.head(10).iterrows():
            comment_block(
                row.get("analysis_text", ""),
                [
                    f"Sentiment: {row.get('sentiment_label', 'n/a')}",
                    f"Emotion: {row.get('emotion_label', 'n/a')}",
                    f"Constructiveness: {float(row.get('constructiveness_score', 0)):.2f}" if "constructiveness_score" in row else "",
                ],
                max_chars=480,
            )
        download_frame(subset, f"civiclens_topic_{selected}.csv", "Download this theme's comments", key=f"download_topic_{selected}")


def _render_temporal(temporal, summary: dict) -> None:
    if temporal is None:
        empty_state(
            "Temporal analysis is unavailable",
            "The dataset has no usable date or timestamp column, so CivicLens cannot build a trend line. Map a date column under Data & profile to enable it.",
            icon="◷",
        )
        return
    meta = summary.get("temporal") or temporal.summary
    plot(temporal_chart(temporal.series), height=390, key="topics_temporal_chart")
    metric_row(
        [
            {
                "label": "Date range",
                "value": f"{meta.get('span_days', 0):.0f} days",
                "sub": f"{meta.get('date_start', '—')} → {meta.get('date_end', '—')}",
            },
            {
                "label": "Peak negative period",
                "value": str(meta.get("peak_negative_period") or "—"),
                "sub": f"{meta.get('peak_negative_share', 0):.1f}% negative",
            },
            {
                "label": "Peak volume",
                "value": f"{meta.get('peak_volume', 0):,}",
                "sub": str(meta.get("peak_volume_period") or "—"),
            },
            {
                "label": "Change points",
                "value": str(meta.get("n_change_points", 0)),
                "sub": str(meta.get("frequency", "—")).replace("_", " "),
            },
        ]
    )
    st.write("")
    if temporal.change_points:
        section("Detected shifts")
        st.dataframe(pd.DataFrame(temporal.change_points), width="stretch", height=220)
    st.dataframe(temporal.series, width="stretch", height=260)
    download_frame(temporal.series, "civiclens_temporal_series.csv", "Download the trend data", key="download_temporal")
    if meta.get("trend"):
        note(f"<strong>Trend:</strong> {meta['trend']}", "info")


def _render_historical(historical) -> None:
    if historical is None:
        empty_state(
            "No historical comparison",
            "Upload a previous consultation under Data & profile → Historical to see recurring concerns and similar comments.",
            icon="◷",
        )
        return
    meta = historical.summary or {}
    metric_row(
        [
            {"label": "Historical comments", "value": f"{meta.get('historical_comments', 0):,}"},
            {"label": "Recurring concerns", "value": f"{meta.get('n_recurring', 0):,}"},
            {
                "label": "Current comments matched",
                "value": f"{meta.get('matched', 0):,}",
                "sub": f"{meta.get('matched_pct', 0):.1f}% of current",
            },
            {"label": "Similarity threshold", "value": f"{meta.get('threshold', 0):.2f}"},
        ]
    )
    st.write("")
    if historical.recurring:
        section("Recurring concerns", "Historical comments with the strongest matches in the current feedback.")
        rows = []
        for item in historical.recurring:
            rows.append(
                {
                    "Historical concern": item.get("historical_text"),
                    "Current matches": item.get("count"),
                    "Max similarity": item.get("max_similarity"),
                    "Theme": item.get("topic"),
                    "Current comment indices": ", ".join(str(index) for index in item.get("current_indices", [])[:8]),
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", height=260)
    if historical.by_topic:
        section("Recurrence by theme")
        st.dataframe(pd.DataFrame(historical.by_topic), width="stretch", height=280)
    note("Recurring language does not prove that a concern was ignored or implemented. Historical datasets may differ in scope and wording.", "warn")


def render() -> None:
    results = get_results()
    if results is None:
        from ui.components import require_results

        require_results()
        return
    summary = results.get("summary", {})
    topics = results.get("topics")
    topics_summary = summary.get("topics") or {}
    temporal = results.get("temporal")
    historical = results.get("historical")

    page_heading(
        "Topics & trends",
        "What are people talking about, how does sentiment vary by theme, and what changed over time?",
        icon="◫",
    )
    metric_row(
        [
            {"label": "Discovered themes", "value": f"{topics_summary.get('n_topics', 0):,}", "sub": str(topics_summary.get("method", ""))},
            {"label": "Largest theme", "value": f"{(topics.topic_info[0]['share'] if topics and topics.topic_info else 0):.1f}%", "sub": (topics.topic_info[0].get("label", "—") if topics and topics.topic_info else "—")},
            {
                "label": "Negative peak",
                "value": str((summary.get("temporal") or {}).get("peak_negative_period") or "—"),
                "sub": f"{(summary.get('temporal') or {}).get('peak_negative_share', 0):.1f}%",
            },
            {"label": "Historical data", "value": "Yes" if historical is not None else "No"},
        ]
    )
    st.write("")
    tab_topics, tab_temporal, tab_history = st.tabs(["Themes", "Over time", "Historical"])
    with tab_topics:
        _render_themes(results["df"], topics, summary)
    with tab_temporal:
        _render_temporal(temporal, summary)
    with tab_history:
        _render_historical(historical)
