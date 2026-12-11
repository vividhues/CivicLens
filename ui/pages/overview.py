"""Sentiment emotion dashboard"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.components import (
    comment_block,
    download_frame,
    emotion_bar,
    metric_row,
    note,
    page_heading,
    plot,
    section,
    sentiment_by_group,
    sentiment_donut,
)
from utils.state import get_results
from utils.theme import INK_SCALE, MUTED, SENTIMENT_COLORS, apply_plotly_theme


def _emotion_heatmap(frame: pd.DataFrame) -> go.Figure:
    if "emotion_label" not in frame.columns:
        return go.Figure()
    table = pd.crosstab(frame["emotion_label"], frame["sentiment_label"])
    table = table.reindex(columns=["positive", "neutral", "negative"], fill_value=0)
    totals = table.sum(axis=0).replace(0, np.nan)
    shares = table.div(totals, axis=1).fillna(0) * 100
    shares = shares.loc[shares.sum(axis=1).sort_values().index]
    fig = go.Figure(
        go.Heatmap(
            z=shares.values,
            x=[column.title() for column in shares.columns],
            y=[str(index).title() for index in shares.index],
            colorscale=INK_SCALE,
            text=np.round(shares.values, 1),
            texttemplate="%{text}%",
            hovertemplate="%{y} · %{x}: %{z:.1f}%<extra></extra>",
            colorbar=dict(title="Share within<br>sentiment %", thickness=8),
        )
    )
    return apply_plotly_theme(fig, height=360, showlegend=False)


def _confidence_chart(frame: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for label in ("positive", "neutral", "negative"):
        subset = frame[frame["sentiment_label"] == label]
        if len(subset) == 0:
            continue
        fig.add_trace(
            go.Box(
                y=subset["sentiment_confidence"],
                name=label.title(),
                marker_color=SENTIMENT_COLORS[label],
                boxpoints="outliers",
                line=dict(width=1),
            )
        )
    fig.update_layout(yaxis_title="Model confidence", xaxis_title="", showlegend=False)
    return apply_plotly_theme(fig, height=300)


def _render_sentiment(df: pd.DataFrame, summary: dict, profile) -> None:
    sentiment = summary.get("sentiment") or {}
    counts = sentiment.get("counts") or {}
    left, right = st.columns([1, 1.25])
    with left:
        section("Overall polarity")
        plot(sentiment_donut(counts), height=300, key="overview_sentiment_donut")
    with right:
        section("Reading the result")
        total = max(1, sentiment.get("total", len(df)))
        for label in ("positive", "neutral", "negative"):
            value = counts.get(label, 0)
            share = value / total * 100
            st.markdown(
                f"""<div style="display:flex;align-items:center;gap:10px;margin-bottom:9px">
<span style="width:78px;font-weight:500;font-size:0.76rem;color:{MUTED};letter-spacing:0.02em">{label.title()}</span>
<div style="flex:1;background:#302920;height:6px;overflow:hidden;border-radius:3px">
<div style="width:{share:.1f}%;background:{SENTIMENT_COLORS[label]};height:6px"></div></div>
 <span style="width:92px;text-align:right;font-size:0.76rem;color:{MUTED}">{share:.1f}%</span>
</div>""",
                unsafe_allow_html=True,
            )
        st.write("")
        if "sentiment_confidence" in df.columns:
            st.caption(f"Mean confidence: {df['sentiment_confidence'].mean():.1%} · Mean polarity: {df['sentiment_score'].mean():+.3f}")

    group_col = None
    for candidate in (profile.category_col, profile.location_col, "channel"):
        if candidate and candidate in df.columns:
            group_col = candidate
            break
    if group_col:
        section("Sentiment by group", f"Grouped by `{group_col}`")
        plot(sentiment_by_group(df, group_col), height=360, key="overview_sentiment_group")
        grouped = (
            df.groupby(group_col)["sentiment_label"]
            .value_counts(normalize=True)
            .unstack(fill_value=0)
            .reindex(columns=["positive", "neutral", "negative"], fill_value=0)
            * 100
        ).round(1)
        grouped["comments"] = df.groupby(group_col).size()
        st.dataframe(grouped.reset_index(), width="stretch")

    if "sentiment_confidence" in df.columns:
        section("Confidence by predicted class")
        plot(_confidence_chart(df), height=280, key="overview_confidence")


def _render_emotion(df: pd.DataFrame, summary: dict) -> None:
    emotion = summary.get("emotion") or {}
    if not emotion:
        note("Emotion analysis was not enabled for this run.", "warn")
        return
    if emotion.get("backend"):
        st.caption(f"Emotion backend: {emotion['backend']}")
    left, right = st.columns([1.1, 1])
    with left:
        section("Emotion distribution")
        plot(emotion_bar(emotion.get("counts")), height=330, key="overview_emotion_bar")
    with right:
        section("Emotion within each sentiment")
        plot(_emotion_heatmap(df), height=330, key="overview_emotion_heatmap")

    if "topic_label" in df.columns and df["topic_label"].notna().any():
        section("Emotion by topic")
        table = pd.crosstab(df["topic_label"], df["emotion_label"])
        table = table.loc[table.sum(axis=1).sort_values(ascending=False).head(10).index]
        st.dataframe(table.reset_index(), width="stretch")
        st.caption("Counts are raw comments. A blank cell means the emotion was not predicted for that theme.")


def _render_explorer(df: pd.DataFrame, profile) -> None:
    section("Comment explorer", "Filter the submitted evidence; every row keeps its original text.")
    c1, c2, c3 = st.columns([1.5, 1, 1])
    with c1:
        search = st.text_input("Search comments", placeholder="e.g. tenant, delay, portal", key="overview_search")
    with c2:
        sentiments = st.multiselect(
            "Sentiment",
            ["positive", "neutral", "negative"],
            default=["positive", "neutral", "negative"],
            key="overview_sentiments",
        )
    with c3:
        group_col = profile.category_col if profile and profile.category_col in df.columns else None
        if group_col:
            options = ["All"] + sorted(df[group_col].dropna().astype(str).unique().tolist())
            group = st.selectbox("Respondent category", options, key="overview_group")
        else:
            group = "All"

    filtered = df.copy()
    if sentiments:
        filtered = filtered[filtered["sentiment_label"].isin(sentiments)]
    else:
        filtered = filtered.iloc[0:0]
    if group != "All" and group_col:
        filtered = filtered[filtered[group_col].astype(str) == group]
    if search.strip():
        filtered = filtered[filtered["analysis_text"].str.contains(search.strip(), case=False, na=False)]

    st.caption(f"{len(filtered):,} comments match the current filters.")
    if len(filtered) == 0:
        note("No comments match these filters.", "warn")
        return

    columns = ["analysis_text", "sentiment_label", "sentiment_confidence", "emotion_label", "topic_label"]
    if "constructiveness_score" in filtered.columns:
        columns.append("constructiveness_score")
    if "matched_clause_id" in filtered.columns:
        columns.append("matched_clause_id")
    available = [column for column in columns if column in filtered.columns]
    st.dataframe(
        filtered[available].head(200).rename(columns={"analysis_text": "comment"}),
        width="stretch",
        height=300,
    )
    download_frame(filtered[available], "civiclens_filtered_comments.csv", "Download filtered comments", key="download_filtered_comments")

    st.write("")
    with st.expander("Read representative comments", expanded=True):
        for _, row in filtered.head(12).iterrows():
            meta = [
                f"Sentiment: {row.get('sentiment_label', 'n/a')}",
                f"Emotion: {row.get('emotion_label', 'n/a')}",
            ]
            if "topic_label" in row and pd.notna(row.get("topic_label")):
                meta.append(f"Theme: {row.get('topic_label')}")
            if "constructiveness_score" in row:
                meta.append(f"Constructiveness: {float(row.get('constructiveness_score', 0)):.2f}")
            comment_block(row.get("analysis_text", ""), meta, max_chars=500)


def render(focus: str | None = None) -> None:
    results = get_results()
    if results is None:
        from ui.components import require_results

        require_results()
        return
    df: pd.DataFrame = results["df"]
    summary = results.get("summary", {})
    profile = results.get("profile")
    sentiment = summary.get("sentiment") or {}
    emotion = summary.get("emotion") or {}
    constructiveness = summary.get("constructiveness") or {}

    page_heading(
        "Sentiment & emotion",
        "What is the overall tone, how confident is the model, and which emotions sit underneath the polarity?",
        icon="◔",
    )
    metric_row(
        [
            {
                "label": "Negative share",
                "value": f"{(sentiment.get('percentages') or {}).get('negative', 0):.1f}%",
                "sub": f"{(sentiment.get('counts') or {}).get('negative', 0):,} comments",
            },
            {
                "label": "Positive share",
                "value": f"{(sentiment.get('percentages') or {}).get('positive', 0):.1f}%",
                "sub": f"{(sentiment.get('counts') or {}).get('positive', 0):,} comments",
            },
            {
                "label": "Neutral share",
                "value": f"{(sentiment.get('percentages') or {}).get('neutral', 0):.1f}%",
                "sub": f"{(sentiment.get('counts') or {}).get('neutral', 0):,} comments",
            },
            {
                "label": "Constructive",
                "value": f"{constructiveness.get('constructive_pct', 0):.1f}%",
                "sub": "regardless of sentiment",
            },
        ]
    )
    st.write("")
    if focus in (None, "sentiment"):
        _render_sentiment(df, summary, profile)
    if focus in (None, "emotion"):
        _render_emotion(df, summary)
    if focus in (None, "explorer"):
        _render_explorer(df, profile)

    warnings = results.get("warnings") or []
    if warnings:
        with st.expander("Method notes and warnings", expanded=False):
            for warning in warnings:
                st.markdown(f"- {warning}")
