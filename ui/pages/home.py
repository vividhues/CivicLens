"""Landing page public."""

from __future__ import annotations

import streamlit as st

from ui.components import (
    argument_sankey,
    constructiveness_histogram,
    emotion_bar,
    metric_row,
    plot,
    section,
    sentiment_donut,
    temporal_chart,
    topic_sentiment_chart,
)
from utils.state import get_results, has_results, load_demo, navigate


_STEPS = [
    ("Add feedback", "Upload or use the sample."),
    ("Check the profile", "Confirm the important columns."),
    ("Run the review", "Build the evidence views."),
    ("Read and share", "Explore findings or write a brief."),
]


def _steps_html() -> str:
    from ui.components import esc

    steps = "".join(
        f'<div class="cl-step"><div class="cl-step-num">{index:02d}</div>'
        f'<div><div class="cl-step-title">{esc(title)}</div>'
        f'<div class="cl-step-text">{esc(text)}</div></div></div>'
        for index, (title, text) in enumerate(_STEPS, start=1)
    )
    return f'<div class="cl-steps">{steps}</div>'


def _panel(title: str):
    """Bordered analytics panel."""
    return st.container(key=f"panel_{title.lower().replace(' ', '_').replace('&', 'and')}")


def _panel_title(title: str) -> None:
    st.markdown(f'<div class="cl-panel-title">{title}</div>', unsafe_allow_html=True)


def _insight_text(results: dict, summary: dict) -> str:
    sentiment = summary.get("sentiment") or {}
    topics = summary.get("topics") or {}
    constructive = summary.get("constructiveness") or {}
    negative = (sentiment.get("percentages") or {}).get("negative", 0)
    parts = [f"{results.get('n_analyzed', 0):,} comments were analysed."]
    parts.append(f"Negative sentiment accounts for {negative:.1f}% of them.")
    if topics.get("largest_topic"):
        parts.append(
            f"The largest theme is “{topics['largest_topic']}”, covering "
            f"{topics.get('largest_share', 0):.1f}% of comments."
        )
    if constructive.get("constructive_pct") is not None:
        parts.append(f"{constructive['constructive_pct']:.1f}% scored constructive.")
    return " ".join(parts)


def _dashboard(results: dict) -> None:
    import pandas as pd

    summary = results.get("summary") or {}
    df: pd.DataFrame = results["df"]
    sentiment = summary.get("sentiment") or {}
    topics = summary.get("topics") or {}
    emotion = summary.get("emotion") or {}
    arguments = summary.get("arguments") or {}
    negative = (sentiment.get("percentages") or {}).get("negative", 0)

    metric_row(
        [
            {"label": "Comments Analysed", "value": f"{results.get('n_analyzed', 0):,}", "icon": "◉"},
            {"label": "Topics Identified", "value": f"{topics.get('n_topics', 0):,}", "icon": "◫"},
            {"label": "Argument Units", "value": f"{arguments.get('n_claims', 0):,}", "icon": "⇄"},
            {
                "label": "Negative Sentiment",
                "value": f"{negative:.1f}%",
                "sub": "of analysed comments",
                "icon": "◆",
            },
        ]
    )

    section("Analytics", "Live views from the current analysis run.")

    left, right = st.columns([1, 1.15])
    with left, _panel("Sentiment Distribution"):
        _panel_title("Sentiment Distribution")
        plot(sentiment_donut(sentiment.get("counts")), height=230, key="home_sentiment_donut")
    with right, _panel("Top Topics"):
        _panel_title("Top Topics")
        info = list(getattr(results.get("topics"), "topic_info", []) or [])
        if info:
            plot(topic_sentiment_chart(info), height=230, key="home_topic_chart")
        else:
            st.caption("No themes were discovered for this dataset.")

    with left, _panel("Emotion Distribution"):
        _panel_title("Emotion Distribution")
        if emotion.get("counts"):
            plot(emotion_bar(emotion["counts"]), height=240, key="home_emotion_chart")
        else:
            st.caption("Emotion analysis was not enabled for this run.")
    with right, _panel("Constructive vs Destructive"):
        _panel_title("Constructive vs Destructive Feedback")
        if "constructiveness_score" in df.columns:
            scores = df["constructiveness_score"].dropna().tolist()
            plot(constructiveness_histogram(scores), height=240, key="home_constructive_chart")
        else:
            st.caption("Constructiveness was not computed for this run.")

    with left, _panel("Argument Classification"):
        _panel_title("Argument Classification")
        graph = getattr(results.get("arguments"), "graph", None)
        if graph and graph.get("nodes"):
            plot(argument_sankey(graph, max_claims=6), height=260, key="home_argument_graph")
        else:
            st.caption("Argument extraction was not enabled for this run.")
    with right, _panel("Temporal Trends"):
        _panel_title("Temporal Trends")
        series = getattr(results.get("temporal"), "series", None)
        if series is not None and len(series):
            plot(temporal_chart(series), height=260, key="home_temporal_chart")
        else:
            st.caption("No dated comments, so no time series is available.")

    st.write("")
    with _panel("Key Insight"):
        _panel_title("Key Insight")
        st.markdown(
            f'<p class="cl-insight-text">{_insight_text(results, summary)}</p>',
            unsafe_allow_html=True,
        )
        if st.button("Explore Analysis", type="primary"):
            navigate("overview")
            st.rerun()


def render() -> None:
    st.markdown(
        """<div class="cl-hero">
<h1>Sentiment Analysis and Policy Feedback</h1>
</div>""",
        unsafe_allow_html=True,
    )

    left, right = st.columns([1, 1])
    with left:
        if st.button("Upload Dataset", type="primary", width="stretch"):
            navigate("data")
            st.rerun()
    with right:
        if st.button("Load synthetic demo dataset", type="primary", width="stretch"):
            load_demo()
            st.session_state["toast"] = (
                "Synthetic demo dataset loaded. Review the profile, then run the analysis.",
                "success",
            )
            st.rerun()

    if has_results():
        _dashboard(get_results())
    else:
        st.write("")
        st.markdown("### How a review runs")
        st.markdown(_steps_html(), unsafe_allow_html=True)
