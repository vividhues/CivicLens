"""Project style Analysis."""

from __future__ import annotations

import importlib

import streamlit as st

from ui.components import page_heading
from utils.state import get_results


_VIEWS = {
    "Overview": ("home", "High-level dataset and finding summary."),
    "Data Explorer": ("data", "Upload, profile, map columns, and run analysis."),
    "Sentiment": ("sentiment", "Sentiment distribution, confidence, and group comparisons."),
    "Emotion": ("emotion", "Emotion distribution and sentiment/emotion relationships."),
    "Model comparison": ("model_comparison", "Compare TF-IDF, BM25, RoBERTa, and DistilRoBERTa sentiment predictions."),
    "Comment explorer": ("comment_explorer", "Search, filter, inspect, and download individual comments."),
    "Topics": ("topics", "Topic discovery, representatives, and topic trends."),
    "Feedback Quality": ("constructiveness", "Constructiveness scores, examples, calibration, and annotation."),
    "Coordination Risk": ("coordination", "Similarity clusters and potential coordination signals."),
    "Argument Analysis": ("arguments", "Claims, reasons, stances, and argument networks."),
    "Policy Analysis": ("policy", "Clause matching, coverage, and clause-level evidence."),
    "Blind-Spot Analysis": ("blindspots", "Rare or overlooked concerns for human review."),
    "Temporal Analysis": ("topics", "Time series, changes, and historical recurrence."),
}


def render() -> None:
    page_heading(
        "Analysis",
        "Explore tone, themes, and review signals. Choose a view to open it.",
        icon="◉",
    )
    if get_results() is None:
        st.info("Load feedback and run the analysis in **Data & profile** first. Every view fills in from the same results.")

    # Single dropdown selects
    # Active page avoids
    labels = list(_VIEWS)
    st.markdown('<div class="cl-evidence-dropdown">', unsafe_allow_html=True)
    c_dropdown, _ = st.columns([3, 7])
    with c_dropdown:
        selected_label = st.selectbox(
            "Evidence views",
            options=labels,
            key="evidence_dashboard_view",
            label_visibility="collapsed",
        )
    st.markdown('</div>', unsafe_allow_html=True)
    target, description = _VIEWS[selected_label]
    st.caption(description)
    importlib.import_module(f"ui.pages.{target}").render()
