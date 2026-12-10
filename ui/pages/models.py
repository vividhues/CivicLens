"""Models workspace comparisons."""

from __future__ import annotations

import importlib

import streamlit as st

from ui.components import button_group, page_heading


_VIEWS = {
    "Sentiment models": ("comparison", "Compare TF-IDF, BM25, RoBERTa and DistilRoBERTa; inspect retrieval benchmarks."),
    "Review integrity": ("review_integrity", "Check evidence quality, consensus, and review signals."),
    "AI Reports": ("report", "Evidence-grounded Groq, Ollama, and offline reports."),
    "Export": ("export", "Download analysed data, evidence bundles, reports, and PDF exports."),
}


def render() -> None:
    page_heading(
        "Models",
        "Compare all sentiment models, review integrity, and generate or export evidence-grounded reports.",
        icon="⚖",
    )
    labels = list(_VIEWS)
    selected = button_group(
        "models_workspace_view",
        labels,
        horizontal=True,
        label="Model views",
    )
    target, description = _VIEWS[selected]
    st.caption(description)
    importlib.import_module(f"ui.pages.{target}").render()
