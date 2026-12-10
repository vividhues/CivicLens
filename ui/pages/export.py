"""Explicit export workspace."""

from __future__ import annotations

import json

import streamlit as st

from llm.evidence import build_evidence_bundle
from ui.components import download_frame, empty_state, page_heading, section
from utils.pdf_export import PdfExportError, build_pdf_report
from utils.state import get_results


def render() -> None:
    results = get_results()
    if results is None:
        empty_state("Run the analysis first", "Exports become available after structured evidence has been produced.", icon="⇩", cta="Go to Data & profile", page="data")
        return

    page_heading("Export", "Download the analysed evidence in reusable CSV, JSON, Markdown, or PDF formats.", icon="⇩")
    bundle = build_evidence_bundle(results)
    df = results.get("df")
    section("Analysed data")
    if df is not None:
        download_frame(df, "civiclens_analysed_feedback.csv", "Download analysed comments", key="export_analysed_csv")

    section("Evidence bundle")
    bundle_bytes = json.dumps(bundle, ensure_ascii=False, indent=2, default=str).encode("utf-8")
    st.download_button("Download evidence bundle (.json)", bundle_bytes, "civiclens_evidence_bundle.json", "application/json", key="export_bundle_json")

    report = st.session_state.get("groq_report")
    if report:
        section("Generated report")
        st.download_button("Download report (.md)", report.encode("utf-8"), "civiclens_report.md", "text/markdown", key="export_report_md")

    section("PDF report")
    try:
        pdf = build_pdf_report(bundle, report_text=report, meta=st.session_state.get("groq_report_meta"))
    except PdfExportError as exc:
        st.info(str(exc))
    except Exception as exc:
        st.warning(f"PDF export could not be created: {exc}")
    else:
        st.download_button("Download PDF report", pdf, "civiclens_report.pdf", "application/pdf", key="export_report_pdf")
