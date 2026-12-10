"""Short workflow guide."""

from __future__ import annotations

import streamlit as st

from ui.components import page_heading, section


def render() -> None:
    page_heading("The workspace", "A short guide to the review flow.")
    section("1. Add feedback")
    st.markdown("Upload a file or use the sample.")
    section("2. Check the profile")
    st.markdown("Confirm the text and grouping fields.")
    section("3. Run the review")
    st.markdown("CivicLens organises tone, themes, and concerns.")
    section("4. Read the evidence")
    st.markdown("Open each view and read the source comments.")
    section("5. Share the brief")
    st.markdown("Use Report for a short, evidence-based summary.")
