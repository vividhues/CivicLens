from __future__ import annotations

import importlib
import os

# Transformers uses PyTorch
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")

import streamlit as st

from ui.components import monitor_analysis_job, section
from utils.app_control import ensure_pid_file, request_shutdown, reset_session
from utils.logging import setup_logging
from utils.state import (
    PAGE_TITLES,
    PAGES,
    init_state,
    navigate,
)
from utils.theme import inject_css

# Pages grouped sections
# First page page
_NAV_SECTIONS: list[tuple[str, tuple[str, ...], str]] = [
    ("Home", ("home",), "Ingest, profile and prepare your data."),
    (
        "Analysis",
        (
            "evidence",
            "overview",
            "topics",
            "constructiveness",
            "coordination",
            "arguments",
            "policy",
            "blindspots",
        ),
        "Explore every analysis view in one dashboard.",
    ),
]
_PAGE_LABELS = {key: label for key, label, _ in PAGES}
_PAGE_ICONS = {key: icon for key, _, icon in PAGES}


def _navigate_from_menu(menu_key: str) -> None:
    """Update app page"""
    selected = st.session_state.get(menu_key)
    if selected in PAGE_TITLES:
        navigate(selected)


def _top_bar_content() -> None:
    """Compact navigation public"""
    current = st.session_state.get("page", "home")

    analysis_pages = (
        "evidence", "overview", "topics", "constructiveness", "coordination",
        "arguments", "policy", "blindspots", "comparison", "models", "export",
    )
    active_analysis = current if current in analysis_pages else analysis_pages[0]

    c_analysis, c_review, c_report, c_settings, c_theme = st.columns(
        [1, 1, 1, 1, 0.2]
    )

    with c_analysis:
        menu_key = "top_menu_analysis"
        if menu_key not in st.session_state or st.session_state[menu_key] not in analysis_pages:
            st.session_state[menu_key] = active_analysis
        st.selectbox(
            "Analysis",
            options=list(analysis_pages),
            format_func=lambda page: _PAGE_LABELS.get(page, page),
            key=menu_key,
            label_visibility="collapsed",
            width="stretch",
            on_change=_navigate_from_menu,
            args=(menu_key,),
        )

    with c_review:
        if st.button(
            "Review integrity", key="top_review_integrity",
            type="secondary",
            width="stretch", help="Review the feedback integrity",
        ):
            navigate("review_integrity")
            st.rerun()

    with c_report:
        if st.button(
            "Report", key="top_report",
            type="secondary",
            width="stretch", help="View all reports",
        ):
            navigate("report")
            st.rerun()

    with c_settings:
        if st.button("Settings", key="top_settings", type="secondary", width="stretch", help="Customize dashboard"):
            navigate("settings")
            st.rerun()

    with c_theme, st.container(key="theme_toggle"):
        dark = st.session_state.get("theme", "light") == "dark"
        if st.button(
            "☀" if dark else "☾",
            key="top_theme_toggle",
            type="secondary",
            width="stretch",
            help="Switch to light mode" if dark else "Switch to dark mode",
        ):
            st.session_state["theme"] = "light" if dark else "dark"
            st.rerun()

    return


def _top_bar() -> None:
    with st.container(key="topbar"):
        _top_bar_content()



def _toast() -> None:
    value = st.session_state.pop("toast", None)
    if not value:
        return
    if isinstance(value, tuple):
        message = value[0]
    else:
        message = value
    st.toast(str(message))


def _job_monitor() -> None:
    if not isinstance(st.session_state.get("analysis_job"), dict):
        return
    section(
        "Analysis in progress",
        "The workspace stays responsive. Results replace the current view when every step finishes.",
    )
    monitor_analysis_job()
    st.write("")


_RESULT_PAGES = {
    "evidence", "overview", "topics", "constructiveness", "coordination",
    "arguments", "policy", "blindspots", "review_integrity", "report",
    "comparison", "models", "export",
}


def _analysis_scope() -> None:
    """State plainly how"""
    results = st.session_state.get("results")
    if not isinstance(results, dict) or st.session_state.get("page") not in _RESULT_PAGES:
        return
    analysed = int(results.get("n_analyzed") or 0)
    overview = (results.get("summary") or {}).get("overview") or {}
    uploaded = int(overview.get("n_rows_uploaded") or 0)
    sampled = any("sample" in str(w).lower() for w in results.get("warnings", []))
    scope = f"Analysed {analysed:,}" + (f" of {uploaded:,} comments" if uploaded else " comments")
    if sampled:
        scope += " · random sample"
    st.caption(scope)
    sentiment = results.get("sentiment")
    if getattr(sentiment, "backend", None) == "skipped":
        st.warning(
            "Sentiment analysis was unavailable for this run; sentiment figures are not valid results. "
            "See Method notes for the fallback errors."
        )


def _render_page(page: str) -> None:
    if page not in PAGE_TITLES:
        page = "home"
        st.session_state["page"] = "home"
    try:
        module = importlib.import_module(f"ui.pages.{page}")
        module.render()
    except Exception as exc:  # Keep one broken
        st.error(f"The **{PAGE_TITLES.get(page, page)}** page could not be rendered.")


def _footer() -> None:
    """Quiet footer actions"""
    st.markdown('<div class="cl-footer-rule"></div>', unsafe_allow_html=True)
    reset, exit_col = st.columns([1, 1], gap="small")
    with reset:
        if st.button("Reset", key="footer_reset", type="secondary", width="stretch", help="Reset the current session"):
            st.session_state["show_reset"] = True
            st.session_state["show_exit"] = False
            st.rerun()
    with exit_col:
        if st.button("Exit", key="footer_exit", type="secondary", width="stretch", help="Stop the server"):
            st.session_state["show_exit"] = True
            st.session_state["show_reset"] = False
            st.rerun()
    st.caption("Note: This project only supports review. It does not replace human judgment.")


@st.dialog("Exit CivicLens")
def _exit_dialog() -> None:
    st.markdown("This will **terminate the local Streamlit server process**")
    st.caption(f"Process ID: {os.getpid()} · results that were not downloaded will be lost.")
    left, right = st.columns(2)
    with left:
        if st.button("Cancel", width="stretch", key="exit_cancel"):
            st.session_state["show_exit"] = False
            st.rerun()
    with right:
        if st.button("Stop the server", type="primary", width="stretch", key="exit_confirm"):
            st.session_state["show_exit"] = False
            request_shutdown()
            st.success("You can close this tab now.")
            st.stop()


@st.dialog("Reset session")
def _reset_dialog() -> None:
    st.markdown(
        "Clear the current analysis, generated reports, and page-level selections. "
        "The server keeps running, so you can load another dataset immediately."
    )
    keep_dataset = st.checkbox(
        "Keep the loaded dataset and policy context",
        value=False,
        key="reset_keep_dataset",
        help="If cleared, the uploaded data, generated profile, policy text, and historical context are removed.",
    )
    if keep_dataset:
        st.caption("Results and reports will be cleared; the dataset and policy stay loaded.")
    else:
        st.caption("The dataset, policy, historical data, profile, results, and reports will all be cleared.")
    left, right = st.columns(2)
    with left:
        if st.button("Cancel", width="stretch", key="reset_cancel"):
            st.session_state["show_reset"] = False
            st.rerun()
    with right:
        if st.button("Reset now", type="primary", width="stretch", key="reset_confirm"):
            reset_session(keep_dataset=keep_dataset)
            st.session_state["page"] = "home"
            st.session_state["toast"] = ("Session reset. The server is still running.", "info")
            st.rerun()


def _dialogs() -> None:
    if st.session_state.get("show_exit"):
        _exit_dialog()
    elif st.session_state.get("show_reset"):
        _reset_dialog()


def main() -> None:
    setup_logging()
    st.set_page_config(
        page_title="CivicLens",
        page_icon="📑",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    ensure_pid_file()
    init_state()
    inject_css()
    _top_bar()
    _toast()
    _job_monitor()
    _analysis_scope()
    _render_page(st.session_state.get("page", "report"))
    _footer()
    _dialogs()


if __name__ == "__main__":
    main()
