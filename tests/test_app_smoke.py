from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from utils.state import DEFAULT_SETTINGS, PAGES

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")
PAGE_KEYS = [key for key, _, _ in PAGES]


def _app(timeout: int = 90) -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=timeout)
    at.run()
    return at


def _page_errors(at: AppTest) -> list[str]:
    return [str(item.value) for item in at.error if "could not be rendered" in str(item.value)]


def _click(at: AppTest, label: str) -> None:
    matches = [button for button in at.button if button.label == label]
    assert len(matches) == 1, f"Expected one button labelled {label!r}, found {len(matches)}"
    matches[0].click()


@pytest.mark.parametrize("page", PAGE_KEYS)
def test_every_page_renders_without_results(page):
    at = _app()
    at.session_state["page"] = page
    at.run()

    assert not at.exception, [exception.value for exception in at.exception]
    assert not _page_errors(at)


def test_sidebar_navigation_and_dialogs():
    at = _app()

    at.selectbox(key="top_menu_analysis").set_value("overview")
    at.run()
    assert at.session_state["page"] == "overview"
    assert not at.exception

    at.button(key="footer_exit").click()
    at.run()
    assert at.session_state["show_exit"] is True
    keys = [button.key for button in at.button]
    assert "exit_cancel" in keys and "exit_confirm" in keys

    at.button(key="exit_cancel").click()
    at.run()
    assert at.session_state["show_exit"] is False

    at.button(key="footer_reset").click()
    at.run()
    assert at.session_state["show_reset"] is True
    at.button(key="reset_cancel").click()
    at.run()
    assert at.session_state["show_reset"] is False
    assert not at.exception


def test_theme_toggle_defaults_to_light_and_inverts_dark():
    at = _app()
    assert at.session_state["theme"] == "light"
    assert any("invert(1) hue-rotate(180deg)" in str(m.value) for m in at.markdown)

    at.button(key="top_theme_toggle").click()
    at.run()
    assert at.session_state["theme"] == "dark"
    assert not any("invert(1) hue-rotate(180deg)" in str(m.value) for m in at.markdown)

    at.button(key="top_theme_toggle").click()
    at.run()
    assert at.session_state["theme"] == "light"
    assert not at.exception


def test_settings_forms_save():
    at = _app()
    at.session_state["page"] = "settings"
    at.run()

    at.number_input(key="as_n_topics").set_value(3)
    _click(at, "Save analysis settings")
    at.run()
    assert at.session_state["settings"]["n_topics"] == 3
    assert not at.exception

    at.selectbox(key="as_similarity_method").set_value("bm25")
    _click(at, "Save model settings")
    at.run()
    assert at.session_state["settings"]["similarity_method"] == "bm25"

    at.button(key="settings_restore_defaults").click()
    at.run()
    assert at.session_state["settings"] == DEFAULT_SETTINGS
    assert at.session_state["as_similarity_method"] == "tfidf"
    assert not at.exception


def test_groq_session_key_controls():
    at = _app()
    at.session_state["page"] = "settings"
    at.run()

    at.text_input(key="settings_groq_key_input").set_value("gsk_test_123")
    at.run()
    at.button(key="settings_save_groq_key").click()
    at.run()
    assert at.session_state["groq_key"] == "gsk_test_123"

    at.button(key="settings_clear_groq_key").click()
    at.run()
    assert at.session_state["groq_key"] == ""
    assert not at.exception


def test_start_job_runs_the_pipeline_in_a_thread(toy_df, toy_profile, policy_text):
    """Regression start_job shadow"""
    at = AppTest.from_string(
        """
import time
import streamlit as st
from utils.state import start_job

job = start_job(
    st.session_state["df"],
    st.session_state["profile"].text_col or "comment",
    st.session_state["profile"],
    st.session_state["policy"],
    {"n_topics": 4, "max_rows": 40, "max_argument_comments": 20},
)
deadline = time.time() + 60
while not job.get("finished") and time.time() < deadline:
    time.sleep(0.1)
st.session_state["job_finished"] = job.get("finished")
st.session_state["job_error"] = job.get("error")
st.session_state["job_has_result"] = job.get("result") is not None
""",
        default_timeout=90,
    )
    at.session_state["df"] = toy_df
    at.session_state["profile"] = toy_profile
    at.session_state["policy"] = policy_text
    at.run()

    assert not at.exception, [exception.value for exception in at.exception]
    assert at.session_state["job_finished"] is True
    assert at.session_state["job_error"] is None
    assert at.session_state["job_has_result"] is True


def test_pages_render_with_pipeline_results(toy_df, toy_profile, toy_results, policy_text):
    at = _app()
    at.session_state["raw_df"] = toy_df
    at.session_state["dataset_name"] = "toy.csv"
    at.session_state["profile"] = toy_profile
    at.session_state["policy_text"] = policy_text
    at.session_state["policy_name"] = "policy.txt"
    at.session_state["results"] = toy_results

    for page in PAGE_KEYS:
        at.session_state["page"] = page
        at.run()
        assert not at.exception, (page, [exception.value for exception in at.exception])
        assert not _page_errors(at), page

    at.session_state["page"] = "report"
    at.run()
    _click(at, "Generate offline evidence report")
    at.run()
    assert at.session_state["groq_report"]
    meta = at.session_state["groq_report_meta"]
    assert meta.get("backend") == "offline"
    assert not at.exception


def test_review_integrity_page_renders(toy_df, toy_profile, toy_results, policy_text):
    at = _app()
    at.session_state["raw_df"] = toy_df
    at.session_state["dataset_name"] = "toy.csv"
    at.session_state["profile"] = toy_profile
    at.session_state["policy_text"] = policy_text
    at.session_state["results"] = toy_results

    at.session_state["page"] = "review_integrity"
    at.run()
    assert not at.exception, [exception.value for exception in at.exception]
    assert not _page_errors(at)

    # Page exposes three
    assert any(widget.label == "General consensus" for widget in at.tabs)
    assert any(widget.label == "Bot-spam signals" for widget in at.tabs)
    assert any(widget.label == "Constructive criticism" for widget in at.tabs)
    assert any(b.label in {"Groq API (hosted)", "Ollama (local models)"} for b in at.button)
    assert any("Generate offline evidence briefing" == b.label for b in at.button)
    assert not at.exception


def test_review_integrity_page_empty_state():
    at = _app()
    at.session_state["page"] = "review_integrity"
    at.run()
    assert not at.exception, [exception.value for exception in at.exception]
    assert not _page_errors(at)


def test_report_page_switches_between_groq_and_ollama(toy_df, toy_profile, toy_results, policy_text):
    at = _app()
    at.session_state["raw_df"] = toy_df
    at.session_state["dataset_name"] = "toy.csv"
    at.session_state["profile"] = toy_profile
    at.session_state["policy_text"] = policy_text
    at.session_state["results"] = toy_results
    at.session_state["page"] = "report"
    at.run()

    assert at.session_state["report_provider"] == "groq"
    assert any(button.label == "Generate Groq report" for button in at.button)

    ollama_buttons = [b for b in at.button if b.label == "Ollama (local models)"]
    assert len(ollama_buttons) == 1
    ollama_buttons[0].click()
    at.run()

    assert at.session_state["report_provider"] == "ollama"
    labels = [button.label for button in at.button]
    assert "Generate Ollama report" in labels
    assert "Generate Groq report" not in labels
    assert any(widget.label == "Ollama base URL" for widget in at.text_input)
    assert not at.exception
    assert not _page_errors(at)


def test_settings_page_exposes_both_reporting_providers(toy_results):
    at = _app()
    at.session_state["results"] = toy_results
    at.session_state["page"] = "settings"
    at.run()

    assert any(b.label in {"Groq API (hosted)", "Ollama (local models)"} for b in at.button)
    assert any(widget.label == "Ollama base URL" for widget in at.text_input)
    assert any(button.label == "Discover local models" for button in at.button)
    assert any(button.label == "Test local connection" for button in at.button)
    assert not at.exception
