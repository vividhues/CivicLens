"""Process session controls."""

from __future__ import annotations

import os
import signal
import threading
import time

import streamlit as st

from utils.state import clear_analysis

PID_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".civiclens.pid")


def _write_pid() -> None:
    try:
        with open(PID_FILE, "w", encoding="utf-8") as handle:
            handle.write(str(os.getpid()))
    except OSError:
        pass


def _read_pid() -> int | None:
    try:
        with open(PID_FILE, "r", encoding="utf-8-sig") as handle:
            text = handle.read().strip()
        return int(text) if text else None
    except (OSError, ValueError):
        return None


def ensure_pid_file() -> None:
    """Record server process."""
    if os.environ.get("CIVICLENS_DISABLE_PID_FILE") == "1":
        return
    if _read_pid() == os.getpid():
        return
    _write_pid()


def _clear_pid_file() -> None:
    """Remove pid file."""
    if _read_pid() != os.getpid():
        return
    try:
        os.remove(PID_FILE)
    except OSError:
        pass


def reset_session(keep_dataset: bool = False) -> None:
    """Clear analysis results."""
    clear_analysis()
    for key in (
        "analysis_job",
        "groq_report",
        "groq_structured",
        "groq_report_meta",
        "evidence_bundle",
        "bench_sentiment",
        "bench_retrieval",
        "available_models",
        "ollama_models",
    ):
        st.session_state.pop(key, None)
    if not keep_dataset:
        for key in (
            "raw_df",
            "dataset_name",
            "dataset_meta",
            "profile",
            "profile_overrides",
            "policy_text",
            "policy_name",
            "historical_texts",
            "historical_name",
            "historical_sentiment",
            "last_upload_signature",
            "policy_upload_signature",
            "historical_upload_signature",
        ):
            st.session_state.pop(key, None)
        # Upload widgets cleared
        # Are instantiated
        # Opened page owns
        st.session_state["_clear_upload_widgets"] = True
    st.session_state["show_reset"] = False


def _terminate(delay: float = 0.8) -> None:
    time.sleep(max(0.0, delay))
    pid = os.getpid()
    _clear_pid_file()
    try:
        # Windows os.kill SIGTERM
        # POSIX lets Streamlit
        os.kill(pid, signal.SIGTERM)
        # Give Streamlit moment
        time.sleep(2.0)
    except Exception:
        pass
    os._exit(0)


def request_shutdown(delay: float = 0.8) -> None:
    """Kill Streamlit server."""
    _write_pid()
    threading.Thread(target=_terminate, args=(delay,), name="civiclens-shutdown", daemon=True).start()


