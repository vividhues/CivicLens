"""module notes"""

from __future__ import annotations

import os
import threading
import time
from typing import Any

import pandas as pd
import streamlit as st

from utils.data_loader import load_sample_frame, load_sample_policy
from utils.profiler import DatasetProfile, profile_dataframe

PAGES: list[tuple[str, str, str]] = [
    ("workspace", "The workspace", "⌂"),
    ("evidence", "Analysis", "◉"),
    ("home", "Home", "⌂"),
    ("data", "Data & profile", "▤"),
    ("overview", "Sentiment & emotion", "◔"),
    ("topics", "Topics & trends", "◫"),
    ("constructiveness", "Constructiveness", "◎"),
    ("coordination", "Similarity signals", "⬡"),
    ("policy", "Policy clause map", "§"),
    ("arguments", "Arguments", "⇄"),
    ("blindspots", "Blind spots", "◈"),
    ("review_integrity", "Review integrity", "🛡"),
    ("report", "Report", "✦"),
    ("comparison", "Model comparison", "⚖"),
    ("models", "Models", "◫"),
    ("export", "Export", "⇩"),
    ("settings", "Settings", "⚙"),
]

PAGE_TITLES = {key: label for key, label, _ in PAGES}
PAGE_ICONS = {key: icon for key, _, icon in PAGES}

DEFAULT_SETTINGS: dict[str, Any] = {
    "sentiment_backend": "roberta",
    "emotion_backend": "emoroBERTa",
    "similarity_method": "tfidf",
    "topic_method": "lda",
    "n_topics": 0,
    "max_rows": 5_000,
    "max_argument_comments": 1500,
    "coordination_threshold": 0.92,
    "min_cluster_size": 3,
    "clause_min_similarity": 0.18,
    "blindspot_top_k": 5,
    "enable_emotion": True,
    "enable_topics": True,
    "enable_constructiveness": True,
    "enable_coordination": True,
    "enable_arguments": True,
    "enable_clause_mapping": True,
    "enable_blindspots": True,
    "enable_temporal": True,
    "use_constructiveness_classifier": True,
    "temporal_frequency": "auto",
    "transformer_model": None,
    "emotion_model": None,
}

_REQUIRED_KEYS = {
    "page": "home",
    "raw_df": None,
    "dataset_name": "",
    "dataset_meta": {},
    "profile": None,
    "profile_overrides": {},
    "policy_text": "",
    "policy_name": "",
    "historical_texts": None,
    "historical_name": "",
    "historical_sentiment": None,
    "results": None,
    "analysis_job": None,
    "analysis_error": None,
    "settings": dict(DEFAULT_SETTINGS),
    "groq_report": None,
    "groq_report_meta": {},
    "groq_structured": None,
    "groq_key": "",
    "groq_model": "",
    "report_provider": "groq",
    "ollama_base_url": "",
    "ollama_model": "",
    "ollama_models": [],
    "show_exit": False,
    "show_reset": False,
    "theme": "light",
    "toast": None,
    "last_upload_signature": None,
}


_ENV_LOADED = False


def _load_env_file() -> None:
    """Load env once"""
    global _ENV_LOADED
    if _ENV_LOADED:
        return
    _ENV_LOADED = True
    try:
        from dotenv import load_dotenv

        load_dotenv(override=False)
    except Exception:
        pass


def init_state() -> None:
    _load_env_file()
    for key, value in _REQUIRED_KEYS.items():
        if key not in st.session_state:
            st.session_state[key] = value.copy() if isinstance(value, (dict, list)) else value
    if not st.session_state.get("settings"):
        st.session_state["settings"] = dict(DEFAULT_SETTINGS)
    # Fill settings added
    for key, value in DEFAULT_SETTINGS.items():
        st.session_state["settings"].setdefault(key, value)


def navigate(page: str) -> None:
    if page not in PAGE_TITLES:
        page = "workspace"
    st.session_state["page"] = page


def refresh_profile() -> DatasetProfile | None:
    df = st.session_state.get("raw_df")
    if df is None:
        st.session_state["profile"] = None
        return None
    profile = profile_dataframe(
        df,
        source_name=st.session_state.get("dataset_name", ""),
        policy_text=st.session_state.get("policy_text") or None,
        has_historical=bool(st.session_state.get("historical_texts")),
    )
    overrides = st.session_state.get("profile_overrides") or {}
    if overrides:
        from utils.profiler import apply_overrides

        profile = apply_overrides(
            profile,
            overrides,
            policy_text=st.session_state.get("policy_text") or None,
            has_historical=bool(st.session_state.get("historical_texts")),
        )
    st.session_state["profile"] = profile
    return profile


def set_dataset(df: pd.DataFrame, name: str, meta: dict | None = None) -> DatasetProfile | None:
    st.session_state["raw_df"] = df
    st.session_state["dataset_name"] = name
    st.session_state["dataset_meta"] = meta or {}
    st.session_state["profile_overrides"] = {}
    clear_analysis()
    return refresh_profile()


def clear_analysis() -> None:
    st.session_state["results"] = None
    st.session_state["analysis_job"] = None
    st.session_state["analysis_error"] = None
    st.session_state["groq_report"] = None
    st.session_state["groq_report_meta"] = {}
    st.session_state["groq_structured"] = None


def set_policy(text: str, name: str = "Pasted policy") -> DatasetProfile | None:
    st.session_state["policy_text"] = text or ""
    st.session_state["policy_name"] = name if text else ""
    clear_analysis()
    return refresh_profile()


def set_historical(texts: list[str] | None, name: str = "", sentiments: list[str] | None = None) -> DatasetProfile | None:
    st.session_state["historical_texts"] = texts
    st.session_state["historical_name"] = name if texts else ""
    st.session_state["historical_sentiment"] = sentiments
    clear_analysis()
    return refresh_profile()


def load_demo() -> None:
    df = load_sample_frame("civic_feedback")
    policy = load_sample_policy()
    st.session_state["policy_text"] = policy
    st.session_state["policy_name"] = "civic_policy.txt"
    st.session_state["historical_texts"] = None
    st.session_state["historical_name"] = ""
    st.session_state["historical_sentiment"] = None
    set_dataset(df, "civic_feedback.csv", {"kind": "sample"})
    navigate("data")


def has_results() -> bool:
    return st.session_state.get("results") is not None


def get_results() -> dict | None:
    return st.session_state.get("results")


def start_job(df: pd.DataFrame, text_col: str, profile: DatasetProfile, policy_text: str | None, config: dict) -> dict:
    """Start pipeline background"""
    from analysis.pipeline import run_pipeline

    job: dict[str, Any] = {
        "thread": None,
        "cancel": threading.Event(),
        "progress": (0, 1, "Starting"),
        "result": None,
        "error": None,
        "cancelled": False,
        "started": time.time(),
    }

    def progress_callback(completed: int, total: int, label: str) -> None:
        job["progress"] = (completed, total, label)

    def should_cancel() -> bool:
        return bool(job["cancel"].is_set())

    def target() -> None:
        from analysis.pipeline import AnalysisCancelled

        try:
            job["result"] = run_pipeline(
                df,
                text_col,
                profile,
                policy_text=policy_text,
                config=config,
                progress_cb=progress_callback,
                should_cancel=should_cancel,
            )
        except AnalysisCancelled:
            job["cancelled"] = True
            job["error"] = "Analysis stopped by the user."
        except Exception as exc:  # Surface readable message
            job["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            job["finished"] = True

    thread = threading.Thread(target=target, name="civiclens-analysis", daemon=True)
    job["thread"] = thread
    thread.start()
    st.session_state["analysis_job"] = job
    st.session_state["analysis_error"] = None
    return job


def groq_api_key() -> str:
    key = st.session_state.get("groq_key") or ""
    if key:
        return key.strip()
    return secret_api_key()


def groq_key_source() -> str:
    if st.session_state.get("groq_key"):
        return "entered this session"
    if (os.getenv("GROQ_API_KEY") or "").strip():
        return ".env / environment"
    try:
        if "GROQ_API_KEY" in st.secrets:  # type: ignore[operator]
            return "Streamlit secrets"
    except Exception:
        pass
    return "not configured"


def secret_api_key() -> str:
    key = (os.getenv("GROQ_API_KEY") or "").strip()
    if key:
        return key
    try:
        return str(st.secrets.get("GROQ_API_KEY", "")).strip()
    except Exception:
        return ""


DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"


def report_provider() -> str:
    """Selected reporting provider"""
    provider = str(st.session_state.get("report_provider") or "groq").strip().lower()
    return provider if provider in {"groq", "ollama"} else "groq"


def ollama_base_url() -> str:
    """Session value first"""
    value = str(st.session_state.get("ollama_base_url") or "").strip()
    if not value:
        value = (os.getenv("OLLAMA_BASE_URL") or "").strip()
    return value or DEFAULT_OLLAMA_BASE_URL


def ollama_base_url_source() -> str:
    if str(st.session_state.get("ollama_base_url") or "").strip():
        return "entered this session"
    if (os.getenv("OLLAMA_BASE_URL") or "").strip():
        return ".env / environment"
    return "local default"


def ollama_model() -> str:
    value = str(st.session_state.get("ollama_model") or "").strip()
    if value:
        return value
    return (os.getenv("OLLAMA_MODEL") or "").strip()


def ollama_model_source() -> str:
    if str(st.session_state.get("ollama_model") or "").strip():
        return "selected this session"
    if (os.getenv("OLLAMA_MODEL") or "").strip():
        return ".env / environment"
    return "auto-discover"
