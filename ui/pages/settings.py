"""Analysis configuration Groq"""

from __future__ import annotations

import importlib.util
import json

import streamlit as st

from llm import GroqError, OllamaError, PROVIDERS, make_client
from ui.components import button_group, esc, metric_row, note, page_heading, section
from utils.state import (
    DEFAULT_SETTINGS,
    groq_api_key,
    groq_key_source,
    navigate,
    ollama_base_url,
    ollama_base_url_source,
    ollama_model,
    ollama_model_source,
    report_provider,
)

_SENTIMENT_BACKENDS = {
    "tfidf": "TF-IDF + Logistic Regression (needs labels)",
    "bm25": "BM25 + Logistic Regression (needs labels)",
    "roberta": "RoBERTa (Twitter sentiment)",
    "distilroberta": "DistilRoBERTa / DistilBERT sentiment",
}
_EMOTION_BACKENDS = {
    "lexicon": "Lexicon emotion (fallback)",
    "emoroBERTa": "EmoRoBERTa (GoEmotions)",
    "roberta": "RoBERTa emotion",
}
_TOPIC_METHODS = {
    "lda": "LDA (scikit-learn)",
    "gensim_lda": "LDA (Gensim)",
    "nmf": "NMF (scikit-learn)",
    "bertopic": "BERTopic (embeddings)",
}
_SIMILARITY_METHODS = {
    "tfidf": "TF-IDF cosine similarity",
    "bm25": "Okapi BM25",
    "semantic": "Semantic embeddings + TF-IDF",
}
_TEMPORAL_FREQUENCIES = {
    "auto": "Auto (based on date span)",
    "day": "Daily",
    "week": "Weekly",
    "month": "Monthly",
}

_OPTIONAL_PACKAGES = [
    ("transformers", "RoBERTa, DistilRoBERTa and EmoRoBERTa"),
    ("torch", "PyTorch runtime for transformer models"),
    ("sentence_transformers", "Semantic similarity upgrade"),
    ("bertopic", "BERTopic topic modelling"),
    ("spacy", "spaCy argument parsing"),
    ("rank_bm25", "Reference BM25 implementation"),
    ("fitz", "PyMuPDF (PDF fallback)"),
]

_REPORT_PROVIDER_ERRORS = (GroqError, OllamaError)


def _installed(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except Exception:
        return False


def _option_index(options: dict[str, str], value: str) -> int:
    keys = list(options)
    return keys.index(value) if value in keys else 0


def _save(updates: dict, message: str) -> None:
    settings = dict(st.session_state.get("settings") or {})
    settings.update(updates)
    st.session_state["settings"] = settings
    st.session_state["toast"] = (message, "success")
    st.rerun()


def _restore_defaults() -> None:
    st.session_state["settings"] = dict(DEFAULT_SETTINGS)
    st.session_state["_reset_settings_widgets"] = True
    st.session_state["toast"] = ("All analysis settings were restored to their defaults.", "info")
    st.rerun()


def _consume_widget_reset() -> None:
    """Clear settings widgets"""
    if not st.session_state.pop("_reset_settings_widgets", False):
        return
    for key in list(st.session_state.keys()):
        if str(key).startswith("as_"):
            st.session_state.pop(key, None)


def _render_analysis_form(settings: dict) -> None:
    section("Processing and thresholds", "These values are read from scratch every time the pipeline runs.")
    with st.form("analysis_settings_form"):
        left, right = st.columns(2)
        with left:
            max_rows = int(settings.get("max_rows", 5_000))
            max_args_limit = max(100, max_rows)
            max_args = st.number_input(
                "Argument extraction cap",
                min_value=100,
                max_value=max_args_limit,
                value=min(int(settings.get("max_argument_comments", 1_500)), max_args_limit),
                step=100,
                key="as_max_args",
                help="Argument mining is the slowest stage. Cap it separately for very large datasets.",
            )
            n_topics = st.number_input(
                "Number of topics (0 = automatic)",
                min_value=0,
                max_value=25,
                value=int(settings.get("n_topics", 0)),
                step=1,
                key="as_n_topics",
            )
            top_k = st.number_input(
                "Blind spots to surface",
                min_value=3,
                max_value=20,
                value=int(settings.get("blindspot_top_k", 5)),
                step=1,
                key="as_top_k",
                help="Rare is not automatically important. This is a review shortlist, not a ranking of truth.",
            )

        with right:
            coordination_threshold = st.slider(
                "Similarity threshold",
                min_value=0.50,
                max_value=0.99,
                value=float(settings.get("coordination_threshold", 0.92)),
                step=0.01,
                key="as_coord_threshold",
                help="Higher values are stricter and surface fewer, more similar clusters.",
            )
            min_cluster = st.slider(
                "Minimum cluster size",
                min_value=2,
                max_value=20,
                value=int(settings.get("min_cluster_size", 3)),
                step=1,
                key="as_min_cluster",
            )
            clause_similarity = st.slider(
                "Clause match threshold",
                min_value=0.05,
                max_value=0.80,
                value=float(settings.get("clause_min_similarity", 0.18)),
                step=0.01,
                key="as_clause_similarity",
                help="Minimum similarity before a comment is mapped to a policy clause.",
            )
            temporal_frequency = st.selectbox(
                "Temporal grouping",
                options=list(_TEMPORAL_FREQUENCIES),
                index=_option_index(_TEMPORAL_FREQUENCIES, str(settings.get("temporal_frequency", "auto"))),
                format_func=lambda value: _TEMPORAL_FREQUENCIES.get(value, value),
                key="as_temporal_frequency",
            )

        st.markdown("**Enabled analyses**")
        st.caption("Unavailable modules are skipped automatically when the required columns are missing.")
        modules = [
            ("enable_emotion", "Emotion"),
            ("enable_topics", "Topics"),
            ("enable_constructiveness", "Constructiveness"),
            ("enable_coordination", "Similarity signals"),
            ("enable_arguments", "Arguments"),
            ("enable_clause_mapping", "Clause mapping"),
            ("enable_blindspots", "Blind spots"),
            ("enable_temporal", "Temporal trends"),
        ]
        columns = st.columns(4)
        values: dict[str, bool] = {}
        for index, (key, label) in enumerate(modules):
            with columns[index % 4]:
                values[key] = st.checkbox(
                    label,
                    value=bool(settings.get(key, True)),
                    key=f"as_{key}",
                )

        submitted = st.form_submit_button("Save analysis settings", type="primary", width="stretch")

    if not submitted:
        return
    if int(max_args) > int(max_rows):
        st.error("The argument cap cannot exceed the analysis row cap.")
        return
    updates = {
        "max_rows": int(max_rows),
        "max_argument_comments": int(max_args),
        "n_topics": int(n_topics),
        "blindspot_top_k": int(top_k),
        "coordination_threshold": round(float(coordination_threshold), 2),
        "min_cluster_size": int(min_cluster),
        "clause_min_similarity": round(float(clause_similarity), 2),
        "temporal_frequency": str(temporal_frequency),
        **values,
    }
    _save(updates, "Analysis settings saved. Re-run the analysis to apply them.")


def _render_model_form(settings: dict) -> None:
    has_dataset, has_labels, has_clause = _profile_context()

    section("Models and representations", "Choose the evidence engine. The core pipeline works offline with the defaults.")
    with st.form("model_settings_form"):
        left, right = st.columns(2)
        with left:
            sentiment_backend = st.selectbox(
                "Sentiment backend",
                options=list(_SENTIMENT_BACKENDS),
                index=_option_index(_SENTIMENT_BACKENDS, str(settings.get("sentiment_backend", "tfidf"))),
                format_func=lambda value: _SENTIMENT_BACKENDS.get(value, value),
                key="as_sentiment_backend",
            )
            emotion_backend = st.selectbox(
                "Emotion backend",
                options=list(_EMOTION_BACKENDS),
                index=_option_index(_EMOTION_BACKENDS, str(settings.get("emotion_backend", "lexicon"))),
                format_func=lambda value: _EMOTION_BACKENDS.get(value, value),
                key="as_emotion_backend",
            )
            topic_method = st.selectbox(
                "Topic method",
                options=list(_TOPIC_METHODS),
                index=_option_index(_TOPIC_METHODS, str(settings.get("topic_method", "lda"))),
                format_func=lambda value: _TOPIC_METHODS.get(value, value),
                key="as_topic_method",
            )
        with right:
            similarity_method = st.selectbox(
                "Similarity representation",
                options=list(_SIMILARITY_METHODS),
                index=_option_index(_SIMILARITY_METHODS, str(settings.get("similarity_method", "tfidf"))),
                format_func=lambda value: _SIMILARITY_METHODS.get(value, value),
                key="as_similarity_method",
                help="Used by policy-clause matching; similarity clusters stay lexical. Semantic blends sentence embeddings with TF-IDF and falls back to TF-IDF when embeddings are unavailable.",
            )
            use_classifier = st.checkbox(
                "Blend the seeded constructiveness classifier with transparent heuristics",
                value=bool(settings.get("use_constructiveness_classifier", True)),
                key="as_use_constructiveness_classifier",
            )
            transformer_model = st.text_input(
                "Transformer model override",
                value=str(settings.get("transformer_model") or ""),
                placeholder="leave blank for the built-in default",
                key="as_transformer_model",
                help="Optional HuggingFace checkpoint override for the selected transformer backend.",
            )
            emotion_model = st.text_input(
                "Emotion model override",
                value=str(settings.get("emotion_model") or ""),
                placeholder="leave blank for EmoRoBERTa",
                key="as_emotion_model",
                help="Optional HuggingFace model id for EmoRoBERTa/RoBERTa emotion classification.",
            )

        st.caption(
            "TF-IDF and BM25 sentiment require a sentiment-label column for training. RoBERTa and DistilRoBERTa "
            "can classify comments without labels. EmoRoBERTa is the primary emotion model; lexicon remains its fallback."
        )
        submitted = st.form_submit_button("Save model settings", type="primary", width="stretch")

    if not submitted:
        return
    updates = {
        "sentiment_backend": str(sentiment_backend),
        "emotion_backend": str(emotion_backend),
        "topic_method": str(topic_method),
        "similarity_method": str(similarity_method),
        "use_constructiveness_classifier": bool(use_classifier),
        "transformer_model": transformer_model.strip() or None,
        "emotion_model": emotion_model.strip() or None,
    }
    _save(updates, "Model settings saved. Re-run the analysis to apply them.")

    if has_dataset and not has_labels and sentiment_backend in {"tfidf", "bm25"}:
        note(
            "This dataset has no sentiment-label column, so the selected supervised backend will fall back to a "
            "transformer backend (RoBERTa or DistilRoBERTa). Add a label column "
            "to use tf-idf or BM25, or use the model comparison page for a side-by-side comparison.",
            "warn",
        )
    if not has_clause and settings.get("enable_clause_mapping", True):
        note("Clause mapping is enabled but no policy document or clause column is loaded.", "warn")


def _profile_context() -> tuple[bool, bool, bool]:
    """Has dataset has"""
    profile = st.session_state.get("profile")
    has_dataset = profile is not None
    has_labels = bool(getattr(profile, "sentiment_label_col", None))
    has_clause = bool(getattr(profile, "clause_col", None)) or bool(st.session_state.get("policy_text"))
    return has_dataset, has_labels, has_clause


def _reporting_client(provider: str):
    if provider == "ollama":
        return make_client("ollama", base_url=ollama_base_url(), model=ollama_model() or None)
    return make_client("groq", api_key=groq_api_key(), model=st.session_state.get("groq_model") or None)


def _discover_models(provider: str) -> None:
    name = "Ollama" if provider == "ollama" else "Groq"
    with st.spinner(f"Asking {name} which chat models are available…"):
        try:
            client = _reporting_client(provider)
            models = client.list_models(refresh=True)
            chosen = client.choose_model()
            if provider == "ollama":
                st.session_state["ollama_models"] = models
                st.session_state["ollama_model"] = chosen
            else:
                st.session_state["available_models"] = models
                st.session_state["groq_model"] = chosen
            st.session_state["toast"] = (f"Found {len(models)} chat model(s). Using {chosen}.", "success")
            st.rerun()
        except _REPORT_PROVIDER_ERRORS as exc:
            st.error(exc.user_message())
        except Exception as exc:
            st.error(f"Could not discover models: {type(exc).__name__}: {exc}")


def _test_connection(provider: str) -> None:
    name = "Ollama" if provider == "ollama" else "Groq"
    with st.spinner(f"Testing the {name} connection…"):
        try:
            info = _reporting_client(provider).test_connection()
            st.success(
                f"Connected in {info['latency_seconds']:.2f}s. "
                f"{len(info['models'])} chat model(s) available. Using `{info['chosen']}`."
            )
        except _REPORT_PROVIDER_ERRORS as exc:
            st.error(exc.user_message())
        except Exception as exc:
            st.error(f"Connection test failed: {type(exc).__name__}: {exc}")


def _render_groq_provider() -> None:
    key = groq_api_key()
    source = groq_key_source()

    section("Groq · hosted API", "Optional. Reports are grounded in the evidence bundle and the key stays in this session.")
    if key:
        st.markdown(
            f"Groq key configured · source: <strong>{esc(source)}</strong>",
            unsafe_allow_html=True,
        )
    else:
        note(
            "No Groq key is configured. The deterministic offline report is fully available, and a local Ollama "
            "model can be used instead. A key is only needed for Groq-written summaries.",
            "warn",
        )

    entered = st.text_input(
        "Groq API key",
        type="password",
        key="settings_groq_key_input",
        placeholder="gsk_…",
        help="Held in this Streamlit session only. CivicLens does not write it to disk.",
    )
    c1, c2, c3 = st.columns([1, 1, 1.4])
    with c1:
        if st.button("Save for this session", type="primary", disabled=not entered.strip(), key="settings_save_groq_key"):
            st.session_state["groq_key"] = entered.strip()
            st.session_state["available_models"] = []
            st.session_state["groq_model"] = ""
            st.session_state["toast"] = ("Groq key stored for this session.", "success")
            st.rerun()
    with c2:
        if st.button(
            "Clear session key",
            disabled=not st.session_state.get("groq_key"),
            key="settings_clear_groq_key",
        ):
            st.session_state["groq_key"] = ""
            st.session_state["available_models"] = []
            st.session_state["groq_model"] = ""
            st.session_state["toast"] = ("Session Groq key cleared.", "info")
            st.rerun()
    with c3:
        st.caption("`GROQ_API_KEY` in `.env` or Streamlit secrets is also supported. The key is never displayed again after saving.")

    st.write("")
    c1, c2 = st.columns(2)
    discover_clicked = False
    test_clicked = False
    with c1:
        if st.button("Discover available models", width="stretch", disabled=not bool(key), key="settings_discover_models"):
            discover_clicked = True
    with c2:
        if st.button("Test connection", width="stretch", disabled=not bool(key), key="settings_test_connection"):
            test_clicked = True
    if discover_clicked:
        _discover_models("groq")
    if test_clicked:
        _test_connection("groq")

    models = st.session_state.get("available_models") or []
    if models:
        current = st.session_state.get("groq_model")
        if current not in models:
            current = models[0]
        selected = st.selectbox(
            "Groq model",
            options=models,
            index=models.index(current),
            key="settings_groq_model_select",
            help="Only models reported as available for this key are listed.",
        )
        st.session_state["groq_model"] = selected
    else:
        typed = st.text_input(
            "Groq model (optional)",
            value=st.session_state.get("groq_model", ""),
            placeholder="leave blank to discover a supported chat model",
            key="settings_groq_model_text",
        )
        st.session_state["groq_model"] = typed.strip()

    st.caption(
        "Groq receives a compact evidence bundle — aggregated findings and a few trimmed excerpts — not the raw "
        "uploaded file. Reports are drafts to verify against the dashboard."
    )


def _render_ollama_provider() -> None:
    section("Ollama · local models", "Optional and offline. Uses the Ollama server already running on this machine; no key or new package is needed.")
    st.markdown(
        f"Local Ollama server · URL source: <strong>{esc(ollama_base_url_source())}</strong>",
        unsafe_allow_html=True,
    )
    entered_url = st.text_input(
        "Ollama base URL",
        value=st.session_state.get("ollama_base_url") or "",
        key="settings_ollama_base_url",
        placeholder=ollama_base_url(),
        help="Leave blank to use OLLAMA_BASE_URL or http://localhost:11434.",
    )
    if entered_url.strip() != str(st.session_state.get("ollama_base_url") or ""):
        st.session_state["ollama_base_url"] = entered_url.strip()
        st.session_state["ollama_models"] = []

    c1, c2 = st.columns(2)
    discover_clicked = False
    test_clicked = False
    with c1:
        if st.button("Discover local models", width="stretch", key="settings_ollama_discover_models"):
            discover_clicked = True
    with c2:
        if st.button("Test local connection", width="stretch", key="settings_ollama_test_connection"):
            test_clicked = True
    if discover_clicked:
        _discover_models("ollama")
    if test_clicked:
        _test_connection("ollama")

    models = st.session_state.get("ollama_models") or []
    if models:
        current = st.session_state.get("ollama_model")
        if current not in models:
            current = models[0]
        selected = st.selectbox(
            "Ollama model",
            options=models,
            index=models.index(current),
            key="settings_ollama_model_select",
            help="Only chat models installed on the local server are listed.",
        )
        st.session_state["ollama_model"] = selected
    else:
        typed = st.text_input(
            "Ollama model (optional)",
            value=st.session_state.get("ollama_model", ""),
            placeholder="leave blank to use the first installed chat model",
            key="settings_ollama_model_text",
        )
        st.session_state["ollama_model"] = typed.strip()

    st.caption(
        f"Model source: {ollama_model_source()}. Start Ollama with `ollama serve` and pull a model with "
        "`ollama pull llama3.2`. `OLLAMA_BASE_URL` and `OLLAMA_MODEL` are also read from `.env`. "
        "The evidence stays on this machine."
    )


def _render_reporting() -> None:
    section(
        "Reporting providers",
        "Optional. The analytics pipeline never depends on a language model, and the deterministic offline report always works.",
    )
    button_group(
        "report_provider",
        options=list(PROVIDERS),
        format_func=lambda value: PROVIDERS.get(value, value),
        horizontal=True,
        label="Default provider",
    )
    st.caption("The Report page opens with this provider selected. You can switch there without changing the default.")

    st.write("")
    _render_groq_provider()
    st.write("")
    _render_ollama_provider()


def _render_application() -> None:
    df = st.session_state.get("raw_df")
    results = st.session_state.get("results")
    job = st.session_state.get("analysis_job")
    key = groq_api_key()
    provider = report_provider()
    if provider == "ollama":
        reporting_value, reporting_sub = "Ollama · local", ollama_base_url_source()
    else:
        reporting_value = "Groq · configured" if key else "Groq · offline"
        reporting_sub = groq_key_source()

    section("Session snapshot")
    if isinstance(job, dict):
        analysis_value = "Running"
        analysis_sub = job.get("progress", (0, 1, "Working"))[2]
    elif results is not None:
        analysis_value = "Ready"
        analysis_sub = f"{results.get('n_analyzed', 0):,} rows · {results.get('elapsed_seconds', 0):.1f}s"
    else:
        analysis_value = "Not run"
        analysis_sub = "run from Data & profile"

    metric_row(
        [
            {
                "label": "Dataset",
                "value": f"{len(df):,} rows" if df is not None else "None",
                "sub": st.session_state.get("dataset_name") or "load a file or demo",
            },
            {"label": "Analysis", "value": analysis_value, "sub": analysis_sub},
            {
                "label": "Reporting",
                "value": reporting_value,
                "sub": reporting_sub,
            },
            {
                "label": "Policy",
                "value": "Loaded" if st.session_state.get("policy_text") else "None",
                "sub": st.session_state.get("policy_name") or "clause mapping optional",
            },
        ]
    )

    st.write("")
    section("Run and reset")
    c1, c2, c3 = st.columns(3)
    with c1:
        if st.button("Open the run panel", width="stretch", key="settings_open_run"):
            navigate("data")
            st.rerun()
    with c2:
        if st.button("Reset session…", width="stretch", key="settings_reset_session"):
            st.session_state["show_reset"] = True
            st.session_state["show_exit"] = False
            st.rerun()
    with c3:
        if st.button("Exit CivicLens…", type="primary", width="stretch", key="settings_exit_app"):
            st.session_state["show_exit"] = True
            st.session_state["show_reset"] = False
            st.rerun()

    note(
        "<strong>Exit is a real shutdown.</strong> It terminates the local Streamlit server process, not just the "
        "browser tab. You will need to start CivicLens again from the terminal or launch script. The action is "
        "behind a confirmation dialog.",
        "danger",
    )

    st.write("")
    section("Configuration")
    safe_settings = {key: value for key, value in dict(st.session_state.get("settings") or {}).items()}
    st.download_button(
        "Download settings (.json)",
        data=json.dumps(safe_settings, indent=2, default=str).encode("utf-8"),
        file_name="civiclens_settings.json",
        mime="application/json",
        key="settings_download_json",
    )
    if st.button("Restore all defaults", key="settings_restore_defaults"):
        _restore_defaults()
    st.caption("Restoring defaults does not delete the dataset or existing results; re-run the analysis to apply them.")

    st.write("")
    section("Environment")
    rows = []
    for package, purpose in _OPTIONAL_PACKAGES:
        installed = _installed(package)
        rows.append(
            {
                "Analysis library": package,
                "Used for": purpose,
                "Status": "installed" if installed else "not installed",
            }
        )
    st.dataframe(rows, width="stretch", hide_index=True, height=270)
    st.caption(
        "The core workflow is declared in `requirements.txt`, including the transformer and topic-model libraries. "
        "Sentence-transformer embeddings, BERTopic and spaCy are available as first-class analysis engines. "
        "A missing package is skipped with a warning."
    )

    st.write("")
    note(
        "<strong>Scope reminder.</strong> CivicLens analyses only the feedback that was submitted. It does not infer "
        "the views of non-participants, score representation, or claim that a similarity cluster proves coordination. "
        "Rare concerns are surfaced for human review, not declared important.",
        "info",
    )


def render() -> None:
    _consume_widget_reset()
    settings = dict(st.session_state.get("settings") or DEFAULT_SETTINGS)

    page_heading(
        "Settings",
        "Tune the evidence engines and thresholds, configure Groq or a local Ollama model for this session, "
        "inspect installed analysis libraries, and control the running application.",
        icon="⚙",
    )
    provider = report_provider()
    if provider == "ollama":
        reporting_value, reporting_sub = "Ollama · local", ollama_base_url_source()
    elif groq_api_key():
        reporting_value, reporting_sub = "Groq · configured", groq_key_source()
    else:
        reporting_value, reporting_sub = "Offline fallback", "no Groq key"
    metric_row(
        [
            {
                "label": "Sentiment",
                "value": _SENTIMENT_BACKENDS.get(str(settings.get("sentiment_backend", "tfidf")), "—").split(" (")[0],
                "sub": "next run",
            },
            {
                "label": "Similarity",
                "value": str(settings.get("similarity_method", "tfidf")).upper(),
                "sub": "clusters and clauses",
            },
            {
                "label": "Row cap",
                "value": f"{int(settings.get('max_rows', 5000)):,}",
                "sub": "reproducible sampling above this",
            },
            {
                "label": "Reporting",
                "value": reporting_value,
                "sub": reporting_sub,
            },
        ]
    )
    st.write("")

    tabs = st.tabs(["Analysis", "Models", "Reporting", "Application"])
    with tabs[0]:
        _render_analysis_form(settings)
        has_dataset, _, has_clause = _profile_context()
        if has_dataset and not has_clause and settings.get("enable_clause_mapping", True):
            note(
                "Clause mapping is enabled but no policy document or clause column is loaded. "
                "The pipeline will skip it and record a warning.",
                "warn",
            )
        note(
            "Settings are applied the next time you press <strong>Run the analysis</strong>. Existing results are "
            "kept and labelled with the configuration that produced them.",
            "info",
        )
    with tabs[1]:
        _render_model_form(settings)
        note(
        "Backends fall back safely: a supervised sentiment model without labels falls back to a transformer "
        "backend (RoBERTa or DistilRoBERTa), and an unavailable checkpoint falls back to "
            "tf-idf or BM25 if labels are available. All fallbacks are recorded as warnings.",
            "info",
        )
    with tabs[2]:
        _render_reporting()
    with tabs[3]:
        _render_application()
