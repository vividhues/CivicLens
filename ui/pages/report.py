"""module notes"""

from __future__ import annotations

import json

import streamlit as st

from utils.theme import FAINT, MUTED

from llm import (
    GroqError,
    OllamaError,
    PROVIDERS,
    REPORT_TYPES,
    build_evidence_bundle,
    build_local_report,
    evidence_to_text,
    make_client,
)
from ui.components import (
    button_group,
    empty_state,
    esc,
    metric_row,
    note,
    page_heading,
    section,
)
from utils.state import (
    get_results,
    groq_api_key,
    groq_key_source,
    has_results,
    ollama_base_url,
    ollama_base_url_source,
    ollama_model,
    report_provider,
)
_REPORT_CHOICES = list(REPORT_TYPES.keys())
_PROVIDER_ERRORS = (GroqError, OllamaError)
_PROVIDER_NAMES = {"groq": "Groq", "ollama": "Ollama"}


def _provider_name(provider: str | None = None) -> str:
    return _PROVIDER_NAMES.get(provider or report_provider(), "Model")


def _client():
    provider = report_provider()
    if provider == "ollama":
        return make_client(
            "ollama",
            base_url=ollama_base_url(),
            model=ollama_model() or None,
        )
    return make_client(
        "groq",
        api_key=groq_api_key(),
        model=st.session_state.get("groq_model") or None,
    )


def _provider_ready() -> bool:
    return bool(groq_api_key()) if report_provider() == "groq" else True


def _store_report(text: str, meta: dict) -> None:
    st.session_state["groq_report"] = text
    st.session_state["groq_report_meta"] = meta


def _render_provider_panel() -> None:
    provider = report_provider()
    provider_label = _provider_name(provider)
    if provider == "groq":
        key = groq_api_key()
        source = groq_key_source()
        if key:
            st.markdown(
                f"Groq configured · key source: <strong>{esc(source)}</strong>",
                unsafe_allow_html=True,
            )
        else:
            note(
                "No Groq API key is configured. You can still generate the deterministic offline evidence report "
                "below, use a local Ollama model instead, or add a key here. Keys are kept in this session only.",
                "warn",
            )
        with st.expander("Connect to Groq", expanded=not bool(key)):
            entered = st.text_input("Groq API key", type="password", key="groq_key_input", placeholder="gsk_…")
            c1, c2, c3 = st.columns([1, 1, 1.4])
            with c1:
                if st.button("Use key", key="use_groq_key", disabled=not entered.strip()):
                    st.session_state["groq_key"] = entered.strip()
                    st.session_state["available_models"] = []
                    st.session_state["toast"] = ("Groq key stored for this session.", "success")
                    st.rerun()
            with c2:
                if st.button("Clear key", key="clear_groq_key", disabled=not st.session_state.get("groq_key")):
                    st.session_state["groq_key"] = ""
                    st.session_state["available_models"] = []
                    st.session_state["toast"] = ("Session key cleared.", "info")
                    st.rerun()
            with c3:
                st.caption(".env and Streamlit secrets are also supported. Settings has the same controls.")
    else:
        st.markdown(
            f"Ollama · local · URL source: <strong>{esc(ollama_base_url_source())}</strong>",
            unsafe_allow_html=True,
        )
        with st.expander("Connect to Ollama", expanded=True):
            entered_url = st.text_input(
                "Ollama base URL",
                value=st.session_state.get("ollama_base_url") or "",
                key="ollama_base_url_input",
                placeholder=ollama_base_url(),
                help="Leave blank to use OLLAMA_BASE_URL or http://localhost:11434.",
            )
            if entered_url.strip() != str(st.session_state.get("ollama_base_url") or ""):
                st.session_state["ollama_base_url"] = entered_url.strip()
                st.session_state["ollama_models"] = []
            st.caption(
                "Run `ollama serve` on this machine and pull a model such as `ollama pull llama3.2`. "
                "No API key is used and the evidence never leaves the local machine."
            )

    with st.expander("Connection", expanded=False):
        c1, c2 = st.columns([1, 1])
        discover_clicked = False
        test_clicked = False
        with c1:
            if st.button("Discover models", key="discover_models", disabled=not _provider_ready()):
                discover_clicked = True
        with c2:
            if st.button("Test connection", key="test_connection", disabled=not _provider_ready()):
                test_clicked = True
        if discover_clicked:
            _discover_models()
        if test_clicked:
            _test_connection()


def _discover_models() -> None:
    provider = report_provider()
    name = _provider_name(provider)
    if provider == "groq" and not groq_api_key():
        return
    with st.spinner(f"Asking {name} which chat models are available…"):
        try:
            client = _client()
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
        except _PROVIDER_ERRORS as exc:
            st.error(exc.user_message())
        except Exception as exc:
            st.error(f"Could not discover models: {type(exc).__name__}: {exc}")


def _test_connection() -> None:
    provider = report_provider()
    name = _provider_name(provider)
    with st.spinner(f"Testing the {name} connection…"):
        try:
            info = _client().test_connection()
            st.success(
                f"Connected in {info['latency_seconds']:.2f}s. "
                f"{len(info['models'])} chat model(s) available. Using `{info['chosen']}`."
            )
        except _PROVIDER_ERRORS as exc:
            st.error(exc.user_message())
        except Exception as exc:
            st.error(f"Connection test failed: {type(exc).__name__}: {exc}")


def _generate(report_type: str, question: str, audience: str, *, stream: bool = False) -> None:
    provider = report_provider()
    name = _provider_name(provider)
    bundle = st.session_state.get("evidence_bundle")
    if bundle is None:
        bundle = build_evidence_bundle(get_results())
    client = _client()
    stored = False
    try:
        with st.spinner(f"{name} is writing from the structured evidence…"):
            result = client.generate_report(
                bundle=bundle,
                report_type=report_type,
                question=question or None,
                audience=audience,
                model=(
                    st.session_state.get("ollama_model") or ollama_model() or None
                    if provider == "ollama"
                    else st.session_state.get("groq_model") or None
                ),
                stream=stream,
            )
        _store_report(
            result.text,
            {
                "backend": provider,
                "model": result.model,
                "report_type": report_type,
                "latency_seconds": result.latency_seconds,
                "usage": result.usage,
                "warnings": result.warnings,
                "finish_reason": result.finish_reason,
                "question": question,
            },
        )
        st.session_state["toast"] = (f"{name} report generated.", "success")
        stored = True
    except _PROVIDER_ERRORS as exc:
        st.error(exc.user_message())
        note("No report was stored. Try again or use the offline report.", "warn")
    except Exception as exc:
        st.error(f"{name} reporting failed: {type(exc).__name__}: {exc}")
    if stored:
        st.rerun()


def _generate_structured(report_type: str, question: str) -> None:
    provider = report_provider()
    name = _provider_name(provider)
    bundle = st.session_state.get("evidence_bundle")
    if bundle is None:
        bundle = build_evidence_bundle(get_results())
    client = _client()
    stored = False
    try:
        with st.spinner(f"{name} is assembling a structured brief…"):
            payload, result = client.generate_structured_report(
                bundle=bundle,
                report_type=report_type,
                question=question or None,
                model=(
                    st.session_state.get("ollama_model") or ollama_model() or None
                    if provider == "ollama"
                    else st.session_state.get("groq_model") or None
                ),
            )
        st.session_state["groq_structured"] = payload
        _store_report(
            json.dumps(payload, ensure_ascii=False, indent=2),
            {
                "backend": f"{provider}-json",
                "model": result.model,
                "report_type": report_type,
                "latency_seconds": result.latency_seconds,
                "usage": result.usage,
                "warnings": result.warnings,
                "question": question,
            },
        )
        st.session_state["toast"] = ("Structured brief generated.", "success")
        stored = True
    except _PROVIDER_ERRORS as exc:
        st.error(exc.user_message())
    except Exception as exc:
        st.error(f"Structured generation failed: {type(exc).__name__}: {exc}")
    if stored:
        st.rerun()


def _offline_report(report_type: str) -> None:
    bundle = st.session_state.get("evidence_bundle")
    if bundle is None:
        bundle = build_evidence_bundle(get_results())
    text = build_local_report(bundle, report_type)
    _store_report(
        text,
        {
            "backend": "offline",
            "model": "deterministic template",
            "report_type": report_type,
            "latency_seconds": 0.0,
            "usage": {},
            "warnings": ["This report was generated without a language model; it contains only pipeline evidence."],
        },
    )
    st.session_state["toast"] = ("Offline evidence report generated.", "success")
    st.rerun()


def _render_structured(payload: dict) -> None:
    title = payload.get("title")
    if title:
        st.markdown(f"### {title}")
    summary = payload.get("executive_summary")
    if summary:
        st.markdown(summary)
    findings = payload.get("key_findings")
    if isinstance(findings, list) and findings:
        section("Key findings")
        for item in findings:
            if not isinstance(item, dict):
                st.markdown(f"- {item}")
                continue
            st.markdown(
                f"""<div class="cl-card" style="margin-bottom:10px">
<div style="font-weight:500;margin-bottom:5px">{esc(item.get('finding', ''))}</div>
<div style="color:{MUTED};font-size:0.82rem;line-height:1.6">{esc(item.get('evidence', ''))}</div>
<div style="margin-top:8px;font-size:0.68rem;letter-spacing:0.05em;text-transform:uppercase;color:{FAINT}">Confidence: {esc(item.get('confidence', 'n/a'))} · Caveat: {esc(item.get('caveat', 'n/a'))}</div>
</div>""",
                unsafe_allow_html=True,
            )
    priorities = payload.get("clause_priorities")
    if isinstance(priorities, list) and priorities:
        section("Clause priorities")
        import pandas as pd

        st.dataframe(pd.DataFrame([item for item in priorities if isinstance(item, dict)]), width="stretch")
    blind = payload.get("potential_blind_spots")
    if isinstance(blind, list) and blind:
        section("Potential blind spots")
        for item in blind:
            if isinstance(item, dict):
                st.markdown(f"- **{item.get('theme', '')}** — {item.get('why_surfaced', '')} *Caution: {item.get('caution', '')}*")
            else:
                st.markdown(f"- {item}")
    for key, label in (("coordination_notes", "Coordination notes"), ("limitations", "Limitations"), ("review_questions", "Review questions")):
        values = payload.get(key)
        if isinstance(values, list) and values:
            section(label)
            for value in values:
                st.markdown(f"- {value}")
    with st.expander("Raw JSON"):
        st.code(json.dumps(payload, ensure_ascii=False, indent=2), language="json")


def _backend_label(value: str) -> str:
    if value == "offline":
        return "offline template"
    if value.endswith("-json"):
        return f"{_provider_name(value[:-5])} · structured JSON"
    return _provider_name(value)


def render() -> None:
    if not has_results():
        empty_state(
            "Run the analysis first",
            "The reporting layer explains structured evidence produced by the local pipeline. Load a dataset and run the analysis to continue.",
            icon="✦",
            cta="Go to Data & profile",
            page="data",
        )
        return

    results = get_results()
    bundle = build_evidence_bundle(results)
    st.session_state["evidence_bundle"] = bundle
    evidence_text = evidence_to_text(bundle)

    page_heading(
        "Report",
        "The analytics pipeline finds the evidence; a reporting model explains it. Use hosted Groq, a local Ollama "
        "model, or the deterministic offline template. Nothing is sent except the compact structured bundle below.",
        icon="✦",
    )
    metric_row(
        [
            {"label": "Evidence size", "value": f"{len(evidence_text):,}", "sub": "characters in the prompt bundle"},
            {"label": "Rows represented", "value": f"{results.get('n_analyzed', 0):,}", "sub": "aggregated, not raw upload"},
            {"label": "Warnings carried", "value": f"{len(bundle.get('warnings', [])):,}", "sub": "ethical and method notes"},
            {"label": "Reporting backend", "value": f"{_provider_name()} + offline", "sub": "fallback always available"},
        ]
    )
    st.write("")

    section("Reporting provider", "Groq is hosted; Ollama runs on this machine. Both are optional and neither changes the analysis.")
    button_group(
        "report_provider",
        options=list(PROVIDERS),
        format_func=lambda value: PROVIDERS.get(value, value),
        horizontal=True,
        label="Provider",
    )
    _render_provider_panel()

    st.write("")
    section("Report settings")
    left, right = st.columns([1, 1])
    with left:
        report_type = st.selectbox("Report type", _REPORT_CHOICES, index=0, key="report_type_select")
        st.caption(REPORT_TYPES[report_type]["description"])
        audience = st.text_input("Audience", value="policy analysts and decision-makers", key="report_audience")
    with right:
        question = st.text_area(
            "Specific question (optional)",
            key="report_question",
            height=104,
            placeholder="e.g. Which clause needs the most urgent review, and what evidence would help verify the concern?",
        )
        st.caption("The question is answered only from the evidence bundle. Missing evidence is reported as missing.")

    st.write("")
    provider = report_provider()
    name = _provider_name(provider)
    enabled = _provider_ready()
    c1, c2, c3 = st.columns([1.2, 1.2, 1])
    generate_clicked = False
    offline_clicked = False
    structured_clicked = False
    with c1:
        if st.button(f"Generate {name} report", type="primary", width="stretch", disabled=not enabled):
            generate_clicked = True
    with c2:
        if st.button("Generate offline evidence report", width="stretch"):
            offline_clicked = True
    with c3:
        if st.button("Structured JSON brief", width="stretch", disabled=not enabled):
            structured_clicked = True
    if generate_clicked:
        _generate(report_type, question, audience)
    if offline_clicked:
        _offline_report(report_type)
    if structured_clicked:
        _generate_structured(report_type, question)
    st.caption(
        "The offline report is deterministic and uses no external service. Compare it with a model-written version "
        "to see what the model adds."
    )

    report = st.session_state.get("groq_report")
    meta = st.session_state.get("groq_report_meta") or {}
    structured = st.session_state.get("groq_structured")
    if report:
        st.write("")
        section("Report", f"{meta.get('report_type', '')} · {_backend_label(str(meta.get('backend', '')))}")
        backend = str(meta.get("backend", ""))
        if backend == "offline":
            note("This is the deterministic offline report. No language model was called.", "info")
        else:
            usage = meta.get("usage") or {}
            token_text = (
                f" · {usage.get('total_tokens', 0)} tokens"
                if usage.get("total_tokens") is not None
                else ""
            )
            st.caption(
                f"Model: {meta.get('model', 'n/a')} · latency {meta.get('latency_seconds', 0):.2f}s{token_text} · "
                "generated from the evidence bundle only"
            )
        if backend.endswith("-json") and structured:
            _render_structured(structured)
        else:
            with st.container(border=True):
                st.markdown(report)
        st.download_button(
            "Download report (.md)",
            data=report.encode("utf-8"),
            file_name=f"civiclens_report_{meta.get('backend', 'report')}.md",
            mime="text/markdown",
            key="download_markdown_report",
        )
        if meta.get("warnings"):
            with st.expander("Generation warnings"):
                for warning in meta["warnings"]:
                    st.markdown(f"- {warning}")

    st.write("")
    with st.expander("Inspect the evidence bundle", expanded=False):
        st.caption(
            "Representative comments are trimmed, and only aggregated findings plus a small number of excerpts are "
            "included. The full raw dataset is never sent to Groq, and an Ollama model runs locally."
        )
        st.json(bundle)
        st.download_button(
            "Download evidence bundle (.json)",
            data=json.dumps(bundle, ensure_ascii=False, indent=2, default=str).encode("utf-8"),
            file_name="civiclens_evidence_bundle.json",
            mime="application/json",
            key="download_evidence_bundle",
        )

