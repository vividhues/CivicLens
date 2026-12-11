"""module notes"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from llm import (
    GroqError,
    OllamaError,
    PROVIDERS,
    build_evidence_bundle,
    make_client,
)
from ui.components import (
    button_group,
    comment_block,
    download_frame,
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
from utils.theme import (
    ACCENT,
    BRONZE,
    GOLD,
    INK,
    INK_SCALE,
    MUTED,
    PRIMARY,
    SENTIMENT_COLORS,
    TEXT,
    apply_plotly_theme,
)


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


def _store_briefing(text: str, meta: dict) -> None:
    st.session_state["review_integrity_briefing"] = text
    st.session_state["review_integrity_briefing_meta"] = meta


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
                "No Groq API key is configured. You can still generate the deterministic offline briefing below, "
                "use a local Ollama model instead, or add a key here. Keys are kept in this session only.",
                "warn",
            )
        with st.expander("Connect to Groq", expanded=not bool(key)):
            entered = st.text_input("Groq API key", type="password", key="integrity_groq_key", placeholder="gsk_…")
            c1, c2, c3 = st.columns([1, 1, 1.4])
            with c1:
                if st.button("Use key", key="integrity_use_groq_key", disabled=not entered.strip()):
                    st.session_state["groq_key"] = entered.strip()
                    st.session_state["available_models"] = []
                    st.session_state["toast"] = ("Groq key stored for this session.", "success")
                    st.rerun()
            with c2:
                if st.button(
                    "Clear key",
                    key="integrity_clear_groq_key",
                    disabled=not st.session_state.get("groq_key"),
                ):
                    st.session_state["groq_key"] = ""
                    st.session_state["available_models"] = []
                    st.session_state["toast"] = ("Session key cleared.", "info")
                    st.rerun()
            with c3:
                st.caption(".env and Streamlit secrets are also supported.")
    else:
        st.markdown(
            f"Ollama · local · URL source: <strong>{esc(ollama_base_url_source())}</strong>",
            unsafe_allow_html=True,
        )
        with st.expander("Connect to Ollama", expanded=True):
            entered_url = st.text_input(
                "Ollama base URL",
                value=st.session_state.get("ollama_base_url") or "",
                key="integrity_ollama_base_url",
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


    with st.expander(f"{provider_label} model", expanded=False):
        c1, c2, c3 = st.columns([1, 1, 1.4])
        discover_clicked = False
        test_clicked = False
        with c1:
            if st.button("Discover models", key="integrity_discover_models", disabled=not _provider_ready()):
                discover_clicked = True
        with c2:
            if st.button("Test connection", key="integrity_test_connection", disabled=not _provider_ready()):
                test_clicked = True
        with c3:
            if provider == "groq":
                models = st.session_state.get("available_models") or []
                current = st.session_state.get("groq_model")
                if models:
                    if current not in models:
                        current = models[0]
                    selected = st.selectbox("Model", models, index=models.index(current), key="integrity_groq_model")
                    st.session_state["groq_model"] = selected
                else:
                    typed = st.text_input(
                        "Model (blank = auto-discover)",
                        value=st.session_state.get("groq_model", ""),
                        key="integrity_groq_model_text",
                        placeholder="leave blank",
                    )
                    st.session_state["groq_model"] = typed.strip()
            else:
                models = st.session_state.get("ollama_models") or []
                current = st.session_state.get("ollama_model")
                if models:
                    if current not in models:
                        current = models[0]
                    selected = st.selectbox("Model", models, index=models.index(current), key="integrity_ollama_model")
                    st.session_state["ollama_model"] = selected
                else:
                    typed = st.text_input(
                        "Model (blank = auto-discover)",
                        value=st.session_state.get("ollama_model", ""),
                        key="integrity_ollama_model_text",
                        placeholder="leave blank",
                    )
                    st.session_state["ollama_model"] = typed.strip()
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


def _cluster_sentiment(df: pd.DataFrame, cluster_id) -> dict:
    mask = df["coordination_cluster"] == cluster_id
    subset = df[mask]
    if subset.empty:
        return {"size": 0, "negative_pct": 0.0, "dominant": "neutral"}
    labels = subset["sentiment_label"].value_counts()
    total = len(subset)
    return {
        "size": total,
        "negative_pct": round(float(labels.get("negative", 0)) / total * 100, 1),
        "dominant": str(labels.idxmax()) if len(labels) else "neutral",
    }


def _potential_spam_clusters(df: pd.DataFrame, clusters: list[dict]) -> list[dict]:
    """potential spam clusters"""
    flagged = []
    for cluster in clusters or []:
        size = int(cluster.get("size") or 0)
        if size < 3:
            continue
        sentiment = _cluster_sentiment(df, cluster.get("cluster_id"))
        unique_authors = int(cluster.get("unique_authors") or 0)
        author_concentration = (unique_authors / size) if size else 1.0
        if float(cluster.get("time_concentration") or 0) >= 0.5:
            flagged.append(
                {
                    **cluster,
                    "negative_pct": sentiment["negative_pct"],
                    "dominant_sentiment": sentiment["dominant"],
                    "author_concentration": round(author_concentration, 2),
                }
            )
    return flagged


def _identical_text_bursts(df: pd.DataFrame, min_size: int = 3, limit: int = 10) -> list[dict]:
    """identical text bursts"""
    if "analysis_text" not in df.columns:
        return []
    counts = df["analysis_text"].astype(str).str.strip().str.lower().value_counts()
    bursts = counts[counts >= min_size].head(limit)
    return [{"text": str(text)[:160], "count": int(count)} for text, count in bursts.items()]


def _generate(question: str) -> None:
    provider = report_provider()
    name = _provider_name(provider)
    results = get_results()
    bundle = build_evidence_bundle(results)
    client = _client()
    model = (
        st.session_state.get("ollama_model") or ollama_model() or None
        if provider == "ollama"
        else st.session_state.get("groq_model") or None
    )
    try:
        with st.spinner(f"{name} is reviewing the evidence…"):
            result = client.generate_report(
                bundle=bundle,
                report_type="Executive briefing",
                question=question,
                audience="product and policy reviewers",
                model=model,
            )
        _store_briefing(
            result.text,
            {
                "backend": provider,
                "model": result.model,
                "latency_seconds": result.latency_seconds,
                "usage": result.usage,
                "warnings": result.warnings,
                "question": question,
            },
        )
        st.session_state["toast"] = (f"{name} integrity briefing generated.", "success")
        st.rerun()
    except _PROVIDER_ERRORS as exc:
        st.error(exc.user_message())
        note("No briefing was stored. Try again or use the offline briefing.", "warn")
    except Exception as exc:
        st.error(f"{name} briefing failed: {type(exc).__name__}: {exc}")


def _offline_briefing(results: dict, df: pd.DataFrame, spam_clusters: list[dict]) -> str:
    summary = results.get("summary", {})
    sentiment = summary.get("sentiment") or {}
    constructiveness = summary.get("constructiveness") or {}
    coordination = summary.get("coordination") or {}
    counts = sentiment.get("counts") or {}
    percentages = sentiment.get("percentages") or {}
    dominant = sentiment.get("dominant", "neutral")
    mean_polarity = sentiment.get("mean_polarity", 0.0)

    lines: list[str] = []
    lines.append("# Review integrity briefing (offline template)")
    lines.append("")
    lines.append("This is a deterministic summary of the local analysis. No language model was called.")
    lines.append("")

    lines.append("## General consensus")
    lines.append(
        f"- Dominant sentiment: **{dominant}** (mean polarity {mean_polarity:+.2f})."
    )
    lines.append(
        f"- {counts.get('positive', 0)} positive · {counts.get('neutral', 0)} neutral · "
        f"{counts.get('negative', 0)} negative comments."
    )
    lines.append(
        f"- Shares: {percentages.get('positive', 0):.1f}% positive · {percentages.get('neutral', 0):.1f}% neutral · "
        f"{percentages.get('negative', 0):.1f}% negative."
    )
    lines.append("")

    lines.append("## Potential rating-tanking spam signals")
    n_clusters = coordination.get("n_clusters", 0)
    flagged = coordination.get("flagged_comments", 0)
    lines.append(
        f"- The similarity analysis found {n_clusters} cluster(s), covering {flagged} comment(s) "
        f"({coordination.get('pct_flagged', 0):.1f}% of analysed comments)."
    )
    if spam_clusters:
        lines.append(
            f"- {len(spam_clusters)} cluster(s) look suspicious for a coordinated negative campaign: "
            "predominantly negative, tightly concentrated in time, and driven by relatively few authors."
        )
        for cluster in spam_clusters[:6]:
            lines.append(
                f"  - Cluster #{cluster.get('cluster_id')}: {cluster.get('size')} comments, "
                f"{cluster.get('negative_pct'):.1f}% negative, {cluster.get('unique_authors')} distinct authors, "
                f"time concentration {float(cluster.get('time_concentration') or 0):.2f}."
            )
    else:
        lines.append("- No cluster met the heuristic for a likely coordinated negative campaign.")
    lines.append("Similar wording is a prompt to look closer.")
    lines.append("")

    lines.append("## Constructive criticism")
    lines.append(
        f"- {constructiveness.get('constructive', 0)} constructive and {constructiveness.get('low_information', 0)} "
        f"low-information comments ({constructiveness.get('constructive_pct', 0):.1f}% constructive)."
    )
    lines.append(
        f"- {constructiveness.get('constructive_negative', 0)} negative comments were nonetheless constructive: "
        "these contain reasons, alternatives or trade-offs and are worth acting on."
    )
    lines.append("")
    return "\n".join(lines)


def _offline_briefing_button(results: dict, df: pd.DataFrame, spam_clusters: list[dict]) -> None:
    text = _offline_briefing(results, df, spam_clusters)
    _store_briefing(
        text,
        {
            "backend": "offline",
            "model": "deterministic template",
            "latency_seconds": 0.0,
            "usage": {},
            "warnings": ["This briefing was generated without a language model; it contains only pipeline evidence."],
        },
    )
    st.session_state["toast"] = ("Offline integrity briefing generated.", "success")
    st.rerun()


def _render_briefing(briefing: str, meta: dict) -> None:
    backend = str(meta.get("backend", ""))
    if backend == "offline":
        note("This is the deterministic offline briefing. No language model was called.", "info")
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
    with st.container(border=True):
        st.markdown(briefing)
    st.download_button(
        "Download briefing (.md)",
        data=briefing.encode("utf-8"),
        file_name=f"civiclens_review_integrity_{backend}.md",
        mime="text/markdown",
        key="download_integrity_briefing",
    )


def render() -> None:
    if not has_results():
        empty_state(
            "Run the analysis first",
            "Review integrity combines similarity clusters, sentiment consensus and constructiveness results "
            "produced by the local pipeline. Load a dataset and run the analysis to continue.",
            icon="🛡",
            cta="Go to Data & profile",
            page="data",
        )
        return

    results = get_results()
    df: pd.DataFrame = results["df"]
    summary = results.get("summary", {})
    sentiment = summary.get("sentiment") or {}
    constructiveness = summary.get("constructiveness") or {}
    coordination = summary.get("coordination") or {}

    coordination_result = results.get("coordination")
    clusters = coordination_result.clusters if coordination_result else []
    spam_clusters = _potential_spam_clusters(df, clusters)

    counts = sentiment.get("counts") or {}
    percentages = sentiment.get("percentages") or {}
    dominant = sentiment.get("dominant", "neutral")
    mean_polarity = sentiment.get("mean_polarity", 0.0)

    page_heading(
        "Review integrity",
        "Spot rating-tanking spam signals, read the general consensus, and separate constructive criticism "
        "from noise. Hosted Groq or a local Ollama model can explain the combined evidence.",
        icon="🛡",
    )
    metric_row(
        [
            {"label": "Dominant sentiment", "value": dominant.title(), "sub": f"mean polarity {mean_polarity:+.2f}"},
            {
                "label": "Negative share",
                "value": f"{percentages.get('negative', 0):.1f}%",
                "sub": f"{counts.get('negative', 0)} of {counts.get('positive', 0) + counts.get('neutral', 0) + counts.get('negative', 0)} comments",
            },
            {
                "label": "Constructive",
                "value": f"{constructiveness.get('constructive_pct', 0):.1f}%",
                "sub": f"{constructiveness.get('constructive', 0)} of {constructiveness.get('total', 0)} comments",
            },
            {
                "label": "Possible spam clusters",
                "value": f"{len(spam_clusters)}",
                "sub": f"{coordination.get('n_clusters', 0)} similarity clusters found",
            },
        ]
    )
    st.write("")

    tab_consensus, tab_spam, tab_constructive = st.tabs(
        ["General consensus", "Bot-spam signals", "Constructive criticism"]
    )

    with tab_consensus:
        left, right = st.columns([1, 1.4])
        with left:
            section("Overall polarity")
            counts = sentiment.get("counts") or {}
            percentages = sentiment.get("percentages") or {}
            values = [float(percentages.get(label, 0)) for label in ("positive", "neutral", "negative")]
            labels = ["Positive", "Neutral", "Negative"]
            fig = go.Figure(
                go.Bar(
                    x=values,
                    y=labels,
                    orientation="h",
                    marker=dict(color=[SENTIMENT_COLORS[k] for k in ("positive", "neutral", "negative")]),
                    text=[f"{v:.1f}%" for v in values],
                    textposition="outside",
                    textfont=dict(size=12, color=TEXT, family="Inter, sans-serif"),
                    cliponaxis=False,
                    hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
                )
            )
            fig.update_layout(
                font=dict(family="Inter, sans-serif", color=TEXT, size=12),
                xaxis_title="Share of comments (%)",
                yaxis_title="",
                xaxis=dict(range=[0, 118], tickfont=dict(size=11, color=MUTED), title_font=dict(size=11, color=MUTED)),
                yaxis=dict(tickfont=dict(size=11, color=MUTED), categoryorder="array", categoryarray=labels),
                bargap=0.38,
                margin=dict(l=18, r=72, t=22, b=48),
            )
            apply_plotly_theme(fig, height=300)
            st.plotly_chart(
                fig,
                width="stretch",
                config={"displayModeBar": False, "responsive": True},
                key="integrity_sentiment_bar",
            )
        with right:
            section("What the numbers mean")
            st.markdown(
                f"- **Overall tone:** {dominant}."
            )
            st.markdown(
                f"- **Tone balance:** {mean_polarity:+.2f}."
            )
            st.markdown(
                f"- **Negative comments:** {counts.get('negative', 0)} ({percentages.get('negative', 0):.1f}%). "
                "Read them before deciding what needs attention."
            )

    with tab_spam:
        bursts = _identical_text_bursts(df)
        if bursts:
            section(
                "Identical-text bursts",
                "Repeated identical wording can signal a copy-paste campaign. Review it separately from similarity clusters.",
            )
            st.dataframe(
                pd.DataFrame([{"Repeated text": item["text"], "Comments": item["count"]} for item in bursts]),
                width="stretch",
                height=min(240, 40 + 35 * len(bursts)),
            )
            st.write("")
        section("Similarity clusters reviewed for spam signals")
        if not coordination_result or not clusters:
            note("No similarity clusters were found. Enable similarity signals under Settings and re-run the analysis.", "info")
        else:
            st.markdown("These groups contain unusually similar comments.")
            if spam_clusters:
                overview = pd.DataFrame(
                    [
                        {
                            "Cluster": f"#{c.get('cluster_id')}",
                            "Comments": c.get("size"),
                            "Negative share": f"{c.get('negative_pct'):.1f}%",
                            "Authors": c.get("unique_authors"),
                            "Author share": f"{c.get('author_concentration'):.2f}",
                            "Time concentration": f"{float(c.get('time_concentration') or 0):.2f}",
                            "Time span (h)": c.get("time_span_hours"),
                            "Risk band": c.get("risk_band"),
                        }
                        for c in spam_clusters
                    ]
                )
                st.dataframe(overview, width="stretch", height=260)
                download_frame(
                    overview,
                    "civiclens_spam_signal_clusters.csv",
                    "Download spam-signal clusters",
                    key="download_spam_clusters",
                )
                section("Inspect a flagged cluster")
                options = [c.get("cluster_id") for c in spam_clusters]
                selected = st.selectbox(
                    "Cluster",
                    options,
                    format_func=lambda value: next(
                        (
                            f"#{c['cluster_id']} · {c['size']} comments · {c.get('negative_pct', 0):.1f}% negative"
                            for c in spam_clusters
                            if c.get("cluster_id") == value
                        ),
                        str(value),
                    ),
                    key="integrity_spam_cluster",
                )
                cluster = next(c for c in spam_clusters if c.get("cluster_id") == selected)
                c_left, c_right = st.columns([1, 1.4])
                with c_left:
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {"Field": k.replace("_", " ").title(), "Value": v}
                                for k, v in {
                                    "cluster_id": cluster.get("cluster_id"),
                                    "size": cluster.get("size"),
                                    "negative_share": f"{cluster.get('negative_pct'):.1f}%",
                                    "dominant_sentiment": cluster.get("dominant_sentiment"),
                                    "unique_authors": cluster.get("unique_authors"),
                                    "author_concentration": cluster.get("author_concentration"),
                                    "time_concentration": cluster.get("time_concentration"),
                                    "time_span_hours": cluster.get("time_span_hours"),
                                    "mean_similarity": cluster.get("mean_similarity"),
                                    "risk_band": cluster.get("risk_band"),
                                    "shared_terms": ", ".join(cluster.get("shared_terms", [])[:8]),
                                }.items()
                            ]
                        ),
                        width="stretch",
                        hide_index=True,
                        height=300,
                    )
                with c_right:
                    indices = [int(i) for i in cluster.get("representative_indices", [])]
                    if len(indices) >= 2:
                        from analysis.coordination import cluster_similarity_frame

                        texts = df["analysis_text"].astype(str).tolist()
                        matrix = cluster_similarity_frame(texts, indices, method=coordination_result.method)
                        labels = [f"#{i}" for i in matrix.index]
                        fig = go.Figure(
                            go.Heatmap(
                                z=matrix.values,
                                x=labels,
                                y=labels,
                                colorscale=INK_SCALE,
                                zmin=0,
                                zmax=1,
                                xgap=2,
                                ygap=2,
                                hovertemplate="%{x} ↔ %{y}: %{z:.3f}<extra></extra>",
                                colorbar=dict(title="Similarity", thickness=8),
                            )
                        )
                        apply_plotly_theme(fig, height=340)
                        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "responsive": True}, key="integrity_spam_heatmap")
                    for index in indices[:5]:
                        if 0 <= index < len(df):
                            row = df.iloc[index]
                            meta = [f"Comment index {index}"]
                            for column in ("author_id", "date", "region", "channel", "sentiment_label"):
                                if column in df.columns and pd.notna(row.get(column)):
                                    meta.append(f"{column}: {row.get(column)}")
                            comment_block(row.get("analysis_text", ""), meta, max_chars=440)
            else:
                note("No cluster met the heuristic for a likely coordinated negative campaign.", "info")
        note(
            "Sophisticated actors can vary wording and evade lexical similarity. Absence of a cluster is not "
            "evidence of authenticity; presence of a cluster is not evidence of manipulation.",
            "info",
        )

    with tab_constructive:
        section("Constructive vs low-information feedback")
        left, right = st.columns([1.2, 1])
        with left:
            values = [v for v in df["constructiveness_score"].tolist() if v is not None]
            hist_fig = go.Figure()
            hist_fig.add_trace(
                go.Histogram(
                    x=[v for v in values if v < 0.42],
                    name="Low-information",
                    marker=dict(color=BRONZE, line=dict(color=INK, width=1)),
                    nbinsx=24,
                )
            )
            hist_fig.add_trace(
                go.Histogram(
                    x=[v for v in values if v >= 0.42],
                    name="Constructive",
                    marker=dict(color=GOLD, line=dict(color=INK, width=1)),
                    nbinsx=24,
                )
            )
            hist_fig.add_vline(x=0.42, line_width=1, line_dash="dot", line_color=ACCENT)
            hist_fig.update_layout(barmode="overlay", xaxis_title="Constructiveness score", yaxis_title="Comments")
            apply_plotly_theme(hist_fig, height=320)
            st.plotly_chart(hist_fig, width="stretch", config={"displayModeBar": False, "responsive": True}, key="integrity_construct_hist")
        with right:
            section("Feedback types")
            type_counts = constructiveness.get("type_counts") or {}
            ordered = sorted(type_counts.items(), key=lambda item: item[1])
            fig = go.Figure(
                go.Bar(
                    x=[value for _, value in ordered],
                    y=[key for key, _ in ordered],
                    orientation="h",
                    marker=dict(
                        color=[PRIMARY if str(key).startswith("Constructive") else BRONZE for key, _ in ordered]
                    ),
                    text=[value for _, value in ordered],
                    textposition="outside",
                    textfont=dict(size=10, color=MUTED),
                    hovertemplate="%{y}: %{x}<extra></extra>",
                )
            )
            fig.update_layout(xaxis_title="Comments", yaxis_title="")
            apply_plotly_theme(fig, height=320)
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False, "responsive": True}, key="integrity_construct_types")

        section("Negative but constructive — worth reading")
        negative_constructive = df[
            (df["sentiment_label"] == "negative") & (df["constructive_label"] == "constructive")
        ]
        if len(negative_constructive):
            for _, row in negative_constructive.sort_values("constructiveness_score", ascending=False).head(6).iterrows():
                comment_block(
                    row.get("analysis_text", ""),
                    [
                        f"score {float(row.get('constructiveness_score', 0)):.2f}",
                        str(row.get("constructiveness_reasons", ""))[:160],
                    ],
                    max_chars=400,
                )
        else:
            st.caption("No negative-but-constructive comments were identified.")

    st.write("")
    section("AI briefing", "Ask Groq or a local Ollama model to explain the combined evidence.")
    button_group(
        "report_provider",
        options=list(PROVIDERS),
        format_func=lambda value: PROVIDERS.get(value, value),
        horizontal=True,
        label="Provider",
    )
    _render_provider_panel()

    st.write("")
    provider = report_provider()
    name = _provider_name(provider)
    enabled = _provider_ready()
    c1, c2 = st.columns([1.4, 1])
    with c1:
        if st.button(
            f"Generate {name} integrity briefing",
            type="primary",
            width="stretch",
            disabled=not enabled,
        ):
            _generate(
                "Based on the evidence, assess this product's review integrity: "
                "(1) Is there a targeted campaign of bot or spam comments designed to tank the rating — "
                "point to similar, time-concentrated, predominantly negative comments and suspicious author patterns; "
                "(2) What is the general consensus of genuine feedback — overall sentiment distribution and dominant tone; "
                "(3) Which negative comments are constructive criticism worth acting on versus low-information noise. "
                "Distinguish observed patterns from hypotheses, flag uncertainty, and avoid accusing specific authors."
            )
    with c2:
        if st.button("Generate offline evidence briefing", width="stretch"):
            _offline_briefing_button(results, df, spam_clusters)

    briefing = st.session_state.get("review_integrity_briefing")
    meta = st.session_state.get("review_integrity_briefing_meta") or {}
    if briefing:
        st.write("")
        section("Review integrity briefing", f"{meta.get('backend', '')}")
        _render_briefing(briefing, meta)

