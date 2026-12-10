"""Reusable Streamlit components."""

from __future__ import annotations

import html
from typing import Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from utils.state import navigate

from utils.theme import (
    ACCENT,
    ACCENT_SCALE,
    BRONZE,
    EMOTION_COLORS,
    GOLD,
    INK,
    MUTED,
    PALE,
    SENTIMENT_COLORS,
    STANCE_COLORS,
    apply_plotly_theme,
)

PLOTLY_CONFIG = {
    "displayModeBar": False,
    "responsive": True,
    "scrollZoom": False,
}


def esc(value: object) -> str:
    return html.escape(str(value if value is not None else ""))


def page_heading(title: str, subtitle: str | None = None, icon: str | None = None) -> None:
    # Icon accepted call-site
    sub = f'<p>{esc(subtitle)}</p>' if subtitle else ""
    st.markdown(
        f'<div class="cl-page-head"><h1>{esc(title)}</h1>{sub}</div>',
        unsafe_allow_html=True,
    )


def section(title: str, caption: str | None = None) -> None:
    cap = f'<span>{esc(caption)}</span>' if caption else ""
    st.markdown(f'<div class="cl-section"><h3>{esc(title)}</h3>{cap}</div>', unsafe_allow_html=True)


def button_group(
    key: str,
    options: list[str],
    *,
    format_func=None,
    horizontal: bool = True,
    label: str | None = None,
) -> str:
    """Aesthetic click-button radio."""
    format_func = format_func or (lambda value: value)
    if key not in st.session_state or st.session_state[key] not in options:
        st.session_state[key] = options[0]

    selected = st.session_state[key]

    if label:
        st.markdown(
            f'<div class="cl-nav-label">{esc(label)}</div>',
            unsafe_allow_html=True,
        )

    cls = "cl-button-group-row" if horizontal else "cl-button-group-col"
    st.markdown(f'<div class="{esc(cls)}">', unsafe_allow_html=True)

    if horizontal:
        columns = st.columns(len(options), gap="small")
    else:
        columns = None

    for index, option in enumerate(options):
        is_active = option == selected
        label_text = format_func(option)
        if horizontal:
            with columns[index]:
                if st.button(
                    label_text,
                    key=f"{key}_{index}",
                    type="primary" if is_active else "secondary",
                    width="stretch",
                ):
                    st.session_state[key] = option
                    st.rerun()
        else:
            if st.button(
                label_text,
                key=f"{key}_{index}",
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                st.session_state[key] = option
                st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)
    return selected


def note(text: str, kind: str = "info") -> None:
    st.markdown(f'<div class="cl-note {esc(kind)}">{text}</div>', unsafe_allow_html=True)


def metric_card(label: str, value: str, sub: str | None = None, *, icon: str | None = None) -> None:
    icon_html = f'<span class="cl-metric-icon">{esc(icon)}</span>' if icon else ""
    sub_html = f'<div class="cl-metric-sub">{esc(sub)}</div>' if sub else ""
    st.markdown(
        f"""<div class="cl-metric">
<div class="cl-metric-label">{icon_html}{esc(label)}</div>
<div class="cl-metric-value">{esc(value)}</div>
{sub_html}
</div>""",
        unsafe_allow_html=True,
    )



def metric_row(items: Sequence[dict]) -> None:
    if not items:
        return
    columns = st.columns(len(items))
    for column, item in zip(columns, items):
        with column:
            metric_card(
                item.get("label", ""),
                item.get("value", "—"),
                item.get("sub"),
                icon=item.get("icon"),
            )


def comment_block(text: str, meta: Sequence[str] | None = None, max_chars: int = 700) -> None:
    value = " ".join(str(text or "").split())
    if len(value) > max_chars:
        value = value[: max_chars - 1].rstrip() + "…"
    meta_html = ""
    if meta:
        meta_html = '<div class="cl-comment-meta">' + "".join(f"<span>{esc(item)}</span>" for item in meta if item) + "</div>"
    st.markdown(f'<div class="cl-comment">{esc(value)}{meta_html}</div>', unsafe_allow_html=True)


def empty_state(title: str, message: str, *, icon: str = "◌", cta: str | None = None, page: str | None = None) -> bool:
    # Icon accepted compatibility
    st.markdown(
        f"""<div class="cl-empty">
<h3>{esc(title)}</h3>
<p>{esc(message)}</p>
</div>""",
        unsafe_allow_html=True,
    )
    if cta and page:
        if st.button(cta, type="primary"):
            navigate(page)
            st.rerun()
        return True
    return False


def require_results() -> bool:
    if st.session_state.get("results") is not None:
        return True
    empty_state(
        "No analysis yet",
        "Load the synthetic demo dataset or upload your own feedback, then run the analysis. Every page in this workspace will populate automatically.",
        icon="◇",
        cta="Go to Data & profile",
        page="data",
    )
    return False


def download_frame(df: pd.DataFrame, filename: str, label: str = "Download CSV", key: str | None = None) -> None:
    if df is None or len(df) == 0:
        return
    csv = df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label,
        data=csv,
        file_name=filename,
        mime="text/csv",
        key=key or f"download_{filename}",
    )


def plot(fig: go.Figure, *, height: int | None = None, key: str | None = None) -> None:
    apply_plotly_theme(fig, height=height)
    st.plotly_chart(fig, width="stretch", config=PLOTLY_CONFIG, key=key)


# Charts
def sentiment_donut(counts: dict | None, *, height: int = 300) -> go.Figure:
    counts = counts or {}
    labels = ["positive", "neutral", "negative"]
    values = [int(counts.get(label, 0)) for label in labels]
    fig = go.Figure(
        go.Pie(
            labels=[label.title() for label in labels],
            values=values,
            hole=0.64,
            marker=dict(colors=[SENTIMENT_COLORS[label] for label in labels], line=dict(color=INK, width=2)),
            textinfo="percent",
            textposition="outside",
            textfont=dict(size=11, color=PALE, family="Inter, system-ui, sans-serif"),
            hovertemplate="%{label}: %{value} comments (%{percent})<extra></extra>",
            sort=False,
            automargin=True,
        )
    )
    total = sum(values)
    fig.add_annotation(
        text=f"<b>{total}</b><br><span style='font-size:11px;color:{MUTED}'>comments</span>",
        showarrow=False,
        font=dict(size=22, color=PALE),
    )
    fig = apply_plotly_theme(fig, height=height, showlegend=True)
    fig.update_layout(
        margin=dict(l=38, r=38, t=24, b=24),
        uniformtext=dict(minsize=10, mode="hide"),
    )
    return fig


def emotion_bar(counts: dict | None, *, height: int = 310) -> go.Figure:
    counts = counts or {}
    ordered = sorted(((label, int(value)) for label, value in counts.items()), key=lambda item: item[1])
    labels = [item[0].title() for item in ordered]
    values = [item[1] for item in ordered]
    colors = [EMOTION_COLORS.get(item[0].lower(), MUTED) for item in ordered]
    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(color=colors),
            text=values,
            textposition="outside",
            textfont=dict(size=10, color=MUTED),
            hovertemplate="%{y}: %{x} comments<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title="Comments", yaxis_title="")
    return apply_plotly_theme(fig, height=height, showlegend=False)


def sentiment_by_group(df: pd.DataFrame, group_col: str, *, top_n: int = 10, height: int = 360) -> go.Figure:
    if group_col not in df.columns:
        return go.Figure()
    frame = df.copy()
    frame[group_col] = frame[group_col].fillna("(missing)").astype(str)
    top = frame[group_col].value_counts().head(top_n).index
    frame = frame[frame[group_col].isin(top)]
    grouped = (
        frame.groupby([group_col, "sentiment_label"]).size().unstack(fill_value=0).reindex(columns=["positive", "neutral", "negative"], fill_value=0)
    )
    totals = grouped.sum(axis=1).replace(0, np.nan)
    shares = grouped.div(totals, axis=0).fillna(0) * 100
    shares = shares.loc[grouped.sum(axis=1).sort_values().index]
    fig = go.Figure()
    for label in ("positive", "neutral", "negative"):
        fig.add_trace(
            go.Bar(
                y=shares.index.astype(str),
                x=shares[label],
                name=label.title(),
                orientation="h",
                marker=dict(color=SENTIMENT_COLORS[label]),
                hovertemplate=f"{label.title()}: %{{x:.1f}}%<extra></extra>",
            )
        )
    fig.update_layout(barmode="stack", xaxis_title="Share of comments (%)", yaxis_title="")
    return apply_plotly_theme(fig, height=height)


def topic_sentiment_chart(topic_info: Sequence[dict], *, height: int = 420) -> go.Figure:
    rows = list(topic_info)
    rows = sorted(rows, key=lambda item: item.get("size", 0))[-12:]
    fig = go.Figure()
    for label in ("positive", "neutral", "negative"):
        values = [float((item.get("sentiment") or {}).get(label, 0.0)) for item in rows]
        fig.add_trace(
            go.Bar(
                y=[item.get("label", "") for item in rows],
                x=values,
                name=label.title(),
                orientation="h",
                marker=dict(color=SENTIMENT_COLORS[label]),
                hovertemplate=f"{label.title()}: %{{x:.1f}}%<extra></extra>",
            )
        )
    fig.update_layout(barmode="stack", xaxis_title="Sentiment share (%)", yaxis_title="")
    return apply_plotly_theme(fig, height=height)


def temporal_chart(series: pd.DataFrame, *, height: int = 380) -> go.Figure:
    if series is None or len(series) == 0:
        return go.Figure()
    frame = series.copy()
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=frame["period_label"],
            y=frame["comments"],
            name="Comments",
            marker=dict(color=BRONZE),
            hovertemplate="%{x}<br>%{y} comments<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=frame["period_label"],
            y=frame["negative_rolling"],
            name="Negative share (rolling)",
            mode="lines+markers",
            line=dict(color=SENTIMENT_COLORS["negative"], width=2),
            marker=dict(size=5),
            hovertemplate="%{x}<br>%{y:.1f}% negative<extra></extra>",
        ),
        secondary_y=True,
    )
    fig.update_yaxes(title_text="Comments", secondary_y=False, showgrid=False)
    fig.update_yaxes(title_text="Negative share (%)", secondary_y=True, showgrid=False, rangemode="tozero")
    fig.update_xaxes(type="category")
    return apply_plotly_theme(fig, height=height)


def constructiveness_histogram(scores: Sequence[float], threshold: float = 0.42, *, height: int = 320) -> go.Figure:
    values = np.asarray(list(scores), dtype=float)
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=values[values < threshold],
            name="Low-information",
            marker=dict(color=BRONZE, line=dict(color=INK, width=1)),
            nbinsx=24,
        )
    )
    fig.add_trace(
        go.Histogram(
            x=values[values >= threshold],
            name="Constructive",
            marker=dict(color=GOLD, line=dict(color=INK, width=1)),
            nbinsx=24,
        )
    )
    fig.add_vline(x=threshold, line_width=1, line_dash="dot", line_color=ACCENT)
    fig.update_layout(barmode="overlay", xaxis_title="Constructiveness score", yaxis_title="Comments")
    return apply_plotly_theme(fig, height=height)


def similarity_histogram(values: Sequence[float], threshold: float, *, height: int = 300) -> go.Figure:
    data = np.asarray([v for v in values if v is not None], dtype=float)
    fig = go.Figure(
        go.Histogram(
            x=data,
            nbinsx=36,
            marker=dict(color=BRONZE, line=dict(color=INK, width=1)),
            hovertemplate="Similarity %{x:.2f}<br>%{y} comments<extra></extra>",
        )
    )
    if threshold:
        fig.add_vline(x=threshold, line_width=1, line_dash="dot", line_color=SENTIMENT_COLORS["negative"])
    fig.update_layout(xaxis_title="Mean similarity to cluster", yaxis_title="Comments", showlegend=False)
    return apply_plotly_theme(fig, height=height)


def clause_chart(clauses: Sequence[dict], *, height: int = 430) -> go.Figure:
    rows = sorted(list(clauses), key=lambda item: item.get("comments", 0))[-12:]
    labels = [f"{item.get('clause_id')} · {item.get('title', '')}" for item in rows]
    comments = [item.get("comments", 0) for item in rows]
    opposition = [item.get("opposition_pct", 0) for item in rows]
    fig = go.Figure(
        go.Bar(
            x=comments,
            y=labels,
            orientation="h",
            marker=dict(
                color=opposition,
                colorscale=ACCENT_SCALE,
                cmin=0,
                cmax=100,
                colorbar=dict(title="Opposition<br>/ concern %", thickness=8),
            ),
            customdata=opposition,
            hovertemplate="%{y}<br>%{x} comments<br>Opposition/concern: %{customdata:.1f}%<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title="Matched comments", yaxis_title="")
    return apply_plotly_theme(fig, height=height, showlegend=False)


def argument_sankey(graph: dict, *, max_claims: int = 10, height: int = 480) -> go.Figure:
    nodes = graph.get("nodes", []) if graph else []
    edges = graph.get("edges", []) if graph else []
    claims = [node for node in nodes if node.get("type") == "claim"]
    claims = sorted(claims, key=lambda node: node.get("size", 0), reverse=True)[:max_claims]
    claim_ids = {node["id"] for node in claims}

    labels: list[str] = []
    index: dict[str, int] = {}
    colors: list[str] = []

    def add(label: str, color: str) -> int:
        key = f"{label}|{len(labels)}"
        index[key] = len(labels)
        labels.append(label)
        colors.append(color)
        return index[key]

    node_index: dict[str, int] = {}
    for claim in claims:
        node_index[claim["id"]] = add(_short(claim.get("label", "Claim"), 58), PALE)
    stance_nodes: dict[str, int] = {}
    clause_nodes: dict[str, int] = {}
    for edge in edges:
        if edge.get("source") not in claim_ids:
            continue
        target = edge.get("target", "")
        if target.startswith("stance:"):
            stance = target.split(":", 1)[1]
            if stance not in stance_nodes:
                stance_nodes[stance] = add(stance, STANCE_COLORS.get(stance, MUTED))
            node_index[target] = stance_nodes[stance]
        elif target.startswith("clause:"):
            clause = target.split(":", 1)[1]
            if clause not in clause_nodes:
                clause_nodes[clause] = add(f"Clause {clause}", BRONZE)
            node_index[target] = clause_nodes[clause]

    sources: list[int] = []
    targets: list[int] = []
    values: list[float] = []
    link_colors: list[str] = []
    for edge in edges:
        if edge.get("source") not in claim_ids or edge.get("target") not in node_index:
            continue
        sources.append(node_index[edge["source"]])
        targets.append(node_index[edge["target"]])
        values.append(max(0.5, float(edge.get("weight", 1.0))))
        link_colors.append("rgba(198,170,127,0.28)" if edge.get("target", "").startswith("stance:") else "rgba(107,88,66,0.45)")

    if not sources:
        return go.Figure()
    fig = go.Figure(
        go.Sankey(
            arrangement="snap",
            node=dict(label=labels, color=colors, pad=20, thickness=10, line=dict(color=INK, width=1)),
            link=dict(source=sources, target=targets, value=values, color=link_colors),
        )
    )
    return apply_plotly_theme(fig, height=height, showlegend=False)


def _short(text: object, limit: int = 60) -> str:
    value = " ".join(str(text or "").split())
    return value if len(value) <= limit else value[: limit - 1].rstrip() + "…"


# Analysis monitor
@st.fragment(run_every=0.5)
def monitor_analysis_job() -> None:
    """Poll background pipeline."""
    job = st.session_state.get("analysis_job")
    if not isinstance(job, dict):
        return
    completed, total, label = job.get("progress", (0, 1, "Working"))
    finished = bool(job.get("finished"))
    elapsed = max(0.0, __import__("time").time() - float(job.get("started", 0)))

    if finished:
        result = job.get("result")
        error = job.get("error")
        cancelled = job.get("cancelled")
        st.session_state["analysis_job"] = None
        if result is not None:
            st.session_state["results"] = result
            st.session_state["analysis_error"] = None
            st.session_state["page"] = "overview"
            st.session_state["toast"] = ("Analysis complete. Explore the evidence.", "success")
            st.rerun()
        if cancelled:
            st.session_state["analysis_error"] = None
            st.session_state["toast"] = ("Analysis stopped. No results were saved.", "warning")
            st.rerun()
        st.session_state["analysis_error"] = error or "Analysis failed for an unknown reason."
        st.rerun()

    ratio = min(1.0, completed / max(1, total))
    st.progress(ratio, text=f"{label} · {completed}/{total} steps · {elapsed:.1f}s")
    left, right = st.columns([1, 1])
    with left:
        if st.button("Stop analysis", key="stop_analysis_button", type="secondary", width="stretch"):
            job["cancel"].set()
            st.warning("Stopping after the current step…")
    with right:
        st.caption("The pipeline checks for cancellation between steps.")
