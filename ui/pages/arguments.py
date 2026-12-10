"""Claim reason stance."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.components import (
    argument_sankey,
    comment_block,
    download_frame,
    empty_state,
    metric_row,
    note,
    page_heading,
    plot,
    section,
)
from utils.state import get_results
from utils.theme import MUTED, STANCE_COLORS, apply_plotly_theme


def _stance_bar(cluster: dict) -> go.Figure:
    stances = cluster.get("stances") or {}
    ordered = sorted(stances.items(), key=lambda item: item[1])
    fig = go.Figure(
        go.Bar(
            x=[value for _, value in ordered],
            y=[key for key, _ in ordered],
            orientation="h",
            marker=dict(color=[STANCE_COLORS.get(key, MUTED) for key, _ in ordered]),
            text=[value for _, value in ordered],
            textposition="outside",
            textfont=dict(size=10, color=MUTED),
            hovertemplate="%{y}: %{x} comments<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title="Comments", yaxis_title="")
    return apply_plotly_theme(fig, height=260, showlegend=False)


def render() -> None:
    results = get_results()
    if results is None:
        from ui.components import require_results

        require_results()
        return
    arguments = results.get("arguments")
    summary = results.get("summary", {}).get("arguments") or {}
    df: pd.DataFrame = results["df"]

    page_heading(
        "Arguments",
        "What claims are being made, what reasons support them, and which policy clauses do they concern?",
        icon="⇄",
    )
    if arguments is None:
        empty_state("Argument extraction was not run", "Enable it under Settings and re-run the analysis.", icon="⇄")
        return

    metric_row(
        [
            {"label": "Claims extracted", "value": f"{summary.get('n_claims', 0):,}"},
            {"label": "Claim clusters", "value": f"{summary.get('n_clusters', 0):,}"},
            {"label": "Claims with reasons", "value": f"{summary.get('n_with_reasons', 0):,}"},
            {"label": "Support vs oppose", "value": f"{summary.get('support', 0)} / {summary.get('oppose', 0)}", "sub": "claim-level stance"},
        ]
    )
    st.write("")
    note(
        "Argument extraction is rule-based and exploratory. It splits comments into claim-like sentences and looks for explicit reason markers. "
        "It is not a validated argument-mining model, and a missing reason does not mean the comment has no reason.",
        "info",
    )

    tab_graph, tab_clusters = st.tabs(["Debate map", "Claim clusters"])
    with tab_graph:
        section("Claim → stance → clause", "Top claims by number of similar comments")
        figure = argument_sankey(arguments.graph)
        if len(figure.data):
            plot(figure, height=500, key="arguments_sankey")
        else:
            st.caption("Not enough linked claims to draw a debate map.")

    with tab_clusters:
        clusters = list(arguments.claim_clusters)
        if not clusters:
            st.caption("No claim clusters were produced.")
            return
        table = pd.DataFrame(
            [
                {
                    "Claim": cluster.get("claim"),
                    "Comments": cluster.get("size"),
                    "Dominant stance": cluster.get("dominant_stance"),
                    "Dominant sentiment": cluster.get("dominant_sentiment"),
                    "Clauses": ", ".join(str(item.get("clause_id")) for item in cluster.get("clauses", [])[:4]),
                }
                for cluster in clusters[:40]
            ]
        )
        st.dataframe(table, width="stretch", height=300)
        download_frame(table, "civiclens_claim_clusters.csv", "Download claim clusters", key="download_claim_clusters")

        section("Inspect a claim")
        options = list(range(len(clusters)))
        selected = st.selectbox(
            "Claim cluster",
            options,
            format_func=lambda index: f"{clusters[index].get('size')} comments · {clusters[index].get('claim', '')[:110]}",
            key="argument_cluster_select",
        )
        cluster = clusters[selected]
        st.markdown(f"**{cluster.get('claim')}**")
        c1, c2 = st.columns([1, 1.3])
        with c1:
            plot(_stance_bar(cluster), height=260, key="argument_stance_bar")
        with c2:
            st.markdown("**Stated reasons and related sentences**")
            reasons = cluster.get("reasons") or []
            if reasons:
                for reason in reasons[:6]:
                    st.markdown(f"- {reason}")
            else:
                st.caption("No explicit reason was extracted for this claim cluster.")
            if cluster.get("clauses"):
                st.markdown(
                    "**Related clauses:** "
                    + ", ".join(f"{item.get('clause_id')} ({item.get('count')})" for item in cluster.get("clauses", [])[:6])
                )
            example_entities = []
            example_relations = []
            for example_index in cluster.get("example_indices", [])[:4]:
                if 0 <= int(example_index) < len(arguments.claims):
                    claim_row = next(
                        (item for item in arguments.claims if int(item.get("comment_index", -1)) == int(example_index)),
                        {},
                    )
                    example_entities.extend(claim_row.get("entities", []))
                    example_relations.extend(claim_row.get("dependency_relations", []))
            if example_entities:
                st.markdown("**Named entities**")
                st.caption(", ".join(f"{item['text']} ({item['label']})" for item in example_entities[:12]))
            if example_relations:
                st.markdown("**Dependency relations**")
                st.caption(", ".join(f"{item['head']} → {item['dependent']} [{item['relation']}]" for item in example_relations[:12]))
        section("Example comments")
        for index in cluster.get("example_indices", [])[:6]:
            index = int(index)
            if 0 <= index < len(df):
                row = df.iloc[index]
                comment_block(
                    row.get("analysis_text", ""),
                    [
                        f"claim: {cluster.get('claim', '')[:90]}",
                        f"stance {cluster.get('dominant_stance', 'n/a')}",
                        f"sentiment {row.get('sentiment_label', 'n/a')}",
                    ],
                    max_chars=440,
                )
