"""Similarity concentrations potential."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analysis.coordination import cluster_similarity_frame
from ui.components import (
    comment_block,
    download_frame,
    empty_state,
    metric_row,
    note,
    page_heading,
    plot,
    section,
    similarity_histogram,
)
from utils.state import get_results
from utils.theme import INK_SCALE, apply_plotly_theme


def _cluster_frame(cluster: dict) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"Field": "Cluster", "Value": f"#{cluster.get('cluster_id')}"},
            {"Field": "Comments", "Value": str(cluster.get("size"))},
            {"Field": "Share of dataset", "Value": f"{cluster.get('share_pct', 0):.2f}%"},
            {"Field": "Mean similarity", "Value": f"{float(cluster.get('mean_similarity') or 0):.3f}"},
            {"Field": "Risk band", "Value": str(cluster.get("risk_band"))},
            {"Field": "Risk score", "Value": f"{float(cluster.get('risk_score') or 0):.3f}"},
            {"Field": "Unique authors", "Value": str(cluster.get("unique_authors"))},
            {"Field": "Time span (hours)", "Value": f"{float(cluster.get('time_span_hours') or 0):.2f}"},
            {"Field": "Time concentration", "Value": f"{float(cluster.get('time_concentration') or 0):.2f}"},
            {"Field": "Shared terms", "Value": ", ".join(cluster.get("shared_terms", [])[:10])},
        ]
    )


def _heatmap(df: pd.DataFrame, indices: list[int], method: str) -> go.Figure:
    texts = df["analysis_text"].astype(str).tolist()
    matrix = cluster_similarity_frame(texts, indices, method=method)
    labels = [f"#{index}" for index in matrix.index]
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
    return apply_plotly_theme(fig, height=420, showlegend=False)


def render() -> None:
    results = get_results()
    if results is None:
        from ui.components import require_results

        require_results()
        return
    df: pd.DataFrame = results["df"]
    coordination = results.get("coordination")
    summary = results.get("summary", {}).get("coordination") or {}

    page_heading(
        "Similarity signals",
        "Find unusually similar comment clusters.",
        icon="⬡",
    )
    note(
        "<strong>Read this first.</strong> A cluster means that comments are unusually similar in wording, and sometimes close in time. "
        "That can reflect a coordinated campaign, but it can also reflect templates, shared talking points, copy-pasted guidance, "
        "or legitimate repetition. CivicLens does not label anyone as fake or malicious.",
        "warn",
    )
    st.write("")
    if coordination is None:
        empty_state("Similarity analysis was not run", "Enable it under Settings and re-run the analysis.", icon="⬡")
        return

    metric_row(
        [
            {"label": "Potential clusters", "value": f"{summary.get('n_clusters', 0):,}"},
            {
                "label": "Comments in a cluster",
                "value": f"{summary.get('flagged_comments', 0):,}",
                "sub": f"{summary.get('pct_flagged', 0):.1f}% of analysed comments",
            },
            {"label": "Elevated-similarity clusters", "value": f"{summary.get('elevated_clusters', 0):,}"},
            {"label": "Similarity threshold", "value": f"{summary.get('threshold', 0):.2f}", "sub": str(summary.get("method", "TF-IDF"))},
        ]
    )
    st.write("")

    if not coordination.clusters:
        note("No comment groups passed the similarity threshold. That does not prove there is no coordination; it means this method found no strong lexical clusters.", "info")
        return

    tab_clusters, tab_explore = st.tabs(["Cluster review", "All flagged comments"])
    with tab_clusters:
        left, right = st.columns([1, 1.55])
        with left:
            section("Similarity distribution")
            plot(similarity_histogram(df["coordination_similarity"].tolist(), float(summary.get("threshold", 0.9))), height=300, key="coord_similarity_hist")
        with right:
            section("Risk overview")
            overview = pd.DataFrame(
                [
                    {
                        "Cluster": f"#{cluster.get('cluster_id')}",
                        "Comments": cluster.get("size"),
                        "Mean similarity": cluster.get("mean_similarity"),
                        "Authors": cluster.get("unique_authors"),
                        "Span (h)": cluster.get("time_span_hours"),
                        "Band": cluster.get("risk_band"),
                    }
                    for cluster in coordination.clusters
                ]
            )
            st.dataframe(overview, width="stretch", height=300)
            download_frame(overview, "civiclens_coordination_clusters.csv", "Download cluster overview", key="download_coord_overview")

        section("Inspect a cluster")
        options = [cluster.get("cluster_id") for cluster in coordination.clusters]
        selected = st.selectbox(
            "Cluster",
            options,
            format_func=lambda value: next(
                (f"#{item['cluster_id']} · {item['size']} comments · {item['risk_band']}" for item in coordination.clusters if item["cluster_id"] == value),
                str(value),
            ),
            key="coord_cluster_select",
        )
        cluster = next(item for item in coordination.clusters if item["cluster_id"] == selected)
        c1, c2 = st.columns([1, 1.4])
        with c1:
            st.dataframe(_cluster_frame(cluster), width="stretch", hide_index=True, height=360)
        with c2:
            indices = [int(index) for index in cluster.get("representative_indices", [])]
            if len(indices) >= 2:
                plot(_heatmap(df, indices, coordination.method), height=370, key="coord_heatmap")
            for index in indices[:5]:
                if 0 <= index < len(df):
                    row = df.iloc[index]
                    meta = [f"Comment index {index}"]
                    for column in ("author_id", "date", "region", "channel"):
                        if column in df.columns and pd.notna(row.get(column)):
                            meta.append(f"{column}: {row.get(column)}")
                    comment_block(row.get("analysis_text", ""), meta, max_chars=440)

        section("All comments in this cluster", "Use the original text and metadata for human review.")
        indices = [int(index) for index in cluster.get("representative_indices", [])]
        cluster_mask = df["coordination_cluster"] == selected
        subset = df[cluster_mask].copy()
        columns = [column for column in ("analysis_text", "author_id", "date", "region", "channel", "sentiment_label", "coordination_similarity") if column in subset.columns]
        st.dataframe(subset[columns].rename(columns={"analysis_text": "comment"}), width="stretch", height=280)
        download_frame(subset[columns], f"civiclens_cluster_{selected}.csv", "Download this cluster", key=f"download_cluster_{selected}")

    with tab_explore:
        flagged = df[df["coordination_flag"]].copy()
        columns = [column for column in ("analysis_text", "coordination_cluster", "coordination_similarity", "author_id", "date", "sentiment_label") if column in flagged.columns]
        st.dataframe(
            flagged[columns].sort_values(["coordination_cluster", "coordination_similarity"], ascending=[True, False]).rename(columns={"analysis_text": "comment"}),
            width="stretch",
            height=420,
        )
        download_frame(flagged[columns], "civiclens_flagged_comments.csv", "Download flagged comments", key="download_flagged")

    note(
        "Sophisticated actors can vary wording and evade lexical similarity. Absence of a cluster is not evidence of authenticity; "
        "presence of a cluster is not evidence of manipulation.",
        "info",
    )
