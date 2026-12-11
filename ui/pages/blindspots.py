"""Potential blind spots"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.state import get_results

from ui.components import (
    comment_block,
    download_frame,
    empty_state,
    esc,
    metric_row,
    page_heading,
    plot,
)
from utils.theme import (
    BRONZE,
    GOLD,
    INK_SCALE,
    MUTED,
    PALE,
    PRIMARY,
    apply_plotly_theme,
)


def _component_bar(label: str, value: float, color: str) -> str:
    value = max(0.0, min(1.0, float(value or 0)))
    return f"""<div style="margin-bottom:8px">
<div style="display:flex;justify-content:space-between;font-size:9.5px;letter-spacing:0.06em;text-transform:uppercase;color:{MUTED};margin-bottom:3px"><span>{label}</span><span>{value:.2f}</span></div>
<div style="background:#302920;height:4px;border-radius:2px"><div style="width:{value*100:.0f}%;background:{color};height:4px;border-radius:2px"></div></div>
</div>"""


def _score_scatter(topics: list[dict]) -> go.Figure:
    x = [float(item.get("share_pct", 0)) for item in topics]
    y = [float(item.get("score", 0)) for item in topics]
    labels = [str(item.get("label", "")) for item in topics]
    sizes = [max(10, min(46, float(item.get("size", 0)) * 2.2)) for item in topics]
    fig = go.Figure(
        go.Scatter(
            x=x,
            y=y,
            mode="markers+text",
            text=[label[:24] for label in labels],
            textposition="top center",
            textfont=dict(size=9, color=MUTED),
            marker=dict(size=sizes, color=y, colorscale=INK_SCALE, line=dict(color="#171411", width=1)),
            hovertemplate="%{text}<br>Share: %{x:.1f}%<br>Blind-spot score: %{y:.3f}<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title="Share of comments (%) — frequency", yaxis_title="Blind-spot score", showlegend=False)
    return apply_plotly_theme(fig, height=360)


def render() -> None:
    results = get_results()
    if results is None:
        from ui.components import require_results

        require_results()
        return
    blindspots = results.get("blindspots")
    summary = results.get("summary", {}).get("blindspots") or {}
    df: pd.DataFrame = results["df"]

    page_heading(
        "Blind spots",
        "Surface low-frequency themes that are specific and evidence-rich, so a frequency ranking does not get the final word.",
        icon="◈",
    )
    st.write("")
    if blindspots is None:
        empty_state("Blind-spot scoring was not run", "Enable it under Settings and re-run the analysis.", icon="◈")
        return

    topics = list(blindspots.topics)
    metric_row(
        [
            {"label": "Themes scored", "value": f"{summary.get('n_topics_scored', len(topics)):,}"},
            {"label": "Surfaced for review", "value": f"{summary.get('n_surfaced', 0):,}"},
            {"label": "Top score", "value": f"{summary.get('top_score', 0):.3f}", "sub": str(summary.get("top_topic") or "—")},
            {"label": "Distinct outliers", "value": f"{summary.get('n_outliers', 0):,}", "sub": "not assigned a theme"},
        ]
    )
    st.write("")

    tab_ranked, tab_frequency, tab_outliers = st.tabs(["Ranked review", "Frequency vs score", "Outliers"])
    with tab_ranked:
        surfaced = [item for item in topics if item.get("surfaced", True)]
        if not surfaced:
            st.caption("No themes passed the surfacing rule.")
        for item in surfaced[:8]:
            c1, c2 = st.columns([1.45, 1])
            with c1:
                st.markdown(
                    f"""<div class="cl-card" style="margin-bottom:12px">
<div style="display:flex;justify-content:space-between;align-items:baseline;gap:10px">
<div><span style="font-size:9.5px;font-weight:600;letter-spacing:0.12em;text-transform:uppercase;color:{MUTED}">Rank {item.get('rank', '—')}</span>
<div style="font-size:1.02rem;font-weight:500;margin-top:4px">{esc(item.get('label', 'Theme'))}</div></div>
<div style="font-size:1.3rem;font-weight:500;letter-spacing:-0.03em;color:{PRIMARY}">{float(item.get('score', 0)):.3f}</div>
</div>
<div style="color:{MUTED};font-size:0.76rem;margin-top:7px;line-height:1.5">{item.get('size', 0)} comments · {float(item.get('share_pct', 0)):.1f}% of dataset · negative {float(item.get('negative_share', 0)):.1f}% · constructive mean {float(item.get('constructive_mean', 0)):.2f}</div>
<div style="margin-top:14px">
{_component_bar('Rarity', item.get('rarity', 0), PALE)}
{_component_bar('Novelty', item.get('novelty', 0), GOLD)}
{_component_bar('Specificity / evidence', item.get('specificity', 0), BRONZE)}
</div>
<div style="margin-top:14px;padding-top:10px;border-top:1px solid rgba(107,88,66,0.42);color:{MUTED};font-size:0.78rem;line-height:1.55">
<strong>Review question:</strong> {esc(item.get('review_question', ''))}
</div>
</div>""",
                    unsafe_allow_html=True,
                )
            with c2:
                for index in item.get("representative_indices", [])[:2]:
                    index = int(index)
                    if 0 <= index < len(df):
                        row = df.iloc[index]
                        comment_block(
                            row.get("analysis_text", ""),
                            [f"sentiment {row.get('sentiment_label', 'n/a')}", f"constructiveness {float(row.get('constructiveness_score', 0)):.2f}"],
                            max_chars=330,
                        )
                if item.get("clause_focus"):
                    st.caption(
                        "Clauses: "
                        + ", ".join(f"{entry.get('clause_id')} ({entry.get('count')})" for entry in item.get("clause_focus", [])[:5])
                    )


        table = pd.DataFrame(
            [
                {
                    "Rank": item.get("rank"),
                    "Theme": item.get("label"),
                    "Comments": item.get("size"),
                    "Share %": item.get("share_pct"),
                    "Score": item.get("score"),
                    "Rarity": item.get("rarity"),
                    "Novelty": item.get("novelty"),
                    "Specificity": item.get("specificity"),
                    "Impact": item.get("impact"),
                    "Negative %": item.get("negative_share"),
                    "Constructive mean": item.get("constructive_mean"),
                }
                for item in topics
            ]
        )
        download_frame(table, "civiclens_blindspots.csv", "Download blind-spot ranking", key="download_blindspots")

    with tab_frequency:
        plot(_score_scatter(topics), height=360, key="blindspot_scatter")
        st.caption(
            "Points high on the vertical axis but far left on the horizontal axis are low-frequency themes with high review priority. "
            "That does not make them more important; it makes them easier to miss in a frequency table."
        )

    with tab_outliers:
        outliers = list(blindspots.outliers)
        if not outliers:
            st.caption("No distinct outliers were surfaced in this run.")
        else:
            for item in outliers[:10]:
                st.markdown(
                    f"- **Comment {item.get('index')}** · distance {float(item.get('distance', 0)):.3f} — {str(item.get('text', ''))[:300]}"
                )
