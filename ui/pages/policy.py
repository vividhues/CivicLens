"""Policy clause extraction"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.components import (
    clause_chart,
    comment_block,
    download_frame,
    empty_state,
    esc,
    metric_row,
    note,
    page_heading,
    plot,
    section,
)
from utils.state import get_results
from utils.theme import MUTED, PRIMARY, STANCE_COLORS, apply_plotly_theme


def _stance_chart(clause: dict) -> go.Figure:
    stances = clause.get("stances") or {}
    ordered = sorted(stances.items(), key=lambda item: item[1])
    fig = go.Figure(
        go.Bar(
            x=[value for _, value in ordered],
            y=[key for key, _ in ordered],
            orientation="h",
            marker=dict(color=[STANCE_COLORS.get(key, MUTED) for key, _ in ordered]),
            text=[f"{value:.1f}%" for _, value in ordered],
            textposition="outside",
            textfont=dict(size=10, color=MUTED),
            hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
        )
    )
    fig.update_layout(xaxis_title="Share of matched comments (%)", yaxis_title="", xaxis_range=[0, max(100, max(stances.values(), default=0) * 1.15)])
    return apply_plotly_theme(fig, height=280, showlegend=False)


def _render_clause(df: pd.DataFrame, clause: dict) -> None:
    section(f"Clause {clause.get('clause_id')}", clause.get("title"))
    st.markdown(
        f"""<div class="cl-card" style="margin-bottom:14px">
<div class="cl-metric-label">Clause text</div>
<div style="margin-top:8px;line-height:1.7;color:{PRIMARY};font-size:0.88rem">{esc(clause.get('text', ''))}</div>
</div>""",
        unsafe_allow_html=True,
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Matched comments", f"{clause.get('comments', 0):,}")
    c2.metric("Share of dataset", f"{clause.get('share_pct', 0):.1f}%")
    c3.metric("Opposition / concern", f"{clause.get('opposition_pct', 0):.1f}%")
    c4.metric("Constructive", f"{clause.get('constructive_pct', 0):.1f}%")
    left, right = st.columns([1, 1])
    with left:
        plot(_stance_chart(clause), height=280, key=f"clause_stance_{clause.get('clause_id')}")
    with right:
        sentiment = clause.get("sentiment") or {}
        st.markdown("**Sentiment within this clause**")
        for label in ("positive", "neutral", "negative"):
            value = float(sentiment.get(label, 0))
            st.markdown(
                f"""<div style="display:flex;align-items:center;gap:9px;margin-bottom:8px">
<span style="width:70px;font-size:0.74rem;font-weight:500;color:{MUTED}">{label.title()}</span>
<div style="flex:1;background:#302920;height:5px;border-radius:3px"><div style="width:{value:.1f}%;background:{STANCE_COLORS.get(label.title(), MUTED)};height:5px;border-radius:3px"></div></div>
<span style="width:62px;text-align:right;font-size:0.74rem;color:{MUTED}">{value:.1f}%</span>
</div>""",
                unsafe_allow_html=True,
            )
        st.caption("Keywords: " + ", ".join(clause.get("keywords", [])[:10]))

    section("Representative comments")
    for index in clause.get("representative_indices", [])[:6]:
        index = int(index)
        if 0 <= index < len(df):
            row = df.iloc[index]
            comment_block(
                row.get("analysis_text", ""),
                [
                    f"similarity {float(row.get('matched_clause_similarity', 0)):.2f}",
                    f"sentiment {row.get('sentiment_label', 'n/a')}",
                    f"stance {row.get('clause_stance', 'n/a')}",
                ],
                max_chars=480,
            )

    matched = df[df["matched_clause_id"].astype(str) == str(clause.get("clause_id"))].copy()
    if len(matched):
        section("All matched comments")
        columns = [column for column in ("analysis_text", "sentiment_label", "clause_stance", "matched_clause_similarity", "constructiveness_score") if column in matched.columns]
        st.dataframe(matched[columns].rename(columns={"analysis_text": "comment"}), width="stretch", height=280)
        download_frame(matched[columns], f"civiclens_clause_{clause.get('clause_id')}.csv", "Download this clause's comments", key=f"download_clause_{clause.get('clause_id')}")


def render() -> None:
    results = get_results()
    if results is None:
        from ui.components import require_results

        require_results()
        return
    mapping = results.get("clause_mapping")
    summary = results.get("summary", {}).get("clause_mapping") or {}
    df: pd.DataFrame = results["df"]

    page_heading(
        "Policy clause map",
        "Move from document-level sentiment to the specific rule generating the concern. Matches are semantic suggestions for human verification.",
        icon="§",
    )
    if mapping is None:
        empty_state(
            "No clause mapping available",
            "Add a policy document under Data & profile → Policy, or map a clause/section column. Then re-run the analysis.",
            icon="§",
        )
        return

    metric_row(
        [
            {"label": "Extracted clauses", "value": f"{summary.get('n_clauses', 0):,}"},
            {
                "label": "Comments mapped",
                "value": f"{summary.get('n_mapped', 0):,}",
                "sub": f"{summary.get('pct_mapped', 0):.1f}% of analysed",
            },
            {"label": "Most discussed", "value": str(summary.get("top_clause") or "—"), "sub": str(summary.get("top_clause_title") or "")[:44]},
            {"label": "Most opposed", "value": str(summary.get("most_opposed_clause") or "—"), "sub": str(summary.get("method", ""))},
        ]
    )
    st.write("")
    if mapping.mode == "column":
        note(
            "Clause IDs come from the dataset's own clause/section column. The policy document is used only "
            "to describe each clause. Blank clause values remain unmapped.",
            "info",
        )
        agreement = summary.get("reference_agreement") or {}
        if agreement:
            note(
                f"The {esc(agreement.get('method', 'selected'))} matcher agrees with these supplied clause IDs on "
                f"<strong>{agreement.get('pct', 0)}%</strong> of {agreement.get('n', 0):,} labelled comments. "
                "This is how it would perform on this dataset without the clause column.",
                "info",
            )
    else:
        note(
            "Clause matching uses lexical similarity between each comment and the extracted clause text. "
            "A comment can relate to more than one clause, and a confident match still needs a human read. "
            "Low match rates can reflect a policy that is written in very different language from the feedback.",
            "info",
        )

    if not mapping.clause_summaries:
        note("No comments passed the similarity threshold. Try lowering the clause threshold in Settings or using a clearer policy document.", "warn")
        return

    tab_overview, tab_clause = st.tabs(["Coverage overview", "Clause detail"])
    with tab_overview:
        plot(clause_chart(mapping.clause_summaries), height=460, key="clause_overview_chart")
        table = pd.DataFrame(
            [
                {
                    "Clause": item.get("clause_id"),
                    "Title": item.get("title"),
                    "Comments": item.get("comments"),
                    "Share %": item.get("share_pct"),
                    "Negative %": (item.get("sentiment") or {}).get("negative", 0),
                    "Opposition / concern %": item.get("opposition_pct"),
                    "Constructive %": item.get("constructive_pct"),
                    "Mean similarity": item.get("mean_similarity"),
                }
                for item in mapping.clause_summaries
            ]
        )
        st.dataframe(table, width="stretch", height=320)
        download_frame(table, "civiclens_clause_summary.csv", "Download clause summary", key="download_clause_summary")
        with st.expander("Extracted clause text"):
            st.dataframe(pd.DataFrame(mapping.clause_texts), width="stretch", height=300)

    with tab_clause:
        options = [item.get("clause_id") for item in mapping.clause_summaries]
        selected = st.selectbox(
            "Clause",
            options,
            format_func=lambda value: next(
                (f"{item.get('clause_id')} · {item.get('title')}" for item in mapping.clause_summaries if item.get("clause_id") == value),
                str(value),
            ),
            key="policy_clause_select",
        )
        clause = next(item for item in mapping.clause_summaries if item.get("clause_id") == selected)
        _render_clause(df, clause)
