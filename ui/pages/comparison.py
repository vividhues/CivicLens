"""TF-IDF vs Okapi."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analysis.benchmark import (
    benchmark_table,
    compare_sentiment_models,
    retrieval_benchmark,
    retrieval_table,
    sentiment_benchmark,
    weak_sentiment_labels,
)
from ui.components import (
    download_frame,
    empty_state,
    metric_row,
    note,
    page_heading,
    plot,
    section,
)
from utils.state import get_results
from utils.theme import INK_SCALE, MUTED, PRIMARY, apply_plotly_theme


def _confusion(matrix, labels: list[str], title: str) -> go.Figure:
    data = np.asarray(matrix)
    fig = go.Figure(
        go.Heatmap(
            z=data,
            x=[label.title() for label in labels],
            y=[label.title() for label in labels],
            colorscale=INK_SCALE,
            text=data,
            texttemplate="%{text}",
            hovertemplate="True %{y} â†’ predicted %{x}: %{z}<extra></extra>",
            colorbar=dict(title="Count", thickness=8),
        )
    )
    fig.update_layout(title=title, xaxis_title="Predicted", yaxis_title="True")
    return apply_plotly_theme(fig, height=300, showlegend=False)


def _metric_chart(table: pd.DataFrame) -> go.Figure:
    metrics = ["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)"]
    fig = go.Figure()
    colors = {"TFIDF": MUTED, "BM25": PRIMARY}
    for _, row in table.iterrows():
        representation = row["Representation"]
        fig.add_trace(
            go.Bar(
                name=representation,
                x=metrics,
                y=[row[metric] for metric in metrics],
                marker=dict(color=colors.get(representation, PRIMARY)),
                text=[f"{row[metric]:.2f}" for metric in metrics],
                textposition="outside",
                textfont=dict(size=10, color=MUTED),
                hovertemplate="%{x}: %{y:.3f}<extra></extra>",
            )
        )
    fig.update_layout(barmode="group", yaxis_title="Score", yaxis_range=[0, 1.12])
    return apply_plotly_theme(fig, height=340)


def _render_classification(bench: dict) -> None:
    table = benchmark_table(bench)
    if table.empty:
        st.error(bench.get("error", "Benchmark did not produce results."))
        return
    gap = bench.get("f1_gap_bm25_minus_tfidf", 0)
    winner = bench.get("winner_f1", "â€”")
    metric_row(
        [
            {"label": "Winner on macro F1", "value": str(winner), "sub": f"gap {gap:+.3f} (BM25 âˆ’ TF-IDF)"},
            {"label": "Rows used", "value": f"{bench.get('n_total', 0):,}", "sub": f"{bench.get('n_train', 0)} train / {bench.get('n_test', 0)} test"},
            {"label": "Label source", "value": str(bench.get("label_source", "")), "sub": "targets for the comparison"},
            {"label": "Random seed", "value": "42", "sub": "same split for both"},
        ]
    )
    st.write("")
    plot(_metric_chart(table), height=340, key="benchmark_metric_chart")
    st.dataframe(table, width="stretch")
    download_frame(table, "civiclens_tfidf_vs_bm25.csv", "Download the benchmark table", key="download_benchmark")

    section("Per-class results")
    rows = []
    for method in ("tfidf", "bm25"):
        model = bench["models"][method]
        for label, metrics in model["metrics"]["per_class"].items():
            rows.append({"Representation": model["short_name"], "Class": label, **metrics})
    per_class = pd.DataFrame(rows)
    st.dataframe(per_class, width="stretch")

    section("Confusion matrices")
    left, right = st.columns(2)
    with left:
        plot(
            _confusion(bench["models"]["tfidf"]["metrics"]["confusion_matrix"], bench["labels"], "TF-IDF"),
            height=290,
            key="confusion_tfidf",
        )
    with right:
        plot(
            _confusion(bench["models"]["bm25"]["metrics"]["confusion_matrix"], bench["labels"], "BM25"),
            height=290,
            key="confusion_bm25",
        )

    section("Efficiency and vocabulary")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Representation": bench["models"][method]["short_name"],
                    "Vocabulary size": bench["models"][method]["vocabulary_size"],
                    "Train (s)": bench["models"][method]["train_seconds"],
                    "Inference (s)": bench["models"][method]["inference_seconds"],
                    "CV folds": bench["models"][method]["cv"].get("folds"),
                    "CV F1 mean": bench["models"][method]["cv"].get("f1_macro_mean"),
                    "CV F1 std": bench["models"][method]["cv"].get("f1_macro_std"),
                }
                for method in ("tfidf", "bm25")
            ]
        ),
        width="stretch",
    )
    for warning in bench.get("warnings", []):
        note(warning, "warn")


def _render_retrieval(bench: dict) -> None:
    table = retrieval_table(bench)
    if table.empty:
        st.error(bench.get("error", "Retrieval benchmark did not produce results."))
        return
    metric_row(
        [
            {"label": "Queries", "value": f"{bench.get('n_queries', 0):,}"},
            {"label": "Documents", "value": f"{bench.get('n_documents', 0):,}"},
            {"label": "Query dropout", "value": f"{bench.get('dropout_pct', 0):.0f}%", "sub": "tokens removed"},
            {"label": "Metric", "value": "MRR + recall@k"},
        ]
    )
    st.write("")
    long_rows = []
    for _, row in table.iterrows():
        for column in table.columns:
            if column in {"Retriever", "MRR"} or column.startswith("Recall"):
                long_rows.append({"Retriever": row["Retriever"], "Metric": column, "Score": row[column]})
    long = pd.DataFrame(long_rows)
    fig = go.Figure()
    for retriever, subset in long.groupby("Retriever"):
        scores = pd.to_numeric(subset["Score"], errors="coerce").fillna(0.0)
        fig.add_trace(
            go.Bar(
                name=str(retriever),
                x=subset["Metric"],
                y=scores,
                marker=dict(color=PRIMARY if "BM25" in str(retriever) else MUTED),
                textfont=dict(size=10, color=MUTED),
                text=[f"{float(value):.2f}" for value in scores],
                textposition="outside",
                hovertemplate="%{x}: %{y:.3f}<extra></extra>",
            )
        )
    fig.update_layout(barmode="group", yaxis_title="Score", yaxis_range=[0, 1.12])
    plot(fig, height=340, key="retrieval_metric_chart")
    st.dataframe(table, width="stretch")
    download_frame(table, "civiclens_retrieval_benchmark.csv", "Download the retrieval table", key="download_retrieval")
    if bench.get("examples"):
        with st.expander("Example queries and top hits", expanded=False):
            for example in bench["examples"][:3]:
                st.markdown(f"**Partial query:** `{example.get('query', '')}`")
                st.caption(f"Original: {example.get('original', '')[:260]}")
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("**TF-IDF top 3**")
                    for hit in example.get("tfidf_top", []):
                        st.markdown(f"- {hit}")
                with c2:
                    st.markdown("**BM25 top 3**")
                    for hit in example.get("bm25_top", []):
                        st.markdown(f"- {hit}")
    for warning in bench.get("warnings", []):
        note(warning, "info")


def _render_four_way_comparison(df: pd.DataFrame) -> None:
    """Compare TF-IDF BM25."""
    section(
        "Four-model sentiment comparison",
        "All four sentiment implementations score the same feedback. Transformer models may download on first use.",
    )
    labels = None
    if "reference_sentiment_label" in df.columns and df["reference_sentiment_label"].notna().all():
        labels = df["reference_sentiment_label"].astype(str).tolist()
    st.caption(
        "TF-IDF, BM25, RoBERTa and DistilRoBERTa use the same feedback rows. TF-IDF and BM25 use supplied labels, or clearly-marked weak lexicon labels when references are absent. "
        "Accuracy and macro-F1 are shown only against supplied reference labels; TF-IDF/BM25 scores are cross-validated out-of-sample, while transformer scores are from a pretrained held-out model."
    )
    if st.button("Run all four sentiment models", type="primary", key="run_four_way_sentiment_comparison"):
        with st.spinner("Running TF-IDF, BM25, RoBERTa and DistilRoBERTa..."):
            try:
                st.session_state["four_way_sentiment"] = compare_sentiment_models(
                    df["analysis_text"].astype(str).tolist(),
                    labels,
                    transformer_model=(st.session_state.get("settings") or {}).get("transformer_model"),
                )
            except Exception as exc:
                st.session_state["four_way_sentiment"] = {"ok": False, "error": str(exc)}
        st.rerun()
    comparison = st.session_state.get("four_way_sentiment")
    if not comparison:
        st.caption("Press the button to run the comparison; model execution is intentionally explicit.")
        return
    if comparison.get("error"):
        st.error(comparison["error"])
        return
    table = pd.DataFrame(comparison.get("models", []))
    names = {"tfidf": "TF-IDF", "bm25": "BM25", "roberta": "RoBERTa", "distilroberta": "DistilRoBERTa"}
    if not table.empty:
        table.insert(1, "Model", table["model"].map(names).fillna(table["model"]))
        table = table.drop(columns=["model"], errors="ignore")
        st.dataframe(table, width="stretch")
        download_frame(table, "civiclens_four_sentiment_models.csv", "Download four-model comparison", key="download_four_way_sentiment")
    for warning in comparison.get("warnings", []):
        note(warning, "warn")


def render() -> None:
    results = get_results()
    if results is None:
        from ui.components import require_results

        require_results()
        return
    df: pd.DataFrame = results["df"]

    _render_four_way_comparison(df)
    st.write("")

    page_heading(
        "TF-IDF vs Best Match 25",
        "A like-for-like comparison: identical logistic-regression heads and splits, with only the document representation changed.",
        icon="âš–",
    )
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"""<div class="cl-card" style="min-height:154px">
<div class="cl-metric-label">TF-IDF baseline</div>
<div style="font-weight:500;font-size:1rem;margin:6px 0 7px 0;letter-spacing:-0.01em">Term frequency Ã— inverse document frequency</div>
<div style="color:{MUTED};font-size:0.8rem;line-height:1.6">Rewards terms that are frequent in one comment but rare across the corpus. Cosine-normalised. The standard, strong text baseline.</div>
</div>""",
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""<div class="cl-card" style="min-height:154px">
<div class="cl-metric-label">Okapi BM25</div>
<div style="font-weight:500;font-size:1rem;margin:6px 0 7px 0;letter-spacing:-0.01em">Saturating term frequency + length normalisation</div>
<div style="color:{MUTED};font-size:0.8rem;line-height:1.6">Adds <code>k1</code> saturation and <code>b</code> document-length normalisation. Often strong on short, uneven documents; not automatically better.</div>
</div>""",
            unsafe_allow_html=True,
        )

    st.write("")
    labels_available = "reference_sentiment_label" in df.columns and df["reference_sentiment_label"].notna().sum() >= 12
    source_note = (
        "The dataset contains sentiment labels, so the benchmark can use them as the target."
        if labels_available
        else "No usable sentiment labels were supplied. The benchmark can still run against weak lexicon labels, but that measures agreement with the lexicon, not human truth."
    )
    note(source_note, "info" if labels_available else "warn")

    use_weak = False
    if not labels_available:
        use_weak = st.checkbox("Use weak lexicon labels for a demonstration benchmark", value=True, key="use_weak_labels")

    tab_sentiment, tab_retrieval = st.tabs(["Sentiment classification", "Partial-query retrieval"])
    with tab_sentiment:
        if labels_available or use_weak:
            if st.button("Run the sentiment benchmark", type="primary", key="run_sentiment_benchmark"):
                with st.spinner("Training both representations on the same splitâ€¦"):
                    try:
                        if labels_available:
                            texts = df["analysis_text"].astype(str).tolist()
                            labels = df["reference_sentiment_label"].astype(str).tolist()
                            source = "provided labels"
                        else:
                            texts = df["analysis_text"].astype(str).tolist()
                            labels = weak_sentiment_labels(texts)
                            source = "weak lexicon labels"
                        st.session_state["bench_sentiment"] = sentiment_benchmark(
                            texts,
                            labels,
                            label_source=source,
                        )
                    except Exception as exc:
                        st.session_state["bench_sentiment"] = {"ok": False, "error": str(exc)}
                st.rerun()
            bench = st.session_state.get("bench_sentiment")
            if bench:
                _render_classification(bench)
            else:
                st.caption("Nothing runs until you press the button, so the comparison cannot be mistaken for a pre-computed result.")
        else:
            empty_state(
                "No labels for a supervised comparison",
                "Add a sentiment-label column to the dataset, or enable the weak-label demonstration above.",
                icon="âš–",
            )

    with tab_retrieval:
        st.caption(
            "A fragment of each comment (35% of tokens dropped and the rest shuffled) must retrieve the original comment. "
            "This is a synthetic robustness proxy for lexical retrieval, not a human relevance benchmark."
        )
        if st.button("Run the retrieval benchmark", type="primary", key="run_retrieval_benchmark"):
            with st.spinner("Building both retrievers and scoring partial queriesâ€¦"):
                try:
                    st.session_state["bench_retrieval"] = retrieval_benchmark(
                        df["analysis_text"].astype(str).tolist()
                    )
                except Exception as exc:
                    st.session_state["bench_retrieval"] = {"ok": False, "error": str(exc)}
            st.rerun()
        bench = st.session_state.get("bench_retrieval")
        if bench:
            _render_retrieval(bench)
        else:
            st.caption("The retrieval benchmark is independent of sentiment labels and can run on any dataset with moderately long comments.")

    st.write("")
    note(
        "<strong>How to read this page.</strong> A single hold-out split is noisy, especially with a few hundred comments. "
        "The cross-validation column is a stability check, not a guarantee. BM25 and TF-IDF often trade places depending on document length, "
        "vocabulary and domain; the point is to measure that on your data rather than assume one is better.",
        "warn",
    )

