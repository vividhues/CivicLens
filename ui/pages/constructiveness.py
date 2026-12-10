"""Constructive vs low-information."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analysis.constructiveness import ConstructivenessClassifier, load_bundled_classifier
from ui.components import (
    comment_block,
    constructiveness_histogram,
    download_frame,
    metric_row,
    note,
    page_heading,
    plot,
    section,
)
from utils.state import get_results
from utils.theme import BRONZE, INK_SCALE, MUTED, PRIMARY, apply_plotly_theme


def _confusion_figure(matrix, labels) -> go.Figure:
    data = np.asarray(matrix)
    fig = go.Figure(
        go.Heatmap(
            z=data,
            x=labels,
            y=labels,
            colorscale=INK_SCALE,
            text=data,
            texttemplate="%{text}",
            hovertemplate="True %{y} → predicted %{x}: %{z}<extra></extra>",
            colorbar=dict(title="Count", thickness=8),
        )
    )
    fig.update_layout(xaxis_title="Predicted", yaxis_title="Seed label")
    return apply_plotly_theme(fig, height=300, showlegend=False)


def _render_overview(df: pd.DataFrame, result, summary: dict) -> None:
    threshold = 0.42
    left, right = st.columns([1.2, 1])
    with left:
        section("Score distribution")
        plot(constructiveness_histogram(df["constructiveness_score"].tolist(), threshold=threshold), height=330, key="construct_hist")
    with right:
        section("Feedback types")
        type_counts = (summary.get("type_counts") or {})
        ordered = sorted(type_counts.items(), key=lambda item: item[1])
        fig = go.Figure(
            go.Bar(
                x=[value for _, value in ordered],
                y=[key for key, _ in ordered],
                orientation="h",
                marker=dict(color=[PRIMARY if str(key).startswith("Constructive") else BRONZE for key, _ in ordered]),
                text=[value for _, value in ordered],
                textposition="outside",
                textfont=dict(size=10, color=MUTED),
                hovertemplate="%{y}: %{x}<extra></extra>",
            )
        )
        fig.update_layout(xaxis_title="Comments", yaxis_title="")
        plot(fig, height=330, key="construct_types")

    section("Sentiment × usefulness")
    table = pd.crosstab(df["sentiment_label"], df["constructive_label"])
    table = table.reindex(index=["positive", "neutral", "negative"], columns=["constructive", "low-information"], fill_value=0)
    table["constructive %"] = (table["constructive"] / table.sum(axis=1).replace(0, np.nan) * 100).round(1)
    st.dataframe(table.reset_index(), width="stretch")
    note(
        "The key result is usually the <strong>negative-but-constructive</strong> group: criticism that contains reasons, "
        "alternatives, trade-offs or concrete detail. Treating all negative feedback as noise discards useful evidence.",
        "info",
    )

    section("Examples worth reading")
    negative_constructive = df[(df["sentiment_label"] == "negative") & (df["constructive_label"] == "constructive")]
    low_info_negative = df[(df["sentiment_label"] == "negative") & (df["constructive_label"] == "low-information")]
    left, right = st.columns(2)
    with left:
        st.markdown("**Negative but constructive**")
        for _, row in negative_constructive.sort_values("constructiveness_score", ascending=False).head(4).iterrows():
            comment_block(
                row.get("analysis_text", ""),
                [f"score {float(row.get('constructiveness_score', 0)):.2f}", str(row.get("constructiveness_reasons", ""))[:150]],
                max_chars=360,
            )
        if len(negative_constructive) == 0:
            st.caption("No negative-but-constructive comments were identified.")
    with right:
        st.markdown("**Negative and low-information**")
        for _, row in low_info_negative.sort_values("constructiveness_score").head(4).iterrows():
            comment_block(
                row.get("analysis_text", ""),
                [f"score {float(row.get('constructiveness_score', 0)):.2f}"],
                max_chars=360,
            )
        if len(low_info_negative) == 0:
            st.caption("No low-information negative comments were identified.")


def _render_explore(df: pd.DataFrame, result) -> None:
    section("Explore comments", "Filter by label, score and text. Scores below 0.42 are labelled low-information in this run.")
    c1, c2, c3 = st.columns([1, 1.4, 1])
    with c1:
        labels = st.multiselect("Label", ["constructive", "low-information"], default=["constructive", "low-information"], key="construct_labels")
    with c2:
        minimum = st.slider("Minimum constructiveness score", 0.0, 1.0, 0.0, 0.01, key="construct_min_score")
    with c3:
        search = st.text_input("Search", placeholder="reason, alternative, delay…", key="construct_search")

    filtered = df[df["constructive_label"].isin(labels)] if labels else df.iloc[0:0]
    filtered = filtered[filtered["constructiveness_score"] >= minimum]
    if search.strip():
        filtered = filtered[filtered["analysis_text"].str.contains(search.strip(), case=False, na=False)]
    st.caption(f"{len(filtered):,} comments match.")
    columns = ["analysis_text", "sentiment_label", "constructive_label", "feedback_type", "constructiveness_score", "has_reason", "has_alternative", "has_tradeoff", "specificity"]
    available = [column for column in columns if column in filtered.columns]
    st.dataframe(filtered[available].head(200).rename(columns={"analysis_text": "comment"}), width="stretch", height=300)
    download_frame(filtered[available], "civiclens_constructiveness.csv", "Download filtered comments", key="download_constructiveness")
    for _, row in filtered.sort_values("constructiveness_score", ascending=False).head(8).iterrows():
        comment_block(
            row.get("analysis_text", ""),
            [
                f"{row.get('feedback_type', 'n/a')}",
                f"score {float(row.get('constructiveness_score', 0)):.2f}",
                str(row.get("constructiveness_reasons", ""))[:180],
            ],
            max_chars=480,
        )


def _render_calibration(result) -> None:
    calibration = result.calibration or {}
    if not calibration:
        note("The seed classifier was not available for this run; the heuristic alone produced the labels.", "warn")
        return
    section("Seed-classifier calibration", f"{calibration.get('n', 0)} labelled seed examples · {calibration.get('folds', 0)}-fold cross-validation")
    metric_row(
        [
            {"label": "Accuracy", "value": f"{calibration.get('accuracy', 0):.3f}"},
            {"label": "Macro precision", "value": f"{calibration.get('precision_macro', 0):.3f}"},
            {"label": "Macro recall", "value": f"{calibration.get('recall_macro', 0):.3f}"},
            {"label": "Macro F1", "value": f"{calibration.get('f1_macro', 0):.3f}"},
        ]
    )
    st.write("")
    per_class = calibration.get("per_class") or {}
    if per_class:
        st.dataframe(pd.DataFrame(per_class).T.reset_index().rename(columns={"index": "Class"}), width="stretch")
    if calibration.get("confusion_matrix"):
        section("Confusion matrix")
        plot(_confusion_figure(calibration["confusion_matrix"], list(per_class.keys()) or ["constructive", "low-information"]), height=300, key="construct_confusion")
    classifier, _, _ = load_bundled_classifier()
    if classifier is not None:
        features = classifier.top_features(8)
        left, right = st.columns(2)
        with left:
            st.markdown("**Terms associated with constructive**")
            st.write(", ".join(features.get("constructive", [])))
        with right:
            st.markdown("**Terms associated with low-information**")
            st.write(", ".join(features.get("low-information", [])))
    note(
        "The seed set is a teaching artefact, not a validated gold standard. The calibration numbers show internal agreement with that seed set, "
        "not accuracy on this dataset. A proper evaluation would require independent human labels and inter-annotator agreement.",
        "warn",
    )


def _render_annotation(df: pd.DataFrame) -> None:
    """Human annotation local."""
    section(
        "Human annotation and supervised training",
        "Annotate a sample, train a TF-IDF classifier, then inspect predictions without changing the original pipeline results.",
    )
    size = st.number_input("Annotation sample size", min_value=10, max_value=500, value=30, step=10, key="annotation_size")
    if st.button("Create annotation sheet", key="create_annotation_sheet"):
        sample = df.sample(n=min(int(size), len(df)), random_state=42).copy()
        sample["label"] = ""
        st.session_state["construct_annotation"] = sample[["_row_id", "analysis_text", "label"]]
    annotation = st.session_state.get("construct_annotation")
    if annotation is None:
        st.caption("Create a sheet, label examples as constructive or low-information, and train when both classes have enough examples.")
        return
    edited = st.data_editor(
        annotation,
        column_config={"label": st.column_config.SelectboxColumn("label", options=["constructive", "low-information"])},
        disabled=["_row_id", "analysis_text"],
        hide_index=True,
        width="stretch",
        key="construct_annotation_editor",
    )
    st.session_state["construct_annotation"] = edited
    labelled = edited[edited["label"].isin(["constructive", "low-information"])]
    counts = labelled["label"].value_counts()
    st.caption(f"Labelled: {len(labelled):,} · constructive: {int(counts.get('constructive', 0))} · low-information: {int(counts.get('low-information', 0))}")
    if st.button("Train supervised classifier", key="train_constructiveness_classifier"):
        if len(labelled) < 20 or counts.min() < 5:
            st.warning("Label at least 20 comments, including at least 5 from each class.")
        else:
            model = ConstructivenessClassifier().fit(labelled["analysis_text"].tolist(), labelled["label"].tolist())
            st.session_state["annotated_constructiveness_model"] = model
            st.session_state["annotated_constructiveness_report"] = model.calibration
            st.success("Classifier trained from the annotated sample.")
    model = st.session_state.get("annotated_constructiveness_model")
    if model is not None and st.button("Predict with trained classifier", key="predict_constructiveness_classifier"):
        probabilities = model.predict_proba(df["analysis_text"].astype(str).tolist())
        predicted = np.where(probabilities >= 0.5, "constructive", "low-information")
        output = df[["_row_id", "analysis_text"]].copy()
        output["trained_label"] = predicted
        output["trained_constructiveness_probability"] = np.round(probabilities, 3)
        st.session_state["annotated_constructiveness_predictions"] = output
    if st.session_state.get("annotated_constructiveness_report"):
        st.json(st.session_state["annotated_constructiveness_report"])
    predictions = st.session_state.get("annotated_constructiveness_predictions")
    if predictions is not None:
        st.dataframe(predictions.head(200), width="stretch", height=300)
        download_frame(predictions, "civiclens_supervised_constructiveness.csv", "Download supervised predictions", key="download_supervised_constructiveness")


def render() -> None:
    results = get_results()
    if results is None:
        from ui.components import require_results

        require_results()
        return
    df: pd.DataFrame = results["df"]
    summary = results.get("summary", {})
    result = results.get("constructiveness")
    if result is None:
        from ui.components import empty_state

        empty_state("Constructiveness was not computed", "Enable it under Settings and re-run the analysis.", icon="◎")
        return
    constructive = summary.get("constructiveness") or {}

    page_heading(
        "Constructiveness",
        "Separate the emotional tone from the usefulness of the reasoning. Negative feedback can be the most useful feedback.",
        icon="◎",
    )
    metric_row(
        [
            {"label": "Constructive", "value": f"{constructive.get('constructive_pct', 0):.1f}%", "sub": f"{constructive.get('constructive', 0):,} comments"},
            {
                "label": "Negative but constructive",
                "value": f"{constructive.get('constructive_negative', 0):,}",
                "sub": "criticism with reasoning",
            },
            {"label": "Low-information", "value": f"{constructive.get('low_information_pct', 0):.1f}%", "sub": f"{constructive.get('low_information', 0):,} comments"},
            {"label": "Seed macro F1", "value": f"{(constructive.get('calibration') or {}).get('f1_macro', 0):.2f}", "sub": "internal calibration"},
        ]
    )
    st.write("")
    tab_overview, tab_explore, tab_calibration, tab_annotation = st.tabs(["Overview", "Explore", "Calibration", "Human annotation"])
    with tab_overview:
        _render_overview(df, result, constructive)
    with tab_explore:
        _render_explore(df, result)
    with tab_calibration:
        _render_calibration(result)
    with tab_annotation:
        _render_annotation(df)
