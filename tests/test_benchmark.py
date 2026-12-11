from __future__ import annotations

import pandas as pd

from analysis.benchmark import (
    benchmark_table,
    retrieval_benchmark,
    retrieval_table,
    sentiment_benchmark,
    weak_sentiment_labels,
)

TEXTS = [
    "Thank you, the new bus shelter is excellent and very useful.",
    "The staff were helpful and the process was clear and quick.",
    "I support the recycling scheme because it is a good initiative.",
    "This is a welcome step and the service works well.",
    "The service is terrible and the delay was unacceptable.",
    "Staff were rude and the online form rejected my application.",
    "The road is unsafe and the broken drain is a serious problem.",
    "I oppose the new fee because it is unfair and expensive.",
    "The office opens at nine in the morning.",
    "The form asks for a name and an address.",
    "The meeting is scheduled for the first Monday of the month.",
    "The application requires two documents and a photograph.",
]
LABELS = ["positive"] * 4 + ["negative"] * 4 + ["neutral"] * 4


def test_sentiment_benchmark_compares_both_representations():
    result = sentiment_benchmark(TEXTS, LABELS, run_cv=False, max_features=4_000)

    assert result["ok"] is True
    assert result["n_total"] == 12
    assert result["n_train"] + result["n_test"] == 12
    assert set(result["models"]) == {"tfidf", "bm25"}
    for method in ("tfidf", "bm25"):
        model = result["models"][method]
        metrics = model["metrics"]
        assert 0.0 <= metrics["accuracy"] <= 1.0
        assert 0.0 <= metrics["f1_macro"] <= 1.0
        assert set(metrics["per_class"]) <= {"positive", "negative", "neutral"}
        assert model["vocabulary_size"] > 0
        assert model["train_seconds"] >= 0
    assert result["winner_f1"] in {"TF-IDF", "BM25", "Tie"}
    assert result["label_source"] == "provided labels"


def test_sentiment_benchmark_reports_insufficient_data():
    result = sentiment_benchmark(TEXTS[:5], LABELS[:5])
    assert result["ok"] is False
    assert "12" in result["error"]

    single_class = sentiment_benchmark(TEXTS, ["positive"] * len(TEXTS))
    assert single_class["ok"] is False


def test_sentiment_benchmark_warns_for_weak_labels():
    result = sentiment_benchmark(TEXTS, LABELS, run_cv=False, label_source="weak labels")
    assert result["ok"] is True
    assert any("weak labels" in warning for warning in result["warnings"])


def test_weak_sentiment_labels_are_valid_categories():
    labels = weak_sentiment_labels(TEXTS)
    assert len(labels) == len(TEXTS)
    assert set(labels) <= {"positive", "negative", "neutral"}
    assert labels[0] == "positive"
    assert labels[4] == "negative"


def test_retrieval_benchmark_compares_retrievers(sample_df):
    result = retrieval_benchmark(
        sample_df["comment"].head(40).tolist(),
        sample_size=12,
        k_values=(1, 3),
        dropout=0.3,
    )

    assert result["ok"] is True
    assert result["n_queries"] == 12
    assert set(result["models"]) == {"tfidf", "bm25"}
    for method in ("tfidf", "bm25"):
        metrics = result["models"][method]
        assert 0.0 <= metrics["mrr"] <= 1.0
        assert 0.0 <= metrics["recall@1"] <= 1.0
        assert metrics["recall@1"] <= metrics["recall@3"]
    assert len(result["examples"]) <= 5
    assert result["warnings"]


def test_retrieval_benchmark_requires_long_documents():
    result = retrieval_benchmark(["short one", "short two"] * 4)
    assert result["ok"] is False
    assert "8" in result["error"]


def test_benchmark_tables_are_rendered_from_results(sample_df):
    result = sentiment_benchmark(TEXTS, LABELS, run_cv=False, max_features=4_000)
    table = benchmark_table(result)
    assert isinstance(table, pd.DataFrame)
    assert len(table) == 2
    assert {"Representation", "Accuracy", "F1 (macro)"} <= set(table.columns)
    assert benchmark_table({"ok": False}).empty

    retrieval = retrieval_benchmark(sample_df["comment"].head(40).tolist(), sample_size=8, k_values=(1, 3))
    retrieval_frame = retrieval_table(retrieval)
    assert isinstance(retrieval_frame, pd.DataFrame)
    assert len(retrieval_frame) == 2
    assert "MRR" in retrieval_frame.columns
    assert retrieval_table({"ok": False}).empty

