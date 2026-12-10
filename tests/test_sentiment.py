from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis.sentiment import (
    DistilbertSentimentAnalyzer,
    RoberTaSentimentAnalyzer,
    SklearnSentimentAnalyzer,
    add_sentiment_columns,
    build_sentiment_analyzer,
    out_of_sample_predictions,
    sentiment_statistics_by,
    summarize_sentiment,
)


TRAIN_TEXTS = [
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
TRAIN_LABELS = ["positive"] * 4 + ["negative"] * 4 + ["neutral"] * 4


@pytest.mark.parametrize("backend", ["tfidf", "bm25"])
def test_sklearn_backends_train_and_predict(backend):
    analyzer = SklearnSentimentAnalyzer(method=backend)
    analyzer.fit(TRAIN_TEXTS, TRAIN_LABELS)

    result = analyzer.predict(TRAIN_TEXTS[:4])
    assert len(result.labels) == 4
    assert result.backend == backend
    assert np.allclose(
        result.probabilities["positive"] + result.probabilities["neutral"] + result.probabilities["negative"],
        1.0,
    )
    assert analyzer.top_features(n=3)


def test_sklearn_backend_validates_training_data():
    with pytest.raises(ValueError):
        SklearnSentimentAnalyzer().fit(["only one class"] * 6, ["positive"] * 6)
    with pytest.raises(ValueError):
        SklearnSentimentAnalyzer().fit(TRAIN_TEXTS[:3], TRAIN_LABELS[:3])


def test_build_sentiment_analyzer_modes():
    analyzer, warnings = build_sentiment_analyzer("tfidf", texts=TRAIN_TEXTS, labels=TRAIN_LABELS)
    assert isinstance(analyzer, SklearnSentimentAnalyzer)
    assert warnings == []

    analyzer, warnings = build_sentiment_analyzer("bm25", texts=TRAIN_TEXTS, labels=TRAIN_LABELS)
    assert isinstance(analyzer, SklearnSentimentAnalyzer)
    assert warnings == []

    with pytest.raises(ValueError):
        build_sentiment_analyzer("tfidf")
    with pytest.raises(ValueError):
        build_sentiment_analyzer("unknown")


def test_roberta_backend_reports_missing_optional_dependency():
    from analysis.sentiment import HFTransformerSentimentAnalyzer, RoberTaSentimentAnalyzer

    if HFTransformerSentimentAnalyzer.is_available():
        pytest.skip("Optional transformer stack is installed")

    with pytest.raises(RuntimeError, match="not installed"):
        build_sentiment_analyzer("roberta")


def test_distilbert_backend_reports_missing_optional_dependency():
    from analysis.sentiment import DistilbertSentimentAnalyzer, HFTransformerSentimentAnalyzer

    if HFTransformerSentimentAnalyzer.is_available():
        pytest.skip("Optional transformer stack is installed")

    with pytest.raises(RuntimeError, match="not installed"):
        build_sentiment_analyzer("distilbert")


def test_roberta_and_distilbert_are_transformer_subclasses():
    from analysis.sentiment import HFTransformerSentimentAnalyzer

    assert issubclass(RoberTaSentimentAnalyzer, HFTransformerSentimentAnalyzer)
    assert issubclass(DistilbertSentimentAnalyzer, HFTransformerSentimentAnalyzer)
    assert RoberTaSentimentAnalyzer.name == "roberta"
    assert DistilbertSentimentAnalyzer.name == "distilbert"
    assert RoberTaSentimentAnalyzer._default_model.endswith("twitter-roberta-base-sentiment-latest")
    assert DistilbertSentimentAnalyzer._default_model.endswith("sst-2-english")


def test_out_of_sample_predictions_cover_every_labelled_row():
    predictions, folds = out_of_sample_predictions(TRAIN_TEXTS, TRAIN_LABELS)

    assert folds == 4
    assert len(predictions) == len(TRAIN_TEXTS)
    assert set(predictions) <= set(TRAIN_LABELS)


def test_summarize_sentiment_counts_and_percentages():
    summary = summarize_sentiment(["positive", "positive", "negative", "neutral"], [0.8, 0.4, -0.6, 0.0])

    assert summary["total"] == 4
    assert summary["counts"]["positive"] == 2
    assert summary["percentages"]["positive"] == pytest.approx(50.0)
    assert summary["dominant"] == "positive"
    assert summary["mean_polarity"] == pytest.approx(0.15)

    empty = summarize_sentiment([])
    assert empty["total"] == 0
    assert empty["dominant"] == "neutral"


def test_add_sentiment_columns_and_group_statistics():
    frame = pd.DataFrame({"comment": ["a", "b", "c"], "region": ["A", "A", "B"]})
    result = SklearnSentimentAnalyzer(method="tfidf")
    result.fit(TRAIN_TEXTS, TRAIN_LABELS)
    result = result.predict(frame["comment"])

    enriched = add_sentiment_columns(frame, "comment", result)
    for column in ("sentiment_label", "sentiment_score", "sentiment_confidence"):
        assert column in enriched.columns
    assert "sentiment_prob_positive" in enriched.columns

    enriched["sentiment_label"] = ["positive", "negative", "positive"]
    stats = sentiment_statistics_by(enriched, "region")
    assert set(stats["region"]) == {"A", "B"}
    assert stats.loc[stats["region"] == "B", "positive"].iloc[0] == pytest.approx(100.0)
    assert stats.loc[stats["region"] == "A", "comments"].iloc[0] == 2
