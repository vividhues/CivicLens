"""module notes"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from analysis.clause_mapping import infer_stance
from analysis.preprocess import clean_text, is_meaningful_text, tokenize
from analysis.temporal import analyze_temporal
from llm.evidence import _reference_metrics, evidence_to_text
from utils.data_loader import load_dataframe
from utils.pdf_export import build_pdf_report
from utils.profiler import normalize_sentiment_labels
from utils.state import DEFAULT_SETTINGS, PAGES


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([1, 2, 3, 4, 5], ["negative", "negative", "neutral", "positive", "positive"]),
        ([0, 1, 1, 0], ["negative", "positive", "positive", "negative"]),
        ([-1, 0, 1], ["negative", "neutral", "positive"]),
        ([1, 5, 10], ["negative", "neutral", "positive"]),
        ([0.9, 0.1, 0.5], ["positive", "negative", "neutral"]),
    ],
)
def test_normalize_sentiment_labels_uses_column_scale(values, expected):
    assert list(normalize_sentiment_labels(pd.Series(values))) == expected


@pytest.mark.parametrize(
    ("text", "sentiment_label", "expected"),
    [
        ("I do not support this scheme", "negative", "Oppose"),
        ("I cannot support this at all", "negative", "Oppose"),
        ("I do not oppose the plan", "positive", "Support"),
        ("I am not in favour of this scheme", "negative", "Oppose"),
        ("I am in favour of this scheme", "positive", "Support"),
        ("The bus should stop at the market", "neutral", "Neutral"),
        ("They will scrap the old buses", "neutral", "Neutral"),
    ],
)
def test_infer_stance_handles_negation_and_neutral_markers(text, sentiment_label, expected):
    assert infer_stance(text, sentiment_label) == expected


def test_clean_text_preserves_angle_bracket_measurements():
    cleaned = clean_text("Limit land <2 hectares is unfair, income >1 lakh ok <b>bold</b>")
    assert "<2 hectares" in cleaned
    assert ">1 lakh" in cleaned
    assert "<b>" not in cleaned
    assert "bold" in cleaned


def test_devanagari_text_is_kept_and_tokenised():
    text = "यह योजना अच्छी नहीं है"
    assert len(tokenize(text)) >= 2
    assert is_meaningful_text(text)


def test_evidence_to_text_stays_valid_json_and_keeps_critical_keys():
    bundle = {
        "warnings": ["warning"],
        "evidence_rules": ["rule"],
        "dataset": {"name": "test"},
        "topics": [{"text": "x" * 500} for _ in range(200)],
    }
    text = evidence_to_text(bundle, max_chars=5_000)
    assert len(text) <= 5_000
    parsed = json.loads(text)
    assert parsed["warnings"] == ["warning"]
    assert parsed["evidence_rules"] == ["rule"]


def test_single_column_csv_keeps_commas_in_comments():
    frame = load_dataframe(b"feedback\nI like this, but it is slow\nGreat, thanks\n", "feedback.csv")
    assert list(frame["feedback"]) == ["I like this, but it is slow", "Great, thanks"]


def test_csv_reports_skipped_rows():
    raw = b"text,label\nok,positive\nthis,row,has,too,many,fields\n"
    frame = load_dataframe(raw, "feedback.csv")
    assert frame.attrs.get("skipped_rows") == 1


def test_pdf_report_escapes_markup_like_text():
    bundle = {"dataset": {"name": "<bad & text>"}, "warnings": ["<unclosed"]}
    pdf = build_pdf_report(bundle, report_text="Revenue < 5 & costs > 3 <b>unclosed")
    assert pdf.startswith(b"%PDF")


def test_constructiveness_recognises_policy_suggestions():
    from analysis.constructiveness import heuristic_features

    features = heuristic_features(
        "The government should cut duty on lithium batteries to make electric vehicles affordable"
    )
    assert features["score"] >= 0.42


def test_temporal_change_points_ignore_tiny_periods():
    dates = (
        ["2024-01-01"] * 10
        + ["2024-01-02"] * 10
        + ["2024-01-03"] * 10
        + ["2024-01-04"] * 2
    )
    labels = ["positive"] * 30 + ["negative"] * 2
    result = analyze_temporal(dates, labels, frequency="day")
    assert result.change_points == []


def test_defaults_and_navigation_include_handoff_fixes():
    assert DEFAULT_SETTINGS["max_rows"] == 5_000
    assert DEFAULT_SETTINGS["sentiment_backend"] == "roberta"
    pages = {key for key, _, _ in PAGES}
    assert {"comparison", "models", "export"} <= pages


def test_streamlit_config_is_local_and_stable():
    config = Path(".streamlit/config.toml").read_text(encoding="utf-8")
    assert 'address = "127.0.0.1"' in config
    assert "runOnSave = false" in config


def test_default_emotion_model_is_pytorch_compatible():
    from analysis.emotion import _DEFAULT_EMOROBERTA

    assert _DEFAULT_EMOROBERTA == "j-hartmann/emotion-english-distilroberta-base"


def test_spam_clusters_flag_bursts_without_author_concentration():
    from ui.pages.review_integrity import _identical_text_bursts, _potential_spam_clusters

    frame = pd.DataFrame(
        {
            "coordination_cluster": [1] * 30,
            "sentiment_label": ["negative"] * 30,
            "analysis_text": ["same copied text"] * 30,
        }
    )
    cluster = {
        "cluster_id": 1,
        "size": 30,
        "unique_authors": 30,
        "time_concentration": 0.9,
    }
    assert len(_potential_spam_clusters(frame, [cluster])) == 1
    assert _identical_text_bursts(frame)[0]["count"] == 30


def test_integrity_provider_switch_writes_report_provider():
    from ui.pages import review_integrity

    source = inspect.getsource(review_integrity)
    assert "integrity_report_provider" not in source
    assert '"report_provider"' in source


def test_reference_metrics_are_cross_validated_for_tfidf():
    texts = [f"comment {index} about bus delays and fares" for index in range(12)]
    labels = ["positive", "negative"] * 6
    frame = pd.DataFrame(
        {
            "analysis_text": texts,
            "reference_sentiment_label": labels,
            "sentiment_label": labels,
        }
    )
    metrics = _reference_metrics({"df": frame, "sentiment": SimpleNamespace(backend="tfidf")})
    assert metrics
    assert metrics["evaluation"].endswith("cross-validation")
