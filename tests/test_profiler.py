from __future__ import annotations

import pandas as pd
import pytest

from utils.profiler import (
    apply_overrides,
    normalize_sentiment_labels,
    profile_dataframe,
    validate_schema,
)


def test_profile_detects_core_roles(sample_df, policy_text):
    profile = profile_dataframe(sample_df, source_name="civic_feedback.csv", policy_text=policy_text)

    assert profile.text_col == "comment"
    assert profile.date_col == "date"
    assert profile.author_col == "author_id"
    assert profile.category_col in {"respondent_category", "channel", "region"}
    assert profile.clause_col == "policy_clause"
    assert profile.sentiment_label_col == "sentiment_label"
    assert profile.rating_col == "rating"
    assert profile.n_rows == len(sample_df)
    assert profile.source_name == "civic_feedback.csv"
    assert profile.capabilities["topics"]["available"] is True
    assert profile.capabilities["clause_mapping"]["available"] is True


def test_profile_warns_when_no_text_column_exists():
    frame = pd.DataFrame({"a": [1, 2, 3, 4], "b": [5, 6, 7, 8]})
    profile = profile_dataframe(frame)

    assert profile.text_col is None
    assert any("No reliable feedback text column" in warning for warning in profile.warnings)
    assert profile.capabilities["sentiment"]["available"] is False


def test_profile_marks_small_datasets_unstable():
    frame = pd.DataFrame({"comment": [f"Feedback number {index} is useful." for index in range(8)]})
    profile = profile_dataframe(frame)

    assert profile.capabilities["topics"]["available"] is True
    assert profile.capabilities["coordination"]["available"] is True
    assert profile.capabilities["blindspots"]["available"] is False
    assert any("Very small dataset" in warning for warning in profile.warnings)


def test_capabilities_require_optional_context():
    frame = pd.DataFrame({"comment": [f"Feedback number {index} has enough words to count." for index in range(20)]})
    profile = profile_dataframe(frame)

    assert profile.capabilities["temporal"]["available"] is False
    assert profile.capabilities["clause_mapping"]["available"] is False
    assert profile.capabilities["historical"]["available"] is False
    assert profile.capabilities["category_breakdown"]["available"] is False


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("POS", "positive"),
        ("negative", "negative"),
        ("mixed", "neutral"),
        ("support", "positive"),
        ("oppose", "negative"),
        ("very positive", "positive"),
        ("0.9", "positive"),
        ("0.1", "negative"),
        ("0.5", "neutral"),
        ("-0.8", "negative"),
        ("0.8", "positive"),
        ("1", "positive"),
        ("5", "positive"),
        ("3", "neutral"),
        ("7", "positive"),
        ("2", "negative"),
        (None, pd.NA),
        ("unparseable", pd.NA),
    ],
)
def test_normalize_sentiment_labels(raw, expected):
    result = normalize_sentiment_labels(pd.Series([raw])).iloc[0]
    if expected is pd.NA:
        assert result is pd.NA
    else:
        assert result == expected


def test_apply_overrides_changes_roles_and_capabilities():
    frame = pd.DataFrame(
        {
            "free_text": [
                "The bus service is late every morning and the app does not show updates.",
                "Staff were helpful but the queue moved slowly at the office.",
                "I support the new recycling collection and the clear schedule.",
                "The online form rejected my application without a written reason.",
            ],
            "timestamp": ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"],
            "who": ["A", "B", "A", "C"],
            "sentiment": ["negative", "neutral", "positive", "negative"],
        }
    )
    profile = profile_dataframe(frame)
    overridden = apply_overrides(
        profile,
        {"text": "free_text", "date": "timestamp", "author": "who", "sentiment_label": "sentiment"},
        policy_text="Section 1. The agency shall publish service standards.",
    )

    assert overridden.text_col == "free_text"
    assert overridden.date_col == "timestamp"
    assert overridden.author_col == "who"
    assert overridden.sentiment_label_col == "sentiment"
    assert overridden.capabilities["clause_mapping"]["available"] is True
    assert overridden.capabilities["temporal"]["available"] is False  # Fewer rows


def test_validate_schema_reports_unusable_feedback_text():
    frame = pd.DataFrame({"comment": ["", None, "A usable comment about the scheme."]})
    profile = profile_dataframe(frame)

    issues = validate_schema(frame, profile)

    assert any("empty feedback text" in message for _, message in issues)
    assert all(level in {"error", "warn", "ok"} for level, _ in issues)


def test_validate_schema_passes_a_clean_dataset(sample_df):
    profile = profile_dataframe(sample_df)

    assert validate_schema(sample_df, profile) == [("ok", "Required fields are present and usable.")]


def test_profile_serialises_to_dict(sample_df):
    profile = profile_dataframe(sample_df)
    payload = profile.to_dict()

    assert payload["n_rows"] == len(sample_df)
    assert isinstance(payload["columns"], list)
    assert payload["columns"][0]["Column"]
    assert isinstance(profile.display_frame(), pd.DataFrame)
    assert set(profile.role_map()) >= {"text", "date", "author", "sentiment_label"}
