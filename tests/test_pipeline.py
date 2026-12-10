from __future__ import annotations

import pandas as pd
import pytest

from analysis.pipeline import DEFAULT_CONFIG, AnalysisCancelled, run_pipeline

EXPECTED_KEYS = {
    "df",
    "profile",
    "sentiment",
    "emotion",
    "constructiveness",
    "topics",
    "temporal",
    "coordination",
    "clause_mapping",
    "arguments",
    "blindspots",
    "historical",
    "summary",
    "config",
    "warnings",
    "created_at",
    "n_analyzed",
    "elapsed_seconds",
}


def test_full_pipeline_returns_structured_evidence(toy_results, toy_df):
    result = toy_results

    assert EXPECTED_KEYS <= set(result)
    assert result["n_analyzed"] == len(toy_df)
    assert len(result["df"]) == len(toy_df)
    assert result["elapsed_seconds"] >= 0
    assert result["config"]["n_topics"] == 6
    assert result["sentiment"].backend in {"tfidf", "bm25", "roberta", "distilroberta", "distilbert", "skipped"}
    assert result["emotion"] is not None
    assert result["constructiveness"] is not None
    assert result["topics"] is not None
    assert result["temporal"] is not None
    assert result["coordination"] is not None
    assert result["clause_mapping"] is not None
    assert result["arguments"] is not None
    assert result["blindspots"] is not None

    frame = result["df"]
    for column in (
        "analysis_text",
        "sentiment_label",
        "sentiment_score",
        "emotion_label",
        "constructiveness_score",
        "topic_id",
        "coordination_flag",
        "matched_clause_id",
        "argument_claim",
        "reference_sentiment_label",
    ):
        assert column in frame.columns

    assert frame["sentiment_label"].isin({"positive", "neutral", "negative"}).all()
    assert result["summary"]
    assert isinstance(result["warnings"], list)


def test_pipeline_prefers_supplied_clause_column(toy_results):
    frame = toy_results["df"]
    labelled = frame["reference_clause_id"].fillna("").astype(str).str.strip().ne("")

    assert labelled.any()
    assert (frame.loc[labelled, "matched_clause_id"] == frame.loc[labelled, "reference_clause_id"]).all()


def test_pipeline_reports_clause_matcher_agreement(toy_results):
    agreement = toy_results["summary"]["clause_mapping"].get("reference_agreement")

    assert agreement is not None
    assert agreement["n"] >= 8
    assert 0 <= agreement["accuracy"] <= 1
    assert agreement["method"] == "TFIDF"


def test_pipeline_echoes_disabled_modules(toy_df, toy_profile, policy_text):
    config = {
        "enable_emotion": False,
        "enable_topics": False,
        "enable_coordination": False,
        "enable_arguments": False,
        "enable_clause_mapping": False,
        "enable_blindspots": False,
        "enable_temporal": False,
        "enable_constructiveness": False,
        "max_rows": 100,
    }
    result = run_pipeline(toy_df, toy_profile.text_col, toy_profile, policy_text=policy_text, config=config)

    assert result["emotion"] is None
    assert result["topics"] is None
    assert result["coordination"] is None
    assert result["arguments"] is None
    assert result["clause_mapping"] is None
    assert result["blindspots"] is None
    assert result["temporal"] is None
    assert result["constructiveness"] is None


def test_pipeline_samples_above_row_cap(toy_df, toy_profile):
    result = run_pipeline(
        toy_df,
        toy_profile.text_col,
        toy_profile,
        config={"max_rows": 10, "enable_topics": False, "enable_coordination": False},
    )

    assert result["n_analyzed"] == 10
    assert any("analysis cap" in warning for warning in result["warnings"])


def test_pipeline_falls_back_to_transformer_without_sentiment_labels(toy_df, policy_text):
    unlabelled = toy_df.drop(columns=["sentiment_label"])
    from utils.profiler import profile_dataframe

    profile = profile_dataframe(unlabelled, policy_text=policy_text)
    result = run_pipeline(
        unlabelled,
        profile.text_col,
        profile,
        policy_text=policy_text,
        config={"sentiment_backend": "tfidf", "enable_topics": False, "enable_coordination": False},
    )

    assert result["sentiment"].backend in {"roberta", "distilroberta", "distilbert", "skipped"}
    assert any("needs a labelled sentiment column" in warning for warning in result["warnings"])


def test_pipeline_progress_is_monotonic(toy_df, toy_profile):
    updates: list[tuple[int, int, str]] = []
    run_pipeline(
        toy_df,
        toy_profile.text_col,
        toy_profile,
        config={"max_rows": 100, "enable_topics": False, "enable_coordination": False},
        progress_cb=lambda completed, total, label: updates.append((completed, total, label)),
    )

    assert updates
    assert updates[-1][0] == updates[-1][1]
    assert all(earlier[0] <= later[0] for earlier, later in zip(updates, updates[1:]))
    assert all(total > 0 for _, total, _ in updates)


def test_pipeline_can_be_cancelled(toy_df, toy_profile):
    with pytest.raises(AnalysisCancelled):
        run_pipeline(
            toy_df,
            toy_profile.text_col,
            toy_profile,
            config={"max_rows": 100},
            should_cancel=lambda: True,
        )


def test_pipeline_validates_inputs(toy_df, toy_profile):
    with pytest.raises(ValueError, match="empty"):
        run_pipeline(pd.DataFrame(), toy_profile.text_col, toy_profile)
    with pytest.raises(ValueError, match="valid feedback text column"):
        run_pipeline(toy_df, "not_a_column", toy_profile)
    with pytest.raises(ValueError, match="No usable feedback text"):
        run_pipeline(
            pd.DataFrame({"comment": ["", "...", "a"]}),
            "comment",
            toy_profile,
            config={"max_rows": 100},
        )


def test_default_config_is_conservative():
    assert DEFAULT_CONFIG["max_rows"] >= 1_000
    assert 0 < DEFAULT_CONFIG["coordination_threshold"] < 1
    assert 0 < DEFAULT_CONFIG["clause_min_similarity"] < 1
    assert DEFAULT_CONFIG["sentiment_backend"] == "tfidf"
    assert DEFAULT_CONFIG["similarity_method"] in {"tfidf", "bm25"}
