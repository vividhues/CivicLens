"""Compact evidence only"""

from __future__ import annotations

import json
from typing import Any
import numpy as np
import pandas as pd

MAX_REPRESENTATIVE_COMMENTS = 90
MAX_COMMENT_CHARS = 320


def _clip(text: Any, limit: int = MAX_COMMENT_CHARS) -> str:
    value = " ".join(str(text or "").split())
    if len(value) <= limit:
        return value
    return value[: max(0, limit - 1)].rstrip() + "…"


def _round(value: Any, digits: int = 3) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    return round(number, digits)


def _reference_metrics(results: dict) -> dict:
    """Measure how chosen"""
    frame: pd.DataFrame | None = results.get("df")
    if frame is None or "reference_sentiment_label" not in frame.columns:
        return {}
    reference = frame["reference_sentiment_label"].astype("string")
    predicted = frame["sentiment_label"].astype("string")
    mask = reference.notna() & predicted.notna()
    if int(mask.sum()) < 8:
        return {}
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    from analysis.sentiment import out_of_sample_predictions

    backend = results.get("sentiment").backend if results.get("sentiment") is not None else None
    y_true = reference[mask].tolist()
    evaluation = "in-sample agreement"
    y_pred = predicted[mask].tolist()
    if backend in {"tfidf", "bm25"}:
        # Models trained supplied
        # Out fold instead
        cross_validated = out_of_sample_predictions(
            frame.loc[mask, "analysis_text"].astype(str).tolist(),
            y_true,
            method=str(backend),
        )
        if cross_validated is None:
            return {}
        y_pred, folds = cross_validated
        evaluation = f"{folds}-fold cross-validation"
    elif backend and backend != "skipped":
        evaluation = "held-out pretrained model"
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    return {
        "n_labelled": int(mask.sum()),
        "backend": backend,
        "evaluation": evaluation,
        "accuracy": _round(accuracy_score(y_true, y_pred)),
        "precision_macro": _round(precision),
        "recall_macro": _round(recall),
        "f1_macro": _round(f1),
        "note": "Agreement with the labels supplied in the uploaded dataset, not an independent human evaluation.",
    }


def _representative_comments(frame: pd.DataFrame, indices: Iterable[int]) -> list[str]:
    texts: list[str] = []
    text_col = "analysis_text" if "analysis_text" in frame.columns else None
    if text_col is None:
        return texts
    for index in indices:
        try:
            value = frame.iloc[int(index)][text_col]
        except (IndexError, KeyError):
            continue
        clipped = _clip(value)
        if clipped and clipped not in texts:
            texts.append(clipped)
        if len(texts) >= 4:
            break
    return texts


def build_evidence_bundle(
    results: dict,
    *,
    max_topics: int = 8,
    max_clusters: int = 6,
    max_clauses: int = 10,
    max_claims: int = 8,
    max_blindspots: int = 6,
    max_comments: int = MAX_REPRESENTATIVE_COMMENTS,
) -> dict:
    """Select trim structured"""
    if not results or "summary" not in results:
        raise ValueError("Run the analysis before building an evidence bundle.")

    summary = results.get("summary", {})
    overview = dict(summary.get("overview", {}))
    frame: pd.DataFrame = results.get("df")
    budget = {"comments": 0}

    def take_comments(indices: Iterable[int]) -> list[str]:
        remaining = max(0, max_comments - budget["comments"])
        if remaining <= 0:
            return []
        chosen = _representative_comments(frame, indices)[:remaining]
        budget["comments"] += len(chosen)
        return chosen

    sentiment = summary.get("sentiment") or {}
    emotion = summary.get("emotion") or {}
    constructiveness = summary.get("constructiveness") or {}
    topics = results.get("topics")
    coordination = results.get("coordination")
    clause_mapping = results.get("clause_mapping")
    arguments = results.get("arguments")
    blindspots = results.get("blindspots")
    temporal = summary.get("temporal") or {}
    historical = summary.get("historical") or {}

    topic_items: list[dict] = []
    if topics is not None:
        for topic in list(topics.topic_info)[:max_topics]:
            topic_items.append(
                {
                    "topic_id": topic.get("id"),
                    "label": topic.get("label"),
                    "comments": topic.get("size"),
                    "share_pct": topic.get("share"),
                    "keywords": list(topic.get("keywords", []))[:8],
                    "sentiment": topic.get("sentiment", {}),
                    "emotion": topic.get("emotion", {}),
                    "representative_comments": take_comments(topic.get("representative_indices", [])),
                }
            )

    cluster_items: list[dict] = []
    if coordination is not None:
        for cluster in list(coordination.clusters)[:max_clusters]:
            cluster_items.append(
                {
                    "cluster_id": cluster.get("cluster_id"),
                    "size": cluster.get("size"),
                    "share_pct": cluster.get("share_pct"),
                    "mean_similarity": cluster.get("mean_similarity"),
                    "time_concentration": cluster.get("time_concentration"),
                    "time_span_hours": cluster.get("time_span_hours"),
                    "unique_authors": cluster.get("unique_authors"),
                    "risk_band": cluster.get("risk_band"),
                    "risk_score": cluster.get("risk_score"),
                    "shared_terms": list(cluster.get("shared_terms", []))[:8],
                    "representative_comments": take_comments(cluster.get("representative_indices", [])),
                }
            )

    clause_items: list[dict] = []
    if clause_mapping is not None:
        for clause in list(clause_mapping.clause_summaries)[:max_clauses]:
            clause_items.append(
                {
                    "clause_id": clause.get("clause_id"),
                    "title": clause.get("title"),
                    "text": _clip(clause.get("text"), 420),
                    "comments": clause.get("comments"),
                    "share_pct": clause.get("share_pct"),
                    "opposition_pct": clause.get("opposition_pct"),
                    "constructive_pct": clause.get("constructive_pct"),
                    "sentiment": clause.get("sentiment", {}),
                    "stances": clause.get("stances", {}),
                    "keywords": list(clause.get("keywords", []))[:8],
                    "representative_comments": take_comments(clause.get("representative_indices", [])),
                }
            )

    claim_items: list[dict] = []
    if arguments is not None:
        for cluster in list(arguments.claim_clusters)[:max_claims]:
            claim_items.append(
                {
                    "claim": _clip(cluster.get("claim"), 260),
                    "comments": cluster.get("size"),
                    "dominant_stance": cluster.get("dominant_stance"),
                    "dominant_sentiment": cluster.get("dominant_sentiment"),
                    "clauses": list(cluster.get("clauses", []))[:4],
                    "example_reasons": [_clip(reason, 220) for reason in list(cluster.get("reasons", []))[:3]],
                }
            )

    blindspot_items: list[dict] = []
    if blindspots is not None:
        for topic in list(blindspots.topics)[:max_blindspots]:
            if not topic.get("surfaced", True):
                continue
            blindspot_items.append(
                {
                    "rank": topic.get("rank"),
                    "label": topic.get("label"),
                    "comments": topic.get("size"),
                    "share_pct": topic.get("share_pct"),
                    "score": topic.get("score"),
                    "rarity": topic.get("rarity"),
                    "novelty": topic.get("novelty"),
                    "specificity": topic.get("specificity"),
                    "impact": topic.get("impact"),
                    "negative_share": topic.get("negative_share"),
                    "constructive_mean": topic.get("constructive_mean"),
                    "review_question": topic.get("review_question"),
                    "representative_comments": take_comments(topic.get("representative_indices", [])),
                }
            )

    bundle = {
        "dataset": {
            "name": overview.get("dataset_name"),
            "rows_uploaded": overview.get("n_rows_uploaded"),
            "rows_analysed": overview.get("n_analyzed"),
            "columns": overview.get("n_columns"),
            "text_column": overview.get("text_col"),
            "policy_document": overview.get("policy_name"),
            "historical_document": overview.get("historical_name"),
            "analysed_at": overview.get("created_at"),
        },
        "pipeline": {
            "backends": overview.get("backends", {}),
            "config": {
                key: value
                for key, value in (overview.get("config") or {}).items()
                if key
                in {
                    "sentiment_backend",
                    "emotion_backend",
                    "similarity_method",
                    "n_topics",
                    "coordination_threshold",
                    "clause_min_similarity",
                }
            },
            "elapsed_seconds": overview.get("elapsed_seconds"),
        },
        "sentiment": {
            "counts": sentiment.get("counts"),
            "percentages": sentiment.get("percentages"),
            "dominant": sentiment.get("dominant"),
            "mean_polarity": sentiment.get("mean_polarity"),
        },
        "emotion": {
            "counts": emotion.get("counts"),
            "percentages": emotion.get("percentages"),
            "dominant": emotion.get("dominant"),
        },
        "constructiveness": {
            "constructive_pct": constructiveness.get("constructive_pct"),
            "low_information_pct": constructiveness.get("low_information_pct"),
            "constructive_negative_comments": constructiveness.get("constructive_negative"),
            "type_counts": constructiveness.get("type_counts"),
            "mean_score": constructiveness.get("mean_score"),
            "calibration": constructiveness.get("calibration"),
        },
        "topics": topic_items,
        "temporal": {
            key: temporal.get(key)
            for key in (
                "n_with_dates",
                "date_start",
                "date_end",
                "span_days",
                "frequency",
                "peak_negative_period",
                "peak_negative_share",
                "peak_volume_period",
                "peak_volume",
                "trend",
                "n_change_points",
            )
            if key in temporal
        },
        "coordination": {
            "summary": {
                key: coordination.summary.get(key)
                for key in ("n_clusters", "flagged_comments", "pct_flagged", "largest_cluster", "elevated_clusters", "threshold")
            }
            if coordination is not None
            else {},
            "clusters": cluster_items,
        },
        "clause_mapping": {
            "summary": {
                key: clause_mapping.summary.get(key)
                for key in ("n_clauses", "n_clauses_matched", "n_mapped", "pct_mapped", "method", "top_clause")
            }
            if clause_mapping is not None
            else {},
            "clauses": clause_items,
        },
        "arguments": {
            "summary": {
                key: (arguments.summary or {}).get(key)
                for key in ("n_claims", "n_clusters", "n_with_reasons", "support", "oppose")
            }
            if arguments is not None
            else {},
            "claims": claim_items,
        },
        "blindspots": {
            "formula": blindspots.formula if blindspots is not None else None,
            "topics": blindspot_items,
        },
        "historical": historical,
        "reference_validation": _reference_metrics(results),
        "warnings": list(results.get("warnings", [])),
        "evidence_rules": [
            "All counts are computed from the uploaded dataset by the local analytics pipeline.",
            "Representative comments are excerpts, not the full dataset.",
            "Coordination flags are similarity patterns, not proof of manipulation.",
            "Blind-spot scores prioritise review; rare does not automatically mean important.",
            "Temporal associations are not causal claims.",
            "Nothing here describes people who did not submit feedback.",
        ],
    }
    return bundle


_PROTECTED_KEYS = {"warnings", "evidence_rules"}


def _compact(bundle: dict) -> str:
    return json.dumps(bundle, ensure_ascii=False, separators=(",", ":"), default=str)


def _largest_list(node: Any) -> list | None:
    """Find the largest"""
    best: list | None = None

    def walk(value: Any) -> None:
        nonlocal best
        if isinstance(value, list) and (best is None or len(value) > len(best)):
            best = value
        if isinstance(value, dict):
            for child_key, child in value.items():
                if child_key not in _PROTECTED_KEYS:
                    walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    walk(node)
    return best


def _trim_lists(node: Any) -> bool:
    target = _largest_list(node)
    if not target:
        return False
    target.pop()
    return True


def evidence_to_text(bundle: dict, max_chars: int = 26_000) -> str:
    """Serialise the bundle"""
    import copy

    working = copy.deepcopy(bundle)
    text = _compact(working)
    while len(text) > max_chars and _trim_lists(working):
        text = _compact(working)
    if len(text) <= max_chars:
        return text
    essentials = {
        key: working.get(key)
        for key in ("dataset", "sentiment", "warnings", "evidence_rules", "reference_validation")
        if key in working
    }
    essentials.setdefault("warnings", [])
    essentials.setdefault("evidence_rules", [])
    return _compact(essentials)
