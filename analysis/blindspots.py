"""Potential blind-spot rare-insight."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .sentiment import SENTIMENT_LABELS
from .topics import TopicResult, discover_topics


@dataclass
class BlindSpotResult:
    topics: list[dict]
    outliers: list[dict]
    summary: dict
    formula: str
    warnings: list[str] = field(default_factory=list)


def _topic_centroids(texts: Sequence[str], labels: np.ndarray) -> tuple[dict[int, np.ndarray], list[str]]:
    try:
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            max_df=0.95,
            sublinear_tf=True,
            stop_words="english",
        )
        matrix = vectorizer.fit_transform([str(text or "") for text in texts])
    except ValueError:
        return {}, []
    centroids: dict[int, np.ndarray] = {}
    for label in sorted(set(int(value) for value in labels)):
        indices = np.where(labels == label)[0]
        if len(indices) == 0:
            continue
        centroid = np.asarray(matrix[indices].mean(axis=0))
        centroids[label] = normalize(centroid, norm="l2").ravel()
    return centroids, list(vectorizer.get_feature_names_out())


def _novelty_scores(centroids: dict[int, np.ndarray]) -> dict[int, float]:
    if not centroids:
        return {}
    labels = list(centroids)
    matrix = np.vstack([centroids[label] for label in labels])
    similarity = matrix @ matrix.T
    novelty: dict[int, float] = {}
    for idx, label in enumerate(labels):
        if len(labels) <= 1:
            novelty[label] = 1.0
            continue
        others = np.delete(similarity[idx], idx)
        novelty[label] = float(np.clip(1.0 - float(others.max()), 0.0, 1.0))
    return novelty


def _ensure_topics(
    texts: Sequence[str],
    sentiment_labels: Sequence[str],
    topic_result: TopicResult | None,
) -> tuple[TopicResult, list[str]]:
    warnings: list[str] = []
    if topic_result is not None and topic_result.n_topics >= 2 and len(topic_result.labels) == len(texts):
        return topic_result, warnings
    if len(texts) < 15:
        return (
            TopicResult(
                labels=np.zeros(len(texts), dtype=int),
                probabilities=np.ones(len(texts)),
                topic_info=[],
                method="none",
                n_topics=0,
                vocabulary_size=0,
            ),
            ["At least 15 text records are needed for rare-theme comparison."],
        )
    n_topics = int(min(6, max(2, len(texts) // 25)))
    fallback = discover_topics(
        texts,
        sentiment_labels=sentiment_labels,
        n_topics=n_topics,
        method="nmf",
    )
    warnings.append(
        "The primary topic model produced fewer than two themes; a fallback NMF clustering was used for blind-spot scoring."
    )
    return fallback, warnings


def _top_clause_focus(indices: np.ndarray, clause_ids: Sequence[str] | None) -> tuple[list[dict], float]:
    if clause_ids is None:
        return [], 0.0
    from collections import Counter

    values = [str(clause_ids[int(idx)]) for idx in indices if int(idx) < len(clause_ids) and str(clause_ids[int(idx)]).strip()]
    if not values:
        return [], 0.0
    counts = Counter(values)
    total = len(values)
    top = [{"clause_id": clause, "count": count, "share_pct": round(count / total * 100, 1)} for clause, count in counts.most_common(3)]
    return top, counts.most_common(1)[0][1] / total


def detect_blind_spots(
    texts: Sequence[str],
    sentiment_labels: Sequence[str],
    topic_result: TopicResult | None = None,
    constructiveness_scores: Sequence[float] | None = None,
    specificity_scores: Sequence[float] | None = None,
    emotion_intensity: Sequence[float] | None = None,
    clause_ids: Sequence[str] | None = None,
    coordination_flags: Sequence[bool] | None = None,
    top_k: int = 5,
) -> BlindSpotResult:
    warnings: list[str] = [
        "Rare does not automatically mean important. Blind-spot scores prioritise review; they do not prove importance.",
        "The scoring construct is experimental and should be evaluated against human review.",
        "This is not representation analysis and makes no claim about people who did not submit feedback.",
    ]
    if len(texts) == 0:
        return BlindSpotResult([], [], {"n_topics_scored": 0}, "", warnings)
    if constructiveness_scores is None:
        constructiveness_scores = [0.5] * len(texts)
    if specificity_scores is None:
        specificity_scores = list(constructiveness_scores)
    if emotion_intensity is None:
        emotion_intensity = [0.0] * len(texts)
    if coordination_flags is None:
        coordination_flags = [False] * len(texts)

    topics, topic_warnings = _ensure_topics(texts, sentiment_labels, topic_result)
    warnings.extend(topic_warnings)
    if topics.n_topics < 2 or not topics.topic_info:
        return BlindSpotResult([], [], {"n_topics_scored": 0}, "", warnings)

    centroids, _ = _topic_centroids(texts, topics.labels)
    novelty = _novelty_scores(centroids)
    texts_list = [str(text or "") for text in texts]
    n_total = len(texts)
    scored: list[dict] = []

    for info in topics.topic_info:
        topic_id = int(info["id"])
        indices = np.where(topics.labels == topic_id)[0]
        if len(indices) == 0:
            continue
        size = len(indices)
        share = size / max(1, n_total)
        rarity = float(np.clip(1.0 - share, 0.0, 1.0))
        novelty_score = novelty.get(topic_id, 1.0)

        specificity = float(np.mean([float(specificity_scores[int(idx)]) for idx in indices]))
        constructiveness = float(np.mean([float(constructiveness_scores[int(idx)]) for idx in indices]))
        negative_share = float(np.mean([1.0 if str(sentiment_labels[int(idx)]) == "negative" else 0.0 for idx in indices]))
        emotional = float(np.mean([float(emotion_intensity[int(idx)]) for idx in indices]))
        clause_focus_list, clause_focus = _top_clause_focus(indices, clause_ids)
        coordination_share = float(np.mean([1.0 if coordination_flags[int(idx)] else 0.0 for idx in indices]))
        confidence = float(np.clip(1.0 - 0.5 * coordination_share, 0.5, 1.0))
        impact = float(np.clip(0.35 * negative_share + 0.35 * constructiveness + 0.20 * emotional + 0.10 * clause_focus, 0.0, 1.0))

        pbs = (
            (0.25 + 0.75 * novelty_score)
            * (0.50 + 0.50 * confidence)
            * (0.20 + 0.80 * specificity)
            * (0.20 + 0.80 * impact)
            * (0.30 + 0.70 * rarity)
        )
        pbs = float(np.clip(pbs, 0.0, 1.0))

        member_scores = (
            0.5 * np.asarray([float(constructiveness_scores[int(idx)]) for idx in indices])
            + 0.3 * np.asarray([float(specificity_scores[int(idx)]) for idx in indices])
            + 0.2 * np.asarray([1.0 if str(sentiment_labels[int(idx)]) == "negative" else 0.0 for idx in indices])
        )
        representative = indices[np.argsort(-member_scores)][:4]
        sentiment_counts = {label: 0 for label in SENTIMENT_LABELS}
        for idx in indices:
            label = str(sentiment_labels[int(idx)])
            if label in sentiment_counts:
                sentiment_counts[label] += 1
        sentiment_pct = {
            label: round(count / size * 100, 1) for label, count in sentiment_counts.items()
        }

        scored.append(
            {
                "topic_id": topic_id,
                "label": info["label"],
                "keywords": info["keywords"],
                "size": int(size),
                "share_pct": round(share * 100, 1),
                "rarity": round(rarity, 3),
                "novelty": round(novelty_score, 3),
                "confidence": round(confidence, 3),
                "specificity": round(specificity, 3),
                "impact": round(impact, 3),
                "negative_share": round(negative_share * 100, 1),
                "constructive_mean": round(constructiveness, 3),
                "emotion_intensity": round(emotional, 3),
                "coordination_share": round(coordination_share * 100, 1),
                "clause_focus": clause_focus_list,
                "sentiment": sentiment_pct,
                "score": round(pbs, 4),
                "representative_indices": [int(idx) for idx in representative],
                "representative_texts": [texts_list[int(idx)][:320] for idx in representative],
                "review_question": (
                    f"Does the '{info['label']}' theme contain a distinct, evidence-supported concern "
                    "that is not captured by the dominant themes?"
                ),
                "topic_probability": round(float(np.mean(topics.probabilities[indices])), 3),
            }
        )

    scored.sort(key=lambda item: item["score"], reverse=True)
    max_score = max((item["score"] for item in scored), default=0.0)
    for rank, item in enumerate(scored, start=1):
        item["rank"] = rank
        item["relative_score"] = round(item["score"] / max_score * 100, 1) if max_score > 0 else 0.0
        item["surfaced"] = rank <= top_k

    # Low-probability specific comments
    topic_label_by_id = {int(info["id"]): info["label"] for info in topics.topic_info}
    outliers: list[dict] = []
    probabilities = topics.probabilities
    for idx in range(min(len(texts), len(probabilities))):
        if float(probabilities[idx]) > 0.34:
            continue
        score = (
            0.50 * float(constructiveness_scores[idx])
            + 0.30 * float(specificity_scores[idx])
            + 0.20 * (1.0 if str(sentiment_labels[idx]) == "negative" else 0.0)
        )
        outliers.append(
            {
                "index": int(idx),
                "text": texts_list[idx][:400],
                "topic": topic_label_by_id.get(int(topics.labels[idx]), "Unclear topic"),
                "topic_probability": round(float(probabilities[idx]), 3),
                "score": round(score, 3),
                "sentiment": str(sentiment_labels[idx]),
            }
        )
    outliers.sort(key=lambda item: item["score"], reverse=True)
    outliers = outliers[:8]

    summary = {
        "n_topics_scored": len(scored),
        "n_surfaced": min(top_k, len(scored)),
        "top_score": scored[0]["score"] if scored else 0.0,
        "top_topic": scored[0]["label"] if scored else None,
        "n_outliers": len(outliers),
        "warnings": warnings,
    }
    formula = "PBS = N × A × S × I  (rarity-weighted for ranking)"
    return BlindSpotResult(
        topics=scored,
        outliers=outliers,
        summary=summary,
        formula=formula,
        warnings=warnings,
    )
