"""Cross-consultation historical concern."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .sentiment import SENTIMENT_LABELS


@dataclass
class HistoricalResult:
    matches: list[dict]
    by_topic: list[dict]
    recurring: list[dict]
    summary: dict
    warnings: list[str] = field(default_factory=list)


def _sentiment_distribution(labels: Sequence[str] | None) -> dict:
    if labels is None or len(labels) == 0:
        return {}
    values = [str(label) for label in labels]
    return {label: round(values.count(label) / len(values) * 100, 1) for label in SENTIMENT_LABELS}


def compare_historical(
    current_texts: Sequence[str],
    historical_texts: Sequence[str],
    current_topics: Sequence[int] | np.ndarray | None = None,
    topic_labels: dict[int, str] | None = None,
    current_sentiment: Sequence[str] | None = None,
    historical_sentiment: Sequence[str] | None = None,
    threshold: float = 0.50,
    chunk_size: int = 500,
) -> HistoricalResult:
    warnings: list[str] = [
        "Recurring language does not prove that a concern was ignored or implemented.",
        "Historical datasets may differ in scope, population and wording; matches are semantic suggestions.",
    ]
    if not current_texts or not historical_texts:
        return HistoricalResult([], [], [], {"matched": 0}, warnings + ["Both current and historical text are required."])

    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=1,
        max_df=0.97,
        sublinear_tf=True,
        strip_accents="unicode",
    )

    historical_matrix = vectorizer.fit_transform([str(text or "") for text in historical_texts])
    current_matrix = vectorizer.transform([str(text or "") for text in current_texts])
    if historical_matrix.shape[1] == 0:
        return HistoricalResult([], [], [], {"matched": 0}, warnings + ["No shared vocabulary was found."])

    matches: list[dict] = []
    best_scores = np.zeros(len(current_texts), dtype=float)
    for start in range(0, len(current_texts), chunk_size):
        chunk = current_matrix[start : start + chunk_size]
        similarity = np.asarray(cosine_similarity(chunk, historical_matrix), dtype=float)
        for local_idx in range(similarity.shape[0]):
            global_idx = start + local_idx
            best_hist = int(np.argmax(similarity[local_idx]))
            score = float(similarity[local_idx, best_hist])
            best_scores[global_idx] = score
            matches.append(
                {
                    "current_index": global_idx,
                    "historical_index": best_hist,
                    "similarity": round(score, 3),
                    "matched": bool(score >= threshold),
                    "current_text": str(current_texts[global_idx])[:320],
                    "historical_text": str(historical_texts[best_hist])[:320],
                }
            )

    matched_count = int(sum(1 for match in matches if match["matched"]))
    recurring_counter: dict[str, dict] = {}
    for match in matches:
        if not match["matched"]:
            continue
        key = match["historical_text"].strip().lower()[:160]
        entry = recurring_counter.setdefault(
            key,
            {
                "historical_text": match["historical_text"],
                "count": 0,
                "max_similarity": 0.0,
                "current_indices": [],
                "topic": "",
            },
        )
        entry["count"] += 1
        entry["max_similarity"] = max(entry["max_similarity"], match["similarity"])
        if len(entry["current_indices"]) < 5:
            entry["current_indices"].append(match["current_index"])
        if current_topics is not None and topic_labels is not None:
            idx = match["current_index"]
            if idx < len(current_topics):
                entry["topic"] = topic_labels.get(int(current_topics[idx]), "")
    recurring = sorted(recurring_counter.values(), key=lambda item: (item["count"], item["max_similarity"]), reverse=True)[:10]

    by_topic: list[dict] = []
    if current_topics is not None and topic_labels is not None:
        frame = pd.DataFrame(
            {
                "topic_id": list(current_topics)[: len(matches)],
                "similarity": best_scores[: len(matches)],
                "matched": [match["matched"] for match in matches],
                "sentiment": list(current_sentiment or ["neutral"] * len(matches))[: len(matches)],
            }
        )
        for topic_id, group in frame.groupby("topic_id"):
            label = topic_labels.get(int(topic_id), f"Topic {topic_id}")
            topic_matches = [match for match in matches if int(current_topics[match["current_index"]]) == int(topic_id)]
            top_match = max(topic_matches, key=lambda item: item["similarity"], default=None)
            by_topic.append(
                {
                    "topic_id": int(topic_id),
                    "topic": label,
                    "comments": int(len(group)),
                    "matched": int(group["matched"].sum()),
                    "recurrence_pct": round(float(group["matched"].mean() * 100), 1),
                    "mean_similarity": round(float(group["similarity"].mean()), 3),
                    "top_historical": top_match["historical_text"] if top_match else None,
                    "top_similarity": top_match["similarity"] if top_match else 0.0,
                }
            )
        by_topic.sort(key=lambda item: (item["recurrence_pct"], item["mean_similarity"]), reverse=True)

    summary = {
        "current_comments": len(current_texts),
        "historical_comments": len(historical_texts),
        "matched": matched_count,
        "matched_pct": round(matched_count / max(1, len(current_texts)) * 100, 1),
        "mean_best_similarity": round(float(np.mean(best_scores)), 3) if len(best_scores) else 0.0,
        "n_recurring": len(recurring),
        "n_new": int(len(current_texts) - matched_count),
        "current_sentiment": _sentiment_distribution(current_sentiment),
        "historical_sentiment": _sentiment_distribution(historical_sentiment),
        "threshold": threshold,
        "warnings": warnings,
    }
    return HistoricalResult(
        matches=matches,
        by_topic=by_topic,
        recurring=recurring,
        summary=summary,
        warnings=warnings,
    )
