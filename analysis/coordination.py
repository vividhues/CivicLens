"""Potential coordination-risk clustering."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from sklearn.cluster import DBSCAN
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from sklearn.neighbors import NearestNeighbors

from .bm25 import BM25Vectorizer
from .preprocess import tokenize
from .sentiment import SENTIMENT_LABELS

FULL_MATRIX_LIMIT = 1_800


@dataclass
class CoordinationResult:
    cluster_ids: np.ndarray
    mean_similarity: np.ndarray
    is_flagged: np.ndarray
    clusters: list[dict]
    summary: dict
    method: str
    threshold: float
    warnings: list[str] = field(default_factory=list)


def _build_matrix(texts: Sequence[str], method: str):
    documents = [str(text or "") for text in texts]
    matrix = None
    vectorizer = None
    # Small near-identical groups
    # Retry without upper
    for max_df in (0.96, 1.0):
        if method == "bm25":
            vectorizer = BM25Vectorizer(
                ngram_range=(1, 2),
                min_df=1,
                max_df=max_df,
                max_features=25_000,
            )
        else:
            vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=1,
                max_df=max_df,
                max_features=25_000,
                sublinear_tf=True,
                strip_accents="unicode",
            )
        try:
            matrix = vectorizer.fit_transform(documents)
        except ValueError:
            matrix = None
            continue
        if matrix.shape[1] > 0:
            return matrix, vectorizer
    return matrix, vectorizer


def _cluster_labels(matrix, threshold: float, n_docs: int) -> tuple[np.ndarray, np.ndarray | None, list[str]]:
    warnings: list[str] = []
    similarity: np.ndarray | None = None
    if n_docs <= 2:
        return np.full(n_docs, -1, dtype=int), similarity, warnings
    if matrix is None or getattr(matrix, "shape", (0, 0))[1] == 0:
        warnings.append(
            "No usable lexical terms remained for similarity clustering; no clusters were formed."
        )
        return np.full(n_docs, -1, dtype=int), similarity, warnings

    if n_docs <= FULL_MATRIX_LIMIT:
        similarity = np.asarray(linear_kernel(matrix, matrix), dtype=float)
        distance = np.clip(1.0 - similarity, 0.0, 1.0)
        np.fill_diagonal(distance, 0.0)
        labels = DBSCAN(
            eps=max(0.01, 1.0 - threshold),
            min_samples=2,
            metric="precomputed",
            n_jobs=-1,
        ).fit_predict(distance)
    else:
        warnings.append(
            "Large dataset: similarity clustering used a 20-neighbour approximation to stay within memory limits."
        )
        neighbours = NearestNeighbors(
            n_neighbors=min(20, n_docs),
            metric="cosine",
            algorithm="brute",
        ).fit(matrix)
        distances, indices = neighbours.kneighbors(matrix)
        rows = np.repeat(np.arange(n_docs), indices.shape[1])
        columns = indices.ravel()
        values = distances.ravel()
        mask = (values <= (1.0 - threshold)) & (rows != columns)
        adjacency = sparse.csr_matrix(
            (np.ones(int(mask.sum()), dtype=np.int8), (rows[mask], columns[mask])),
            shape=(n_docs, n_docs),
        )
        _, labels = connected_components(adjacency, directed=False)
        # Connected components label
        sizes = np.bincount(labels)
        singleton_or_pairs = {idx for idx, size in enumerate(sizes) if size < 3}
        labels = np.asarray([-1 if label in singleton_or_pairs else label for label in labels], dtype=int)
    return np.asarray(labels, dtype=int), similarity, warnings


def _sliding_window_concentration(timestamps: pd.Series, size: int) -> tuple[float, float, str | None, str | None]:
    valid = timestamps.dropna().sort_values()
    if valid.empty or size <= 0:
        return 0.0, 0.0, None, None
    window = pd.Timedelta(hours=1)
    values = valid.to_list()
    best = 1
    left = 0
    for right, value in enumerate(values):
        while value - values[left] > window:
            left += 1
        best = max(best, right - left + 1)
    concentration = float(best / size)
    span_hours = float((values[-1] - values[0]).total_seconds() / 3600)
    return concentration, span_hours, str(values[0]), str(values[-1])


def _cluster_common_terms(indices: np.ndarray, texts: Sequence[str], n_terms: int = 8) -> list[str]:
    if len(indices) == 0:
        return []
    from collections import Counter

    document_frequency: Counter[str] = Counter()
    tokenized = [set(tokenize(texts[idx], remove_stopwords=True)) for idx in indices]
    for tokens in tokenized:
        document_frequency.update(tokens)
    minimum = max(2, int(len(indices) * 0.6))
    shared = [term for term, count in document_frequency.items() if count >= minimum]
    shared.sort(key=lambda term: (document_frequency[term], -len(term)), reverse=True)
    if not shared:
        shared = [term for term, _ in document_frequency.most_common(n_terms)]
    return shared[:n_terms]


def analyze_coordination(
    texts: Sequence[str],
    dates: Sequence | pd.Series | None = None,
    authors: Sequence | pd.Series | None = None,
    sentiment_labels: Sequence[str] | None = None,
    threshold: float = 0.92,
    min_cluster_size: int = 3,
    method: str = "tfidf",
) -> CoordinationResult:
    n_docs = len(texts)
    if method == "semantic":
        # Embeddings clause-matching signal
        method = "tfidf"
    if n_docs == 0:
        return CoordinationResult(
            cluster_ids=np.array([], dtype=int),
            mean_similarity=np.array([], dtype=float),
            is_flagged=np.array([], dtype=bool),
            clusters=[],
            summary={"n_clusters": 0, "flagged_comments": 0, "pct_flagged": 0.0},
            method=method,
            threshold=threshold,
            warnings=["No documents supplied."],
        )

    matrix, _ = _build_matrix(texts, method)
    labels, similarity, warnings = _cluster_labels(matrix, threshold, n_docs)
    timestamp_series = pd.to_datetime(pd.Series(dates), errors="coerce") if dates is not None else None
    author_series = pd.Series(authors) if authors is not None else None

    cluster_ids = np.full(n_docs, -1, dtype=int)
    mean_sim = np.zeros(n_docs, dtype=float)
    is_flagged = np.zeros(n_docs, dtype=bool)
    clusters: list[dict] = []
    next_id = 0

    for raw_label in sorted(set(int(label) for label in labels if int(label) >= 0)):
        indices = np.where(labels == raw_label)[0]
        if len(indices) < min_cluster_size:
            continue
        if similarity is not None:
            submatrix = similarity[np.ix_(indices, indices)]
        else:
            submatrix = np.asarray(linear_kernel(matrix[indices], matrix[indices]), dtype=float)
        off_diagonal = submatrix[~np.eye(len(indices), dtype=bool)]
        cluster_mean = float(np.mean(off_diagonal)) if off_diagonal.size else 1.0
        cluster_min = float(np.min(off_diagonal)) if off_diagonal.size else 1.0
        centrality = submatrix.mean(axis=1)

        chosen = indices[np.argsort(-centrality)][: min(5, len(indices))]
        timeout = {
            "time_concentration": 0.0,
            "time_span_hours": None,
            "window_start": None,
            "window_end": None,
        }
        if timestamp_series is not None:
            valid_times = timestamp_series.iloc[indices].dropna()
            if len(valid_times) >= 2:
                concentration, span, start, end = _sliding_window_concentration(valid_times, len(indices))
                timeout = {
                    "time_concentration": round(concentration, 3),
                    "time_span_hours": round(span, 2),
                    "window_start": start,
                    "window_end": end,
                }

        author_info = {"unique_authors": None, "author_count": None, "author_ratio": None}
        if author_series is not None:
            values = author_series.iloc[indices].dropna().astype(str)
            if len(values):
                unique_authors = int(values.nunique())
                author_info = {
                    "unique_authors": unique_authors,
                    "author_count": int(len(values)),
                    "author_ratio": round(unique_authors / max(1, len(values)), 3),
                }

        sentiment_mix: dict[str, float] = {}
        if sentiment_labels is not None:
            values = [str(sentiment_labels[idx]) for idx in indices if idx < len(sentiment_labels)]
            if values:
                sentiment_mix = {
                    label: round(values.count(label) / len(values) * 100, 1) for label in SENTIMENT_LABELS
                }

        similarity_component = float(np.clip((cluster_mean - threshold) / max(1e-9, 1.0 - threshold), 0.0, 1.0))
        size_component = float(np.clip(np.log1p(len(indices)) / np.log1p(max(8, n_docs * 0.05)), 0.0, 1.0))
        if timestamp_series is not None and timeout["time_span_hours"] is not None:
            risk = 0.55 * similarity_component + 0.20 * size_component + 0.25 * float(timeout["time_concentration"])
        else:
            risk = 0.70 * similarity_component + 0.30 * size_component
        if risk >= 0.68:
            band = "Elevated similarity concentration"
        elif risk >= 0.38:
            band = "Moderate similarity concentration"
        else:
            band = "Low similarity concentration"

        representative_text = str(texts[int(chosen[0])]) if len(chosen) else ""
        clusters.append(
            {
                "cluster_id": int(next_id),
                "size": int(len(indices)),
                "share_pct": round(len(indices) / n_docs * 100, 2),
                "mean_similarity": round(cluster_mean, 3),
                "min_similarity": round(cluster_min, 3),
                "representative_indices": [int(idx) for idx in chosen],
                "representative_text": representative_text[:300],
                "shared_terms": _cluster_common_terms(indices, texts),
                "sentiment": sentiment_mix,
                **timeout,
                **author_info,
                "risk_score": round(risk, 3),
                "risk_band": band,
            }
        )
        cluster_ids[indices] = next_id
        mean_sim[indices] = np.round(centrality, 4)
        is_flagged[indices] = True
        next_id += 1

    clusters.sort(key=lambda item: item["risk_score"], reverse=True)
    # Re-map IDs displayed
    # Avoid overwriting old
    id_map = {int(cluster["cluster_id"]): new_id for new_id, cluster in enumerate(clusters, start=1)}
    for cluster in clusters:
        cluster["cluster_id"] = id_map[int(cluster["cluster_id"])]
    cluster_ids = np.asarray([id_map.get(int(cluster_id), -1) for cluster_id in cluster_ids], dtype=int)
    # Recompute row similarity
    for cluster in clusters:
        indices = np.where(cluster_ids == cluster["cluster_id"])[0]
        if similarity is not None and len(indices) > 1:
            submatrix = similarity[np.ix_(indices, indices)]
            centrality = submatrix.mean(axis=1)
            mean_sim[indices] = np.round(centrality, 4)

    if dates is None:
        warnings.append("No date/time column: temporal concentration could not be assessed.")
    if authors is None:
        warnings.append("No author/respondent column: author-level patterns could not be assessed.")
    warnings.append(
        "Similarity clusters surface patterns for human review. They do not prove coordination, automation, or bad intent."
    )

    flagged_comments = int(is_flagged.sum())
    summary = {
        "n_clusters": len(clusters),
        "flagged_comments": flagged_comments,
        "pct_flagged": round(flagged_comments / n_docs * 100, 2) if n_docs else 0.0,
        "largest_cluster": max((cluster["size"] for cluster in clusters), default=0),
        "elevated_clusters": sum(1 for cluster in clusters if cluster["risk_score"] >= 0.68),
        "threshold": round(float(threshold), 3),
        "method": method.upper(),
        "warnings": warnings,
    }
    return CoordinationResult(
        cluster_ids=cluster_ids,
        mean_similarity=mean_sim,
        is_flagged=is_flagged,
        clusters=clusters,
        summary=summary,
        method=method,
        threshold=float(threshold),
        warnings=warnings,
    )


def add_coordination_columns(df: pd.DataFrame, result: CoordinationResult) -> pd.DataFrame:
    frame = df.copy()
    frame["coordination_cluster"] = result.cluster_ids
    frame["coordination_similarity"] = np.round(result.mean_similarity, 4)
    frame["coordination_flag"] = result.is_flagged
    return frame


def cluster_similarity_frame(
    texts: Sequence[str],
    indices: Sequence[int],
    method: str = "tfidf",
) -> pd.DataFrame:
    """Small similarity heatmap."""
    selected = [str(texts[int(idx)]) for idx in indices]
    matrix, _ = _build_matrix(selected, method)
    if matrix is None or matrix.shape[1] == 0:
        # Usable lexical terms
        # Relationship between comments
        return pd.DataFrame(np.eye(len(indices)), index=indices, columns=indices)
    similarity = np.asarray(linear_kernel(matrix, matrix), dtype=float)
    return pd.DataFrame(similarity, index=indices, columns=indices)
