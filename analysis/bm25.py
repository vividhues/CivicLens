"""Best Match BM25."""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Sequence

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from .preprocess import tokenize

__all__ = [
    "BM25Vectorizer",
    "BM25Retriever",
    "TfidfRetriever",
    "top_k_from_scores",
]


class BM25Vectorizer(BaseEstimator, TransformerMixin):
    """Scikit-learn transformer producing."""

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        ngram_range: tuple[int, int] = (1, 1),
        min_df: int | float = 1,
        max_df: int | float = 1.0,
        max_features: int | None = None,
        stop_words: str | Sequence[str] | None = None,
        lowercase: bool = True,
        token_pattern: str = r"(?u)\b\w\w+\b",
    ) -> None:
        self.k1 = k1
        self.b = b
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_df = max_df
        self.max_features = max_features
        self.stop_words = stop_words
        self.lowercase = lowercase
        self.token_pattern = token_pattern

    def fit(self, raw_documents: Iterable[str], y=None) -> "BM25Vectorizer":
        self._vectorizer = CountVectorizer(
            ngram_range=self.ngram_range,
            min_df=self.min_df,
            max_df=self.max_df,
            max_features=self.max_features,
            stop_words=self.stop_words,
            lowercase=self.lowercase,
            token_pattern=self.token_pattern,
            dtype=np.float64,
        )
        counts = self._vectorizer.fit_transform(raw_documents)
        if counts.shape[1] == 0 or counts.shape[0] == 0:
            raise ValueError("BM25Vectorizer received no usable vocabulary.")
        self.n_docs_ = counts.shape[0]
        document_frequency = np.bincount(counts.indices, minlength=counts.shape[1]).astype(float)
        self.idf_ = np.log(1.0 + (self.n_docs_ - document_frequency + 0.5) / (document_frequency + 0.5))
        doc_lengths = np.asarray(counts.sum(axis=1)).ravel()
        self.avgdl_ = float(doc_lengths.mean()) if doc_lengths.size else 1.0
        if not np.isfinite(self.avgdl_) or self.avgdl_ <= 0:
            self.avgdl_ = 1.0
        self.n_features_in_ = counts.shape[1]
        self.feature_names_in_ = np.asarray(self._vectorizer.get_feature_names_out(), dtype=object)
        return self

    def transform(self, raw_documents: Iterable[str]) -> sparse.csr_matrix:
        if not hasattr(self, "_vectorizer"):
            raise RuntimeError("BM25Vectorizer must be fitted before transform().")
        counts = self._vectorizer.transform(raw_documents).tocsr().astype(np.float64)
        if counts.shape[1] != self.n_features_in_:
            raise ValueError("Unexpected vocabulary size during BM25 transform.")
        doc_lengths = np.asarray(counts.sum(axis=1)).ravel()
        coo = counts.tocoo()
        length_norm = self.k1 * (1.0 - self.b + self.b * doc_lengths[coo.row] / self.avgdl_)
        weighted = (coo.data * (self.k1 + 1.0)) / (coo.data + length_norm)
        weighted = weighted * self.idf_[coo.col]
        result = sparse.csr_matrix((weighted, (coo.row, coo.col)), shape=counts.shape)
        return normalize(result, norm="l2", copy=False)

    def fit_transform(self, raw_documents: Iterable[str], y=None) -> sparse.csr_matrix:
        return self.fit(raw_documents, y).transform(raw_documents)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        if not hasattr(self, "_vectorizer"):
            raise RuntimeError("BM25Vectorizer must be fitted first.")
        return self._vectorizer.get_feature_names_out(input_features)


class BM25Retriever:
    """Okapi BM25 document."""

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        remove_stopwords: bool = True,
        min_token_length: int = 2,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.remove_stopwords = remove_stopwords
        self.min_token_length = min_token_length

    def fit(self, documents: Sequence[str]) -> "BM25Retriever":
        self.documents_ = [str(doc or "") for doc in documents]
        self.tokenized_ = [
            tokenize(doc, remove_stopwords=self.remove_stopwords, min_length=self.min_token_length)
            for doc in self.documents_
        ]
        self.doc_freqs_ = [Counter(tokens) for tokens in self.tokenized_]
        self.doc_lengths_ = np.asarray([len(tokens) for tokens in self.tokenized_], dtype=float)
        self.n_docs_ = len(self.documents_)
        self.avgdl_ = float(self.doc_lengths_.mean()) if self.n_docs_ else 0.0
        if self.avgdl_ <= 0:
            self.avgdl_ = 1.0

        document_frequency: Counter[str] = Counter()
        for freqs in self.doc_freqs_:
            document_frequency.update(freqs.keys())
        self.idf_: dict[str, float] = {
            term: float(np.log(1.0 + (self.n_docs_ - df + 0.5) / (df + 0.5)))
            for term, df in document_frequency.items()
        }
        self.vocabulary_ = {term: idx for idx, term in enumerate(sorted(self.idf_))}
        return self

    def get_scores(self, query: str) -> np.ndarray:
        if not hasattr(self, "doc_freqs_"):
            raise RuntimeError("BM25Retriever must be fitted before scoring.")
        query_terms = tokenize(query, remove_stopwords=self.remove_stopwords, min_length=self.min_token_length)
        if not query_terms:
            return np.zeros(self.n_docs_, dtype=float)
        query_counts = Counter(query_terms)
        scores = np.zeros(self.n_docs_, dtype=float)
        for term, query_tf in query_counts.items():
            idf = self.idf_.get(term)
            if idf is None:
                continue
            for idx, freqs in enumerate(self.doc_freqs_):
                tf = freqs.get(term, 0)
                if not tf:
                    continue
                denom = tf + self.k1 * (1.0 - self.b + self.b * self.doc_lengths_[idx] / self.avgdl_)
                scores[idx] += query_tf * idf * (tf * (self.k1 + 1.0)) / denom
        return scores

    def top_k(
        self,
        query: str,
        k: int = 5,
        exclude: Iterable[int] | None = None,
    ) -> list[tuple[int, float]]:
        scores = self.get_scores(query)
        return top_k_from_scores(scores, k=k, exclude=exclude)

    def top_k_batch(
        self,
        queries: Sequence[str],
        k: int = 5,
        exclude_self: bool = False,
    ) -> list[list[tuple[int, float]]]:
        results = []
        for idx, query in enumerate(queries):
            exclude = {idx} if exclude_self else None
            results.append(self.top_k(query, k=k, exclude=exclude))
        return results


class TfidfRetriever:
    """Simple TF-IDF cosine."""

    def __init__(
        self,
        ngram_range: tuple[int, int] = (1, 2),
        min_df: int | float = 1,
        max_df: int | float = 1.0,
        sublinear_tf: bool = True,
    ) -> None:
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_df = max_df
        self.sublinear_tf = sublinear_tf

    def fit(self, documents: Sequence[str]) -> "TfidfRetriever":
        self.documents_ = [str(doc or "") for doc in documents]
        self.vectorizer_ = TfidfVectorizer(
            ngram_range=self.ngram_range,
            min_df=self.min_df,
            max_df=self.max_df,
            sublinear_tf=self.sublinear_tf,
            strip_accents="unicode",
            lowercase=True,
        )
        self.matrix_ = self.vectorizer_.fit_transform(self.documents_)
        return self

    def get_scores(self, query: str) -> np.ndarray:
        query_vector = self.vectorizer_.transform([str(query or "")])
        return np.asarray(cosine_similarity(query_vector, self.matrix_)).ravel()

    def top_k(
        self,
        query: str,
        k: int = 5,
        exclude: Iterable[int] | None = None,
    ) -> list[tuple[int, float]]:
        return top_k_from_scores(self.get_scores(query), k=k, exclude=exclude)


def top_k_from_scores(
    scores: np.ndarray,
    k: int = 5,
    exclude: Iterable[int] | None = None,
) -> list[tuple[int, float]]:
    """Index score pairs."""
    scores = np.asarray(scores, dtype=float).copy()
    if exclude is not None:
        for idx in exclude:
            if 0 <= int(idx) < scores.size:
                scores[int(idx)] = -np.inf
    if scores.size == 0:
        return []
    k = max(1, min(int(k), scores.size))
    finite = np.isfinite(scores)
    if not finite.any():
        return []
    candidate_idx = np.argpartition(-scores, kth=min(k - 1, scores.size - 1))[:k]
    order = candidate_idx[np.argsort(-scores[candidate_idx])]
    return [(int(idx), float(scores[idx])) for idx in order if np.isfinite(scores[idx])]


