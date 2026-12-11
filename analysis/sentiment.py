"""Sentiment analysis backends"""

from __future__ import annotations

import importlib.util
import os
from dataclasses import dataclass, field
from typing import Sequence

# Application uses PyTorch
# Optional TensorFlow discovery
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_TORCH", "1")

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from .bm25 import BM25Vectorizer

SENTIMENT_LABELS = ("negative", "neutral", "positive")


@dataclass
class SentimentResult:
    labels: list[str]
    polarity: np.ndarray
    confidence: np.ndarray
    probabilities: dict[str, np.ndarray]
    backend: str
    warnings: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.labels)


class BaseSentimentAnalyzer:
    name = "base"
    display_name = "Base"

    def predict(self, texts: Sequence[str]) -> SentimentResult:  # pragma: no cover
        raise NotImplementedError


class SklearnSentimentAnalyzer(BaseSentimentAnalyzer):
    """TF IDF BM25"""

    def __init__(self, method: str = "tfidf", max_features: int | None = 12_000, C: float = 2.0) -> None:
        if method not in {"tfidf", "bm25"}:
            raise ValueError("method must be 'tfidf' or 'bm25'")
        self.method = method
        self.name = method
        self.display_name = "TF-IDF + Logistic Regression" if method == "tfidf" else "BM25 + Logistic Regression"
        self.max_features = max_features
        self.C = C
        self.pipeline: Pipeline | None = None
        self.classes_: np.ndarray | None = None

    def _build_pipeline(self) -> Pipeline:
        if self.method == "bm25":
            vectorizer = BM25Vectorizer(
                ngram_range=(1, 2),
                min_df=1,
                max_df=0.98,
                max_features=self.max_features,
            )
        else:
            vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=1,
                max_df=0.98,
                max_features=self.max_features,
                sublinear_tf=True,
                strip_accents="unicode",
            )
        classifier = LogisticRegression(
            C=self.C,
            class_weight="balanced",
            max_iter=3_000,
            solver="lbfgs",
            random_state=42,
        )
        return Pipeline([("vectorizer", vectorizer), ("classifier", classifier)])

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "SklearnSentimentAnalyzer":
        frame = pd.DataFrame({"text": list(texts), "label": list(labels)})
        frame = frame[frame["label"].isin(SENTIMENT_LABELS)]
        frame = frame[frame["text"].astype(str).str.strip().str.len() > 0]
        if frame["label"].nunique() < 2:
            raise ValueError("At least two sentiment classes are needed to train a classifier.")
        if len(frame) < 6:
            raise ValueError("At least 6 labelled examples are needed to train a classifier.")
        counts = frame["label"].value_counts()
        if counts.min() < 2:
            raise ValueError("Each sentiment class needs at least 2 labelled examples.")
        self.pipeline = self._build_pipeline()
        self.pipeline.fit(frame["text"].tolist(), frame["label"].tolist())
        self.classes_ = np.asarray(self.pipeline.named_steps["classifier"].classes_)
        return self

    def predict(self, texts: Sequence[str]) -> SentimentResult:
        if self.pipeline is None or self.classes_ is None:
            raise RuntimeError("SklearnSentimentAnalyzer must be fitted before prediction.")
        texts = [str(text or "") for text in texts]
        if not texts:
            return SentimentResult([], np.array([]), np.array([]), {}, self.name)
        predicted = self.pipeline.predict(texts)
        probability_matrix = self.pipeline.predict_proba(texts)
        class_to_index = {label: idx for idx, label in enumerate(self.classes_)}
        probabilities = {
            label: probability_matrix[:, class_to_index[label]] if label in class_to_index else np.zeros(len(texts))
            for label in SENTIMENT_LABELS
        }
        polarity = probabilities["positive"] - probabilities["negative"]
        confidence = probability_matrix.max(axis=1)
        return SentimentResult(
            labels=[str(label) for label in predicted],
            polarity=np.asarray(polarity, dtype=float),
            confidence=np.asarray(confidence, dtype=float),
            probabilities=probabilities,
            backend=self.name,
        )

    def top_features(self, n: int = 8) -> dict[str, list[str]]:
        """Strongest vocabulary terms"""
        if self.pipeline is None:
            return {}
        vectorizer = self.pipeline.named_steps["vectorizer"]
        classifier = self.pipeline.named_steps["classifier"]
        feature_names = np.asarray(vectorizer.get_feature_names_out())
        output: dict[str, list[str]] = {}
        for class_index, class_label in enumerate(self.classes_):
            coefficients = classifier.coef_[class_index] if classifier.coef_.shape[0] > 1 else classifier.coef_[0]
            order = np.argsort(coefficients)[::-1][:n]
            output[str(class_label)] = [str(feature_names[idx]) for idx in order]
        return output


class HFTransformerSentimentAnalyzer(BaseSentimentAnalyzer):
    """Base class HuggingFace"""

    name = "hf_transformer"
    display_name = "HuggingFace Transformer"
    _default_model: str | None = None
    _label_map: dict[str, str] = {}

    def __init__(self, model_name: str | None = None, batch_size: int = 16) -> None:
        self.model_name = model_name or self._default_model
        self.batch_size = batch_size
        self._pipeline = None
        self.warnings: list[str] = []

    @staticmethod
    def is_available() -> bool:
        return importlib.util.find_spec("transformers") is not None and importlib.util.find_spec("torch") is not None

    def _load(self):
        if self._pipeline is not None:
            return self._pipeline
        try:
            import torch
            from transformers import pipeline  # type: ignore

            # NVIDIA CUDA AMD
            # Intel GPUs exposed
            if torch.cuda.is_available():
                device = 0
            elif hasattr(torch, "xpu") and torch.xpu.is_available():
                device = torch.device("xpu")
            elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
                device = torch.device("mps")
            else:
                device = -1

            self._pipeline = pipeline(
                "text-classification",
                model=self.model_name,
                tokenizer=self.model_name,
                top_k=None,
                truncation=True,
                max_length=512,
                device=device,
                framework="pt",
            )
        except Exception as exc:
            raise RuntimeError(
                f"Could not load transformer model '{self.model_name}'. "
                "Check your internet connection or install requirements.txt. "
                f"Details: {exc}"
            ) from exc
        return self._pipeline

    def _map_label(self, raw_label: str) -> str:
        label = str(raw_label).lower()
        if label in self._label_map:
            return self._label_map[label]
        if "pos" in label:
            return "positive"
        if "neg" in label:
            return "negative"
        return "neutral"

    def predict(self, texts: Sequence[str]) -> SentimentResult:
        classifier = self._load()
        outputs = classifier(list(texts), batch_size=self.batch_size)
        labels: list[str] = []
        confidence: list[float] = []
        probabilities = {"positive": [], "neutral": [], "negative": []}
        for item in outputs:
            if isinstance(item, dict):
                item = [item]
            scores = {self._map_label(entry["label"]): float(entry["score"]) for entry in item}
            total = sum(scores.values()) or 1.0
            scores = {key: value / total for key, value in scores.items()}
            for key in probabilities:
                probabilities[key].append(scores.get(key, 0.0))
            label = max(scores, key=scores.get)
            labels.append(label)
            confidence.append(float(scores[label]))
        polarity = np.asarray(probabilities["positive"]) - np.asarray(probabilities["negative"])
        return SentimentResult(
            labels=labels,
            polarity=polarity,
            confidence=np.asarray(confidence, dtype=float),
            probabilities={key: np.asarray(values, dtype=float) for key, values in probabilities.items()},
            backend=self.name,
            warnings=self.warnings,
        )


class RoberTaSentimentAnalyzer(HFTransformerSentimentAnalyzer):
    """RoBERTa sentiment classifier"""

    name = "roberta"
    display_name = "RoBERTa (Twitter sentiment)"
    _default_model = "cardiffnlp/twitter-roberta-base-sentiment-latest"
    _label_map = {
        "label_0": "negative",
        "label_1": "neutral",
        "label_2": "positive",
        "negative": "negative",
        "neutral": "neutral",
        "positive": "positive",
    }


class DistilbertSentimentAnalyzer(HFTransformerSentimentAnalyzer):
    """DistilBERT sentiment classifier"""

    name = "distilbert"
    display_name = "DistilBERT (SST-2 sentiment)"
    _default_model = "distilbert-base-uncased-finetuned-sst-2-english"
    _label_map = {
        "label_0": "negative",
        "label_1": "positive",
        "negative": "negative",
        "positive": "positive",
    }


class DistilRoBERTaSentimentAnalyzer(DistilbertSentimentAnalyzer):
    """Compatibility name DistilRoBERTa"""

    name = "distilroberta"
    display_name = "DistilRoBERTa / DistilBERT sentiment"


def build_sentiment_analyzer(
    backend: str = "tfidf",
    texts: Sequence[str] | None = None,
    labels: Sequence[str] | None = None,
    transformer_model: str | None = None,
) -> tuple[BaseSentimentAnalyzer, list[str]]:
    """Build sentiment backend"""
    backend = (backend or "tfidf").lower()
    warnings: list[str] = []
    if backend == "auto":
        backend = "tfidf"

    if backend in {"tfidf", "bm25"}:
        if texts is None or labels is None:
            raise ValueError("Training a sentiment classifier requires labelled examples.")
        analyzer = SklearnSentimentAnalyzer(method=backend)
        analyzer.fit(texts, labels)
        return analyzer, warnings

    _TRANSFORMER_BACKENDS = {
        "roberta": RoberTaSentimentAnalyzer,
        "distilroberta": DistilRoBERTaSentimentAnalyzer,
        "distilbert": DistilbertSentimentAnalyzer,
    }
    if backend in _TRANSFORMER_BACKENDS:
        if not HFTransformerSentimentAnalyzer.is_available():
            raise RuntimeError(
                "Transformer backend is not installed. Install requirements.txt "
                "or choose the tfidf/bm25 backend."
            )
        analyzer = _TRANSFORMER_BACKENDS[backend](model_name=transformer_model)
        return analyzer, warnings
    raise ValueError(f"Unknown sentiment backend: {backend}")


def out_of_sample_predictions(
    texts: Sequence[str],
    labels: Sequence[str],
    method: str = "tfidf",
    max_splits: int = 5,
    random_state: int = 42,
) -> tuple[list[str], int] | None:
    """Cross validated predictions"""
    frame = pd.DataFrame({"text": [str(text or "") for text in texts], "label": [str(label) for label in labels]})
    frame = frame[frame["label"].isin(SENTIMENT_LABELS)]
    frame = frame[frame["text"].str.strip().str.len() > 0]
    if frame["label"].nunique() < 2:
        return None
    counts = frame["label"].value_counts()
    n_splits = min(max_splits, int(counts.min()))
    if n_splits < 2:
        return None
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    pipeline = SklearnSentimentAnalyzer(method=method)._build_pipeline()
    predictions = cross_val_predict(pipeline, frame["text"].tolist(), frame["label"].tolist(), cv=splitter)
    return [str(label) for label in predictions], int(n_splits)


def summarize_sentiment(labels: Sequence[str], polarity: Sequence[float] | None = None) -> dict:
    labels = [str(label) for label in labels]
    valid = [label for label in labels if label in SENTIMENT_LABELS]
    total = len(valid)
    counts = {label: valid.count(label) for label in SENTIMENT_LABELS}
    percentages = {label: (count / total * 100 if total else 0.0) for label, count in counts.items()}
    mean_polarity = float(np.mean(polarity)) if polarity is not None and len(polarity) else 0.0
    dominant = max(counts, key=counts.get) if total else ("unavailable" if labels else "neutral")
    return {
        "total": total,
        "available": total > 0,
        "counts": counts,
        "percentages": percentages,
        "mean_polarity": mean_polarity,
        "dominant": dominant,
    }


def add_sentiment_columns(
    df: pd.DataFrame,
    text_col: str,
    result: SentimentResult,
) -> pd.DataFrame:
    frame = df.copy()
    if result.backend == "skipped":
        frame["sentiment_label"] = pd.NA
        frame["sentiment_score"] = np.nan
        frame["sentiment_confidence"] = np.nan
        for label in SENTIMENT_LABELS:
            frame[f"sentiment_prob_{label}"] = np.nan
        return frame
    frame["sentiment_label"] = result.labels
    frame["sentiment_score"] = np.round(result.polarity, 4)
    frame["sentiment_confidence"] = np.round(result.confidence, 4)
    for label in SENTIMENT_LABELS:
        frame[f"sentiment_prob_{label}"] = np.round(result.probabilities.get(label, np.zeros(len(frame))), 4)
    return frame


def sentiment_statistics_by(frame: pd.DataFrame, group_col: str) -> pd.DataFrame:
    grouped = (
        frame.groupby(group_col, dropna=False)["sentiment_label"]
        .value_counts(normalize=True)
        .unstack(fill_value=0.0)
        .reindex(columns=list(SENTIMENT_LABELS), fill_value=0.0)
        * 100
    )
    counts = frame.groupby(group_col, dropna=False).size().rename("comments")
    result = grouped.round(1).join(counts)
    return result.reset_index()
