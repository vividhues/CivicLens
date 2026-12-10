"""Constructive vs low-information."""

from __future__ import annotations

import functools
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

from .lexicon import (
    ALTERNATIVE_MARKERS,
    DOMAIN_TERMS,
    EVIDENCE_MARKERS,
    LOW_INFO_MARKERS,
    REASON_MARKERS,
    TRADEOFF_MARKERS,
)
from .preprocess import clean_text, count_numbers, tokenize

LABELS = ("constructive", "low-information")
SEED_PATH = Path(__file__).resolve().parent.parent / "data" / "sample" / "constructiveness_seed.csv"
_THRESHOLD = 0.42


@dataclass
class ConstructivenessResult:
    scores: np.ndarray
    labels: list[str]
    types: list[str]
    reasons: list[list[str]]
    features: list[dict]
    backend: str
    calibration: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def _contains_any(text: str, markers: Sequence[str]) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in markers)


def heuristic_features(text: str) -> dict:
    cleaned = clean_text(text)
    lowered = cleaned.lower()
    words = tokenize(cleaned)
    n_words = len(words)
    numbers = count_numbers(cleaned)

    has_reason = _contains_any(lowered, REASON_MARKERS)
    has_alternative = _contains_any(lowered, ALTERNATIVE_MARKERS)
    has_tradeoff = _contains_any(lowered, TRADEOFF_MARKERS)
    has_evidence = numbers > 0 or _contains_any(lowered, EVIDENCE_MARKERS)
    domain_hits = sum(1 for word in words if word in DOMAIN_TERMS)
    clause_ref = bool(re.search(r"\b(clause|section|article)\s+\d", lowered))

    # Proper-noun-like tokens capitalised
    capitalised = 0
    raw_tokens = re.findall(r"\b[A-Z][a-zA-Z]{2,}\b", cleaned)
    for token in raw_tokens:
        if token.lower() not in {"the", "this", "that", "these", "those", "i", "we", "it", "a", "an"}:
            capitalised += 1

    low_info_hits = sum(1 for word in words if word in LOW_INFO_MARKERS)
    if re.search(r"\b(terrible|worst|nonsense|garbage|useless|scam|fraud|stupid|idiotic|rubbish|trash)\b", lowered):
        low_info_hits += 1
    all_caps = bool(n_words >= 4 and sum(1 for token in cleaned.split() if token.isupper() and len(token) > 2) / max(1, n_words) > 0.45)
    repeated_punctuation = bool(re.search(r"[!?]{3,}", cleaned))

    specificity = float(
        np.clip(
            0.20 * min(numbers, 3)
            + 0.07 * min(domain_hits, 5)
            + 0.04 * min(capitalised, 4)
            + (0.20 if clause_ref else 0.0),
            0.0,
            1.0,
        )
    )
    length_score = float(np.clip((n_words - 6) / 45.0, 0.0, 1.0))
    argument_structure = has_reason or has_alternative or has_tradeoff
    low_information_language = bool(low_info_hits >= 2 or all_caps or repeated_punctuation)

    score = (
        0.30 * float(has_reason)
        + 0.22 * float(has_alternative)
        + 0.12 * float(has_tradeoff)
        + 0.16 * specificity
        + 0.10 * length_score
        + 0.10 * float(has_evidence)
    )
    if low_information_language and not argument_structure:
        score -= 0.30
    elif low_information_language:
        score -= 0.10
    score = float(np.clip(score, 0.0, 1.0))

    return {
        "score": score,
        "n_words": n_words,
        "has_reason": has_reason,
        "has_alternative": has_alternative,
        "has_tradeoff": has_tradeoff,
        "has_evidence": has_evidence,
        "specificity": round(specificity, 3),
        "low_information_language": low_information_language,
        "low_info_hits": low_info_hits,
        "argument_structure": argument_structure,
        "clause_reference": clause_ref,
    }


def _features_to_reasons(features: dict) -> list[str]:
    reasons: list[str] = []
    if features["has_reason"]:
        reasons.append("Explains a reason ('because', 'due to', 'as a result').")
    if features["has_alternative"]:
        reasons.append("Proposes or discusses an alternative action.")
    if features["has_tradeoff"]:
        reasons.append("Acknowledges a trade-off or competing consideration.")
    if features["specificity"] >= 0.25:
        reasons.append("Includes concrete details (numbers, places, policy references).")
    if features["has_evidence"]:
        reasons.append("Cites evidence-like detail.")
    if features["n_words"] >= 30:
        reasons.append("Develops the point at length.")
    if features["low_information_language"]:
        reasons.append("Contains low-information or hostile language.")
    if not reasons:
        reasons.append("Short reaction without reasoning, alternatives, or specific detail.")
    return reasons


class ConstructivenessClassifier:
    """Small seed-trained classifier."""

    def __init__(self) -> None:
        self.pipeline: Pipeline | None = None
        self.calibration: dict = {}
        self.warnings: list[str] = []

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "ConstructivenessClassifier":
        frame = pd.DataFrame({"text": list(texts), "label": list(labels)})
        frame = frame[frame["label"].isin(LABELS) & frame["text"].astype(str).str.strip().astype(bool)]
        counts = frame["label"].value_counts()
        if len(frame) < 20 or len(counts) < 2 or counts.min() < 5:
            raise ValueError("The constructiveness seed set needs at least 20 rows and 5 per class.")
        self.pipeline = Pipeline(
            [
                (
                    "vectorizer",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        min_df=1,
                        max_df=0.95,
                        sublinear_tf=True,
                        stop_words="english",
                    ),
                ),
                (
                    "classifier",
                    LogisticRegression(
                        C=1.5,
                        class_weight="balanced",
                        max_iter=2_000,
                        random_state=42,
                    ),
                ),
            ]
        )
        self.pipeline.fit(frame["text"].tolist(), frame["label"].tolist())
        self.calibration = self._cross_validate(frame)
        return self

    def _cross_validate(self, frame: pd.DataFrame) -> dict:
        if self.pipeline is None:
            return {}
        min_class = int(frame["label"].value_counts().min())
        n_splits = min(5, min_class)
        if n_splits < 2:
            return {"note": "Too few examples per class for cross-validation."}
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        try:
            predictions = cross_val_predict(self.pipeline, frame["text"], frame["label"], cv=splitter)
            precision, recall, f1, _ = precision_recall_fscore_support(
                frame["label"], predictions, average="macro", zero_division=0
            )
            per_precision, per_recall, per_f1, support = precision_recall_fscore_support(
                frame["label"], predictions, labels=list(LABELS), zero_division=0
            )
            return {
                "n": int(len(frame)),
                "folds": int(n_splits),
                "accuracy": round(float(accuracy_score(frame["label"], predictions)), 3),
                "precision_macro": round(float(precision), 3),
                "recall_macro": round(float(recall), 3),
                "f1_macro": round(float(f1), 3),
                "per_class": {
                    label: {
                        "precision": round(float(per_precision[idx]), 3),
                        "recall": round(float(per_recall[idx]), 3),
                        "f1": round(float(per_f1[idx]), 3),
                        "support": int(support[idx]),
                    }
                    for idx, label in enumerate(LABELS)
                },
                "confusion_matrix": confusion_matrix(frame["label"], predictions, labels=list(LABELS)).tolist(),
            }
        except Exception as exc:
            return {"note": f"Cross-validation unavailable: {exc}"}

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        if self.pipeline is None:
            raise RuntimeError("Classifier is not fitted.")
        probabilities = self.pipeline.predict_proba(texts)
        classes = list(self.pipeline.named_steps["classifier"].classes_)
        index = classes.index("constructive") if "constructive" in classes else 0
        return np.asarray(probabilities)[:, index]

    def top_features(self, n: int = 8) -> dict[str, list[str]]:
        if self.pipeline is None:
            return {}
        vectorizer = self.pipeline.named_steps["vectorizer"]
        classifier = self.pipeline.named_steps["classifier"]
        names = np.asarray(vectorizer.get_feature_names_out())
        coefficients = classifier.coef_[0]
        return {
            "constructive": [str(names[idx]) for idx in np.argsort(coefficients)[::-1][:n]],
            "low-information": [str(names[idx]) for idx in np.argsort(coefficients)[:n]],
        }


@functools.lru_cache(maxsize=1)
def load_bundled_classifier() -> tuple[ConstructivenessClassifier | None, dict, list[str]]:
    warnings: list[str] = []
    if not SEED_PATH.exists():
        return None, {}, ["Bundled constructiveness seed set not found; using heuristic only."]
    try:
        frame = pd.read_csv(SEED_PATH)
        classifier = ConstructivenessClassifier().fit(frame["text"].tolist(), frame["label"].tolist())
        return classifier, classifier.calibration, warnings
    except Exception as exc:
        warnings.append(f"Constructiveness classifier unavailable ({exc}); using heuristic only.")
        return None, {}, warnings


def analyze_constructiveness(
    texts: Sequence[str],
    sentiment_labels: Sequence[str] | None = None,
    use_classifier: bool = True,
) -> ConstructivenessResult:
    scores: list[float] = []
    labels: list[str] = []
    types: list[str] = []
    reasons: list[list[str]] = []
    feature_rows: list[dict] = []
    warnings: list[str] = []
    calibration: dict = {}
    backend = "heuristic"
    classifier: ConstructivenessClassifier | None = None

    if use_classifier:
        classifier, calibration, model_warnings = load_bundled_classifier()
        warnings.extend(model_warnings)
        if classifier is not None:
            backend = "heuristic + seed classifier"

    model_probabilities: np.ndarray | None = None
    if classifier is not None:
        try:
            model_probabilities = classifier.predict_proba(list(texts))
        except Exception as exc:
            warnings.append(f"Classifier prediction failed ({exc}); heuristic only.")
            classifier = None
            backend = "heuristic"

    for idx, text in enumerate(texts):
        features = heuristic_features(text)
        score = features["score"]
        if model_probabilities is not None:
            score = float(np.clip(0.65 * score + 0.35 * float(model_probabilities[idx]), 0.0, 1.0))
            features["model_probability"] = round(float(model_probabilities[idx]), 3)
        label = "constructive" if score >= _THRESHOLD else "low-information"
        sentiment = str(sentiment_labels[idx]) if sentiment_labels and idx < len(sentiment_labels) else "neutral"
        if label == "constructive" and sentiment == "negative":
            feedback_type = "Constructive criticism"
        elif label == "constructive" and sentiment == "positive":
            feedback_type = "Constructive support"
        elif label == "constructive":
            feedback_type = "Constructive question"
        elif sentiment == "negative":
            feedback_type = "Low-information negative"
        elif sentiment == "positive":
            feedback_type = "Low-information positive"
        else:
            feedback_type = "Low-information neutral"

        features["score"] = round(score, 3)
        scores.append(score)
        labels.append(label)
        types.append(feedback_type)
        reasons.append(_features_to_reasons(features))
        feature_rows.append(features)

    return ConstructivenessResult(
        scores=np.asarray(scores, dtype=float),
        labels=labels,
        types=types,
        reasons=reasons,
        features=feature_rows,
        backend=backend,
        calibration=calibration,
        warnings=warnings,
    )


def add_constructiveness_columns(df: pd.DataFrame, result: ConstructivenessResult) -> pd.DataFrame:
    frame = df.copy()
    frame["constructiveness_score"] = np.round(result.scores, 3)
    frame["constructive_label"] = result.labels
    frame["feedback_type"] = result.types
    frame["constructiveness_reasons"] = ["; ".join(reasons) for reasons in result.reasons]
    frame["has_reason"] = [bool(features.get("has_reason")) for features in result.features]
    frame["has_alternative"] = [bool(features.get("has_alternative")) for features in result.features]
    frame["has_tradeoff"] = [bool(features.get("has_tradeoff")) for features in result.features]
    frame["specificity"] = [float(features.get("specificity", 0.0)) for features in result.features]
    return frame


def summarize_constructiveness(result: ConstructivenessResult) -> dict:
    total = len(result.labels)
    constructive = result.labels.count("constructive")
    low_info = result.labels.count("low-information")
    type_counts = pd.Series(result.types).value_counts().to_dict() if total else {}
    return {
        "total": total,
        "constructive": constructive,
        "low_information": low_info,
        "constructive_pct": round(constructive / total * 100, 1) if total else 0.0,
        "low_information_pct": round(low_info / total * 100, 1) if total else 0.0,
        "constructive_negative": int(type_counts.get("Constructive criticism", 0)),
        "low_information_negative": int(type_counts.get("Low-information negative", 0)),
        "type_counts": {str(key): int(value) for key, value in type_counts.items()},
        "mean_score": round(float(np.mean(result.scores)), 3) if total else 0.0,
        "backend": result.backend,
        "calibration": result.calibration,
        "warnings": result.warnings,
    }
