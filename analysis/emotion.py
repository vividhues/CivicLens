"""Emotion analysis EmoRoBERTa/RoBERTa."""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from .lexicon import EMOTION_WORDS, INTENSIFIERS, NEGATION_WORDS
from .preprocess import clean_text, tokenize

EMOTION_LABELS = ("anger", "fear", "frustration", "hope", "joy", "sadness", "surprise", "neutral")
_DEFAULT_EMOROBERTA = "arpanghoshal/EmoRoBERTa"
_DEFAULT_ROBERTA = "j-hartmann/emotion-english-distilroberta-base"


@dataclass
class EmotionResult:
    labels: list[str]
    confidence: np.ndarray
    intensity: np.ndarray
    backend: str


class LexiconEmotionAnalyzer:
    name = "lexicon"
    display_name = "Lexicon emotion"

    def predict_one(self, text: str) -> tuple[str, float, float]:
        tokens = tokenize(clean_text(text), remove_stopwords=False)
        if not tokens:
            return "neutral", 0.3, 0.0
        lower = [token.lower() for token in tokens]
        scores = {label: 0.0 for label in EMOTION_LABELS if label != "neutral"}
        for idx, token in enumerate(lower):
            for label, words in EMOTION_WORDS.items():
                if token not in words:
                    continue
                weight = 1.0
                window = lower[max(0, idx - 3) : idx]
                if any(word in NEGATION_WORDS for word in window):
                    weight *= 0.25
                if any(word in INTENSIFIERS for word in window):
                    weight *= 1.4
                scores[label] += weight

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        top_label, top_score = ranked[0]
        total = sum(scores.values())
        if top_score <= 0:
            return "neutral", 0.45, 0.0
        second_score = ranked[1][1] if len(ranked) > 1 else 0.0
        dominance = (top_score - second_score) / max(top_score, 1e-9)
        confidence = float(np.clip(0.4 + 0.35 * dominance + 0.05 * min(top_score, 4), 0.4, 0.95))
        intensity = float(np.clip(top_score / max(2.5, total), 0.0, 1.0))
        return top_label, confidence, intensity

    def predict(self, texts: Sequence[str]) -> EmotionResult:
        labels: list[str] = []
        confidence: list[float] = []
        intensity: list[float] = []
        for text in texts:
            label, conf, score = self.predict_one(text)
            labels.append(label)
            confidence.append(conf)
            intensity.append(score)
        return EmotionResult(
            labels=labels,
            confidence=np.asarray(confidence, dtype=float),
            intensity=np.asarray(intensity, dtype=float),
            backend=self.name,
        )


class TransformerEmotionAnalyzer:
    """Shared HuggingFace emotion."""

    name = "emoroBERTa"
    display_name = "EmoRoBERTa emotion"
    default_model = _DEFAULT_EMOROBERTA

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or self.default_model
        self._pipeline = None

    @staticmethod
    def is_available() -> bool:
        return importlib.util.find_spec("transformers") is not None and importlib.util.find_spec("torch") is not None

    def _load(self):
        if self._pipeline is None:
            try:
                import torch
                from transformers import pipeline  # type: ignore

                # CUDA covers NVIDIA
                # PyTorch XPU
                # Use CPU supported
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
                    top_k=1,
                    truncation=True,
                    max_length=512,
                    device=device,
                )
            except Exception as exc:
                raise RuntimeError(f"Could not load emotion model: {exc}") from exc
        return self._pipeline

    def predict(self, texts: Sequence[str]) -> EmotionResult:
        classifier = self._load()
        outputs = classifier(list(texts), batch_size=16)
        labels: list[str] = []
        confidence: list[float] = []
        for item in outputs:
            entry = item[0] if isinstance(item, list) else item
            raw = str(entry["label"]).lower().replace(" ", "_")
            label = "anger" if raw == "disgust" else raw
            label = {"annoyance": "frustration", "love": "joy"}.get(label, label)
            if label not in EMOTION_LABELS:
                label = "neutral"
            labels.append(label)
            confidence.append(float(entry["score"]))
        return EmotionResult(
            labels=labels,
            confidence=np.asarray(confidence, dtype=float),
            intensity=np.asarray(confidence, dtype=float),
            backend=self.name,
        )


class EmoRoBERTaEmotionAnalyzer(TransformerEmotionAnalyzer):
    """GoEmotions-style EmoRoBERTa classifier."""

    name = "emoroBERTa"
    display_name = "EmoRoBERTa"
    default_model = _DEFAULT_EMOROBERTA


class RoBERTaEmotionAnalyzer(TransformerEmotionAnalyzer):
    """RoBERTa-family emotion classifier."""

    name = "roberta"
    display_name = "RoBERTa emotion"
    default_model = _DEFAULT_ROBERTA


def build_emotion_analyzer(backend: str = "lexicon", model_name: str | None = None) -> tuple[object, list[str]]:
    backend = (backend or "lexicon").lower()
    if backend in {"transformer", "emoroBERTa".lower(), "roberta"}:
        if not TransformerEmotionAnalyzer.is_available():
            raise RuntimeError("RoBERTa emotion requires transformers and torch from requirements.txt.")
        analyzer_class = RoBERTaEmotionAnalyzer if backend == "roberta" else EmoRoBERTaEmotionAnalyzer
        return analyzer_class(model_name=model_name), []
    return LexiconEmotionAnalyzer(), []


def add_emotion_columns(df: pd.DataFrame, result: EmotionResult) -> pd.DataFrame:
    frame = df.copy()
    frame["emotion_label"] = result.labels
    frame["emotion_confidence"] = np.round(result.confidence, 4)
    frame["emotion_intensity"] = np.round(result.intensity, 4)
    return frame


def summarize_emotion(labels: Sequence[str]) -> dict:
    labels = [str(label) for label in labels]
    total = len(labels)
    counts = {label: labels.count(label) for label in EMOTION_LABELS}
    percentages = {label: (count / total * 100 if total else 0.0) for label, count in counts.items()}
    dominant = max(counts, key=counts.get) if total else "neutral"
    return {
        "total": total,
        "counts": counts,
        "percentages": percentages,
        "dominant": dominant,
    }
