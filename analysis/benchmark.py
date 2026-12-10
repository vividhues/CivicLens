"""TF-IDF vs Best."""

from __future__ import annotations

import time
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from analysis.bm25 import BM25Retriever, BM25Vectorizer, TfidfRetriever
from analysis.lexicon import (
    NEGATIVE_WORDS,
    POSITIVE_WORDS,
    STRONG_NEGATIVE_WORDS,
    WEAK_POSITIVE_WORDS,
)
from analysis.preprocess import clean_text, tokenize
from analysis.sentiment import SENTIMENT_LABELS


def _make_pipeline(method: str, max_features: int = 12_000, C: float = 2.0) -> Pipeline:
    if method == "bm25":
        vectorizer = BM25Vectorizer(
            ngram_range=(1, 2),
            min_df=1,
            max_df=0.98,
            max_features=max_features,
        )
    else:
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            max_df=0.98,
            max_features=max_features,
            sublinear_tf=True,
            strip_accents="unicode",
        )
    classifier = LogisticRegression(
        C=C,
        class_weight="balanced",
        max_iter=3_000,
        solver="lbfgs",
        random_state=42,
    )
    return Pipeline([("vectorizer", vectorizer), ("classifier", classifier)])


def _metric_bundle(y_true, y_pred, labels: list[str]) -> dict:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    f1_weighted = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0
    )[2]
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision_macro), 4),
        "recall_macro": round(float(recall_macro), 4),
        "f1_macro": round(float(f1_macro), 4),
        "f1_weighted": round(float(f1_weighted), 4),
        "per_class": {
            label: {
                "precision": round(float(precision[idx]), 4),
                "recall": round(float(recall[idx]), 4),
                "f1": round(float(f1[idx]), 4),
                "support": int(support[idx]),
            }
            for idx, label in enumerate(labels)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def sentiment_benchmark(
    texts: Sequence[str],
    labels: Sequence[str],
    test_size: float = 0.25,
    random_state: int = 42,
    max_features: int = 12_000,
    run_cv: bool = True,
    label_source: str = "provided labels",
) -> dict:
    """Compare TF-IDF BM25."""
    frame = pd.DataFrame({"text": [str(text or "") for text in texts], "label": [str(label) for label in labels]})
    frame = frame[frame["label"].isin(SENTIMENT_LABELS)]
    frame = frame[frame["text"].str.strip().str.len() > 0]
    if len(frame) < 12:
        return {"ok": False, "error": "At least 12 labelled text records are needed for a benchmark."}
    counts = frame["label"].value_counts()
    if len(counts) < 2:
        return {"ok": False, "error": "At least two sentiment classes are needed."}
    if counts.min() < 2:
        return {"ok": False, "error": "Each sentiment class needs at least two examples."}

    labels_present = [label for label in SENTIMENT_LABELS if label in set(frame["label"])]
    class_counts = counts.to_dict()
    warnings: list[str] = []
    if label_source != "provided labels":
        warnings.append(
            "Labels were generated heuristically (weak labels). The comparison measures agreement with a lexicon, not human ground truth."
        )
    if counts.min() < 8:
        warnings.append("Some classes are very small; hold-out metrics will have high variance.")
    if len(frame) > 10_000:
        warnings.append("Large benchmark: cross-validation may take a while.")

    # Keep split stratified
    try:
        train_texts, test_texts, train_labels, test_labels = train_test_split(
            frame["text"].tolist(),
            frame["label"].tolist(),
            test_size=test_size,
            random_state=random_state,
            stratify=frame["label"].tolist(),
        )
    except ValueError:
        train_texts, test_texts, train_labels, test_labels = train_test_split(
            frame["text"].tolist(),
            frame["label"].tolist(),
            test_size=test_size,
            random_state=random_state,
            stratify=None,
        )
        warnings.append("Stratified split was not possible; a random split was used.")

    results: dict[str, dict] = {}
    for method in ("tfidf", "bm25"):
        pipeline = _make_pipeline(method, max_features=max_features)
        started = time.perf_counter()
        pipeline.fit(train_texts, train_labels)
        train_seconds = time.perf_counter() - started
        started = time.perf_counter()
        predictions = pipeline.predict(test_texts)
        inference_seconds = time.perf_counter() - started
        metrics = _metric_bundle(test_labels, predictions, labels_present)

        cv_summary: dict = {"folds": 0}
        if run_cv:
            min_class = int(counts.min())
            n_splits = min(5, min_class)
            if n_splits >= 2:
                try:
                    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
                    scores = cross_val_score(
                        _make_pipeline(method, max_features=max_features),
                        frame["text"].tolist(),
                        frame["label"].tolist(),
                        cv=splitter,
                        scoring="f1_macro",
                        error_score="raise",
                    )
                    cv_summary = {
                        "folds": int(n_splits),
                        "f1_macro_mean": round(float(np.mean(scores)), 4),
                        "f1_macro_std": round(float(np.std(scores)), 4),
                        "scores": [round(float(score), 4) for score in scores],
                    }
                except Exception as exc:
                    cv_summary = {"folds": 0, "note": f"Cross-validation unavailable: {exc}"}

        vectorizer = pipeline.named_steps["vectorizer"]
        results[method] = {
            "name": "TF-IDF + Logistic Regression" if method == "tfidf" else "BM25 + Logistic Regression",
            "short_name": method.upper(),
            "metrics": metrics,
            "train_seconds": round(train_seconds, 4),
            "inference_seconds": round(inference_seconds, 4),
            "vocabulary_size": int(len(vectorizer.get_feature_names_out())),
            "cv": cv_summary,
        }

    tfidf_f1 = results["tfidf"]["metrics"]["f1_macro"]
    bm25_f1 = results["bm25"]["metrics"]["f1_macro"]
    if abs(tfidf_f1 - bm25_f1) < 0.005:
        winner = "Tie"
    elif tfidf_f1 > bm25_f1:
        winner = "TF-IDF"
    else:
        winner = "BM25"

    return {
        "ok": True,
        "n_total": int(len(frame)),
        "n_train": int(len(train_texts)),
        "n_test": int(len(test_texts)),
        "label_distribution": {label: int(count) for label, count in class_counts.items()},
        "labels": labels_present,
        "test_size": test_size,
        "models": results,
        "winner_f1": winner,
        "f1_gap_bm25_minus_tfidf": round(bm25_f1 - tfidf_f1, 4),
        "label_source": label_source,
        "warnings": warnings,
    }


def weak_sentiment_labels(texts: Sequence[str]) -> list[str]:
    """Generate clearly-labelled weak."""
    labels: list[str] = []
    for text in texts:
        tokens = set(tokenize(clean_text(text), remove_stopwords=False))
        pos = bool(tokens & (POSITIVE_WORDS | WEAK_POSITIVE_WORDS))
        neg = bool(tokens & (NEGATIVE_WORDS | STRONG_NEGATIVE_WORDS))
        if pos and neg:
            label = "neutral"
        elif pos:
            label = "positive"
        elif neg:
            label = "negative"
        else:
            label = "neutral"
        labels.append(label)
    return labels


def compare_sentiment_models(
    texts: Sequence[str],
    labels: Sequence[str] | None = None,
    *,
    transformer_model: str | None = None,
) -> dict:
    """Run four handoff."""
    from analysis.sentiment import build_sentiment_analyzer, out_of_sample_predictions

    clean_texts = [str(text or "") for text in texts]
    reference_labels = None
    if labels is not None:
        reference_labels = [str(label) for label in labels]
        if len(reference_labels) != len(clean_texts):
            raise ValueError("texts and labels must have the same length.")
    training_labels = reference_labels or weak_sentiment_labels(clean_texts)
    label_source = "provided labels" if reference_labels is not None else "weak lexicon labels"

    rows: list[dict] = []
    predictions: dict[str, list[str]] = {}
    warnings: list[str] = []
    for backend in ("tfidf", "bm25", "roberta", "distilroberta"):
        row = {"model": backend, "status": "error"}
        try:
            if backend in {"tfidf", "bm25"}:
                analyzer, _ = build_sentiment_analyzer(
                    backend, texts=clean_texts, labels=training_labels
                )
            else:
                analyzer, _ = build_sentiment_analyzer(
                    backend, transformer_model=transformer_model
                )
            result = analyzer.predict(clean_texts)
            predictions[backend] = result.labels
            row.update(
                {
                    "status": "ok",
                    "positive": result.labels.count("positive"),
                    "neutral": result.labels.count("neutral"),
                    "negative": result.labels.count("negative"),
                    "mean_confidence": round(float(np.mean(result.confidence)), 4),
                    "mean_polarity": round(float(np.mean(result.polarity)), 4),
                }
            )
            if reference_labels is not None:
                evaluation = "held-out pretrained model"
                evaluation_labels: list[str] | None = result.labels
                if backend in {"tfidf", "bm25"}:
                    cross_validated = out_of_sample_predictions(
                        clean_texts, reference_labels, method=backend
                    )
                    if cross_validated is None:
                        evaluation_labels = None
                        warnings.append(
                            f"{backend}: too few labelled rows per class for cross-validated metrics."
                        )
                    else:
                        evaluation_labels, folds = cross_validated
                        evaluation = f"{folds}-fold cross-validation"
                if evaluation_labels is not None and len(evaluation_labels) == len(reference_labels):
                    row["evaluation"] = evaluation
                    row["accuracy"] = round(
                        float(np.mean(np.asarray(evaluation_labels) == np.asarray(reference_labels))), 4
                    )
                    row["macro_f1"] = round(
                        float(f1_score(reference_labels, evaluation_labels, labels=list(SENTIMENT_LABELS), average="macro", zero_division=0)),
                        4,
                    )
        except Exception as exc:
            row["error"] = str(exc)
            warnings.append(f"{backend}: {exc}")
        rows.append(row)
    return {
        "ok": any(row["status"] == "ok" for row in rows),
        "models": rows,
        "predictions": predictions,
        "n_documents": len(clean_texts),
        "label_source": label_source,
        "reference_metrics": reference_labels is not None,
        "warnings": warnings,
    }


def retrieval_benchmark(
    texts: Sequence[str],
    sample_size: int = 100,
    k_values: tuple[int, ...] = (1, 5, 10),
    random_state: int = 42,
    dropout: float = 0.35,
    min_tokens: int = 8,
) -> dict:
    """Partial-query retrieval comparison."""
    documents = [str(text or "") for text in texts]
    eligible = [
        idx
        for idx, document in enumerate(documents)
        if len(tokenize(document, remove_stopwords=True)) >= min_tokens
    ]
    if len(eligible) < 8:
        return {"ok": False, "error": "At least 8 moderately long comments are needed for retrieval benchmarking."}
    rng = np.random.default_rng(random_state)
    query_indices = rng.choice(eligible, size=min(sample_size, len(eligible)), replace=False).tolist()
    max_k = max(k_values)

    started = time.perf_counter()
    tfidf = TfidfRetriever(ngram_range=(1, 2), min_df=1, max_df=0.98, sublinear_tf=True).fit(documents)
    tfidf_fit_seconds = time.perf_counter() - started
    started = time.perf_counter()
    bm25 = BM25Retriever(k1=1.5, b=0.75, remove_stopwords=True).fit(documents)
    bm25_fit_seconds = time.perf_counter() - started

    model_ranks: dict[str, list[int]] = {"tfidf": [], "bm25": []}
    examples: list[dict] = []
    for query_index in query_indices:
        tokens = tokenize(documents[query_index], remove_stopwords=True)
        keep = max(4, int(len(tokens) * (1.0 - dropout)))
        keep = min(keep, len(tokens) - 1) if len(tokens) > 4 else keep
        chosen = rng.choice(len(tokens), size=keep, replace=False)
        query_tokens = [tokens[int(idx)] for idx in chosen]
        rng.shuffle(query_tokens)
        query = " ".join(query_tokens)
        for method, retriever in (("tfidf", tfidf), ("bm25", bm25)):
            ranking = retriever.top_k(query, k=max_k)
            ranked_indices = [idx for idx, _ in ranking]
            rank = ranked_indices.index(query_index) if query_index in ranked_indices else 10**6
            model_ranks[method].append(rank)
        if len(examples) < 5:
            examples.append(
                {
                    "query": query,
                    "original": documents[query_index],
                    "tfidf_top": [documents[idx][:120] for idx, _ in tfidf.top_k(query, k=3)],
                    "bm25_top": [documents[idx][:120] for idx, _ in bm25.top_k(query, k=3)],
                }
            )

    metrics: dict[str, dict] = {}
    for method, ranks in model_ranks.items():
        array = np.asarray(ranks, dtype=float)
        metrics[method] = {
            "name": "TF-IDF cosine" if method == "tfidf" else "Okapi BM25",
            "mrr": round(float(np.mean(1.0 / (array + 1.0))), 4),
            **{
                f"recall@{k}": round(float(np.mean(array < k)), 4)
                for k in k_values
            },
            "median_rank": float(np.median(array)) if len(array) else None,
        }

    return {
        "ok": True,
        "n_queries": len(query_indices),
        "n_documents": len(documents),
        "k_values": list(k_values),
        "dropout_pct": round(dropout * 100, 1),
        "models": metrics,
        "tfidf_fit_seconds": round(tfidf_fit_seconds, 4),
        "bm25_fit_seconds": round(bm25_fit_seconds, 4),
        "examples": examples,
        "warnings": [
            "This is a synthetic partial-query proxy: the relevant document is the original comment and queries are token-dropped fragments.",
            "It measures robustness of lexical retrieval, not whether a real user would judge the retrieved comment relevant.",
        ],
    }


def benchmark_table(result: dict) -> pd.DataFrame:
    if not result.get("ok"):
        return pd.DataFrame()
    rows = []
    for method in ("tfidf", "bm25"):
        model = result["models"][method]
        metrics = model["metrics"]
        rows.append(
            {
                "Representation": model["short_name"],
                "Accuracy": metrics["accuracy"],
                "Precision (macro)": metrics["precision_macro"],
                "Recall (macro)": metrics["recall_macro"],
                "F1 (macro)": metrics["f1_macro"],
                "F1 (weighted)": metrics["f1_weighted"],
                "CV F1 (mean)": model["cv"].get("f1_macro_mean"),
                "Train (s)": model["train_seconds"],
                "Inference (s)": model["inference_seconds"],
            }
        )
    return pd.DataFrame(rows)


def retrieval_table(result: dict) -> pd.DataFrame:
    if not result.get("ok"):
        return pd.DataFrame()
    rows = []
    for method in ("tfidf", "bm25"):
        model = result["models"][method]
        row = {"Retriever": model["name"], "MRR": model["mrr"]}
        for key, value in model.items():
            if key.startswith("recall@"):
                row[key.replace("recall@", "Recall @ ")] = value
        rows.append(row)
    return pd.DataFrame(rows)
