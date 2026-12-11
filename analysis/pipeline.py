"""End to end"""

from __future__ import annotations

import time
import threading
from datetime import datetime, timezone
from typing import Callable
import numpy as np
import pandas as pd

from utils.profiler import DatasetProfile, normalize_sentiment_labels

from .arguments import extract_arguments
from .blindspots import detect_blind_spots
from .clause_mapping import (
    add_clause_columns,
    evaluate_clause_mapping,
    extract_clauses,
    map_comments_to_clauses,
    map_from_clause_column,
)
from .constructiveness import (
    add_constructiveness_columns,
    analyze_constructiveness,
    summarize_constructiveness,
)
from .coordination import add_coordination_columns, analyze_coordination
from .emotion import add_emotion_columns, build_emotion_analyzer, summarize_emotion
from .historical import compare_historical
from .preprocess import clean_text, is_meaningful_text
from .sentiment import (
    SentimentResult,
    add_sentiment_columns,
    build_sentiment_analyzer,
    summarize_sentiment,
)
from .temporal import analyze_temporal
from .topics import add_topic_columns, discover_topics, summarize_topics

DEFAULT_CONFIG: dict = {
    "sentiment_backend": "tfidf",
    "emotion_backend": "emoroBERTa",
    "similarity_method": "tfidf",
    "topic_method": "lda",
    "n_topics": 0,
    "max_rows": 5_000,
    "max_argument_comments": 1_500,
    "coordination_threshold": 0.92,
    "min_cluster_size": 3,
    "clause_min_similarity": 0.18,
    "blindspot_top_k": 5,
    "enable_emotion": True,
    "enable_topics": True,
    "enable_constructiveness": True,
    "enable_coordination": True,
    "enable_arguments": True,
    "enable_clause_mapping": True,
    "enable_blindspots": True,
    "enable_temporal": True,
    "use_constructiveness_classifier": True,
    "temporal_frequency": "auto",
    "transformer_model": None,
    "emotion_model": None,
    "historical_texts": None,
    "historical_sentiment": None,
    "historical_name": None,
    "model_timeout_seconds": 50.0,
}

_PREDICTED_COLUMNS = (
    "sentiment_label",
    "sentiment_score",
    "sentiment_confidence",
    "sentiment_prob_positive",
    "sentiment_prob_neutral",
    "sentiment_prob_negative",
    "emotion_label",
    "emotion_confidence",
    "emotion_intensity",
    "constructive_label",
    "constructiveness_score",
    "feedback_type",
    "constructiveness_reasons",
    "has_reason",
    "has_alternative",
    "has_tradeoff",
    "specificity",
    "topic_id",
    "topic_probability",
    "topic_label",
    "coordination_cluster",
    "coordination_similarity",
    "coordination_flag",
    "matched_clause_id",
    "matched_clause_similarity",
    "clause_stance",
    "argument_claim",
    "argument_reasons",
    "argument_stance",
    "argument_entities",
    "argument_relations",
)


class AnalysisCancelled(Exception):
    """Raised user cancels"""


def _run_with_timeout(func: Callable[[], object], timeout_seconds: float) -> object:
    """Run model call"""
    result: list[object] = []
    error: list[BaseException] = []

    def run() -> None:
        try:
            result.append(func())
        except BaseException as exc:  # Propagate model errors
            error.append(exc)

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(timeout=max(0.1, float(timeout_seconds)))
    if worker.is_alive():
        raise TimeoutError(f"Model exceeded the {timeout_seconds:.0f}-second limit.")
    if error:
        raise error[0]
    return result[0] if result else None


def _preserve_original_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Rename dataset columns"""
    renamed = frame.copy()
    for column in _PREDICTED_COLUMNS:
        if column not in renamed.columns:
            continue
        new_name = f"dataset_{column}"
        counter = 1
        while new_name in renamed.columns:
            counter += 1
            new_name = f"dataset_{column}_{counter}"
        renamed = renamed.rename(columns={column: new_name})
    return renamed


def _reference_labels(frame: pd.DataFrame, profile: DatasetProfile) -> tuple[pd.Series | None, pd.Series | None, pd.Series | None]:
    sentiment = None
    emotion = None
    constructive = None
    if profile.sentiment_label_col and profile.sentiment_label_col in frame.columns:
        sentiment = normalize_sentiment_labels(frame[profile.sentiment_label_col])
        frame["reference_sentiment_label"] = sentiment
    if profile.emotion_label_col and profile.emotion_label_col in frame.columns:
        emotion = frame[profile.emotion_label_col].astype("string")
        frame["reference_emotion_label"] = emotion
    if profile.constructiveness_label_col and profile.constructiveness_label_col in frame.columns:
        constructive = frame[profile.constructiveness_label_col].astype("string")
        frame["reference_constructive_label"] = constructive
    return sentiment, emotion, constructive


def run_pipeline(
    df: pd.DataFrame,
    text_col: str,
    profile: DatasetProfile,
    policy_text: str | None = None,
    config: dict | None = None,
    progress_cb: Callable[[int, int, str], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> dict:
    """Run enabled modules"""
    started = time.perf_counter()
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    warnings: list[str] = []

    if df is None or len(df) == 0:
        raise ValueError("The dataset is empty.")
    if not text_col or text_col not in df.columns:
        raise ValueError("Select a valid feedback text column before running the analysis.")

    # Planned steps progress
    optional_steps = [
        bool(cfg.get("enable_emotion")),
        bool(cfg.get("enable_constructiveness")),
        bool(cfg.get("enable_topics")),
        bool(cfg.get("enable_temporal") and profile.date_col),
        bool(cfg.get("enable_coordination")),
        bool(cfg.get("enable_clause_mapping")),
        bool(cfg.get("enable_arguments")),
        bool(cfg.get("enable_blindspots")),
        bool(cfg.get("historical_texts") is not None),
    ]
    total_steps = 2 + sum(1 for step in optional_steps if step) + 1
    completed = 0

    def tick(label: str) -> None:
        nonlocal completed
        if should_cancel is not None and should_cancel():
            raise AnalysisCancelled("Analysis cancelled by the user.")
        completed += 1
        if progress_cb is not None:
            progress_cb(completed, total_steps, label)

    tick("Preparing and validating feedback")

    work = df.copy()
    work["analysis_text"] = work[text_col].map(clean_text)
    before = len(work)
    work = work[work["analysis_text"].map(lambda text: is_meaningful_text(text, min_tokens=2))]
    dropped = before - len(work)
    if dropped:
        warnings.append(f"{dropped} rows were dropped because they contained empty or unusably short text.")
    non_latin = int(work["analysis_text"].str.contains(r"[^\x00-\x7F]", regex=True, na=False).sum())
    if non_latin:
        warnings.append(
            f"{non_latin} comments contain non-Latin script; they are kept but English-only "
            "lexicons and models may score them unreliably."
        )

    max_rows = int(cfg.get("max_rows") or 5_000)
    if len(work) > max_rows:
        work = work.sample(n=max_rows, random_state=42).sort_index()
        warnings.append(
            f"Dataset exceeded the {max_rows:,}-row analysis cap; a reproducible random sample was analysed."
        )
    if len(work) == 0:
        raise ValueError("No usable feedback text remained after cleaning.")

    work = work.reset_index(drop=True)
    work["_row_id"] = np.arange(len(work))
    # Capture reference labels
    reference_sentiment, reference_emotion, reference_constructive = _reference_labels(work, profile)
    if profile.clause_col and profile.clause_col in work.columns:
        work["reference_clause_id"] = work[profile.clause_col].map(clean_text)
    work = _preserve_original_columns(work)
    texts = work["analysis_text"].astype(str).tolist()
    n_docs = len(texts)

    requested_backend = str(cfg.get("sentiment_backend") or "tfidf").lower()
    backend = requested_backend
    sentiment_warnings: list[str] = []
    analyzer = None

    def _try_transformer(name: str) -> bool:
        nonlocal analyzer, backend
        try:
            candidate, extra_warnings = build_sentiment_analyzer(
                name, transformer_model=cfg.get("transformer_model")
            )
            if hasattr(candidate, "_load"):
                candidate._load()
            analyzer = candidate
            backend = name
            sentiment_warnings.extend(extra_warnings)
            return True
        except Exception as exc:
            sentiment_warnings.append(f"{name} sentiment unavailable ({exc}).")
            return False

    if requested_backend in {"tfidf", "bm25"}:
        if reference_sentiment is None or reference_sentiment.notna().sum() < 6:
            sentiment_warnings.append(
                f"{requested_backend.upper()} sentiment needs a labelled sentiment column "
                "(at least 6 labelled rows); falling back to a transformer backend."
            )
            # Try transformer fallbacks
            if not (_try_transformer("roberta") or _try_transformer("distilroberta")):
                sentiment_warnings.append("Sentiment analysis skipped: no labelled data and no transformer backend available.")
        else:
            labelled_mask = reference_sentiment.notna()
            train_texts = work.loc[labelled_mask, "analysis_text"].tolist()
            train_labels = reference_sentiment[labelled_mask].astype(str).tolist()
            try:
                analyzer, extra_warnings = build_sentiment_analyzer(
                    requested_backend,
                    texts=train_texts,
                    labels=train_labels,
                    transformer_model=cfg.get("transformer_model"),
                )
                sentiment_warnings.extend(extra_warnings)
            except Exception as exc:
                sentiment_warnings.append(
                    f"Could not train the {requested_backend.upper()} sentiment model ({exc}); "
                    "falling back to a transformer backend."
                )
                if not (_try_transformer("roberta") or _try_transformer("distilroberta")):
                    sentiment_warnings.append("Sentiment analysis skipped: training failed and no transformer backend available.")
    elif requested_backend in {"roberta", "distilroberta", "distilbert"}:
        if not _try_transformer(requested_backend):
            # Fall back supervised
            if reference_sentiment is not None and reference_sentiment.notna().sum() >= 6:
                labelled_mask = reference_sentiment.notna()
                train_texts = work.loc[labelled_mask, "analysis_text"].tolist()
                train_labels = reference_sentiment[labelled_mask].astype(str).tolist()
                for fallback in ("tfidf", "bm25"):
                    try:
                        analyzer, extra_warnings = build_sentiment_analyzer(
                            fallback, texts=train_texts, labels=train_labels
                        )
                        backend = fallback
                        sentiment_warnings.extend(extra_warnings)
                        sentiment_warnings.append(
                            f"Fell back from {requested_backend} to {fallback} sentiment."
                        )
                        break
                    except Exception as exc:
                        sentiment_warnings.append(f"{fallback} fallback also unavailable ({exc}).")
            if analyzer is None:
                sentiment_warnings.append("Sentiment analysis skipped: transformer backend unavailable and no labelled data.")
    else:
        sentiment_warnings.append(f"Unknown sentiment backend '{requested_backend}'; defaulting to tfidf.")
        if reference_sentiment is not None and reference_sentiment.notna().sum() >= 6:
            labelled_mask = reference_sentiment.notna()
            train_texts = work.loc[labelled_mask, "analysis_text"].tolist()
            train_labels = reference_sentiment[labelled_mask].astype(str).tolist()
            try:
                analyzer, extra_warnings = build_sentiment_analyzer(
                    "tfidf", texts=train_texts, labels=train_labels
                )
                backend = "tfidf"
                sentiment_warnings.extend(extra_warnings)
            except Exception as exc:
                sentiment_warnings.append(f"tfidf fallback failed ({exc}); trying transformers.")
                if not (_try_transformer("roberta") or _try_transformer("distilroberta")):
                    sentiment_warnings.append("Sentiment analysis skipped: no usable backend available.")
        else:
            if not (_try_transformer("roberta") or _try_transformer("distilroberta")):
                sentiment_warnings.append("Sentiment analysis skipped: no labelled data and no transformer backend available.")

    if analyzer is None:
        from analysis.sentiment import SENTIMENT_LABELS

        n = len(texts)
        sentiment = SentimentResult(
            labels=["unavailable"] * n,
            polarity=np.full(n, np.nan),
            confidence=np.full(n, np.nan),
            probabilities={label: np.full(n, np.nan) for label in SENTIMENT_LABELS},
            backend="skipped",
            warnings=sentiment_warnings,
        )
    else:
        tick("Analysing sentiment")
        try:
            sentiment = _run_with_timeout(
                lambda: analyzer.predict(texts),
                float(cfg.get("model_timeout_seconds", 50.0)),
            )
        except TimeoutError as exc:
            sentiment_warnings.append(
                f"{backend} sentiment exceeded the 50-second limit; falling back to a fast TF-IDF/BM25 model."
            )
            fast_analyzer = None
            fast_labels: list[str]
            if reference_sentiment is not None and reference_sentiment.notna().sum() >= 6:
                labelled_mask = reference_sentiment.notna()
                fast_texts = work.loc[labelled_mask, "analysis_text"].tolist()
                fast_labels = reference_sentiment[labelled_mask].astype(str).tolist()
            else:
                from .benchmark import weak_sentiment_labels

                fast_texts = texts
                fast_labels = weak_sentiment_labels(texts)
                sentiment_warnings.append(
                    "The fast sentiment fallback used weak lexicon labels because no labelled column was available."
                )
            for fallback in ("tfidf", "bm25"):
                try:
                    fast_analyzer, extra_warnings = build_sentiment_analyzer(
                        fallback,
                        texts=fast_texts,
                        labels=fast_labels,
                    )
                    sentiment_warnings.extend(extra_warnings)
                    backend = fallback
                    break
                except Exception as fallback_exc:
                    sentiment_warnings.append(f"{fallback} fast fallback unavailable ({fallback_exc}).")
            if fast_analyzer is None:
                raise RuntimeError(f"Fast sentiment fallback failed after timeout: {exc}") from exc
            sentiment = fast_analyzer.predict(texts)
        except Exception:
            raise

    work = add_sentiment_columns(work, "analysis_text", sentiment)
    warnings.extend(sentiment_warnings)
    if backend in {"tfidf", "bm25"} and reference_sentiment is not None and reference_sentiment.notna().any():
        warnings.append(
            "Sentiment labels are in-sample predictions from a classifier trained on this dataset's supplied "
            "labels; treat them as training fit, not accuracy. Use Model comparison for cross-validated scores."
        )
    sentiment_summary = summarize_sentiment(sentiment.labels, sentiment.polarity)

    emotion = None
    emotion_summary = None
    if cfg.get("enable_emotion"):
        tick("Analysing emotion")
        try:
            emotion_analyzer, emotion_warnings = build_emotion_analyzer(
                cfg.get("emotion_backend", "emoroBERTa"),
                model_name=cfg.get("emotion_model"),
            )
            emotion = _run_with_timeout(
                lambda: emotion_analyzer.predict(texts),
                float(cfg.get("model_timeout_seconds", 50.0)),
            )
            work = add_emotion_columns(work, emotion)
            emotion_summary = summarize_emotion(emotion.labels)
            emotion_summary["backend"] = emotion.backend
            warnings.extend(emotion_warnings)
            warnings.append(f"Emotion analysed with the {emotion.backend} backend.")
        except Exception as exc:
            # Keep pipeline useful
            reason = "exceeded the 50-second limit" if isinstance(exc, TimeoutError) else str(exc)
            warnings.append(f"Transformer emotion unavailable ({reason}); using the transparent fallback.")
            try:
                emotion_analyzer, emotion_warnings = build_emotion_analyzer("lexicon")
                emotion = emotion_analyzer.predict(texts)
                work = add_emotion_columns(work, emotion)
                emotion_summary = summarize_emotion(emotion.labels)
                warnings.extend(emotion_warnings)
            except Exception as fallback_exc:
                warnings.append(f"Emotion analysis skipped: {fallback_exc}")

    constructiveness = None
    constructiveness_summary = None
    if cfg.get("enable_constructiveness"):
        tick("Scoring constructiveness")
        try:
            constructiveness = analyze_constructiveness(
                texts,
                None if sentiment.backend == "skipped" else sentiment.labels,
                use_classifier=bool(cfg.get("use_constructiveness_classifier", True)),
            )
            work = add_constructiveness_columns(work, constructiveness)
            constructiveness_summary = summarize_constructiveness(constructiveness)
            warnings.extend(constructiveness.warnings)
        except Exception as exc:
            warnings.append(f"Constructiveness analysis skipped: {exc}")

    topics = None
    topic_summary = None
    if cfg.get("enable_topics") and n_docs >= 4:
        tick("Discovering topics")
        try:
            topics = discover_topics(
                texts,
                sentiment_labels=None if sentiment.backend == "skipped" else sentiment.labels,
                emotion_labels=emotion.labels if emotion is not None else None,
                n_topics=int(cfg.get("n_topics") or 0) or None,
                method=str(cfg.get("topic_method", "lda")),
            )
            work = add_topic_columns(work, topics)
            topic_summary = summarize_topics(topics)
            warnings.extend(topics.warnings)
        except Exception as exc:
            warnings.append(f"Topic discovery skipped: {exc}")

    temporal = None
    temporal_summary = None
    if cfg.get("enable_temporal") and profile.date_col and profile.date_col in work.columns:
        tick("Analysing temporal patterns")
        try:
            if sentiment.backend == "skipped":
                warnings.append(
                    "Sentiment was unavailable, so temporal sentiment shares are not meaningful; "
                    "volume and date coverage are still shown."
                )
            temporal = analyze_temporal(
                work[profile.date_col],
                sentiment.labels,
                sentiment.polarity,
                emotion.labels if emotion is not None else None,
                frequency=str(cfg.get("temporal_frequency", "auto")),
            )
            temporal_summary = temporal.summary
            warnings.extend(temporal.warnings)
        except Exception as exc:
            warnings.append(f"Temporal analysis skipped: {exc}")

    coordination = None
    coordination_summary = None
    if cfg.get("enable_coordination") and n_docs >= 8:
        tick("Checking similarity concentrations")
        try:
            coordination = analyze_coordination(
                texts,
                dates=work[profile.date_col] if profile.date_col and profile.date_col in work.columns else None,
                authors=work[profile.author_col] if profile.author_col and profile.author_col in work.columns else None,
                sentiment_labels=sentiment.labels,
                threshold=float(cfg.get("coordination_threshold", 0.80)),
                min_cluster_size=int(cfg.get("min_cluster_size", 3)),
                method=str(cfg.get("similarity_method", "tfidf")),
            )
            work = add_coordination_columns(work, coordination)
            coordination_summary = coordination.summary
            warnings.extend(coordination.warnings)
        except Exception as exc:
            warnings.append(f"Coordination-risk analysis skipped: {exc}")

    # Clause mapping
    clause_mapping = None
    clause_summary = None
    clause_ids: list[str] | None = None
    if cfg.get("enable_clause_mapping"):
        tick("Mapping policy clauses")
        try:
            policy_clauses = extract_clauses(policy_text) if policy_text and str(policy_text).strip() else []
            if "reference_clause_id" in work.columns:
                clause_values = work["reference_clause_id"].fillna("").astype(str)
            elif profile.clause_col and profile.clause_col in work.columns:
                clause_values = work[profile.clause_col].fillna("").astype(str)
            else:
                clause_values = None
            # Supplied clause column
            if clause_values is not None and clause_values.str.strip().ne("").any():
                clause_mapping = map_from_clause_column(
                    texts,
                    clause_values.tolist(),
                    sentiment_labels=sentiment.labels,
                    constructiveness_scores=constructiveness.scores if constructiveness is not None else None,
                    clause_texts=policy_clauses,
                )
                if policy_clauses:
                    # Diagnostic how well
                    comparison = map_comments_to_clauses(
                        texts,
                        policy_clauses,
                        sentiment_labels=sentiment.labels,
                        constructiveness_scores=constructiveness.scores if constructiveness is not None else None,
                        method=str(cfg.get("similarity_method", "tfidf")),
                        min_similarity=float(cfg.get("clause_min_similarity", 0.08)),
                    )
                    agreement = evaluate_clause_mapping(
                        comparison.assignments,
                        clause_values.tolist(),
                        [clause["clause_id"] for clause in policy_clauses],
                    )
                    if agreement:
                        agreement["method"] = comparison.method.upper()
                        clause_mapping.summary["reference_agreement"] = agreement
            elif policy_clauses:
                clause_mapping = map_comments_to_clauses(
                    texts,
                    policy_clauses,
                    sentiment_labels=sentiment.labels,
                    constructiveness_scores=constructiveness.scores if constructiveness is not None else None,
                    method=str(cfg.get("similarity_method", "tfidf")),
                    min_similarity=float(cfg.get("clause_min_similarity", 0.08)),
                )
            else:
                clause_mapping = None
                warnings.append(
                    "Clause mapping was enabled but no policy document or clause column was available."
                )
            if clause_mapping is not None:
                clause_summary = clause_mapping.summary
                warnings.extend(clause_mapping.warnings)
                work = add_clause_columns(work, clause_mapping, text_col="analysis_text")
                clause_ids = clause_mapping.assignments
        except Exception as exc:
            warnings.append(f"Clause mapping skipped: {exc}")

    arguments = None
    argument_summary = None
    if cfg.get("enable_arguments"):
        tick("Extracting claims and reasons")
        try:
            comment_ids = (
                work["comment_id"].tolist() if "comment_id" in work.columns else work["_row_id"].tolist()
            )
            arguments = extract_arguments(
                texts,
                sentiment.labels,
                clause_ids=clause_ids,
                comment_ids=comment_ids,
                max_comments=int(cfg.get("max_argument_comments", 1_500)),
            )
            claim_by_index = {claim["comment_index"]: claim for claim in arguments.claims}
            work["argument_claim"] = [claim_by_index.get(idx, {}).get("claim", "") for idx in range(n_docs)]
            work["argument_reasons"] = [
                " | ".join(claim_by_index.get(idx, {}).get("reasons", [])) for idx in range(n_docs)
            ]
            work["argument_stance"] = [claim_by_index.get(idx, {}).get("stance", "") for idx in range(n_docs)]
            work["argument_entities"] = [claim_by_index.get(idx, {}).get("entities", []) for idx in range(n_docs)]
            work["argument_relations"] = [
                claim_by_index.get(idx, {}).get("dependency_relations", []) for idx in range(n_docs)
            ]
            argument_summary = arguments.summary
            warnings.extend(arguments.warnings)
        except Exception as exc:
            warnings.append(f"Argument extraction skipped: {exc}")

    blindspots = None
    blindspot_summary = None
    if cfg.get("enable_blindspots") and n_docs >= 15:
        tick("Scoring potential blind spots")
        try:
            specificity_scores = (
                [float(feature.get("specificity", 0.0)) for feature in constructiveness.features]
                if constructiveness is not None
                else None
            )
            blindspots = detect_blind_spots(
                texts,
                sentiment.labels,
                topic_result=topics,
                constructiveness_scores=constructiveness.scores if constructiveness is not None else None,
                specificity_scores=specificity_scores,
                emotion_intensity=emotion.intensity if emotion is not None else None,
                clause_ids=clause_ids,
                coordination_flags=coordination.is_flagged if coordination is not None else None,
                top_k=int(cfg.get("blindspot_top_k", 5)),
            )
            blindspot_summary = blindspots.summary
            warnings.extend(blindspots.warnings)
        except Exception as exc:
            warnings.append(f"Blind-spot scoring skipped: {exc}")

    historical = None
    historical_summary = None
    if cfg.get("historical_texts"):
        tick("Comparing with historical feedback")
        try:
            topic_labels = (
                {int(item["id"]): item["label"] for item in topics.topic_info} if topics is not None else None
            )
            historical = compare_historical(
                texts,
                list(cfg["historical_texts"]),
                current_topics=topics.labels if topics is not None else None,
                topic_labels=topic_labels,
                current_sentiment=sentiment.labels,
                historical_sentiment=cfg.get("historical_sentiment"),
                threshold=0.50,
            )
            historical_summary = historical.summary
            warnings.extend(historical.warnings)
        except Exception as exc:
            warnings.append(f"Historical comparison skipped: {exc}")

    tick("Building the evidence summary")

    # Category breakdown category
    category_breakdown = pd.DataFrame()
    if profile.category_col and profile.category_col in work.columns:
        try:
            grouped = work.copy()
            grouped[profile.category_col] = grouped[profile.category_col].fillna("(missing)")
            category_breakdown = (
                grouped.groupby(profile.category_col)["sentiment_label"]
                .value_counts()
                .unstack(fill_value=0)
            )
            total = category_breakdown.sum(axis=1).replace(0, np.nan)
            for label in ("positive", "neutral", "negative"):
                if label in category_breakdown.columns:
                    category_breakdown[f"{label}_pct"] = (category_breakdown[label] / total * 100).round(1)
            category_breakdown["comments"] = category_breakdown[["positive", "neutral", "negative"]].sum(axis=1)
            category_breakdown = category_breakdown.reset_index()
        except Exception as exc:
            warnings.append(f"Category breakdown skipped: {exc}")

    elapsed = time.perf_counter() - started
    unique_warnings = list(dict.fromkeys(str(warning) for warning in warnings if warning))
    overview = {
        "n_rows_uploaded": int(len(df)),
        "n_analyzed": int(n_docs),
        "n_dropped": int(dropped),
        "n_columns": int(len(df.columns)),
        "text_col": text_col,
        "dataset_name": profile.source_name,
        "policy_name": cfg.get("policy_name"),
        "historical_name": cfg.get("historical_name"),
        "elapsed_seconds": round(elapsed, 2),
        "created_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "config": {key: value for key, value in cfg.items() if key not in {"historical_texts", "historical_sentiment"}},
        "backends": {
            "sentiment": sentiment.backend,
            "emotion": emotion.backend if emotion is not None else None,
            "constructiveness": constructiveness.backend if constructiveness is not None else None,
            "topics": topics.method.upper() if topics is not None else None,
            "similarity": coordination.method.upper() if coordination is not None else cfg.get("similarity_method", "tfidf").upper(),
            "clauses": clause_mapping.method if clause_mapping is not None else None,
        },
        "warnings": unique_warnings,
    }

    summary = {
        "overview": overview,
        "sentiment": sentiment_summary,
        "emotion": emotion_summary,
        "constructiveness": constructiveness_summary,
        "topics": topic_summary,
        "temporal": temporal_summary,
        "coordination": coordination_summary,
        "clause_mapping": clause_summary,
        "arguments": argument_summary,
        "blindspots": blindspot_summary,
        "historical": historical_summary,
        "category_breakdown": category_breakdown,
    }

    return {
        "df": work,
        "profile": profile,
        "sentiment": sentiment,
        "emotion": emotion,
        "constructiveness": constructiveness,
        "topics": topics,
        "temporal": temporal,
        "coordination": coordination,
        "clause_mapping": clause_mapping,
        "arguments": arguments,
        "blindspots": blindspots,
        "historical": historical,
        "summary": summary,
        "config": cfg,
        "warnings": unique_warnings,
        "created_at": overview["created_at"],
        "n_analyzed": n_docs,
        "elapsed_seconds": elapsed,
    }
