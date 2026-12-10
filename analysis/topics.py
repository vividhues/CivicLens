"""Topic discovery LDA."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF, LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from .preprocess import normalize_text
from .sentiment import SENTIMENT_LABELS

THEME_RULES: list[tuple[str, set[str]]] = [
    ("Cost & affordability", {"cost", "costs", "price", "prices", "expensive", "afford", "affordable", "subsidy", "subsidies", "money", "budget", "income", "financial", "finance", "loan", "debt", "rupees", "rs", "payment", "amount", "fund", "funding"}),
    ("Eligibility & exclusions", {"eligibility", "eligible", "ineligible", "threshold", "hectare", "hectares", "landholding", "land", "tenant", "sharecropper", "exclude", "excluded", "exclusion", "criteria", "qualify", "smallholder", "marginal"}),
    ("Application & digital access", {"application", "apply", "portal", "online", "website", "form", "website", "digital", "internet", "smartphone", "csc", "centre", "center", "upload", "document", "documents", "aadhaar", "registration", "deadline", "server"}),
    ("Disbursement & delays", {"disbursement", "payment", "payments", "delay", "delays", "delayed", "transfer", "bank", "account", "dbt", "installment", "installments", "pending", "received", "timely", "deadline"}),
    ("Women & social inclusion", {"women", "woman", "female", "gender", "widow", "widows", "joint", "title", "patriarchy", "inclusion", "inclusive", "marginalised", "marginalized", "dalit", "adivasi", "tribal", "sc", "st"}),
    ("Grievance & accountability", {"grievance", "complaint", "complaints", "redressal", "committee", "officer", "officials", "corruption", "bribe", "bribes", "transparency", "accountability", "audit", "monitoring", "helpline", "response"}),
    ("Accessibility & awareness", {"awareness", "information", "aware", "language", "english", "hindi", "accessible", "accessibility", "disability", "disabled", "rural", "remote", "village", "awareness", "camp", "training"}),
    ("Environment & sustainability", {"environment", "environmental", "organic", "soil", "water", "groundwater", "irrigation", "climate", "drought", "sustainable", "sustainability", "fertilizer", "fertiliser", "pesticide", "crop", "diversification", "green"}),
    ("Implementation & timeline", {"implementation", "implement", "timeline", "time", "transition", "phase", "phased", "rollout", "capacity", "staff", "training", "deadline", "extension", "annual", "review"}),
    ("Market & income support", {"market", "markets", "price", "msp", "procurement", "income", "livelihood", "credit", "insurance", "crop", "harvest", "storage", "warehouse", "sell", "selling"}),
    ("Trust & scheme design", {"trust", "trusted", "promise", "promises", "design", "design", "flaw", "flawed", "loophole", "middleman", "middlemen", "leakage", "transparent", "fair", "unfair", "equity", "equitable"}),
    ("Positive support", {"welcome", "good", "great", "support", "appreciate", "beneficial", "positive", "commend", "thank", "helpful", "needed", "necessary"}),
]


@dataclass
class TopicResult:
    labels: np.ndarray
    probabilities: np.ndarray
    topic_info: list[dict]
    method: str
    n_topics: int
    vocabulary_size: int
    warnings: list[str] = field(default_factory=list)


def _auto_topic_count(n_docs: int) -> int:
    if n_docs < 4:
        return 1
    return int(min(8, max(2, round(np.sqrt(n_docs) / 2))))


def _theme_name(keywords: Sequence[str]) -> str:
    keyword_set = {keyword.lower() for keyword in keywords}
    best_label = ""
    best_score = 0
    for label, terms in THEME_RULES:
        score = len(keyword_set & terms)
        if score > best_score:
            best_label, best_score = label, score
    if best_score >= 2:
        return best_label
    return " / ".join(word.title() for word in list(keywords)[:3])


def _topic_sentiment_distribution(indices: np.ndarray, sentiment_labels: Sequence[str] | None) -> dict:
    if sentiment_labels is None or len(sentiment_labels) == 0:
        return {}
    values = [str(sentiment_labels[int(idx)]) for idx in indices if int(idx) < len(sentiment_labels)]
    total = len(values) or 1
    return {label: round(values.count(label) / total * 100, 1) for label in SENTIMENT_LABELS}


def _topic_emotion_distribution(indices: np.ndarray, emotion_labels: Sequence[str] | None) -> dict:
    if emotion_labels is None or len(emotion_labels) == 0:
        return {}
    values = [str(emotion_labels[int(idx)]) for idx in indices if int(idx) < len(emotion_labels)]
    if not values:
        return {}
    counts = pd.Series(values).value_counts()
    return {str(label): round(float(count) / len(values) * 100, 1) for label, count in counts.head(4).items()}


def discover_topics(
    texts: Sequence[str],
    sentiment_labels: Sequence[str] | None = None,
    emotion_labels: Sequence[str] | None = None,
    n_topics: int | None = None,
    method: str = "lda",
    random_state: int = 42,
    max_features: int = 5_000,
) -> TopicResult:
    """Discover topics per-document."""
    documents = [normalize_text(text) for text in texts]
    n_docs = len(documents)
    if n_docs == 0:
        return TopicResult(np.array([], dtype=int), np.array([]), [], method, 0, 0, ["No documents supplied."])

    # Small corpora become
    if n_docs < 4:
        topic_info = [
            {
                "id": 0,
                "label": "All feedback",
                "keywords": [],
                "size": n_docs,
                "share": 100.0,
                "mean_probability": 1.0,
                "representative_indices": list(range(n_docs)),
                "sentiment": _topic_sentiment_distribution(np.arange(n_docs), sentiment_labels),
                "emotion": _topic_emotion_distribution(np.arange(n_docs), emotion_labels),
            }
        ]
        return TopicResult(
            np.zeros(n_docs, dtype=int),
            np.ones(n_docs),
            topic_info,
            method,
            1,
            len(set(" ".join(documents).split())),
            ["Fewer than four documents: topic modelling is not meaningful, so all rows share one topic."],
        )

    k = int(n_topics or _auto_topic_count(n_docs))
    k = max(2, min(k, n_docs - 1)) if n_docs > 3 else 1
    warnings: list[str] = []
    method = method.lower()

    if method in {"bertopic", "gensim", "gensim_lda"}:
        try:
            if method == "bertopic":
                from bertopic import BERTopic  # type: ignore

                model = BERTopic(verbose=False, calculate_probabilities=True, min_topic_size=max(2, min(10, n_docs // 20)))
                labels, probabilities = model.fit_transform(documents)
                labels = np.asarray(labels, dtype=int)
                if probabilities is None:
                    probabilities = np.ones((n_docs, 1), dtype=float)
                probabilities = np.asarray(probabilities, dtype=float)
                row_probabilities = np.max(probabilities, axis=1) if probabilities.ndim == 2 else np.ones(n_docs)
                topic_info = []
                for topic_id in sorted(set(int(value) for value in labels if int(value) >= 0)):
                    members = np.where(labels == topic_id)[0]
                    words = [str(item[0]) for item in (model.get_topic(topic_id) or [])[:12]]
                    topic_info.append({
                        "id": topic_id,
                        "label": _theme_name(words),
                        "keywords": words,
                        "size": int(len(members)),
                        "share": round(float(len(members) / n_docs * 100), 1),
                        "mean_probability": round(float(np.mean(row_probabilities[members])), 3),
                        "representative_indices": [int(idx) for idx in members[:5]],
                        "sentiment": _topic_sentiment_distribution(members, sentiment_labels),
                        "emotion": _topic_emotion_distribution(members, emotion_labels),
                    })
                if np.any(labels < 0):
                    warnings.append("BERTopic marked some comments as outliers; they remain unassigned.")
                return TopicResult(labels, row_probabilities, topic_info, method, len(topic_info), 0, warnings)

            from gensim.corpora import Dictionary  # type: ignore
            from gensim.models import LdaModel  # type: ignore

            tokenized = [document.split() for document in documents]
            dictionary = Dictionary(tokenized)
            dictionary.filter_extremes(no_below=1, no_above=0.95, keep_n=max_features)
            corpus = [dictionary.doc2bow(tokens) for tokens in tokenized]
            if not dictionary:
                return _single_topic_result(documents, sentiment_labels, emotion_labels, method, ["Gensim found no usable vocabulary."])
            model = LdaModel(corpus=corpus, id2word=dictionary, num_topics=k, random_state=random_state, passes=8)
            assignments = []
            row_probabilities = []
            for bow in corpus:
                distribution = model.get_document_topics(bow, minimum_probability=0.0)
                topic_id, probability = max(distribution, key=lambda item: item[1])
                assignments.append(int(topic_id))
                row_probabilities.append(float(probability))
            labels = np.asarray(assignments, dtype=int)
            row_probabilities = np.asarray(row_probabilities, dtype=float)
            topic_info = []
            for topic_id in range(k):
                members = np.where(labels == topic_id)[0]
                if len(members) == 0:
                    continue
                words = [str(word) for word, _ in model.show_topic(topic_id, topn=12)]
                topic_info.append({
                    "id": topic_id,
                    "label": _theme_name(words),
                    "keywords": words,
                    "size": int(len(members)),
                    "share": round(float(len(members) / n_docs * 100), 1),
                    "mean_probability": round(float(np.mean(row_probabilities[members])), 3),
                    "representative_indices": [int(idx) for idx in members[:5]],
                    "sentiment": _topic_sentiment_distribution(members, sentiment_labels),
                    "emotion": _topic_emotion_distribution(members, emotion_labels),
                })
            return TopicResult(labels, row_probabilities, topic_info, method, len(topic_info), len(dictionary), warnings)
        except ImportError as exc:
            package = "BERTopic" if method == "bertopic" else "Gensim"
            raise RuntimeError(
                f"{package} is not installed. Install requirements.txt or use method='lda' or method='nmf'."
            ) from exc
        except Exception as exc:
            warnings.append(f"{method} topic model failed ({exc}); using one broad topic.")
            return _single_topic_result(documents, sentiment_labels, emotion_labels, method, warnings)

    try:
        if method == "nmf":
            vectorizer = TfidfVectorizer(
                stop_words="english",
                ngram_range=(1, 2),
                min_df=1,
                max_df=0.95,
                max_features=max_features,
                sublinear_tf=True,
            )
            matrix = vectorizer.fit_transform(documents)
            model = NMF(
                n_components=min(k, max(2, matrix.shape[1] - 1)),
                init="nndsvda",
                random_state=random_state,
                max_iter=400,
            )
            doc_topic = model.fit_transform(matrix)
            components = model.components_
        else:
            vectorizer = CountVectorizer(
                stop_words="english",
                ngram_range=(1, 2),
                min_df=1,
                max_df=0.95,
                max_features=max_features,
            )
            matrix = vectorizer.fit_transform(documents)
            if matrix.shape[1] < 3:
                warnings.append("Very small vocabulary: falling back to a single broad topic.")
                return _single_topic_result(documents, sentiment_labels, emotion_labels, method, warnings)
            model = LatentDirichletAllocation(
                n_components=min(k, matrix.shape[1] - 1),
                max_iter=25,
                learning_method="batch",
                random_state=random_state,
                learning_offset=50.0,
            )
            doc_topic = model.fit_transform(matrix)
            components = model.components_
    except Exception as exc:
        warnings.append(f"Topic model failed ({exc}); using one broad topic.")
        return _single_topic_result(documents, sentiment_labels, emotion_labels, method, warnings)

    if doc_topic.size == 0:
        return _single_topic_result(documents, sentiment_labels, emotion_labels, method, warnings)

    k_actual = doc_topic.shape[1]
    feature_names = np.asarray(vectorizer.get_feature_names_out())
    labels = np.argmax(doc_topic, axis=1)
    probabilities = np.max(doc_topic, axis=1)
    if float(np.mean(probabilities)) < 0.32:
        warnings.append(
            "Topic assignments are not sharply separated. Treat topic labels as exploratory clusters, not definitive categories."
        )

    topic_info: list[dict] = []
    for topic_id in range(k_actual):
        top_indices = np.argsort(components[topic_id])[::-1][:12]
        keywords = [str(feature_names[idx]) for idx in top_indices]
        member_indices = np.where(labels == topic_id)[0]
        if len(member_indices) == 0:
            continue
        representative = member_indices[np.argsort(-doc_topic[member_indices, topic_id])][:5]
        topic_info.append(
            {
                "id": int(topic_id),
                "label": _theme_name(keywords),
                "keywords": keywords[:10],
                "size": int(len(member_indices)),
                "share": round(float(len(member_indices) / n_docs * 100), 1),
                "mean_probability": round(float(np.mean(doc_topic[member_indices, topic_id])), 3),
                "representative_indices": [int(idx) for idx in representative],
                "sentiment": _topic_sentiment_distribution(member_indices, sentiment_labels),
                "emotion": _topic_emotion_distribution(member_indices, emotion_labels),
            }
        )

    topic_info.sort(key=lambda item: item["size"], reverse=True)
    return TopicResult(
        labels=np.asarray(labels, dtype=int),
        probabilities=np.asarray(probabilities, dtype=float),
        topic_info=topic_info,
        method=method,
        n_topics=len(topic_info),
        vocabulary_size=int(matrix.shape[1]),
        warnings=warnings,
    )


def _single_topic_result(
    documents: Sequence[str],
    sentiment_labels: Sequence[str] | None,
    emotion_labels: Sequence[str] | None,
    method: str,
    warnings: list[str],
) -> TopicResult:
    n_docs = len(documents)
    indices = np.arange(n_docs)
    info = [
        {
            "id": 0,
            "label": "All feedback",
            "keywords": [],
            "size": n_docs,
            "share": 100.0,
            "mean_probability": 1.0,
            "representative_indices": [int(idx) for idx in indices[:5]],
            "sentiment": _topic_sentiment_distribution(indices, sentiment_labels),
            "emotion": _topic_emotion_distribution(indices, emotion_labels),
        }
    ]
    return TopicResult(
        labels=np.zeros(n_docs, dtype=int),
        probabilities=np.ones(n_docs),
        topic_info=info,
        method=method,
        n_topics=1,
        vocabulary_size=len(set(" ".join(documents).split())),
        warnings=list(warnings),
    )


def add_topic_columns(df: pd.DataFrame, result: TopicResult) -> pd.DataFrame:
    frame = df.copy()
    label_map = {item["id"]: item["label"] for item in result.topic_info}
    frame["topic_id"] = result.labels
    frame["topic_probability"] = np.round(result.probabilities, 4)
    frame["topic_label"] = [label_map.get(int(topic_id), "Unassigned") for topic_id in result.labels]
    return frame


def summarize_topics(result: TopicResult) -> dict:
    largest = max(result.topic_info, key=lambda item: item["size"]) if result.topic_info else None
    return {
        "n_topics": result.n_topics,
        "method": result.method.upper(),
        "vocabulary_size": result.vocabulary_size,
        "largest_topic": largest["label"] if largest else None,
        "largest_share": largest["share"] if largest else 0.0,
        "warnings": result.warnings,
    }
