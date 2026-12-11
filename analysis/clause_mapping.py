"""Policy clause extraction"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .bm25 import BM25Retriever
from .lexicon import CONCERN_MARKERS, OPPOSE_MARKERS, SUPPORT_MARKERS
from .preprocess import clean_text, split_sentences, tokenize
from .sentiment import SENTIMENT_LABELS

_HEADING_RE = re.compile(
    r"^\s*((?:(?:clause|section|article|part|annexure|schedule)\s*)?\d+(?:\.\d+)*)\s*[\).:\-–—]?\s*(.*)$",
    re.IGNORECASE,
)
_CLAUSE_DISPLAY_RE = re.compile(r"^\s*((?:clause|section|article)\s+\d+(?:\.\d+)*)\b", re.IGNORECASE)


@dataclass
class ClauseMappingResult:
    clause_texts: list[dict]
    assignments: list[str]
    similarities: np.ndarray
    clause_summaries: list[dict]
    mode: str
    method: str
    summary: dict
    warnings: list[str] = field(default_factory=list)

    @property
    def clause_assignments(self) -> list[list[str]]:
        """Assignments list single"""
        return [[assignment] for assignment in self.assignments]

    @property
    def clause_similarities(self) -> list[list[float]]:
        """Similarities list single"""
        sims = self.similarities
        if sims.ndim == 1:
            sims = sims.reshape(-1, 1)
        return sims.tolist()


def _short_title(text: str, max_words: int = 9) -> str:
    words = clean_text(text).split()
    if not words:
        return "Untitled clause"
    title = " ".join(words[:max_words])
    if len(words) > max_words:
        title += "…"
    return title


_CLAUSE_PREFIX_RE = re.compile(r"^\s*(?:clause|section|article|part|annexure|schedule)\s+", re.IGNORECASE)


def normalize_clause_id(value: object) -> str:
    """Reduce Clause 3"""
    text = _CLAUSE_PREFIX_RE.sub("", clean_text(value))
    return text.strip(" .;:-–—")


def evaluate_clause_mapping(
    assignments: Sequence[str],
    reference_values: Sequence,
    clause_ids: Sequence[str],
) -> dict | None:
    """Measure matcher against"""
    clause_set = {normalize_clause_id(clause_id) for clause_id in clause_ids}
    pairs = [
        (str(assignment), normalize_clause_id(reference))
        for assignment, reference in zip(assignments, reference_values)
        if normalize_clause_id(reference) in clause_set
    ]
    if len(pairs) < 8 or len({reference for _, reference in pairs}) < 2:
        return None
    correct = sum(assignment == reference for assignment, reference in pairs)
    return {
        "n": len(pairs),
        "accuracy": round(correct / len(pairs), 3),
        "pct": round(correct / len(pairs) * 100, 1),
    }


def extract_clauses(policy_text: str, max_clauses: int = 80) -> list[dict]:
    """Parse numbered headings"""
    text = str(policy_text or "").replace("\r\n", "\n").replace("\r", "\n")
    if not text.strip():
        return []

    lines = [line.strip() for line in text.splitlines()]
    clauses: list[dict] = []
    current_id: str | None = None
    current_lines: list[str] = []

    def flush() -> None:
        nonlocal current_id, current_lines
        if current_id is not None and current_lines:
            body = " ".join(part for part in current_lines if part).strip()
            if body:
                clauses.append({"clause_id": current_id, "text": body})
        current_id, current_lines = None, []

    for line in lines:
        if not line:
            continue
        match = _HEADING_RE.match(line)
        # Avoid treating year
        if match and (len(match.group(2)) > 0 or "." in match.group(1)):
            flush()
            current_id = match.group(1).strip()
            current_lines = [match.group(2).strip()] if match.group(2).strip() else []
        else:
            if current_id is not None:
                current_lines.append(line)
            else:
                # Preamble before first
                current_id = "Preamble"
                current_lines = [line]

    flush()

    if not clauses:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        if len(paragraphs) < 2:
            paragraphs = split_sentences(text)
        clauses = [
            {"clause_id": f"C{idx + 1}", "text": paragraph}
            for idx, paragraph in enumerate(paragraphs)
            if len(paragraph) > 25
        ]

    expanded: list[dict] = []
    for clause in clauses:
        body = clause["text"]
        clause_id = clause["clause_id"]
        if len(body) <= 700:
            expanded.append({"clause_id": clause_id, "text": body})
            continue
        sentences = split_sentences(body)
        chunk: list[str] = []
        chunk_length = 0
        part = 0
        for sentence in sentences:
            if chunk and chunk_length + len(sentence) > 550:
                part += 1
                expanded.append({"clause_id": f"{clause_id}.{part}", "text": " ".join(chunk)})
                chunk, chunk_length = [], 0
            chunk.append(sentence)
            chunk_length += len(sentence)
        if chunk:
            part += 1
            suffix = f".{part}" if part > 1 else ""
            expanded.append({"clause_id": f"{clause_id}{suffix}", "text": " ".join(chunk)})

    # Deduplicate cap
    seen: set[str] = set()
    unique: list[dict] = []
    for clause in expanded:
        key = re.sub(r"\W+", " ", clause["text"].lower()).strip()
        if not key or key in seen:
            continue
        seen.add(key)
        clauses_entry = {
            "clause_id": str(clause["clause_id"]),
            "text": clause["text"],
            "title": _short_title(clause["text"]),
        }
        unique.append(clauses_entry)
        if len(unique) >= max_clauses:
            break
    return unique


_NEGATION_WORDS = frozenset(
    """
    not no never cannot without hardly barely none neither nor dont doesnt didnt
    isnt arent wasnt werent wont wouldnt shouldnt couldnt mustnt hasnt havent hadnt
    don't doesn't didn't isn't aren't wasn't weren't won't wouldn't shouldn't
    couldn't mustn't hasn't haven't hadn't can't
    """.split()
)


def _marker_signals(
    tokens: Sequence[str],
    lowered: str,
    markers: frozenset[str],
    phrases: Sequence[str] = (),
) -> tuple[bool, bool]:
    """Return affirmed negated"""
    affirmed = negated = False
    for index, token in enumerate(tokens):
        if token not in markers:
            continue
        window = tokens[max(0, index - 3) : index]
        if any(word in _NEGATION_WORDS for word in window):
            negated = True
        else:
            affirmed = True
    for phrase in phrases:
        start = lowered.find(phrase)
        if start < 0:
            continue
        prefix = tokenize(lowered[max(0, start - 24) : start], remove_stopwords=False)
        if any(word in _NEGATION_WORDS for word in prefix):
            negated = True
        else:
            affirmed = True
    return affirmed, negated


def infer_stance(text: str, sentiment_label: str) -> str:
    lowered = clean_text(text).lower()
    tokens = tokenize(lowered, remove_stopwords=False)
    support_hit, support_negated = _marker_signals(
        tokens, lowered, SUPPORT_MARKERS, ("in favour", "in favor", "positive step")
    )
    oppose_hit, oppose_negated = _marker_signals(
        tokens, lowered, OPPOSE_MARKERS, ("not acceptable", "strongly disagree")
    )
    concern_hit, _ = _marker_signals(
        tokens, lowered, CONCERN_MARKERS, ("needs review", "needs to be reviewed")
    )
    support = support_hit or oppose_negated
    oppose = oppose_hit or support_negated
    if support and not oppose:
        return "Support"
    if oppose:
        return "Oppose"
    if concern_hit:
        return "Concern"
    if sentiment_label == "negative":
        return "Negative"
    if sentiment_label == "positive":
        return "Positive"
    return "Neutral"


def _clause_keywords(indices: Sequence[int], texts: Sequence[str], n_terms: int = 8) -> list[str]:
    if not indices:
        return []
    documents = [str(texts[int(idx)]) for idx in indices]
    try:
        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1,
            max_df=0.95,
            sublinear_tf=True,
        )
        matrix = vectorizer.fit_transform(documents)
        scores = np.asarray(matrix.mean(axis=0)).ravel()
        names = np.asarray(vectorizer.get_feature_names_out())
        order = np.argsort(scores)[::-1][:n_terms]
        return [str(names[idx]) for idx in order]
    except Exception:
        return []


def _aggregate_clauses(
    clause_texts: list[dict],
    assignments: list[str],
    similarities: np.ndarray,
    texts: Sequence[str],
    sentiment_labels: Sequence[str] | None,
    constructiveness_scores: Sequence[float] | None,
    n_total: int,
) -> tuple[list[dict], list[str]]:
    frames = pd.DataFrame(
        {
            "assignment": assignments,
            "similarity": similarities,
            "text": list(texts),
        }
    )
    if sentiment_labels is not None:
        frames["sentiment"] = list(sentiment_labels)
    else:
        frames["sentiment"] = "neutral"
    if constructiveness_scores is not None:
        frames["constructiveness"] = list(constructiveness_scores)
    else:
        frames["constructiveness"] = 0.0

    stances: list[str] = [
        infer_stance(text, str(sentiment))
        for text, sentiment in zip(frames["text"], frames["sentiment"])
    ]
    frames["stance"] = stances

    summaries: list[dict] = []
    for clause in clause_texts:
        clause_id = str(clause["clause_id"])
        subset = frames[frames["assignment"] == clause_id]
        if subset.empty:
            continue
        indices = subset.index.to_list()
        sentiment_counts = subset["sentiment"].value_counts()
        sentiment_pct = {
            label: round(float(sentiment_counts.get(label, 0) / len(subset) * 100), 1)
            for label in SENTIMENT_LABELS
        }
        stance_counts = subset["stance"].value_counts()
        stance_pct = {str(label): round(float(count / len(subset) * 100), 1) for label, count in stance_counts.items()}
        # Representative comments similar
        by_similarity = subset.sort_values("similarity", ascending=False).head(3)
        by_constructive = subset.sort_values("constructiveness", ascending=False).head(2)
        negative = subset[subset["sentiment"] == "negative"].sort_values("similarity", ascending=False).head(2)
        rep_indices: list[int] = []
        for idx in list(by_similarity.index) + list(by_constructive.index) + list(negative.index):
            if int(idx) not in rep_indices:
                rep_indices.append(int(idx))
        summaries.append(
            {
                "clause_id": clause_id,
                "title": clause.get("title") or _short_title(clause["text"]),
                "text": clause["text"],
                "comments": int(len(subset)),
                "share_pct": round(len(subset) / max(1, n_total) * 100, 1),
                "mean_similarity": round(float(subset["similarity"].mean()), 3),
                "sentiment": sentiment_pct,
                "stances": stance_pct,
                "opposition_pct": round(
                    float(subset["stance"].isin(["Oppose", "Negative", "Concern"]).mean() * 100), 1
                ),
                "constructive_pct": round(float((subset["constructiveness"] >= 0.42).mean() * 100), 1),
                "keywords": _clause_keywords(indices, texts),
                "representative_indices": rep_indices[:5],
            }
        )
    summaries.sort(key=lambda item: (item["comments"], item["opposition_pct"]), reverse=True)
    return summaries, stances


def _tfidf_similarity(texts: Sequence[str], clause_documents: Sequence[str]) -> np.ndarray:
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=1,
        max_df=1.0,
        sublinear_tf=True,
        strip_accents="unicode",
        stop_words="english",
    )
    try:
        clause_matrix = vectorizer.fit_transform(clause_documents)
        comment_matrix = vectorizer.transform([str(text or "") for text in texts])
        return cosine_similarity(comment_matrix, clause_matrix)
    except ValueError:
        return np.zeros((len(texts), len(clause_documents)))


def _embedding_similarity(
    texts: Sequence[str], clause_documents: Sequence[str], warnings: list[str]
) -> np.ndarray | None:
    """Sentence embedding cosine"""
    from .embeddings import encode, is_available

    if not is_available():
        warnings.append("Semantic embeddings are not installed; used TF-IDF instead.")
        return None
    try:
        comment_vectors = encode([str(text or "") for text in texts])
        clause_vectors = encode(clause_documents)
    except Exception as exc:
        warnings.append(f"Semantic embeddings could not be loaded ({exc}); used TF-IDF instead.")
        return None
    return cosine_similarity(comment_vectors, clause_vectors)


def map_comments_to_clauses(
    texts: Sequence[str],
    clause_texts: list[dict],
    sentiment_labels: Sequence[str] | None = None,
    constructiveness_scores: Sequence[float] | None = None,
    method: str = "tfidf",
    min_similarity: float = 0.18,
) -> ClauseMappingResult:
    method = str(method or "tfidf").lower()
    if method not in {"tfidf", "bm25", "semantic"}:
        method = "tfidf"
    n_total = len(texts)
    if not clause_texts or n_total == 0:
        return ClauseMappingResult(
            clause_texts=clause_texts,
            assignments=[""] * n_total,
            similarities=np.zeros(n_total),
            clause_summaries=[],
            mode="policy",
            method=method,
            summary={"n_clauses": len(clause_texts), "n_mapped": 0, "pct_mapped": 0.0},
            warnings=["No policy clauses were available for matching."],
        )

    # Numbered section headings
    # Clauses used absorb
    candidates = clause_texts
    numbered_clauses = [clause for clause in clause_texts if "." in str(clause["clause_id"])]
    if numbered_clauses and len(numbered_clauses) < len(clause_texts):
        candidates = numbered_clauses
    clause_documents = [clause["text"] for clause in candidates]
    warnings: list[str] = []
    if len(candidates) < len(clause_texts):
        warnings.append(f"{len(clause_texts) - len(candidates)} section headings were excluded from comment matching.")
    assignments: list[str] = []
    similarities = np.zeros(n_total, dtype=float)

    score_matrix: np.ndarray | None = None
    if method == "bm25":
        retriever = BM25Retriever(k1=1.5, b=0.75, remove_stopwords=True)
        retriever.fit(clause_documents)
        for idx, text in enumerate(texts):
            scores = retriever.get_scores(str(text or ""))
            if scores.size == 0 or float(scores.max()) <= 0:
                assignments.append("")
                continue
            best_idx = int(np.argmax(scores))
            query_length = max(1, len(tokenize(str(text or ""), remove_stopwords=True)))
            normalised = float(scores[best_idx] / query_length)
            similarities[idx] = normalised
            if normalised >= min_similarity:
                assignments.append(str(candidates[best_idx]["clause_id"]))
            else:
                assignments.append("")
    else:
        score_matrix = _tfidf_similarity(texts, clause_documents)
        if method == "semantic":
            embedding_scores = _embedding_similarity(texts, clause_documents, warnings)
            if embedding_scores is not None and embedding_scores.shape == score_matrix.shape:
                # Embeddings catch paraphrases
                score_matrix = 0.7 * embedding_scores + 0.3 * score_matrix
            else:
                method = "tfidf"
        for idx in range(n_total):
            if score_matrix.shape[1] == 0:
                assignments.append("")
                continue
            best_idx = int(np.argmax(score_matrix[idx]))
            best_score = float(score_matrix[idx, best_idx])
            similarities[idx] = best_score
            if best_score >= min_similarity:
                assignments.append(str(candidates[best_idx]["clause_id"]))
            else:
                assignments.append("")

    summaries, stances = _aggregate_clauses(
        clause_texts,
        assignments,
        similarities,
        texts,
        sentiment_labels,
        constructiveness_scores,
        n_total,
    )
    mapped = int(sum(1 for assignment in assignments if assignment))
    if mapped == 0:
        warnings.append("No comments passed the similarity threshold; lower the threshold or supply a clearer policy document.")
    if method == "bm25":
        warnings.append("BM25 scores were length-normalised for thresholding; use them as a relative matching signal.")
    elif method == "semantic":
        warnings.append("Semantic scores blend sentence embeddings (70%) with TF-IDF (30%).")
    warnings.append("Clause matches are semantic suggestions. A comment may relate to more than one clause.")
    summary = {
        "n_clauses": len(clause_texts),
        "n_clauses_matched": len(summaries),
        "n_mapped": mapped,
        "pct_mapped": round(mapped / max(1, n_total) * 100, 1),
        "mean_similarity": round(float(np.mean([item["mean_similarity"] for item in summaries])), 3) if summaries else 0.0,
        "top_clause": summaries[0]["clause_id"] if summaries else None,
        "top_clause_title": summaries[0]["title"] if summaries else None,
        "most_opposed_clause": max(summaries, key=lambda item: item["opposition_pct"])["clause_id"] if summaries else None,
        "method": method.upper(),
        "warnings": warnings,
    }
    return ClauseMappingResult(
        clause_texts=clause_texts,
        assignments=assignments,
        similarities=similarities,
        clause_summaries=summaries,
        mode="policy",
        method=method,
        summary=summary,
        warnings=warnings,
    )


def map_from_clause_column(
    texts: Sequence[str],
    clause_values: Sequence,
    sentiment_labels: Sequence[str] | None = None,
    constructiveness_scores: Sequence[float] | None = None,
    clause_texts: list[dict] | None = None,
) -> ClauseMappingResult:
    """Use dataset s"""
    values = [clean_text(value) for value in clause_values]
    unique_values = sorted({value for value in values if value})
    catalog = {str(clause["clause_id"]): clause for clause in (clause_texts or [])}
    clause_rows = []
    for value in unique_values:
        source = catalog.get(value)
        clause_rows.append(
            {
                "clause_id": value,
                "text": source["text"] if source else value,
                "title": source.get("title") or _short_title(value, max_words=12),
            }
        )
    mapping = {value: value for value in unique_values}
    assignments = [mapping.get(value, "") for value in values]
    similarities = np.asarray([1.0 if assignment else 0.0 for assignment in assignments], dtype=float)
    summaries, _ = _aggregate_clauses(
        clause_rows,
        assignments,
        similarities,
        texts,
        sentiment_labels,
        constructiveness_scores,
        len(texts),
    )
    mapped = int(sum(1 for assignment in assignments if assignment))
    warnings = [
        "Clause values came from the dataset, so no semantic matching was performed.",
        "Blank clause values remain unmapped.",
    ]
    summary = {
        "n_clauses": len(clause_rows),
        "n_clauses_matched": len(summaries),
        "n_mapped": mapped,
        "pct_mapped": round(mapped / max(1, len(texts)) * 100, 1),
        "mean_similarity": 1.0 if mapped else 0.0,
        "top_clause": summaries[0]["clause_id"] if summaries else None,
        "top_clause_title": summaries[0]["title"] if summaries else None,
        "most_opposed_clause": max(summaries, key=lambda item: item["opposition_pct"])["clause_id"] if summaries else None,
        "method": "dataset column",
        "warnings": warnings,
    }
    return ClauseMappingResult(
        clause_texts=clause_rows,
        assignments=assignments,
        similarities=similarities,
        clause_summaries=summaries,
        mode="column",
        method="dataset column",
        summary=summary,
        warnings=warnings,
    )


def add_clause_columns(
    df: pd.DataFrame,
    result: ClauseMappingResult,
    text_col: str | None = None,
) -> pd.DataFrame:
    frame = df.copy()
    frame["matched_clause_id"] = result.assignments
    frame["matched_clause_similarity"] = np.round(result.similarities, 4)
    if text_col and text_col in frame.columns:
        texts = frame[text_col].astype(str)
    else:
        texts = frame.iloc[:, 0].astype(str)
    if "sentiment_label" in frame.columns:
        sentiments = frame["sentiment_label"].astype(str)
    else:
        sentiments = pd.Series(["neutral"] * len(frame), index=frame.index)
    frame["clause_stance"] = [infer_stance(text, sentiment) for text, sentiment in zip(texts, sentiments)]
    return frame
