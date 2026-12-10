"""Lightweight claim/reason extraction."""

from __future__ import annotations

import re
import importlib.util
from collections import Counter
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .clause_mapping import infer_stance
from .lexicon import ALTERNATIVE_MARKERS, CLAIM_CUES, CONCERN_MARKERS, REASON_MARKERS
from .preprocess import clean_text, normalize_text, split_sentences, truncate

try:  # Networkx core dependency
    import networkx as nx

    NETWORKX_AVAILABLE = True
except Exception:  # pragma: no cover - networkx is a declared dependency
    NETWORKX_AVAILABLE = False

STANCE_ORDER = ("Support", "Oppose", "Concern", "Negative", "Positive", "Neutral")
_STANCE_ORDER = STANCE_ORDER
_SPACY_NLP = None
_SPACY_ATTEMPTED = False


def _spacy_annotations(text: str) -> tuple[list[dict], list[dict], str | None]:
    """Optional NER dependency."""
    global _SPACY_NLP, _SPACY_ATTEMPTED
    if not _SPACY_ATTEMPTED:
        _SPACY_ATTEMPTED = True
        if importlib.util.find_spec("spacy") is not None:
            try:
                import spacy  # type: ignore

                _SPACY_NLP = spacy.load("en_core_web_sm")
            except Exception:
                _SPACY_NLP = None
    if _SPACY_NLP is None:
        return [], [], "spaCy model en_core_web_sm is unavailable; NER/dependency enrichment was skipped."
    doc = _SPACY_NLP(text)
    entities = [
        {"text": entity.text, "label": entity.label_, "start": int(entity.start_char), "end": int(entity.end_char)}
        for entity in doc.ents
    ]
    relations = [
        {"head": token.head.text, "dependent": token.text, "relation": token.dep_}
        for token in doc
        if token.head is not token and token.dep_ not in {"punct", "det"}
    ]
    return entities, relations, None


@dataclass
class ArgumentResult:
    claims: list[dict]
    claim_clusters: list[dict]
    graph: dict
    summary: dict
    warnings: list[str] = field(default_factory=list)


def _pick_claim(sentences: list[str], stance: str) -> str:
    if not sentences:
        return ""
    cue_sentences = [sentence for sentence in sentences if any(cue in sentence.lower() for cue in CLAIM_CUES)]
    if cue_sentences:
        return cue_sentences[0]
    concern_sentences = [sentence for sentence in sentences if any(word in sentence.lower() for word in CONCERN_MARKERS)]
    if concern_sentences:
        return concern_sentences[0]
    if stance in {"Oppose", "Support"}:
        return sentences[0]
    return max(sentences, key=len)


def _extract_reasons(sentences: list[str], claim: str) -> list[str]:
    reasons: list[str] = []
    for sentence in sentences:
        lowered = sentence.lower()
        if sentence == claim:
            continue
        if any(marker in lowered for marker in REASON_MARKERS):
            reasons.append(sentence)
            continue
        if any(marker in lowered for marker in ALTERNATIVE_MARKERS) and len(reasons) < 2:
            reasons.append(sentence)
    # Pull out explicit
    for match in re.finditer(r"\b(?:because|since|due to|as)\b(.{10,220})", claim, flags=re.IGNORECASE):
        fragment = match.group(0).strip(" ,;")
        if fragment and fragment.lower() not in {reason.lower() for reason in reasons}:
            reasons.append(fragment)
    cleaned: list[str] = []
    seen: set[str] = set()
    for reason in reasons:
        reason = truncate(reason, 240)
        key = normalize_text(reason)
        if key and key not in seen:
            seen.add(key)
            cleaned.append(reason)
    return cleaned[:3]


def _greedy_claim_clusters(claim_texts: Sequence[str], threshold: float = 0.62) -> np.ndarray:
    n = len(claim_texts)
    if n == 0:
        return np.array([], dtype=int)
    if n == 1:
        return np.array([0], dtype=int)
    try:
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            max_df=0.95,
            sublinear_tf=True,
            stop_words="english",
        )
        matrix = vectorizer.fit_transform(claim_texts)
        similarity = np.asarray(cosine_similarity(matrix), dtype=float)
    except ValueError:
        return np.arange(n, dtype=int)

    assigned = np.full(n, -1, dtype=int)
    cluster_id = 0
    for idx in range(n):
        if assigned[idx] != -1:
            continue
        assigned[idx] = cluster_id
        neighbours = np.where(similarity[idx] >= threshold)[0]
        for neighbour in neighbours:
            if assigned[int(neighbour)] == -1:
                assigned[int(neighbour)] = cluster_id
        cluster_id += 1
    return assigned


def extract_arguments(
    texts: Sequence[str],
    sentiment_labels: Sequence[str],
    clause_ids: Sequence[str] | None = None,
    comment_ids: Sequence | None = None,
    max_comments: int = 1_500,
    claim_similarity: float = 0.62,
    max_claims_in_graph: int = 24,
) -> ArgumentResult:
    if len(texts) != len(sentiment_labels):
        raise ValueError("texts and sentiment_labels must have the same length.")

    warnings: list[str] = [
        "Claim and reason extraction is rule-based and exploratory; it is not a validated argument-mining model.",
        "A sentiment lean is not the same as a policy stance. Review the source sentence before drawing conclusions.",
    ]
    spaCy_warning_added = False
    rows: list[dict] = []
    claim_texts: list[str] = []
    total = min(len(texts), max_comments)
    for idx in range(total):
        text = clean_text(texts[idx])
        sentences = split_sentences(text)
        if not sentences:
            continue
        sentiment = str(sentiment_labels[idx])
        stance = infer_stance(text, sentiment)
        claim = _pick_claim(sentences, stance)
        if not claim:
            continue
        reasons = _extract_reasons(sentences, claim)
        entities, dependency_relations, annotation_warning = _spacy_annotations(text)
        if annotation_warning and not spaCy_warning_added:
            warnings.append(annotation_warning)
            spaCy_warning_added = True
        clause_id = ""
        if clause_ids is not None and idx < len(clause_ids):
            clause_id = str(clause_ids[idx] or "")
        comment_id = comment_ids[idx] if comment_ids is not None and idx < len(comment_ids) else idx
        rows.append(
            {
                "comment_index": idx,
                "comment_id": comment_id,
                "claim": truncate(claim, 260),
                "reasons": reasons,
                "stance": stance,
                "sentiment": sentiment,
                "clause_id": clause_id,
                "sentence_count": len(sentences),
                "original_text": text,
                "entities": entities,
                "dependency_relations": dependency_relations,
            }
        )
        claim_texts.append(truncate(claim, 300))

    if not rows:
        return ArgumentResult(
            claims=[],
            claim_clusters=[],
            graph={"nodes": [], "edges": []},
            summary={"n_claims": 0, "n_clusters": 0},
            warnings=warnings + ["No claim-like sentences could be extracted."],
        )

    cluster_assignments = _greedy_claim_clusters(claim_texts, threshold=claim_similarity)
    clusters: list[dict] = []
    for cluster_id in sorted(set(int(value) for value in cluster_assignments)):
        member_indices = [idx for idx, value in enumerate(cluster_assignments) if int(value) == cluster_id]
        members = [rows[idx] for idx in member_indices]
        stances = Counter(member["stance"] for member in members)
        sentiments = Counter(member["sentiment"] for member in members)
        reasons_counter: Counter[str] = Counter()
        for member in members:
            for reason in member["reasons"]:
                reasons_counter[reason] += 1
        clauses = Counter(member["clause_id"] for member in members if member["clause_id"])
        representative = min(
            members,
            key=lambda member: (abs(len(member["claim"].split()) - 14), len(member["claim"])),
        )
        clusters.append(
            {
                "cluster_id": int(cluster_id),
                "claim": representative["claim"],
                "size": len(members),
                "stances": dict(stances),
                "sentiments": dict(sentiments),
                "dominant_stance": stances.most_common(1)[0][0],
                "dominant_sentiment": sentiments.most_common(1)[0][0],
                "reasons": [reason for reason, _ in reasons_counter.most_common(4)],
                "clauses": [{"clause_id": clause, "count": count} for clause, count in clauses.most_common(3)],
                "example_indices": [int(member["comment_index"]) for member in members[:4]],
                "member_indices": [int(member["comment_index"]) for member in members],
            }
        )
        for idx in member_indices:
            rows[idx]["claim_cluster"] = int(cluster_id)

    clusters.sort(key=lambda item: item["size"], reverse=True)
    graph = _build_graph(clusters, max_claims=max_claims_in_graph)
    stance_counts = Counter(row["stance"] for row in rows)
    summary = {
        "n_claims": len(rows),
        "n_clusters": len(clusters),
        "n_with_reasons": sum(1 for row in rows if row["reasons"]),
        "support": int(stance_counts.get("Support", 0) + stance_counts.get("Positive", 0)),
        "oppose": int(stance_counts.get("Oppose", 0) + stance_counts.get("Negative", 0)),
        "concern": int(stance_counts.get("Concern", 0)),
        "neutral": int(stance_counts.get("Neutral", 0)),
        "clause_coverage": sum(1 for row in rows if row["clause_id"]),
        "warnings": warnings,
    }
    return ArgumentResult(
        claims=rows,
        claim_clusters=clusters,
        graph=graph,
        summary=summary,
        warnings=warnings,
    )


def _build_graph(clusters: list[dict], max_claims: int = 24) -> dict:
    top_clusters = clusters[:max_claims]
    nodes: dict[str, dict] = {}
    edges: list[dict] = []

    def add_node(node_id: str, label: str, node_type: str, **extra) -> None:
        if node_id not in nodes:
            nodes[node_id] = {"id": node_id, "label": label, "type": node_type, **extra}

    def add_edge(source: str, target: str, relation: str, weight: float = 1.0) -> None:
        key = (source, target, relation)
        if any(edge["source"] == key[0] and edge["target"] == key[1] and edge["relation"] == key[2] for edge in edges):
            return
        edges.append({"source": source, "target": target, "relation": relation, "weight": round(float(weight), 3)})

    for cluster in top_clusters:
        claim_id = f"claim:{cluster['cluster_id']}"
        add_node(
            claim_id,
            truncate(cluster["claim"], 86),
            "claim",
            size=cluster["size"],
            stance=cluster["dominant_stance"],
            sentiment=cluster["dominant_sentiment"],
            example_indices=cluster["example_indices"],
            full_claim=cluster["claim"],
        )
        stance_id = f"stance:{cluster['dominant_stance']}"
        add_node(stance_id, cluster["dominant_stance"], "stance", stance=cluster["dominant_stance"])
        add_edge(claim_id, stance_id, "leans", cluster["size"])

        for reason_idx, reason in enumerate(cluster["reasons"][:2]):
            reason_id = f"reason:{cluster['cluster_id']}:{reason_idx}"
            add_node(reason_id, truncate(reason, 76), "reason", full_text=reason)
            add_edge(claim_id, reason_id, "supported by", 1.0)

        for clause in cluster["clauses"][:2]:
            clause_id = f"clause:{clause['clause_id']}"
            add_node(clause_id, f"Clause {clause['clause_id']}", "clause", clause=clause["clause_id"])
            add_edge(claim_id, clause_id, "concerns", clause["count"])

    return {"nodes": list(nodes.values()), "edges": edges}


def build_networkx_graph(clusters: Sequence[dict]):
    """Build NetworkX DiGraph."""
    if not NETWORKX_AVAILABLE:
        return None

    graph = nx.DiGraph()
    for cluster in clusters:
        claim_id = f"claim:{cluster['cluster_id']}"
        claim_text = str(cluster.get("claim", ""))
        graph.add_node(
            claim_id,
            label=claim_text,
            type="claim",
            size=int(cluster.get("size", 1)),
            stance=str(cluster.get("dominant_stance", "")),
            sentiment=str(cluster.get("dominant_sentiment", "")),
        )

        stance = str(cluster.get("dominant_stance", ""))
        stance_id = f"stance:{stance}"
        graph.add_node(stance_id, label=stance, type="stance", stance=stance)
        graph.add_edge(claim_id, stance_id, relation="leans")

        for reason_idx, reason in enumerate(cluster.get("reasons", [])[:2]):
            reason_id = f"reason:{cluster['cluster_id']}:{reason_idx}"
            graph.add_node(reason_id, label=str(reason), type="reason")
            graph.add_edge(claim_id, reason_id, relation="supported_by")

        for clause in cluster.get("clauses", [])[:2]:
            clause_id = str(clause.get("clause_id", ""))
            clause_node_id = f"clause:{clause_id}"
            graph.add_node(
                clause_node_id, label=f"Clause {clause_id}", type="clause", clause=clause_id
            )
            graph.add_edge(claim_id, clause_node_id, relation="concerns")

    return graph


__all__ = [
    "ArgumentResult",
    "NETWORKX_AVAILABLE",
    "STANCE_ORDER",
    "_STANCE_ORDER",
    "build_networkx_graph",
    "extract_arguments",
]
