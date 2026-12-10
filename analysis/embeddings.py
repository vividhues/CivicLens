"""Sentence-transformer semantic embeddings."""

from __future__ import annotations

from typing import Sequence

import numpy as np

_MODEL = None
_MODEL_NAME: str | None = None


class EmbeddingUnavailable(RuntimeError):
    """Raised sentence-transformers installed."""


def is_available() -> bool:
    """True sentence-transformers imported."""
    try:
        import sentence_transformers  # noqa: F401
        return True
    except Exception:
        return False


def _load_model(model_name: str = "all-MiniLM-L6-v2"):
    """Load process-cache sentence-transformers."""
    global _MODEL, _MODEL_NAME
    if not is_available():
        raise EmbeddingUnavailable(
            "sentence-transformers is not installed. Install requirements.txt "
            "or choose the TF-IDF/BM25 method."
        )
    from sentence_transformers import SentenceTransformer  # type: ignore

    if _MODEL is None or _MODEL_NAME != model_name:
        _MODEL = SentenceTransformer(model_name)
        _MODEL_NAME = model_name
    return _MODEL


def encode(
    texts: Sequence[str],
    model_name: str = "all-MiniLM-L6-v2",
    batch_size: int = 32,
    normalize_embeddings: bool = True,
) -> np.ndarray:
    """Encode texts semantic."""
    documents = [str(text or "") for text in texts]
    model = _load_model(model_name)
    embeddings = model.encode(
        documents,
        batch_size=batch_size,
        normalize_embeddings=normalize_embeddings,
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return np.asarray(embeddings, dtype=float)


