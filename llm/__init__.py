"""Evidence-grounded reporting layer."""

from .client import GroqClient, GroqError, ReportResult
from .evidence import build_evidence_bundle, evidence_to_text
from .local_report import build_local_report
from .ollama_client import OllamaClient, OllamaError
from .prompts import REPORT_TYPES, build_messages

PROVIDERS = {
    "groq": "Groq API (hosted)",
    "ollama": "Ollama (local models)",
}


def make_client(
    provider: str = "groq",
    *,
    api_key: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
) -> GroqClient | OllamaClient:
    """Build reporting client."""
    name = str(provider or "groq").strip().lower()
    if name == "ollama":
        return OllamaClient(base_url=base_url or None, model=model or None)
    if name != "groq":
        raise ValueError(f"Unknown reporting provider: {provider!r}")
    return GroqClient(api_key=api_key or None, model=model or None)


__all__ = [
    "GroqClient",
    "GroqError",
    "OllamaClient",
    "OllamaError",
    "ReportResult",
    "PROVIDERS",
    "make_client",
    "build_evidence_bundle",
    "evidence_to_text",
    "build_local_report",
    "REPORT_TYPES",
    "build_messages",
]
