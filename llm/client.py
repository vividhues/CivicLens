"""Groq API client."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Iterable, Iterator

from .evidence import build_evidence_bundle
from .prompts import DEFAULT_REPORT_TYPE, build_messages

_DEFAULT_BASE_URL = "https://api.groq.com"

# Candidates rough preference
# First asks Groq
_PREFERRED_MODELS = (
    "llama-3.3-70b-versatile",
    "llama-3.1-8b-instant",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "meta-llama/llama-4-maverick-17b-128e-instruct",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "qwen/qwen3-32b",
    "deepseek-r1-distill-llama-70b",
    "gemma2-9b-it",
    "llama3-70b-8192",
    "llama3-8b-8192",
)
_NON_CHAT_HINTS = (
    "whisper",
    "tts",
    "text-to-speech",
    "playai",
    "guard",
    "embed",
    "moderation",
    "vision",
    "rerank",
)


class GroqError(RuntimeError):
    """User-facing Groq error."""

    def __init__(
        self,
        message: str,
        *,
        kind: str = "error",
        retryable: bool = False,
        status_code: int | None = None,
        detail: str | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.retryable = retryable
        self.status_code = status_code
        self.detail = detail

    def user_message(self) -> str:
        messages = {
            "missing_package": "The `groq` package is not installed. Run `pip install groq`.",
            "missing_key": (
                "No Groq API key is configured. Add `GROQ_API_KEY` to your `.env` file or enter a key in Settings."
            ),
            "auth": "Groq rejected the API key. Check that the key is active and has not been revoked.",
            "rate_limit": "Groq rate limit reached. Wait a moment and retry, or use a smaller report.",
            "connection": "Could not reach Groq. Check your internet connection and try again.",
            "bad_request": "Groq rejected the request. The selected model may not support this report format.",
            "server": "Groq returned a server error. This is usually temporary; retry shortly.",
            "no_models": "The API key is valid but no chat model is available for it.",
            "empty": "Groq returned an empty response. Try again or choose another model.",
        }
        return messages.get(self.kind, str(self))


@dataclass
class ReportResult:
    text: str
    model: str
    report_type: str
    usage: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    latency_seconds: float = 0.0
    finish_reason: str | None = None


def _normalize_base_url(value: str) -> str:
    """Normalize Groq URLs."""
    normalized = value.strip().rstrip("/")
    suffix = "/openai/v1"
    if normalized.lower().endswith(suffix):
        normalized = normalized[: -len(suffix)].rstrip("/")
    return normalized


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv(override=False)
    except Exception:  # pragma: no cover - dotenv is optional at runtime
        pass


def _is_chat_model(model_id: str) -> bool:
    lowered = model_id.lower()
    return not any(hint in lowered for hint in _NON_CHAT_HINTS)


def _rank_models(model_ids: Iterable[str]) -> list[str]:
    ids = [str(model_id) for model_id in model_ids if _is_chat_model(str(model_id))]
    preferred = [model for model in _PREFERRED_MODELS if model in ids]
    remainder = sorted(model for model in ids if model not in preferred)
    return preferred + remainder


def _extract_json(text: str) -> dict:
    """Parse JSON even."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        value = json.loads(cleaned)
        return value if isinstance(value, dict) else {"report": value}
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        try:
            value = json.loads(match.group(0))
            return value if isinstance(value, dict) else {"report": value}
        except json.JSONDecodeError:
            pass
    raise GroqError(
        "Groq returned text that was not valid JSON.",
        kind="bad_request",
        detail=text[:500],
    )


class GroqClient:
    """Small wrapper around."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        *,
        timeout: float = 60.0,
    ) -> None:
        _load_dotenv()
        self.api_key = (api_key or os.getenv("GROQ_API_KEY") or "").strip()
        self.requested_model = (model or os.getenv("GROQ_MODEL") or "").strip() or None
        self.base_url = _normalize_base_url(
            base_url or os.getenv("GROQ_BASE_URL") or _DEFAULT_BASE_URL
        )
        self.timeout = timeout
        self._client = None
        self._models: list[str] | None = None
        self._chosen_model: str | None = None
        self.warnings: list[str] = []

    # Setup
    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def _sdk(self):
        try:
            import groq  # type: ignore
        except Exception as exc:  # pragma: no cover - depends on install
            raise GroqError(
                f"The Groq SDK could not be imported: {exc}",
                kind="missing_package",
                detail=str(exc),
            ) from exc
        return groq

    def _get_client(self):
        if self._client is not None:
            return self._client
        if not self.api_key:
            raise GroqError("No Groq API key configured.", kind="missing_key")
        groq = self._sdk()
        try:
            self._client = groq.Groq(
                api_key=self.api_key,
                base_url=self.base_url or None,
                timeout=self.timeout,
                max_retries=0,
            )
        except TypeError:
            self._client = groq.Groq(api_key=self.api_key)
        except Exception as exc:
            raise GroqError(
                f"Could not initialise the Groq client: {exc}",
                kind="connection",
                retryable=True,
                detail=str(exc),
            ) from exc
        return self._client

    # Models
    def list_models(self, refresh: bool = False) -> list[str]:
        if self._models is not None and not refresh:
            return self._models
        client = self._get_client()
        try:
            response = client.models.list()
        except Exception as exc:
            raise self._translate(exc) from exc
        data = getattr(response, "data", None) or []
        ids = [str(getattr(item, "id", "") or "") for item in data]
        ids = [model_id for model_id in ids if model_id]
        if not ids:
            raise GroqError("Groq returned no models for this API key.", kind="no_models")
        self._models = _rank_models(ids)
        return self._models

    def choose_model(self, refresh: bool = False) -> str:
        if self._chosen_model:
            return self._chosen_model
        models = self.list_models(refresh=refresh)
        if self.requested_model:
            if self.requested_model in models:
                self._chosen_model = self.requested_model
                return self._chosen_model
            self.warnings.append(
                f"The configured model `{self.requested_model}` is not listed for this key; "
                f"using `{models[0]}` instead."
            )
        self._chosen_model = models[0]
        return self._chosen_model

    def test_connection(self) -> dict:
        started = time.perf_counter()
        models = self.list_models(refresh=True)
        chosen = self.choose_model()
        return {
            "ok": True,
            "models": models,
            "chosen": chosen,
            "latency_seconds": round(time.perf_counter() - started, 3),
        }

    # Calls
    @staticmethod
    def _retry_after(exc: Exception, default: float) -> float:
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", None)
        if headers:
            value = headers.get("retry-after") or headers.get("Retry-After")
            if value is not None:
                try:
                    return float(value)
                except (TypeError, ValueError):
                    pass
        return default

    def _translate(self, exc: Exception) -> GroqError:
        groq = self._sdk()
        name = type(exc).__name__
        detail = str(exc)
        status_code = getattr(exc, "status_code", None)
        if isinstance(exc, getattr(groq, "AuthenticationError", ())):
            return GroqError(detail, kind="auth", status_code=status_code, detail=detail)
        if isinstance(exc, getattr(groq, "PermissionDeniedError", ())):
            return GroqError(detail, kind="auth", status_code=status_code, detail=detail)
        if isinstance(exc, getattr(groq, "RateLimitError", ())):
            return GroqError(detail, kind="rate_limit", retryable=True, status_code=status_code, detail=detail)
        if isinstance(exc, getattr(groq, "APIConnectionError", ())):
            return GroqError(detail, kind="connection", retryable=True, detail=detail)
        if isinstance(exc, getattr(groq, "APITimeoutError", ())):
            return GroqError(detail, kind="connection", retryable=True, detail=detail)
        if isinstance(exc, getattr(groq, "BadRequestError", ())):
            return GroqError(detail, kind="bad_request", status_code=status_code, detail=detail)
        if isinstance(exc, getattr(groq, "APIStatusError", ())):
            code = int(status_code or 0)
            if code == 429:
                return GroqError(detail, kind="rate_limit", retryable=True, status_code=code, detail=detail)
            if code >= 500:
                return GroqError(detail, kind="server", retryable=True, status_code=code, detail=detail)
            return GroqError(detail, kind="bad_request", status_code=code, detail=detail)
        if "authentication" in name.lower() or "api key" in detail.lower():
            return GroqError(detail, kind="auth", detail=detail)
        lowered_detail = detail.lower()
        if "connection" in name.lower() or "timeout" in name.lower() or "connection" in lowered_detail or "timed out" in lowered_detail:
            return GroqError(detail, kind="connection", retryable=True, detail=detail)
        if "rate limit" in lowered_detail or "too many requests" in lowered_detail:
            return GroqError(detail, kind="rate_limit", retryable=True, detail=detail)
        return GroqError(detail or "Groq request failed.", kind="error", detail=detail)

    def _create(
        self,
        *,
        messages: list[dict],
        model: str,
        temperature: float,
        max_tokens: int,
        json_mode: bool,
        stream: bool,
    ):
        client = self._get_client()
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        return client.chat.completions.create(**kwargs)

    def generate(
        self,
        messages: list[dict],
        *,
        model: str | None = None,
        temperature: float = 0.25,
        max_tokens: int = 4_096,
        json_mode: bool = False,
        stream: bool = False,
        retries: int = 2,
    ) -> ReportResult:
        chosen = model or self.choose_model()
        warnings = list(self.warnings)
        started = time.perf_counter()
        attempt = 0
        last_error: GroqError | None = None
        last_exception: Exception | None = None
        while attempt <= retries:
            last_exception = None
            try:
                response = self._create(
                    messages=messages,
                    model=chosen,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    json_mode=json_mode,
                    stream=stream,
                )
                if stream:
                    text, finish_reason = self._consume_stream(response)
                    usage: dict = {}
                else:
                    choice = response.choices[0]
                    text = (getattr(choice.message, "content", None) or "").strip()
                    finish_reason = getattr(choice, "finish_reason", None)
                    usage_obj = getattr(response, "usage", None)
                    usage = (
                        {
                            key: getattr(usage_obj, key)
                            for key in (
                                "prompt_tokens",
                                "completion_tokens",
                                "total_tokens",
                            )
                            if getattr(usage_obj, key, None) is not None
                        }
                        if usage_obj is not None
                        else {}
                    )
                if not text:
                    raise GroqError("Groq returned an empty response.", kind="empty")
                return ReportResult(
                    text=text,
                    model=chosen,
                    report_type="json" if json_mode else "markdown",
                    usage=usage,
                    warnings=warnings,
                    latency_seconds=round(time.perf_counter() - started, 3),
                    finish_reason=finish_reason,
                )
            except GroqError as exc:
                last_error = exc
            except Exception as exc:
                last_exception = exc
                last_error = self._translate(exc)
            if last_error is None or not last_error.retryable or attempt >= retries:
                break
            delay = self._retry_after(
                last_exception or Exception(last_error.detail or ""), default=1.5 * (2 ** attempt)
            )
            time.sleep(min(15.0, max(0.5, delay)))
            attempt += 1
        assert last_error is not None
        raise last_error

    @staticmethod
    def _consume_stream(stream) -> tuple[str, str | None]:
        parts: list[str] = []
        finish_reason: str | None = None
        try:
            for chunk in stream:
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                choice = choices[0]
                delta = getattr(choice, "delta", None)
                content = getattr(delta, "content", None) if delta is not None else None
                if content:
                    parts.append(str(content))
                if getattr(choice, "finish_reason", None):
                    finish_reason = choice.finish_reason
        finally:
            close = getattr(stream, "close", None)
            if callable(close):
                close()
        return "".join(parts).strip(), finish_reason

    def generate_report(
        self,
        results: dict | None = None,
        *,
        bundle: dict | None = None,
        report_type: str = DEFAULT_REPORT_TYPE,
        question: str | None = None,
        audience: str = "policy analysts and decision-makers",
        model: str | None = None,
        stream: bool = False,
        max_evidence_chars: int = 26_000,
    ) -> ReportResult:
        if bundle is None:
            if results is None:
                raise ValueError("Provide either analysis results or a pre-built evidence bundle.")
            bundle = build_evidence_bundle(results)
        messages = build_messages(
            bundle,
            report_type,
            question=question,
            audience=audience,
            max_evidence_chars=max_evidence_chars,
        )
        result = self.generate(
            messages,
            model=model,
            temperature=0.25,
            max_tokens=4_096,
            json_mode=False,
            stream=stream,
        )
        result.report_type = report_type
        return result

    def generate_structured_report(
        self,
        results: dict | None = None,
        *,
        bundle: dict | None = None,
        report_type: str = DEFAULT_REPORT_TYPE,
        question: str | None = None,
        model: str | None = None,
    ) -> tuple[dict, ReportResult]:
        if bundle is None:
            if results is None:
                raise ValueError("Provide either analysis results or a pre-built evidence bundle.")
            bundle = build_evidence_bundle(results)
        messages = build_messages(bundle, report_type, question=question)
        messages[0]["content"] += (
            "\nReturn a single JSON object with keys: title, executive_summary, key_findings "
            "(list of {finding, evidence, confidence, caveat}), clause_priorities (list of "
            "{clause_id, issue, support, opposition, caution}), potential_blind_spots (list of "
            "{theme, why_surfaced, caution}), coordination_notes (list), limitations (list), "
            "review_questions (list). Use only evidence from the bundle."
        )
        try:
            result = self.generate(
                messages,
                model=model,
                temperature=0.2,
                max_tokens=3_500,
                json_mode=True,
            )
        except GroqError as exc:
            # Groq models support
            # Optional response_format json_object
            # Already requires one
            # Parse returned object
            if exc.kind != "bad_request":
                raise
            self.warnings.append("The selected model does not support JSON mode; retried with prompt-guided JSON.")
            result = self.generate(
                messages,
                model=model,
                temperature=0.2,
                max_tokens=3_500,
                json_mode=False,
            )
        try:
            payload = _extract_json(result.text)
        except GroqError:
            # Models honour JSON
            self.warnings.append("JSON mode was not honoured; retried as plain text.")
            result = self.generate(messages, model=model, temperature=0.2, max_tokens=3_500, json_mode=False)
            payload = _extract_json(result.text)
        return payload, result

    def stream_report(self, results: dict | None = None, **kwargs) -> Iterator[str]:
        """Yield text chunks."""
        bundle = kwargs.pop("bundle", None)
        if bundle is None:
            if results is None:
                raise ValueError("Provide either analysis results or an evidence bundle.")
            bundle = build_evidence_bundle(results)
        report_type = kwargs.pop("report_type", DEFAULT_REPORT_TYPE)
        messages = build_messages(
            bundle,
            report_type,
            question=kwargs.pop("question", None),
            audience=kwargs.pop("audience", "policy analysts and decision-makers"),
        )
        client = self._get_client()
        try:
            response = self._create(
                messages=messages,
                model=kwargs.pop("model", None) or self.choose_model(),
                temperature=kwargs.pop("temperature", 0.25),
                max_tokens=kwargs.pop("max_tokens", 4_096),
                json_mode=False,
                stream=True,
            )
        except GroqError:
            raise
        except Exception as exc:
            raise self._translate(exc) from exc
        try:
            for chunk in response:
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                delta = getattr(choices[0], "delta", None)
                content = getattr(delta, "content", None) if delta is not None else None
                if content:
                    yield str(content)
        except GroqError:
            raise
        except Exception as exc:
            raise self._translate(exc) from exc
