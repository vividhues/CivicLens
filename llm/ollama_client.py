"""Local Ollama reporting."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any, Iterable, Iterator

from .client import ReportResult, _extract_json, _load_dotenv
from .evidence import build_evidence_bundle
from .prompts import DEFAULT_REPORT_TYPE, build_messages

_DEFAULT_BASE_URL = "http://localhost:11434"

# Common local chat
# Source truth decides
_PREFERRED_MODELS = (
    "llama3.2",
    "llama3.1",
    "llama3",
    "qwen2.5",
    "qwen3",
    "mistral",
    "gemma3",
    "gemma2",
    "phi4",
    "deepseek-r1",
    "mixtral",
)
_NON_CHAT_HINTS = ("embed", "bge", "nomic", "minilm", "rerank")


class OllamaError(RuntimeError):
    """User-facing Ollama error."""

    def __init__(
        self,
        message: str,
        *,
        kind: str = "error",
        retryable: bool = False,
        status_code: int | None = None,
        detail: str | None = None,
        base_url: str | None = None,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.retryable = retryable
        self.status_code = status_code
        self.detail = detail
        self.base_url = base_url

    def user_message(self) -> str:
        url = self.base_url or _DEFAULT_BASE_URL
        messages = {
            "connection": (
                f"Could not reach Ollama at {url}. Start it with `ollama serve` "
                "and check the base URL in Settings."
            ),
            "timeout": (
                f"Ollama at {url} took too long to respond. A smaller model or a "
                "shorter report may help."
            ),
            "no_models": (
                "Ollama is running but no chat models are installed. "
                "Pull one first, for example `ollama pull llama3.2`."
            ),
            "model_not_found": (
                "The selected model is not installed in Ollama. "
                "Run `ollama pull <model>` or discover the available models again."
            ),
            "bad_request": (
                "Ollama rejected the request. The selected model may not support "
                "this report format or context length."
            ),
            "server": "Ollama returned a server error. Check its terminal output and retry.",
            "empty": "Ollama returned an empty response. Try again or choose another model.",
            "bad_response": "Ollama returned a response that CivicLens could not read.",
        }
        return messages.get(self.kind, str(self))


class _Response:
    """Tiny adapter tests."""

    def __init__(self, body: bytes) -> None:
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc_info) -> None:
        return None

    def __iter__(self):
        for line in self._body.splitlines():
            yield line + b"\n"


def _urlopen(request: urllib.request.Request, timeout: float):  # pragma: no cover - patched in tests
    return urllib.request.urlopen(request, timeout=timeout)


def _is_chat_model(model_id: str) -> bool:
    lowered = model_id.lower()
    return not any(hint in lowered for hint in _NON_CHAT_HINTS)


def _rank_models(model_ids: Iterable[str]) -> list[str]:
    ids = [str(model_id).strip() for model_id in model_ids if str(model_id).strip()]
    unique = list(dict.fromkeys(ids))
    preferred: list[str] = []
    for prefix in _PREFERRED_MODELS:
        for model in unique:
            if model in preferred or not _is_chat_model(model):
                continue
            if model.lower().startswith(prefix):
                preferred.append(model)
    remainder = sorted(model for model in unique if model not in preferred and _is_chat_model(model))
    return preferred + remainder


def _normalise_base_url(value: str | None) -> str:
    url = (value or os.getenv("OLLAMA_BASE_URL") or _DEFAULT_BASE_URL).strip().rstrip("/")
    if url.endswith("/v1"):
        url = url[: -len("/v1")]
    return url or _DEFAULT_BASE_URL


class OllamaClient:
    """Small wrapper around."""

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        *,
        timeout: float = 180.0,
        num_ctx: int = 8192,
    ) -> None:
        _load_dotenv()
        self.base_url = _normalise_base_url(base_url)
        self.requested_model = (model or os.getenv("OLLAMA_MODEL") or "").strip() or None
        self.timeout = timeout
        self.num_ctx = num_ctx
        self._models: list[str] | None = None
        self._chosen_model: str | None = None
        self.warnings: list[str] = []

    # Setup
    @property
    def is_configured(self) -> bool:
        return bool(self.base_url)

    def _error(self, message: str, **kwargs) -> OllamaError:
        return OllamaError(message, base_url=self.base_url, **kwargs)

    def _request_json(self, path: str, payload: dict | None = None, *, timeout: float | None = None) -> dict:
        url = f"{self.base_url}{path}"
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST" if body is not None else "GET",
        )
        try:
            with _urlopen(request, self.timeout if timeout is None else timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", "replace")
            except Exception:
                pass
            raise self._translate_http(exc.code, detail) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            kind = "timeout" if "timed out" in str(reason).lower() else "connection"
            raise self._error(
                f"Could not reach Ollama: {reason}",
                kind=kind,
                retryable=True,
                detail=str(reason),
            ) from exc
        try:
            value = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise self._error(
                "Ollama returned invalid JSON.",
                kind="bad_response",
                detail=str(exc),
            ) from exc
        if not isinstance(value, dict):
            raise self._error("Ollama returned an unexpected response.", kind="bad_response")
        return value

    def _translate_http(self, status_code: int, detail: str) -> OllamaError:
        message = detail.strip()
        try:
            parsed = json.loads(detail)
            if isinstance(parsed, dict) and parsed.get("error"):
                message = str(parsed["error"])
        except json.JSONDecodeError:
            pass
        lowered = message.lower()
        if status_code == 404 and "model" in lowered:
            kind = "model_not_found"
        elif status_code == 429:
            kind = "connection"
        elif status_code >= 500:
            kind = "server"
        else:
            kind = "bad_request"
        return self._error(
            message or f"Ollama returned HTTP {status_code}.",
            kind=kind,
            retryable=kind in {"connection", "server"},
            status_code=status_code,
            detail=message,
        )

    # Models
    def list_models(self, refresh: bool = False) -> list[str]:
        if self._models is not None and not refresh:
            return self._models
        payload = self._request_json("/api/tags", timeout=min(20.0, self.timeout))
        items = payload.get("models") or []
        ids: list[str] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or item.get("model") or "").strip()
            if name:
                ids.append(name)
        ranked = _rank_models(ids)
        if not ranked:
            raise self._error(
                "Ollama is running but no chat models are installed.",
                kind="no_models",
            )
        self._models = ranked
        return self._models

    def choose_model(self, refresh: bool = False) -> str:
        if self._chosen_model:
            return self._chosen_model
        models = self.list_models(refresh=refresh)
        if self.requested_model:
            matched = self._match_requested(models)
            if matched:
                self._chosen_model = matched
                return self._chosen_model
            self.warnings.append(
                f"The configured model `{self.requested_model}` is not installed in Ollama; "
                f"using `{models[0]}` instead."
            )
        self._chosen_model = models[0]
        return self._chosen_model

    def _match_requested(self, models: list[str]) -> str | None:
        """Match llama3.2 installed."""
        requested = self.requested_model
        if not requested:
            return None
        if requested in models:
            return requested
        base = requested.split(":", 1)[0]
        for model in models:
            if model.split(":", 1)[0] == base:
                return model
        return None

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
    def _payload(self, messages: list[dict], model: str, temperature: float, max_tokens: int, json_mode: bool, stream: bool) -> dict:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": stream,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "num_ctx": self.num_ctx,
            },
        }
        if json_mode:
            payload["format"] = "json"
        return payload

    @staticmethod
    def _usage(data: dict) -> dict:
        prompt = data.get("prompt_eval_count")
        completion = data.get("eval_count")
        usage: dict[str, int] = {}
        if prompt is not None:
            usage["prompt_tokens"] = int(prompt)
        if completion is not None:
            usage["completion_tokens"] = int(completion)
        if prompt is not None and completion is not None:
            usage["total_tokens"] = int(prompt) + int(completion)
        return usage

    def generate(
        self,
        messages: list[dict],
        *,
        model: str | None = None,
        temperature: float = 0.25,
        max_tokens: int = 4_096,
        json_mode: bool = False,
        stream: bool = False,
        retries: int = 1,
    ) -> ReportResult:
        chosen = model or self.choose_model()
        warnings = list(self.warnings)
        started = time.perf_counter()
        attempt = 0
        last_error: OllamaError | None = None
        while attempt <= retries:
            try:
                payload = self._payload(messages, chosen, temperature, max_tokens, json_mode, stream)
                if stream:
                    text, finish_reason = self._consume_stream("/api/chat", payload)
                    usage: dict = {}
                else:
                    data = self._request_json("/api/chat", payload)
                    message = data.get("message") or {}
                    text = str(message.get("content") or "").strip()
                    finish_reason = data.get("done_reason")
                    usage = self._usage(data)
                if not text:
                    raise self._error("Ollama returned an empty response.", kind="empty")
                return ReportResult(
                    text=text,
                    model=chosen,
                    report_type="json" if json_mode else "markdown",
                    usage=usage,
                    warnings=warnings,
                    latency_seconds=round(time.perf_counter() - started, 3),
                    finish_reason=finish_reason,
                )
            except OllamaError as exc:
                last_error = exc
            if last_error is None or not last_error.retryable or attempt >= retries:
                break
            time.sleep(min(5.0, 0.8 * (2**attempt)))
            attempt += 1
        assert last_error is not None
        raise last_error

    def _consume_stream(self, path: str, payload: dict) -> tuple[str, str | None]:
        url = f"{self.base_url}{path}"
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/x-ndjson"},
            method="POST",
        )
        parts: list[str] = []
        finish_reason: str | None = None
        try:
            with _urlopen(request, self.timeout) as response:
                for raw_line in response:
                    line = raw_line.decode("utf-8", "replace").strip()
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    message = chunk.get("message") or {}
                    content = message.get("content")
                    if content:
                        parts.append(str(content))
                    if chunk.get("done"):
                        finish_reason = chunk.get("done_reason")
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", "replace")
            except Exception:
                pass
            raise self._translate_http(exc.code, detail) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            raise self._error(
                f"Could not reach Ollama: {reason}",
                kind="connection",
                retryable=True,
                detail=str(reason),
            ) from exc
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
        result = self.generate(
            messages,
            model=model,
            temperature=0.2,
            max_tokens=3_500,
            json_mode=True,
        )
        try:
            payload = _extract_json(result.text)
        except Exception:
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
        chosen = kwargs.pop("model", None) or self.choose_model()
        payload = self._payload(
            messages,
            chosen,
            kwargs.pop("temperature", 0.25),
            kwargs.pop("max_tokens", 4_096),
            json_mode=False,
            stream=True,
        )
        url = f"{self.base_url}/api/chat"
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/x-ndjson"},
            method="POST",
        )
        try:
            with _urlopen(request, self.timeout) as response:
                for raw_line in response:
                    line = raw_line.decode("utf-8", "replace").strip()
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    content = (chunk.get("message") or {}).get("content")
                    if content:
                        yield str(content)
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", "replace")
            except Exception:
                pass
            raise self._translate_http(exc.code, detail) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            raise self._error(
                f"Could not reach Ollama: {reason}",
                kind="connection",
                retryable=True,
                detail=str(reason),
            ) from exc
