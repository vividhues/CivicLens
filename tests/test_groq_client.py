from __future__ import annotations

from types import SimpleNamespace

import pytest

from llm import client as client_module
from llm.client import GroqClient, GroqError, ReportResult, _extract_json, _is_chat_model, _rank_models


class FakeCompletions:
    def __init__(self, responses=(), error: Exception | None = None):
        self.responses = list(responses)
        self.error = error
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.responses.pop(0)


class FakeChat:
    def __init__(self, completions: FakeCompletions):
        self.completions = completions


class FakeSdkClient:
    def __init__(self, completions: FakeCompletions | None = None, model_ids=()):
        self.chat = FakeChat(completions or FakeCompletions())
        self._model_ids = list(model_ids)

    def models_list_response(self):
        return SimpleNamespace(data=[SimpleNamespace(id=model_id) for model_id in self._model_ids])

    class _Models:
        def __init__(self, parent):
            self.parent = parent

        def list(self):
            return self.parent.models_list_response()

    @property
    def models(self):
        return self._Models(self)


def completion(content: str, finish_reason: str = "stop"):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish_reason)],
        usage=SimpleNamespace(prompt_tokens=11, completion_tokens=7, total_tokens=18),
    )


def stream_chunk(content: str | None = None, finish_reason: str | None = None):
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content=content), finish_reason=finish_reason)]
    )


def test_missing_key_is_reported_without_network(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    # Let developer's parent-directory
    monkeypatch.setattr("llm.client._load_dotenv", lambda: None)
    client = GroqClient(api_key="")

    assert client.is_configured is False
    with pytest.raises(GroqError) as info:
        client.list_models()
    assert info.value.kind == "missing_key"
    assert "No Groq API key" in info.value.user_message()


def test_chat_model_filter_and_ranking():
    assert _is_chat_model("llama-3.3-70b-versatile")
    assert not _is_chat_model("whisper-large-v3")
    assert not _is_chat_model("text-embedding-3-small")

    ranked = _rank_models(
        [
            "some/other-model",
            "openai/gpt-oss-20b",
            "whisper-large-v3",
            "llama-3.3-70b-versatile",
        ]
    )
    assert ranked[:2] == ["llama-3.3-70b-versatile", "openai/gpt-oss-20b"]


def test_list_models_filters_and_chooses_a_candidate():
    client = GroqClient(api_key="gsk-test")
    client._client = FakeSdkClient(
        model_ids=[
            "whisper-large-v3",
            "text-embedding-3-small",
            "llama-3.3-70b-versatile",
            "openai/gpt-oss-20b",
        ]
    )

    models = client.list_models(refresh=True)
    assert models == ["llama-3.3-70b-versatile", "openai/gpt-oss-20b"]
    assert client.choose_model() == "llama-3.3-70b-versatile"
    assert client.test_connection()["ok"] is True


def test_requested_model_falls_back_with_a_warning():
    client = GroqClient(api_key="gsk-test", model="not-returned-by-api")
    client._client = FakeSdkClient(model_ids=["llama-3.1-8b-instant"])

    assert client.choose_model() == "llama-3.1-8b-instant"
    assert any("not listed" in warning for warning in client.warnings)


def test_list_models_reports_an_empty_catalogue():
    client = GroqClient(api_key="gsk-test")
    client._client = FakeSdkClient(model_ids=[])

    with pytest.raises(GroqError) as info:
        client.list_models(refresh=True)
    assert info.value.kind == "no_models"


def test_generate_returns_text_usage_and_latency():
    completions = FakeCompletions(responses=[completion("Hello evidence.")])
    client = GroqClient(api_key="gsk-test")
    client._client = FakeSdkClient(completions)

    result = client.generate([{"role": "user", "content": "Summarise"}], model="test-model")

    assert isinstance(result, ReportResult)
    assert result.text == "Hello evidence."
    assert result.model == "test-model"
    assert result.usage["total_tokens"] == 18
    assert result.finish_reason == "stop"
    assert result.latency_seconds >= 0
    assert completions.calls[0]["stream"] is False


def test_generate_retries_retryable_errors(monkeypatch):
    sleeps = []
    monkeypatch.setattr(client_module.time, "sleep", lambda seconds: sleeps.append(seconds))
    completions = FakeCompletions(responses=[completion("Recovered.")])
    client = GroqClient(api_key="gsk-test")
    client._client = FakeSdkClient(completions)

    def create(**kwargs):
        completions.calls.append(kwargs)
        if len(completions.calls) == 1:
            raise GroqError("busy", kind="rate_limit", retryable=True, detail="1")
        return completion("Recovered.")

    completions.create = create
    result = client.generate([{"role": "user", "content": "x"}], model="test-model", retries=2)

    assert result.text == "Recovered."
    assert len(completions.calls) == 2
    assert sleeps and sleeps[0] >= 0.5


def test_generate_stops_on_non_retryable_error(monkeypatch):
    monkeypatch.setattr(client_module.time, "sleep", lambda seconds: None)
    completions = FakeCompletions(error=GroqError("bad key", kind="auth"))
    client = GroqClient(api_key="gsk-test")
    client._client = FakeSdkClient(completions)

    with pytest.raises(GroqError) as info:
        client.generate([{"role": "user", "content": "x"}], model="test-model", retries=3)
    assert info.value.kind == "auth"
    assert len(completions.calls) == 1


def test_generate_rejects_empty_completion():
    completions = FakeCompletions(responses=[completion("   ")])
    client = GroqClient(api_key="gsk-test")
    client._client = FakeSdkClient(completions)

    with pytest.raises(GroqError) as info:
        client.generate([{"role": "user", "content": "x"}], model="test-model", retries=0)
    assert info.value.kind == "empty"


def test_generate_stream_collects_chunks():
    completions = FakeCompletions(
        responses=[[stream_chunk("Hello "), stream_chunk("world", "stop"), stream_chunk()]]
    )
    client = GroqClient(api_key="gsk-test")
    client._client = FakeSdkClient(completions)

    result = client.generate([{"role": "user", "content": "x"}], model="test-model", stream=True)

    assert result.text == "Hello world"
    assert result.finish_reason == "stop"
    assert result.usage == {}


def test_stream_report_translates_unexpected_errors(monkeypatch):
    monkeypatch.setattr(
        client_module,
        "build_messages",
        lambda *args, **kwargs: [{"role": "system", "content": "system"}],
    )
    completions = FakeCompletions(error=ValueError("connection reset by proxy"))
    client = GroqClient(api_key="gsk-test")
    client._client = FakeSdkClient(completions)

    generator = client.stream_report(bundle={"sections": []}, model="test-model")
    with pytest.raises(GroqError) as info:
        list(generator)
    assert info.value.kind == "connection"
    assert info.value.retryable is True


def test_extract_json_handles_fences_and_prose():
    assert _extract_json('{"title": "A"}') == {"title": "A"}
    assert _extract_json('```json\n{"title": "B"}\n```') == {"title": "B"}
    assert _extract_json('Here is the report:\n{"title": "C"}\nDone.') == {"title": "C"}

    with pytest.raises(GroqError):
        _extract_json("not json at all")


def test_retry_after_header_is_used():
    response = SimpleNamespace(headers={"retry-after": "4.5"})
    error = SimpleNamespace(response=response)

    assert GroqClient._retry_after(error, default=1.0) == pytest.approx(4.5)
    assert GroqClient._retry_after(Exception("no headers"), default=2.0) == 2.0


def test_translate_classifies_common_exceptions():
    client = GroqClient(api_key="gsk-test")

    class AuthenticationError(Exception):
        status_code = 401

    class APIConnectionError(Exception):
        pass

    auth = client._translate(AuthenticationError("bad key"))
    connection = client._translate(APIConnectionError("network down"))
    generic = client._translate(ValueError("unexpected"))

    assert auth.kind == "auth"
    assert connection.kind == "connection" and connection.retryable
    assert generic.kind == "error"


def test_generate_report_uses_evidence_bundle(monkeypatch):
    captured = {}

    def fake_build_messages(bundle, report_type, question=None, audience=None, max_evidence_chars=26_000):
        captured.update(
            {
                "bundle": bundle,
                "report_type": report_type,
                "question": question,
                "audience": audience,
            }
        )
        return [{"role": "system", "content": "system"}, {"role": "user", "content": "evidence"}]

    monkeypatch.setattr(client_module, "build_messages", fake_build_messages)
    client = GroqClient(api_key="gsk-test")
    client._client = FakeSdkClient(FakeCompletions(responses=[completion("Report text")]))

    result = client.generate_report(
        bundle={"headline": "Test bundle"},
        report_type="executive",
        question="What matters?",
        model="test-model",
    )

    assert result.text == "Report text"
    assert result.report_type == "executive"
    assert captured["bundle"] == {"headline": "Test bundle"}
    assert captured["report_type"] == "executive"
    assert captured["question"] == "What matters?"


def test_generate_structured_report_parses_json(monkeypatch):
    monkeypatch.setattr(
        client_module,
        "build_messages",
        lambda *args, **kwargs: [{"role": "system", "content": "system"}],
    )
    client = GroqClient(api_key="gsk-test")
    client._client = FakeSdkClient(
        FakeCompletions(responses=[completion('{"title": "Structured", "key_findings": []}')])
    )

    payload, result = client.generate_structured_report(bundle={"headline": "Test"}, model="test-model")

    assert payload["title"] == "Structured"
    assert result.report_type == "json"
