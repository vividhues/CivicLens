from __future__ import annotations

import json
import urllib.error

import pytest

from llm import OllamaClient, OllamaError, make_client
from llm import ollama_client as ollama_module


class FakeResponse:
    def __init__(self, payload: dict | None = None, chunks: list[dict] | None = None):
        self.payload = payload or {}
        self.chunks = chunks or []

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc_info) -> None:
        return None

    def __iter__(self):
        for chunk in self.chunks:
            yield (json.dumps(chunk) + "\n").encode("utf-8")


def fake_urlopen(responses, calls):
    responses = list(responses)

    def _fake(request, timeout):
        body = json.loads(request.data.decode("utf-8")) if request.data else None
        calls.append({"url": request.full_url, "body": body, "timeout": timeout, "headers": dict(request.headers)})
        item = responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    return _fake


@pytest.fixture(autouse=True)
def no_retry_sleep(monkeypatch):
    monkeypatch.setattr(ollama_module.time, "sleep", lambda *_: None)


# Basics
def test_base_url_normalises_trailing_slash_and_v1():
    assert OllamaClient(base_url="http://localhost:11434/").base_url == "http://localhost:11434"
    assert OllamaClient(base_url="http://box:11434/v1/").base_url == "http://box:11434"
    assert OllamaClient(base_url="").base_url == "http://localhost:11434"


def test_base_url_can_come_from_environment(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama.internal:11434/")
    assert OllamaClient().base_url == "http://ollama.internal:11434"


def test_rank_models_filters_embedding_models_and_prefers_known_chat_models():
    ranked = ollama_module._rank_models(
        ["nomic-embed-text:latest", "phi4:latest", "llama3.2:latest", "custom:latest"]
    )
    assert ranked == ["llama3.2:latest", "phi4:latest", "custom:latest"]


def test_make_client_returns_ollama_for_provider():
    client = make_client("ollama", base_url="http://localhost:11434", model="llama3.2")
    assert isinstance(client, OllamaClient)
    assert client.requested_model == "llama3.2"


# Models
def test_list_models_uses_native_tags_endpoint(monkeypatch):
    calls: list[dict] = []
    monkeypatch.setattr(
        ollama_module,
        "_urlopen",
        fake_urlopen(
            [FakeResponse({"models": [{"name": "llama3.2:latest"}, {"model": "mistral:latest"}]})],
            calls,
        ),
    )

    models = OllamaClient().list_models(refresh=True)

    assert models == ["llama3.2:latest", "mistral:latest"]
    assert calls[0]["url"] == "http://localhost:11434/api/tags"
    assert calls[0]["body"] is None


def test_list_models_without_chat_models_raises_no_models(monkeypatch):
    monkeypatch.setattr(
        ollama_module,
        "_urlopen",
        fake_urlopen([FakeResponse({"models": [{"name": "nomic-embed-text:latest"}]})], []),
    )

    with pytest.raises(OllamaError) as excinfo:
        OllamaClient().list_models(refresh=True)

    assert excinfo.value.kind == "no_models"
    assert "ollama pull" in excinfo.value.user_message()


def test_choose_model_falls_back_with_a_warning(monkeypatch):
    monkeypatch.setattr(
        ollama_module,
        "_urlopen",
        fake_urlopen([FakeResponse({"models": [{"name": "llama3.2:latest"}]})], []),
    )

    client = OllamaClient(model="missing-model")
    chosen = client.choose_model(refresh=True)

    assert chosen == "llama3.2:latest"
    assert any("missing-model" in warning for warning in client.warnings)


def test_choose_model_matches_an_untagged_name(monkeypatch):
    monkeypatch.setattr(
        ollama_module,
        "_urlopen",
        fake_urlopen([FakeResponse({"models": [{"name": "llama3.2:latest"}]})], []),
    )

    client = OllamaClient(model="llama3.2")
    chosen = client.choose_model(refresh=True)

    assert chosen == "llama3.2:latest"
    assert client.warnings == []


# Generate
def test_generate_posts_chat_payload_with_context_options(monkeypatch):
    calls: list[dict] = []
    monkeypatch.setattr(
        ollama_module,
        "_urlopen",
        fake_urlopen(
            [
                FakeResponse(
                    {
                        "message": {"content": "A grounded briefing."},
                        "done_reason": "stop",
                        "prompt_eval_count": 120,
                        "eval_count": 40,
                    }
                )
            ],
            calls,
        ),
    )

    client = OllamaClient(model="llama3.2")
    result = client.generate([{"role": "user", "content": "hello"}], model="llama3.2")

    assert result.text == "A grounded briefing."
    assert result.model == "llama3.2"
    assert result.usage == {"prompt_tokens": 120, "completion_tokens": 40, "total_tokens": 160}
    assert result.finish_reason == "stop"

    body = calls[0]["body"]
    assert calls[0]["url"] == "http://localhost:11434/api/chat"
    assert body["stream"] is False
    assert body["options"]["num_ctx"] == 8192
    assert body["options"]["num_predict"] == 4096
    assert "format" not in body


def test_generate_retries_a_connection_error(monkeypatch):
    calls: list[dict] = []
    monkeypatch.setattr(
        ollama_module,
        "_urlopen",
        fake_urlopen(
            [
                urllib.error.URLError("connection refused"),
                FakeResponse({"message": {"content": "Recovered."}}),
            ],
            calls,
        ),
    )

    result = OllamaClient(model="llama3.2").generate(
        [{"role": "user", "content": "hello"}], model="llama3.2", retries=1
    )

    assert result.text == "Recovered."
    assert len(calls) == 2


def test_generate_raises_friendly_connection_error(monkeypatch):
    monkeypatch.setattr(
        ollama_module,
        "_urlopen",
        fake_urlopen([urllib.error.URLError("connection refused")], []),
    )

    with pytest.raises(OllamaError) as excinfo:
        OllamaClient().generate([{"role": "user", "content": "hello"}], model="llama3.2", retries=0)

    assert excinfo.value.kind == "connection"
    assert "ollama serve" in excinfo.value.user_message()


def test_generate_rejects_an_empty_response(monkeypatch):
    monkeypatch.setattr(
        ollama_module,
        "_urlopen",
        fake_urlopen([FakeResponse({"message": {"content": "   "}})], []),
    )

    with pytest.raises(OllamaError) as excinfo:
        OllamaClient(model="llama3.2").generate(
            [{"role": "user", "content": "hello"}], model="llama3.2", retries=0
        )

    assert excinfo.value.kind == "empty"


def test_http_404_is_translated_to_model_not_found(monkeypatch):
    error = urllib.error.HTTPError(
        "http://localhost:11434/api/chat",
        404,
        "Not Found",
        {},
        None,
    )
    error.read = lambda: b'{"error":"model \'ghost\' not found"}'  # type: ignore[method-assign]
    monkeypatch.setattr(ollama_module, "_urlopen", fake_urlopen([error], []))

    with pytest.raises(OllamaError) as excinfo:
        OllamaClient(model="ghost").generate(
            [{"role": "user", "content": "hello"}], model="ghost", retries=0
        )

    assert excinfo.value.kind == "model_not_found"
    assert "ollama pull" in excinfo.value.user_message()


def test_generate_streams_chunks(monkeypatch):
    monkeypatch.setattr(
        ollama_module,
        "_urlopen",
        fake_urlopen(
            [
                FakeResponse(
                    chunks=[
                        {"message": {"content": "Hello "}, "done": False},
                        {"message": {"content": "world"}, "done": True, "done_reason": "stop"},
                    ]
                )
            ],
            [],
        ),
    )

    result = OllamaClient(model="llama3.2").generate(
        [{"role": "user", "content": "hello"}],
        model="llama3.2",
        stream=True,
    )

    assert result.text == "Hello world"
    assert result.finish_reason == "stop"


def test_generate_report_uses_the_evidence_bundle(monkeypatch):
    calls: list[dict] = []
    monkeypatch.setattr(
        ollama_module,
        "_urlopen",
        fake_urlopen([FakeResponse({"message": {"content": "Report body."}})], calls),
    )

    result = OllamaClient(model="llama3.2").generate_report(
        bundle={"n_analyzed": 12, "warnings": []},
        report_type="Policy memo",
        model="llama3.2",
    )

    assert result.text == "Report body."
    assert result.report_type == "Policy memo"
    prompt = calls[0]["body"]["messages"][1]["content"]
    assert "n_analyzed" in prompt
    assert "policy memo" in prompt.lower()


def test_generate_structured_report_parses_json(monkeypatch):
    payload = {"title": "Brief", "key_findings": []}
    monkeypatch.setattr(
        ollama_module,
        "_urlopen",
        fake_urlopen([FakeResponse({"message": {"content": json.dumps(payload)}})], []),
    )

    parsed, result = OllamaClient(model="llama3.2").generate_structured_report(
        bundle={"n_analyzed": 12, "warnings": []},
        model="llama3.2",
    )

    assert parsed == payload
    assert result.report_type == "json"


def test_structured_report_retries_without_json_mode(monkeypatch):
    calls: list[dict] = []
    monkeypatch.setattr(
        ollama_module,
        "_urlopen",
        fake_urlopen(
            [
                FakeResponse({"message": {"content": "not json at all"}}),
                FakeResponse({"message": {"content": '{"title": "Recovered"}'}}),
            ],
            calls,
        ),
    )

    parsed, _ = OllamaClient(model="llama3.2").generate_structured_report(
        bundle={"n_analyzed": 12, "warnings": []},
        model="llama3.2",
    )

    assert parsed == {"title": "Recovered"}
    assert calls[0]["body"].get("format") == "json"
    assert "format" not in calls[1]["body"]


def test_stream_report_yields_text_chunks(monkeypatch):
    monkeypatch.setattr(
        ollama_module,
        "_urlopen",
        fake_urlopen(
            [
                FakeResponse(
                    chunks=[
                        {"message": {"content": "One "}},
                        {"message": {"content": "two"}},
                    ]
                )
            ],
            [],
        ),
    )

    chunks = list(
        OllamaClient(model="llama3.2").stream_report(
            bundle={"n_analyzed": 12, "warnings": []}, model="llama3.2"
        )
    )

    assert chunks == ["One ", "two"]


def test_test_connection_returns_models_and_chosen(monkeypatch):
    monkeypatch.setattr(
        ollama_module,
        "_urlopen",
        fake_urlopen([FakeResponse({"models": [{"name": "llama3.2:latest"}]})], []),
    )

    info = OllamaClient().test_connection()

    assert info["ok"] is True
    assert info["models"] == ["llama3.2:latest"]
    assert info["chosen"] == "llama3.2:latest"
    assert info["latency_seconds"] >= 0
