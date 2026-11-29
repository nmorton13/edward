"""Tests for batched embedding generation, shared model-API HTTP client, and lazy pypdf."""

import hashlib
import subprocess
import sys

import httpx
import pytest

from edward.services import embed as embed_service
from edward.services import http_pool
from edward.services.embed import (
    DEFAULT_EMBEDDING_MODEL,
    EMBED_BATCH_SIZE,
    deterministic_embedding,
    generate_embedding,
    generate_embeddings_batch,
)
from edward.services.processor import _perform_job_work


class _RecordingEmbedder:
    def __init__(self):
        self.calls: list[tuple[list[str], int | None]] = []

    def embed(self, texts, batch_size=None):
        texts = list(texts)
        self.calls.append((texts, batch_size))
        for i, _ in enumerate(texts):
            yield [float(i), 1.0, 0.5]


def test_batch_preserves_order_prefix_and_batch_size(monkeypatch):
    monkeypatch.delenv("EDWARD_EMBEDDING_MODEL", raising=False)
    fake = _RecordingEmbedder()
    monkeypatch.setattr(embed_service, "_load_local_embedding_model", lambda model: fake)

    results = generate_embeddings_batch(["a", "b", "c"])

    assert fake.calls == [(["passage: a", "passage: b", "passage: c"], EMBED_BATCH_SIZE)]
    assert [vec[0] for vec, _ in results] == [0.0, 1.0, 2.0]
    assert {model for _, model in results} == {DEFAULT_EMBEDDING_MODEL}


def test_batch_query_prefix_and_empty_input(monkeypatch):
    monkeypatch.delenv("EDWARD_EMBEDDING_MODEL", raising=False)
    fake = _RecordingEmbedder()
    monkeypatch.setattr(embed_service, "_load_local_embedding_model", lambda model: fake)

    assert generate_embeddings_batch([]) == []
    generate_embeddings_batch(["q"], is_query=True)
    assert fake.calls == [(["query: q"], EMBED_BATCH_SIZE)]


def test_batch_matches_single_for_deterministic_model():
    texts = ["alpha beta", "gamma", "delta epsilon zeta"]
    batch = generate_embeddings_batch(texts, model="deterministic-v1")
    singles = [generate_embedding(t, model="deterministic-v1") for t in texts]
    assert batch == singles
    assert batch[0][0] == deterministic_embedding("alpha beta")


def test_batch_rejects_short_model_output(monkeypatch):
    class _ShortEmbedder:
        def embed(self, texts, batch_size=None):
            yield [0.1]

    monkeypatch.setattr(embed_service, "_load_local_embedding_model", lambda m: _ShortEmbedder())
    with pytest.raises(RuntimeError, match="1 vectors for 2 texts"):
        generate_embeddings_batch(["x", "y"], model="custom-model")


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_embed_job_batches_cache_misses_once(monkeypatch):
    """One embed job makes a single model call covering only uncached texts, in order."""
    monkeypatch.setenv("EDWARD_EMBEDDING_MODEL", "deterministic-v1")
    calls: list[list[str]] = []

    def fake_batch(texts, model=None, **kwargs):
        calls.append(list(texts))
        return [([float(len(t)), 0.0], model) for t in texts]

    monkeypatch.setattr(embed_service, "generate_embeddings_batch", fake_batch)

    text = "# Heading\n\nFirst paragraph of text.\n\n## Second\n\nAnother paragraph here."
    chunks = embed_service.chunk_markdown_text(text)
    assert len(chunks) >= 2
    cached_chunk = chunks[0]["text"]
    finding_text = "A finding statement."
    cached_vec = [9.0, 9.0]

    context = {
        "text": text,
        "existing_embeddings": {
            ("resource_chunk", _sha(cached_chunk)): {
                "vector": cached_vec,
                "model": "deterministic-v1",
            }
        },
        "findings": [{"id": "fnd_1", "statement": finding_text}],
    }
    job = {"stage": "embed", "resource_id": "res_1", "capture_id": "cap_1"}

    result = _perform_job_work(None, job, context)

    expected_misses = [c["text"] for c in chunks[1:]] + [text[:1500], finding_text]
    assert calls == [expected_misses]
    assert result["status"] == "completed"
    assert result["chunk_embeddings"][0]["vector"] == cached_vec
    for entry in result["chunk_embeddings"][1:]:
        assert entry["vector"] == [float(len(entry["chunk"]["text"])), 0.0]
    assert result["resource_embedding"]["vector"] == [float(len(text[:1500])), 0.0]
    assert result["finding_embeddings"][0]["finding_id"] == "fnd_1"
    assert result["finding_embeddings"][0]["vector"] == [float(len(finding_text)), 0.0]
    assert result["capture_embedding"] is None


def test_embed_job_fully_cached_skips_model(monkeypatch):
    monkeypatch.setenv("EDWARD_EMBEDDING_MODEL", "deterministic-v1")

    def fail_batch(*args, **kwargs):
        raise AssertionError("model should not run when everything is cached")

    monkeypatch.setattr(embed_service, "generate_embeddings_batch", fail_batch)
    text = "Short standalone capture text."
    context = {
        "text": text,
        "existing_embeddings": {
            ("resource_chunk", _sha(c["text"])): {"vector": [1.0], "model": "deterministic-v1"}
            for c in embed_service.chunk_markdown_text(text)
        }
        | {("cap_1", _sha(text[:1500])): {"vector": [2.0], "model": "deterministic-v1"}},
    }
    result = _perform_job_work(None, {"stage": "embed", "capture_id": "cap_1"}, context)
    assert result["capture_embedding"]["vector"] == [2.0]


def test_embed_job_standalone_capture_without_text_fails(monkeypatch):
    monkeypatch.setenv("EDWARD_EMBEDDING_MODEL", "deterministic-v1")
    result = _perform_job_work(None, {"stage": "embed", "capture_id": "cap_1"}, {"text": ""})
    assert result["status"] == "failed"
    assert result["capture_id"] == "cap_1"


def test_shared_http_client_is_reused_and_reopened():
    http_pool.close_shared_http_client()
    first = http_pool.shared_http_client()
    assert http_pool.shared_http_client() is first
    http_pool.close_shared_http_client()
    assert first.is_closed
    second = http_pool.shared_http_client()
    assert second is not first
    http_pool.close_shared_http_client()


def test_shared_cookie_policy_stores_no_cookies():
    def handler(request):
        return httpx.Response(200, headers={"Set-Cookie": "session=abc; Path=/"}, text="ok")

    with httpx.Client(
        transport=httpx.MockTransport(handler), cookies=http_pool._no_cookie_jar()
    ) as client:
        client.get("https://api.example.com/one")
        assert len(client.cookies.jar) == 0


def test_llm_client_uses_shared_client_when_none_passed(monkeypatch):
    from edward.services.llm import LLMClient

    seen: list[str] = []

    def handler(request):
        seen.append(str(request.url))
        return httpx.Response(200, json={"choices": [{"message": {"content": "hello"}}]})

    mock_client = httpx.Client(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("edward.services.llm.shared_http_client", lambda: mock_client)

    client = LLMClient(
        provider="ollama", base_url="http://localhost:11434/v1", model="m", location="local"
    )
    raw, _ = client.chat_completion([{"role": "user", "content": "hi"}])
    raw2, _ = client.chat_completion([{"role": "user", "content": "again"}])

    assert raw == raw2 == "hello"
    assert seen == ["http://localhost:11434/v1/chat/completions"] * 2
    mock_client.close()


def test_cli_import_does_not_load_pypdf():
    code = "import sys, edward.cli; print('pypdf' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
