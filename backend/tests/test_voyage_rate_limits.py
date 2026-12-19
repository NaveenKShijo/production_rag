import json
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from pydantic import SecretStr

from rag_system.ingestion import embedding
from rag_system.ingestion.embedding import EmbeddingRateLimitError, VoyageEmbeddingClient


def settings(**overrides):
    values = {
        "voyage_api_key": SecretStr("test-key"),
        "voyage_api_url": "https://voyage.test/v1/embeddings",
        "voyage_embedding_model": "voyage-3",
        "voyage_embedding_batch_size": 2,
        "voyage_embedding_batch_delay_seconds": 0.0,
        "voyage_embedding_rate_limit_retries": 2,
        "qdrant_dense_vector_size": 2,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.asyncio
async def test_retries_only_rate_limited_batch_and_honors_retry_after(monkeypatch):
    calls = []
    sleeps = []

    def handle(request):
        batch = json.loads(request.content)["input"]
        calls.append(batch)
        if calls == [["a", "b"], ["c", "d"]]:
            return httpx.Response(
                429, headers={"retry-after": "7"},
                json={"detail": "Tokens per minute limit exceeded"},
            )
        return httpx.Response(200, json={
            "data": [
                {"index": index, "embedding": [float(ord(text)), 0.0]}
                for index, text in enumerate(batch)
            ]
        })

    async def sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(embedding, "get_settings", lambda: settings(
        voyage_embedding_batch_delay_seconds=0.2
    ))
    monkeypatch.setattr(embedding.asyncio, "sleep", sleep)
    monkeypatch.setattr(embedding.random, "uniform", lambda a, b: 0.0)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        vectors = await VoyageEmbeddingClient(client).embed_documents(["a", "b", "c", "d"])

    assert calls == [["a", "b"], ["c", "d"], ["c", "d"]]
    assert sleeps == [0.2, 7.0]
    assert [vector[0] for vector in vectors] == [97, 98, 99, 100]


@pytest.mark.asyncio
async def test_persistent_rate_limit_stops_after_bounded_retries(monkeypatch):
    attempts = []
    sleeps = []

    def handle(request):
        attempts.append(request)
        return httpx.Response(429, json={"detail": "Requests per minute limit exceeded"})

    async def sleep(seconds):
        sleeps.append(seconds)

    monkeypatch.setattr(embedding, "get_settings", settings)
    monkeypatch.setattr(embedding.asyncio, "sleep", sleep)
    monkeypatch.setattr(embedding.random, "uniform", lambda a, b: 0.0)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(EmbeddingRateLimitError, match="requests per minute"):
            await VoyageEmbeddingClient(client).embed_documents(["a"])
    assert len(attempts) == 3
    assert sleeps == [5.0, 10.0]


@pytest.mark.asyncio
async def test_query_rate_limit_fails_without_long_ingestion_backoff(monkeypatch):
    attempts = []

    def handle(request):
        attempts.append(request)
        return httpx.Response(429)

    monkeypatch.setattr(embedding, "get_settings", settings)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        with pytest.raises(EmbeddingRateLimitError):
            await VoyageEmbeddingClient(client).embed_query("question")
    assert len(attempts) == 1


def test_celery_does_not_restart_document_after_embedding_retries_exhaust(monkeypatch):
    from rag_system.jobs import tasks

    async def fail(_):
        raise EmbeddingRateLimitError("rate limited")

    monkeypatch.setattr(tasks, "run", fail)
    monkeypatch.setattr(tasks.ingest_document, "retry", lambda **kwargs: pytest.fail("retried"))
    with pytest.raises(EmbeddingRateLimitError):
        tasks.ingest_document.run(str(uuid4()))
