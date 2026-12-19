from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from pydantic import SecretStr

from rag_system.ingestion import embedding
from rag_system.ingestion.embedding import VoyageEmbeddingClient
from rag_system.retrieval import reranker, search
from rag_system.retrieval.reranker import VoyageReranker
from rag_system.retrieval.search import HybridSearch
from rag_system.retrieval.service import QueryService, hydrate_parents
from rag_system.retrieval.types import RankedChild, RetrievedChild


@pytest.mark.asyncio
async def test_hybrid_search_uses_one_rrf_query_with_dense_sparse_prefetch_and_filter(monkeypatch):
    document_id = uuid4()
    point_id = uuid4()
    qdrant = SimpleNamespace(
        query_points=AsyncMock(
            return_value=SimpleNamespace(
                points=[
                    SimpleNamespace(
                        id=point_id,
                        score=0.72,
                        payload={
                            "text": "A supported child passage.",
                            "source_refs": [
                                {"document_id": str(document_id), "parent_id": str(uuid4())},
                                {"document_id": str(uuid4()), "parent_id": str(uuid4())},
                            ],
                        },
                    )
                ]
            )
        )
    )
    embedder = SimpleNamespace(embed_query=AsyncMock(return_value=[0.1, 0.2]))
    monkeypatch.setattr(search, "get_settings", lambda: SimpleNamespace(qdrant_collection="rag_chunks"))

    results = await HybridSearch(qdrant, embedder).search("annual revenue", [document_id])

    assert len(results) == 1
    assert results[0].point_id == str(point_id)
    assert [ref["document_id"] for ref in results[0].payload["source_refs"]] == [
        str(document_id)
    ]
    embedder.embed_query.assert_awaited_once_with("annual revenue")
    qdrant.query_points.assert_awaited_once()
    request = qdrant.query_points.await_args.kwargs
    assert request["limit"] == 50
    assert request["query"].fusion == search.models.Fusion.RRF
    assert len(request["prefetch"]) == 2
    assert {prefetch.using for prefetch in request["prefetch"]} == {"dense", "bm25"}
    dense = next(prefetch for prefetch in request["prefetch"] if prefetch.using == "dense")
    sparse = next(prefetch for prefetch in request["prefetch"] if prefetch.using == "bm25")
    assert dense.query == [0.1, 0.2]
    assert sparse.query.text == "annual revenue"
    assert sparse.query.model == "Qdrant/bm25"
    assert request["query_filter"].must[0].key == "document_id"
    assert all(prefetch.filter.must[0].key == "document_id" for prefetch in request["prefetch"])


@pytest.mark.asyncio
async def test_voyage_reranker_sorts_scores_and_limits_to_top_five(monkeypatch):
    settings = SimpleNamespace(
        voyage_api_key=SecretStr("test-key"),
        voyage_rerank_api_url="https://voyage.test/v1/rerank",
        voyage_rerank_model="rerank-2",
    )
    monkeypatch.setattr(reranker, "get_settings", lambda: settings)
    candidates = [
        RetrievedChild(str(index), f"candidate {index}", 0.1, {}) for index in range(7)
    ]
    response = SimpleNamespace(
        is_error=False,
        json=lambda: {
            "data": [
                {"index": index, "relevance_score": 0.9 - index * 0.1}
                for index in range(7)
            ]
        },
    )
    client = SimpleNamespace(post=AsyncMock(return_value=response))

    ranked = await VoyageReranker(client).rerank("query", candidates)

    assert [result.child.point_id for result in ranked] == ["0", "1", "2", "3", "4"]
    assert ranked[0].score == pytest.approx(0.9)
    payload = client.post.await_args.kwargs["json"]
    assert payload["model"] == "rerank-2"
    assert payload["top_k"] == 5
    assert payload["documents"] == [candidate.text for candidate in candidates]


@pytest.mark.asyncio
async def test_voyage_query_embedding_uses_query_input_type(monkeypatch):
    import httpx

    requests = []

    def handler(request):
        import json

        requests.append(json.loads(request.content))
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [0.5] * 1024}]})

    monkeypatch.setattr(
        embedding,
        "get_settings",
        lambda: SimpleNamespace(
            voyage_api_key=SecretStr("test-key"),
            voyage_api_url="https://voyage.test/v1/embeddings",
            voyage_embedding_model="voyage-3",
            voyage_embedding_batch_size=32,
            voyage_embedding_batch_delay_seconds=0.0,
            voyage_embedding_rate_limit_retries=5,
            qdrant_dense_vector_size=1024,
        ),
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        vector = await VoyageEmbeddingClient(client).embed_query("question")
    finally:
        await client.aclose()

    assert vector == [0.5] * 1024
    assert requests == [
        {"input": ["question"], "model": "voyage-3", "input_type": "query"}
    ]


@pytest.mark.asyncio
async def test_query_service_abstains_before_generation_when_nothing_meets_threshold(monkeypatch):
    candidate = RetrievedChild("point", "weakly related passage", 0.5, {})
    reranker_mock = SimpleNamespace(
        rerank=AsyncMock(return_value=[RankedChild(candidate, 0.34)])
    )
    generator = SimpleNamespace(generate=AsyncMock())
    rewriter = SimpleNamespace(rewrite=AsyncMock(return_value="query"))
    search_client = SimpleNamespace(search=AsyncMock(return_value=[candidate]))
    session = SimpleNamespace(execute=AsyncMock())
    monkeypatch.setattr("rag_system.retrieval.service.get_settings", lambda: SimpleNamespace(rerank_threshold=0.35))

    result = await QueryService(
        session,
        search=search_client,
        reranker=reranker_mock,
        generator=generator,
        rewriter=rewriter,
    ).query("query")

    assert result.abstained is True
    assert result.citations == ()
    assert "do not contain enough information" in result.answer
    session.execute.assert_not_awaited()
    generator.generate.assert_not_awaited()


@pytest.mark.asyncio
async def test_parent_hydration_deduplicates_and_preserves_rerank_order():
    document_id, parent_id = uuid4(), uuid4()
    document = SimpleNamespace(id=document_id, filename="annual.pdf")
    parent = SimpleNamespace(
        id=parent_id,
        document_id=document_id,
        page_number=4,
        section_title="Revenue",
        content="Full parent passage with the supporting fact.",
    )
    result = SimpleNamespace(all=lambda: [(parent, document)])
    session = SimpleNamespace(execute=AsyncMock(return_value=result))
    ranked = [
        RankedChild(
            RetrievedChild(
                "one",
                "child one",
                0.8,
                {"source_refs": [{"document_id": str(document_id), "parent_id": str(parent_id)}]},
            ),
            0.91,
        ),
        RankedChild(
            RetrievedChild(
                "two",
                "child two",
                0.7,
                {"source_refs": [{"document_id": str(document_id), "parent_id": str(parent_id)}]},
            ),
            0.88,
        ),
    ]

    passages = await hydrate_parents(session, ranked)

    assert len(passages) == 1
    assert passages[0].content == parent.content
    assert passages[0].score == pytest.approx(0.91)
    assert passages[0].snippet == "child one"
    session.execute.assert_awaited_once()
