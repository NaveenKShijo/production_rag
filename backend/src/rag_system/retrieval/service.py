from dataclasses import dataclass
from uuid import UUID

import httpx
from qdrant_client import AsyncQdrantClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from rag_system.config import get_settings
from rag_system.db.models import Document, ParentChunk
from rag_system.db.qdrant_setup import create_qdrant_client
from rag_system.generation.client import GroqChatClient
from rag_system.generation.generator import (
    ABSTENTION_MESSAGE,
    GenerationResult,
    GroundedGenerator,
)
from rag_system.ingestion.embedding import VoyageEmbeddingClient
from rag_system.observability.tracing import observation
from rag_system.retrieval.reranker import VoyageReranker
from rag_system.retrieval.rewriter import QueryRewriter
from rag_system.retrieval.search import HybridSearch
from rag_system.retrieval.types import HydratedPassage, RankedChild


@dataclass(frozen=True, slots=True)
class QueryCitation:
    doc_id: int
    filename: str
    page_number: int | None
    section_title: str | None
    snippet: str
    score: float


@dataclass(frozen=True, slots=True)
class QueryResult:
    answer: str
    abstained: bool
    citations: tuple[QueryCitation, ...]
    contexts: tuple[str, ...] = ()


class QueryService:
    """Orchestrate rewrite, hybrid retrieval, reranking, hydration, and generation."""

    def __init__(
        self,
        session: AsyncSession,
        *,
        search: HybridSearch | None = None,
        reranker: VoyageReranker | None = None,
        generator: GroundedGenerator | None = None,
        rewriter: QueryRewriter | None = None,
        qdrant_client: AsyncQdrantClient | None = None,
    ) -> None:
        self.session = session
        self.search = search
        self.reranker = reranker
        self.generator = generator
        self.rewriter = rewriter
        self.qdrant_client = qdrant_client

    async def query(
        self,
        query: str,
        *,
        chat_history: list[dict[str, str]] | None = None,
        document_ids: list[UUID] | None = None,
    ) -> QueryResult:
        with observation(
            "query_pipeline",
            input={"query": query, "chat_history": chat_history},
            metadata={"document_filter_count": len(document_ids or [])},
        ) as trace:
            result = await self._query(query, chat_history=chat_history, document_ids=document_ids)
            trace.update(
                output={"answer": result.answer, "abstained": result.abstained},
                metadata={"citation_count": len(result.citations)},
            )
            return result

    async def _query(
        self,
        query: str,
        *,
        chat_history: list[dict[str, str]] | None,
        document_ids: list[UUID] | None,
    ) -> QueryResult:
        owns_qdrant = self.search is None and self.qdrant_client is None
        qdrant = self.qdrant_client
        needs_http_client = any(
            dependency is None
            for dependency in (self.search, self.reranker, self.generator, self.rewriter)
        )
        http_client = httpx.AsyncClient(timeout=90.0) if needs_http_client else None
        try:
            if self.search is None:
                qdrant = qdrant or create_qdrant_client()
                search = HybridSearch(qdrant, VoyageEmbeddingClient(http_client))
            else:
                search = self.search

            llm = (
                GroqChatClient(http_client)
                if self.generator is None or self.rewriter is None
                else None
            )
            if (self.generator is None or self.rewriter is None) and llm is None:
                raise RuntimeError("Default generation client was not initialized")
            rewriter = self.rewriter or QueryRewriter(llm)
            generator = self.generator or GroundedGenerator(llm)
            reranker = self.reranker or VoyageReranker(http_client)

            with observation(
                "query_rewrite", input={"query": query, "chat_history": chat_history}
            ) as span:
                standalone_query = await rewriter.rewrite(query, chat_history)
                span.update(output={"rewritten_query": standalone_query})

            with observation("qdrant_hybrid_retrieval", input={"query": standalone_query}) as span:
                candidates = await search.search(standalone_query, document_ids)
                span.update(
                    output={
                        "candidate_count": len(candidates),
                        "candidates": [
                            {"point_id": item.point_id, "score": item.score} for item in candidates
                        ],
                    }
                )

            with observation(
                "voyage_reranking",
                input={"query": standalone_query, "candidate_count": len(candidates)},
            ) as span:
                ranked = await reranker.rerank(standalone_query, candidates, top_k=5)
                span.update(
                    output=[
                        {"point_id": item.child.point_id, "score": item.score} for item in ranked
                    ]
                )
            threshold = get_settings().rerank_threshold
            qualifying = [result for result in ranked if result.score >= threshold]
            if not qualifying:
                return _abstention(reason="rerank_threshold", threshold=threshold)

            passages = await hydrate_parents(self.session, qualifying, document_ids)
            if not passages:
                return _abstention(reason="no_hydrated_passages", threshold=threshold)

            generated = await generator.generate(standalone_query, passages)
            return _to_query_result(generated, passages)
        finally:
            try:
                if owns_qdrant and qdrant is not None:
                    await qdrant.close()
            finally:
                if http_client is not None:
                    await http_client.aclose()


async def hydrate_parents(
    session: AsyncSession,
    ranked: list[RankedChild],
    document_ids: list[UUID] | None = None,
) -> list[HydratedPassage]:
    """Fetch one best source parent per ranked child and deduplicate parent IDs."""
    allowed_document_ids = {str(document_id) for document_id in document_ids or []}
    source_order: dict[UUID, tuple[UUID, float, str]] = {}
    for result in ranked:
        refs = result.child.payload.get("source_refs", [])
        if not isinstance(refs, list):
            continue
        valid_refs: list[tuple[UUID, UUID]] = []
        for ref in refs:
            if not isinstance(ref, dict):
                continue
            document_id, parent_id = ref.get("document_id"), ref.get("parent_id")
            try:
                parsed_document_id = UUID(str(document_id))
                parsed_parent_id = UUID(str(parent_id))
            except (ValueError, TypeError, AttributeError):
                continue
            if allowed_document_ids and str(parsed_document_id) not in allowed_document_ids:
                continue
            valid_refs.append((parsed_document_id, parsed_parent_id))
        if not valid_refs:
            continue
        document_id, parent_id = valid_refs[0]
        previous = source_order.get(parent_id)
        if previous is None or result.score > previous[1]:
            source_order[parent_id] = (document_id, result.score, result.child.text)

    if not source_order:
        return []
    statement = (
        select(ParentChunk, Document)
        .join(Document, Document.id == ParentChunk.document_id)
        .where(ParentChunk.id.in_(list(source_order)))
    )
    rows = (await session.execute(statement)).all()
    passages_by_id = {
        parent.id: HydratedPassage(
            parent_id=parent.id,
            document_id=document.id,
            filename=document.filename,
            page_number=parent.page_number,
            section_title=parent.section_title,
            content=parent.content,
            score=source_order[parent.id][1],
            snippet=source_order[parent.id][2],
        )
        for parent, document in rows
        if parent.id in source_order and parent.document_id == source_order[parent.id][0]
    }
    return [passages_by_id[parent_id] for parent_id in source_order if parent_id in passages_by_id]


def _to_query_result(
    generated: GenerationResult,
    passages: list[HydratedPassage],
) -> QueryResult:
    if generated.abstained:
        return _abstention(
            reason=generated.abstention_reason or "generator_abstained",
            threshold=get_settings().rerank_threshold,
            contexts=passages,
        )
    citations = tuple(
        QueryCitation(
            doc_id=doc_id,
            filename=passage.filename,
            page_number=passage.page_number,
            section_title=passage.section_title,
            snippet=passage.snippet or passage.content[:500],
            score=passage.score,
        )
        for doc_id, passage in enumerate(passages, start=1)
        if doc_id in generated.cited_doc_ids
    )
    if not citations:
        return _abstention(
            reason="missing_valid_citations",
            threshold=get_settings().rerank_threshold,
            contexts=passages,
        )
    with observation("abstention_decision", input={"decision": "grounded_answer"}) as span:
        span.update(
            output={"abstained": False},
            metadata={"reason": "grounded_answer_with_citations"},
        )
    return QueryResult(
        generated.answer, False, citations, tuple(passage.content for passage in passages)
    )


def _abstention(
    *,
    reason: str,
    threshold: float,
    contexts: list[HydratedPassage] | None = None,
) -> QueryResult:
    with observation("abstention_decision", input={"reason": reason}) as span:
        span.update(
            output={"abstained": True},
            metadata={"reason": reason, "threshold": threshold},
        )
    return QueryResult(
        ABSTENTION_MESSAGE,
        True,
        (),
        tuple(passage.content for passage in contexts or []),
    )
