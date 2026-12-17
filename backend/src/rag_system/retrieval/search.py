from uuid import UUID

from qdrant_client import AsyncQdrantClient, models

from rag_system.config import get_settings
from rag_system.ingestion.embedding import VoyageEmbeddingClient
from rag_system.retrieval.types import RetrievedChild

PREFETCH_LIMIT = 50
FUSED_CANDIDATE_LIMIT = 50


class HybridSearch:
    def __init__(
        self,
        qdrant: AsyncQdrantClient,
        embedder: VoyageEmbeddingClient | None = None,
    ) -> None:
        self.qdrant = qdrant
        self.embedder = embedder or VoyageEmbeddingClient()

    async def search(
        self,
        query: str,
        document_ids: list[UUID] | None = None,
    ) -> list[RetrievedChild]:
        query_vector = await self.embedder.embed_query(query)
        query_filter = None
        if document_ids:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchAny(any=[str(document_id) for document_id in document_ids]),
                    )
                ]
            )
        prefetch = [
            models.Prefetch(
                query=query_vector,
                using="dense",
                limit=PREFETCH_LIMIT,
                filter=query_filter,
            ),
            models.Prefetch(
                query=models.Document(text=query, model="Qdrant/bm25"),
                using="bm25",
                limit=PREFETCH_LIMIT,
                filter=query_filter,
            ),
        ]

        response = await self.qdrant.query_points(
            collection_name=get_settings().qdrant_collection,
            prefetch=prefetch,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            query_filter=query_filter,
            limit=FUSED_CANDIDATE_LIMIT,
            with_payload=True,
            with_vectors=False,
        )
        selected_ids = {str(document_id) for document_id in document_ids or []}
        children: list[RetrievedChild] = []
        for point in response.points:
            payload = dict(point.payload or {})
            text = payload.get("text")
            if not isinstance(text, str) or not text.strip():
                continue
            references = payload.get("source_refs")
            if not isinstance(references, list):
                references = []
            references = [reference for reference in references if isinstance(reference, dict)]
            if selected_ids:
                references = [
                    reference
                    for reference in references
                    if str(reference.get("document_id")) in selected_ids
                ]
                if not references:
                    continue
                payload["source_refs"] = references
            children.append(
                RetrievedChild(
                    point_id=str(point.id),
                    text=text,
                    score=float(point.score or 0.0),
                    payload=payload,
                )
            )
        return children
