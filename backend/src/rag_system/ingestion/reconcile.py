"""Remove uncommitted Qdrant references left by an interrupted ingestion."""
from uuid import UUID

from qdrant_client import models
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from rag_system.config import get_settings
from rag_system.db.models import ChunkHash
from rag_system.ingestion.pipeline import IngestionPipeline


async def reconcile_document(session: AsyncSession, qdrant, document_id) -> None:
    collection = get_settings().qdrant_collection
    document_id = str(document_id)
    query = models.Filter(must=[models.FieldCondition(
        key="document_id", match=models.MatchValue(value=document_id)
    )])
    offset = None
    while True:
        points, offset = await qdrant.scroll(
            collection_name=collection, scroll_filter=query, limit=128, offset=offset,
            with_payload=True, with_vectors=False,
        )
        for point in points:
            payload = dict(point.payload or {})
            row = await session.scalar(select(ChunkHash).where(ChunkHash.qdrant_point_id == UUID(str(point.id))))
            if row and document_id in row.source_document_ids:
                continue
            refs = [ref for ref in payload.get("source_refs", []) if ref.get("document_id") != document_id]
            if refs:
                await qdrant.overwrite_payload(
                    collection_name=collection, points=[point.id],
                    payload=IngestionPipeline._payload(payload.get("chunk_hash", ""), refs,
                                                       text=payload.get("text", "")), wait=True,
                )
            else:
                await qdrant.delete(collection_name=collection,
                                    points_selector=models.PointIdsList(points=[point.id]), wait=True)
        if offset is None:
            return
