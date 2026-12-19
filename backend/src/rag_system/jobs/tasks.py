import asyncio
import hashlib
import logging
from uuid import UUID

from sqlalchemy import text

from rag_system.db.models import Document
from rag_system.db.qdrant_setup import create_qdrant_client
from rag_system.db.session import SessionFactory, engine
from rag_system.ingestion.embedding import EmbeddingRateLimitError
from rag_system.ingestion.parser import (
    IngestionConfigurationError,
    TransformJobFailedError,
    TransformSubmissionUnknownError,
)
from rag_system.ingestion.pipeline import IngestionPipeline
from rag_system.ingestion.reconcile import reconcile_document
from rag_system.jobs.celery_app import app
from rag_system.storage import gcs

logger = logging.getLogger(__name__)


def lock_key(scope: str) -> int:
    return int.from_bytes(hashlib.sha256(scope.encode()).digest()[:8], "big", signed=True)


def enqueue(document_id: UUID) -> None:
    ingest_document.delay(str(document_id))


async def run(document_id: UUID) -> None:
    async with SessionFactory() as session:
        document = await session.get(Document, document_id)
        if not document or document.status == "indexed" or not document.object_name:
            return
        scope = document.scope
    # The same scope lock is used by deletion. It serializes shared chunk updates.
    async with engine.connect() as connection:
        await connection.execute(text("SELECT pg_advisory_lock(:key)"), {"key": lock_key(scope)})
        try:
            async with SessionFactory() as session:
                document = await session.get(Document, document_id)
                if not document or document.status == "indexed" or not document.object_name:
                    return
                object_name, generation = document.object_name, document.object_generation
            try:
                async with SessionFactory() as session:
                    qdrant = create_qdrant_client()
                    try:
                        await reconcile_document(session, qdrant, document_id)
                    finally:
                        await qdrant.close()
                content = await asyncio.to_thread(gcs.download, object_name, generation)
                await IngestionPipeline().ingest(document_id, content)
            except Exception as exc:
                async with SessionFactory() as session:
                    document = await session.get(Document, document_id)
                    if document and document.status != "indexed":
                        document.status = "failed"
                        document.error_message = type(exc).__name__
                        await session.commit()
                raise
        finally:
            await connection.execute(text("SELECT pg_advisory_unlock(:key)"), {"key": lock_key(scope)})


@app.task(bind=True, max_retries=3, name="rag.ingest_document")
def ingest_document(self, document_id: str) -> None:
    try:
        asyncio.run(run(UUID(document_id)))
    except (
        EmbeddingRateLimitError,
        IngestionConfigurationError,
        TransformJobFailedError,
        TransformSubmissionUnknownError,
    ):
        logger.exception("Ingestion failed for %s; automatic resubmission was stopped", document_id)
        raise
    except Exception as exc:
        logger.exception("Ingestion failed for %s", document_id)
        if self.request.retries < self.max_retries:
            async def mark_pending():
                async with SessionFactory() as session:
                    document = await session.get(Document, UUID(document_id))
                    if document and document.status == "failed":
                        document.status = "pending"
                        await session.commit()
            asyncio.run(mark_pending())
        raise self.retry(exc=exc, countdown=30 * (2 ** self.request.retries))
