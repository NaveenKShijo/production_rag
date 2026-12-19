import asyncio
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any
from uuid import UUID, uuid4

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Query,
    Response,
    UploadFile,
    status,
)
from pydantic import BaseModel, ConfigDict, field_validator
from qdrant_client import AsyncQdrantClient, models
from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from rag_system.api.auth import browser_scope
from rag_system.config import get_settings
from rag_system.db.models import ChunkHash, Document
from rag_system.db.qdrant_setup import create_qdrant_client
from rag_system.db.session import get_session
from rag_system.ingestion.pipeline import IngestionPipeline, sha256_hex
from rag_system.ingestion.reconcile import reconcile_document
from rag_system.jobs.tasks import enqueue, lock_key
from rag_system.storage import gcs

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/documents", tags=["documents"])
_ALLOWED_SUFFIXES = {".pdf", ".docx", ".txt"}


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    filename: str
    status: str
    error_message: str | None
    created_at: datetime
    scope: str

    @field_validator("scope")
    @classmethod
    def public_scope(cls, value: str) -> str:
        return "shared" if value == "shared" else "private"


class UploadResponse(DocumentResponse):
    duplicate_file: bool = False


@router.post("/upload", response_model=UploadResponse)
async def upload_document(
    response: Response,
    file: Annotated[UploadFile, File()],
    session: Annotated[AsyncSession, Depends(get_session)],
    scope: Annotated[str, Depends(browser_scope)],
) -> UploadResponse:
    filename = (file.filename or "upload").replace("\\", "/").rsplit("/", 1)[-1]
    if Path(filename).suffix.casefold() not in _ALLOWED_SUFFIXES:
        raise HTTPException(status_code=415, detail="Only PDF, DOCX, and TXT files are supported")
    content = await file.read(get_settings().max_upload_bytes + 1)
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    if len(content) > get_settings().max_upload_bytes:
        raise HTTPException(status_code=413, detail="Document exceeds the upload size limit")
    file_hash = sha256_hex(scope.encode() + b"\0" + content)
    existing = await session.scalar(select(Document).where(Document.file_hash == file_hash))
    if existing:
        response.status_code = 200
        return UploadResponse.model_validate(existing).model_copy(update={"duplicate_file": True})
    document_id = uuid4()
    object_name = f"uploads/{scope}/{document_id}"
    try:
        await asyncio.to_thread(gcs.upload, object_name, content, file.content_type)
    except Exception as exc:
        raise HTTPException(status_code=503, detail="Document storage is unavailable") from exc
    document = Document(
        id=document_id, scope=scope, object_name=object_name, filename=filename,
        file_hash=file_hash, status="pending",
        metadata_json={"content_type": file.content_type, "file_size": len(content)},
    )
    session.add(document)
    try:
        await session.commit()
        await session.refresh(document)
    except IntegrityError:
        await session.rollback()
        await asyncio.to_thread(gcs.delete, object_name)
        existing = await session.scalar(select(Document).where(Document.file_hash == file_hash))
        if existing is None:
            raise HTTPException(status_code=503, detail="Could not register this upload")
        response.status_code = 200
        return UploadResponse.model_validate(existing).model_copy(update={"duplicate_file": True})
    except SQLAlchemyError as exc:
        await session.rollback()
        await asyncio.to_thread(gcs.delete, object_name)
        raise HTTPException(status_code=503, detail="Document metadata could not be stored") from exc
    try:
        await asyncio.to_thread(enqueue, document.id)
        document.queued_at = datetime.now(UTC)
        await session.commit()
    except Exception:
        # The maintenance command republishes pending documents after broker recovery.
        logger.exception("Could not queue document %s; it remains pending", document.id)
    response.status_code = 202
    return UploadResponse.model_validate(document)


@router.get("", response_model=list[DocumentResponse])
async def list_documents(
    session: Annotated[AsyncSession, Depends(get_session)],
    scope: Annotated[str, Depends(browser_scope)],
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
) -> list[Document]:
    result = await session.scalars(
        select(Document).where(Document.scope.in_(["shared", scope])).order_by(Document.created_at.desc()).offset(offset).limit(limit)
    )
    return list(result.all())


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    session: Annotated[AsyncSession, Depends(get_session)],
    document_id: UUID,
    scope: Annotated[str, Depends(browser_scope)],
) -> Response:
    return await delete_owned_document(session, document_id, scope)


async def delete_owned_document(session: AsyncSession, document_id: UUID, scope: str) -> Response:
    await session.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": lock_key(scope)})
    document = await session.get(Document, document_id)
    if document is None or document.scope != scope:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")

    chunk_rows = (
        await session.scalars(
            select(ChunkHash).where(ChunkHash.source_document_ids.contains([str(document_id)]))
        )
    ).all()
    qdrant: AsyncQdrantClient | None = create_qdrant_client()
    collection = get_settings().qdrant_collection
    old_payloads: dict[UUID, dict[str, Any]] = {}
    deleted_points: list[Any] = []
    try:
        await reconcile_document(session, qdrant, document_id)
        for chunk_row in chunk_rows:
            remaining_ids = [
                source_id
                for source_id in chunk_row.source_document_ids
                if source_id != str(document_id)
            ]
            point_id = chunk_row.qdrant_point_id
            point = None
            if qdrant:
                retrieved = await qdrant.retrieve(
                    collection_name=collection,
                    ids=[point_id],
                    with_payload=True,
                    with_vectors=True,
                )
                point = retrieved[0] if retrieved else None

            if not remaining_ids:
                if point and qdrant:
                    deleted_points.append(point)
                    await qdrant.delete(
                        collection_name=collection,
                        points_selector=models.PointIdsList(points=[point_id]),
                        wait=True,
                    )
                await session.delete(chunk_row)
                continue

            chunk_row.source_document_ids = remaining_ids
            if point and qdrant:
                old_payload = dict(point.payload or {})
                old_payloads[point_id] = old_payload
                refs = [
                    ref
                    for ref in old_payload.get("source_refs", [])
                    if ref.get("document_id") != str(document_id)
                ]
                await qdrant.overwrite_payload(
                    collection_name=collection,
                    points=[point_id],
                    payload=IngestionPipeline._payload(
                        chunk_row.chunk_hash,
                        refs,
                        text=old_payload.get("text", ""),
                    ),
                    wait=True,
                )

        if document.object_name:
            await asyncio.to_thread(gcs.delete, document.object_name)
        await session.delete(document)
        await session.commit()
    except Exception as exc:
        await session.rollback()
        if qdrant:
            for point_id, payload in old_payloads.items():
                await qdrant.overwrite_payload(
                    collection_name=collection,
                    points=[point_id],
                    payload=payload,
                    wait=True,
                )
            for point in deleted_points:
                await qdrant.upsert(
                    collection_name=collection,
                    points=[
                        models.PointStruct(id=point.id, vector=point.vector, payload=point.payload)
                    ],
                    wait=True,
                )
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Document deletion could not be completed",
        ) from exc
    finally:
        if qdrant:
            await qdrant.close()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
