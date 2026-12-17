from datetime import datetime
from pathlib import Path
from typing import Annotated, Any
from uuid import UUID

from fastapi import (
    APIRouter,
    BackgroundTasks,
    Depends,
    File,
    HTTPException,
    Query,
    Response,
    UploadFile,
    status,
)
from pydantic import BaseModel, ConfigDict
from qdrant_client import AsyncQdrantClient, models
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from rag_system.config import get_settings
from rag_system.db.models import ChunkHash, Document
from rag_system.db.qdrant_setup import create_qdrant_client
from rag_system.db.session import get_session
from rag_system.ingestion.pipeline import IngestionPipeline, sha256_hex

router = APIRouter(prefix="/api/v1/documents", tags=["documents"])
_ALLOWED_SUFFIXES = {".pdf", ".docx", ".txt"}


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: UUID
    filename: str
    status: str
    error_message: str | None
    created_at: datetime


class UploadResponse(DocumentResponse):
    duplicate_file: bool = False


async def run_ingestion(document_id: UUID, content: bytes) -> None:
    await IngestionPipeline().ingest(document_id, content)


@router.post("/upload", response_model=UploadResponse)
async def upload_document(
    response: Response,
    background_tasks: BackgroundTasks,
    file: Annotated[UploadFile, File()],
    session: Annotated[AsyncSession, Depends(get_session)],
) -> UploadResponse:
    filename = (file.filename or "upload").replace("\\", "/").rsplit("/", 1)[-1]
    if Path(filename).suffix.casefold() not in _ALLOWED_SUFFIXES:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail="Only PDF, DOCX, and TXT files are supported",
        )
    content = await file.read()
    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty",
        )

    file_hash = sha256_hex(content)
    existing = await session.scalar(select(Document).where(Document.file_hash == file_hash))
    if existing:
        response.status_code = status.HTTP_200_OK
        return UploadResponse.model_validate(existing, from_attributes=True).model_copy(
            update={"duplicate_file": True}
        )

    document = Document(
        filename=filename,
        file_hash=file_hash,
        status="pending",
        metadata_json={"content_type": file.content_type, "file_size": len(content)},
    )
    session.add(document)
    try:
        await session.commit()
        await session.refresh(document)
    except IntegrityError:
        await session.rollback()
        existing = await session.scalar(select(Document).where(Document.file_hash == file_hash))
        if existing is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Could not safely register this upload",
            )
        response.status_code = status.HTTP_200_OK
        return UploadResponse.model_validate(existing, from_attributes=True).model_copy(
            update={"duplicate_file": True}
        )
    except SQLAlchemyError as exc:
        await session.rollback()
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Document metadata could not be stored",
        ) from exc

    response.status_code = status.HTTP_202_ACCEPTED
    background_tasks.add_task(run_ingestion, document.id, content)
    return UploadResponse.model_validate(document, from_attributes=True)


@router.get("", response_model=list[DocumentResponse])
async def list_documents(
    session: Annotated[AsyncSession, Depends(get_session)],
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
) -> list[Document]:
    result = await session.scalars(
        select(Document).order_by(Document.created_at.desc()).offset(offset).limit(limit)
    )
    return list(result.all())


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    session: Annotated[AsyncSession, Depends(get_session)],
    document_id: UUID,
) -> Response:
    document = await session.get(Document, document_id)
    if document is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")

    chunk_rows = (
        await session.scalars(
            select(ChunkHash).where(ChunkHash.source_document_ids.contains([str(document_id)]))
        )
    ).all()
    qdrant: AsyncQdrantClient | None = create_qdrant_client() if chunk_rows else None
    collection = get_settings().qdrant_collection
    old_payloads: dict[UUID, dict[str, Any]] = {}
    deleted_points: list[Any] = []
    try:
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
