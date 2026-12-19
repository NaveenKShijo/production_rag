import asyncio
import hashlib
import logging
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID, uuid4

from qdrant_client import AsyncQdrantClient, models
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker

from rag_system.config import get_settings
from rag_system.db.models import ChunkHash, Document, ParentChunk
from rag_system.db.qdrant_setup import create_qdrant_client
from rag_system.db.session import SessionFactory
from rag_system.ingestion.chunker import build_child_chunks, build_parent_chunks
from rag_system.ingestion.embedding import VoyageEmbeddingClient
from rag_system.ingestion.normalization import clean_elements, normalized_document_text
from rag_system.ingestion.parser import UnstructuredParser
from rag_system.ingestion.pii import PiiRedactor
from rag_system.ingestion.types import ChildDraft, ParsedElement

logger = logging.getLogger(__name__)


@dataclass
class QdrantMutationLedger:
    previous_payloads: dict[UUID, dict[str, Any]] = field(default_factory=dict)
    new_point_ids: set[UUID] = field(default_factory=set)


def sha256_hex(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


class IngestionPipeline:
    def __init__(
        self,
        parser: UnstructuredParser | None = None,
        redactor: PiiRedactor | None = None,
        embedder: VoyageEmbeddingClient | None = None,
        session_factory: async_sessionmaker | None = None,
        qdrant_factory=create_qdrant_client,
    ) -> None:
        self.parser = parser or UnstructuredParser()
        self.redactor = redactor or PiiRedactor()
        self.embedder = embedder or VoyageEmbeddingClient()
        self.session_factory = session_factory or SessionFactory
        self.qdrant_factory = qdrant_factory

    async def ingest(self, document_id: UUID, content: bytes) -> None:
        ledger = QdrantMutationLedger()
        qdrant: AsyncQdrantClient | None = None
        async with self.session_factory() as session:
            document = await session.get(Document, document_id)
            if document is None:
                return
            document.status = "processing"
            document.error_message = None
            await session.commit()

            try:
                async def save_transform_job(job):
                    metadata = dict(document.metadata_json or {})
                    if job is None:
                        metadata.pop("unstructured_transform_job", None)
                    else:
                        metadata["unstructured_transform_job"] = job
                    document.metadata_json = metadata
                    await session.commit()

                elements = clean_elements(await self.parser.parse(
                    document.filename,
                    content,
                    saved_job=(document.metadata_json or {}).get("unstructured_transform_job"),
                    save_job=save_transform_job,
                ))
                raw_document_text = normalized_document_text(elements)
                if not raw_document_text:
                    raise ValueError("Document parsing produced no usable text")
                document.content_hash = sha256_hex(
                    (document.scope + "\0" + raw_document_text).encode("utf-8")
                )

                duplicate = await session.scalar(
                    select(Document)
                    .where(
                        Document.content_hash == document.content_hash,
                        Document.scope == document.scope,
                        Document.status == "indexed",
                        Document.id != document.id,
                    )
                    .limit(1)
                )
                qdrant = self.qdrant_factory()
                if duplicate:
                    await self._link_duplicate_content(
                        session=session,
                        qdrant=qdrant,
                        document=document,
                        duplicate=duplicate,
                        ledger=ledger,
                    )
                else:
                    await self._index_new_content(
                        session=session,
                        qdrant=qdrant,
                        document=document,
                        elements=elements,
                        ledger=ledger,
                    )
                document.status = "indexed"
                document.error_message = None
                await session.commit()
            except Exception as exc:
                await session.rollback()
                if qdrant:
                    await self._rollback_qdrant(qdrant, ledger)
                failed = await session.get(Document, document_id)
                if failed:
                    failed.status = "failed"
                    failed.error_message = type(exc).__name__
                    await session.commit()
                logger.error("Ingestion failed for document %s (%s)", document_id, type(exc).__name__)
                raise
            finally:
                if qdrant:
                    await qdrant.close()

    async def _index_new_content(
        self,
        session,
        qdrant: AsyncQdrantClient,
        document: Document,
        elements: list[ParsedElement],
        ledger: QdrantMutationLedger,
    ) -> None:
        safe_filename = await asyncio.to_thread(self.redactor.redact, document.filename)
        redacted_elements = await self._redact_elements(elements)
        parents = build_parent_chunks(redacted_elements)
        if not parents:
            raise ValueError("No parent passages were created")

        session.add_all(
            [
                ParentChunk(
                    id=parent.id,
                    document_id=document.id,
                    section_title=parent.section_title,
                    page_number=parent.page_number,
                    content=parent.content,
                )
                for parent in parents
            ]
        )

        children_by_hash: dict[str, list[ChildDraft]] = {}
        for parent in parents:
            for child in build_child_chunks(parent, safe_filename):
                digest = sha256_hex((document.scope + "\0" + child.content).encode("utf-8"))
                children_by_hash.setdefault(digest, []).append(child)
        if not children_by_hash:
            raise ValueError("No child passages were created")

        hashes = list(children_by_hash)
        existing_rows = (
            await session.scalars(select(ChunkHash).where(ChunkHash.chunk_hash.in_(hashes)))
        ).all()
        row_by_hash = {row.chunk_hash: row for row in existing_rows}
        existing_point_ids = [row.qdrant_point_id for row in existing_rows]
        points_by_id = await self._retrieve_points(qdrant, existing_point_ids)

        point_upserts: list[models.PointStruct] = []
        point_updates: list[tuple[UUID, dict[str, Any]]] = []
        vectors_to_embed: list[tuple[str, str, UUID, list[dict[str, Any]]]] = []
        document_id = str(document.id)

        for chunk_hash, child_drafts in children_by_hash.items():
            references = [self._reference(document, child) for child in child_drafts]
            existing_row = row_by_hash.get(chunk_hash)
            existing_point = points_by_id.get(existing_row.qdrant_point_id) if existing_row else None

            if existing_row:
                if document_id not in existing_row.source_document_ids:
                    existing_row.source_document_ids = [
                        *existing_row.source_document_ids,
                        document_id,
                    ]
            else:
                existing_row = ChunkHash(
                    chunk_hash=chunk_hash,
                    qdrant_point_id=uuid4(),
                    source_document_ids=[document_id],
                )
                session.add(existing_row)
                row_by_hash[chunk_hash] = existing_row

            if existing_point is not None:
                old_payload = dict(existing_point.payload or {})
                ledger.previous_payloads.setdefault(existing_row.qdrant_point_id, old_payload)
                old_refs = old_payload.get("source_refs", [])
                merged_refs = self._merge_references(old_refs, references)
                point_updates.append(
                    (
                        existing_row.qdrant_point_id,
                        self._payload(
                            chunk_hash,
                            merged_refs,
                            text=old_payload.get("text", child_drafts[0].content),
                        ),
                    )
                )
            else:
                ledger.new_point_ids.add(existing_row.qdrant_point_id)
                vectors_to_embed.append(
                    (chunk_hash, child_drafts[0].content, existing_row.qdrant_point_id, references)
                )

        if vectors_to_embed:
            embeddings = await self.embedder.embed_documents(
                [entry[1] for entry in vectors_to_embed]
            )
            for entry, vector in zip(vectors_to_embed, embeddings, strict=True):
                chunk_hash, text, point_id, references = entry
                point_upserts.append(
                    models.PointStruct(
                        id=point_id,
                        vector={
                            "dense": vector,
                            "bm25": models.Document(text=text, model="Qdrant/bm25"),
                        },
                        payload=self._payload(chunk_hash, references, text=text),
                    )
                )

        if point_upserts:
            settings = get_settings()
            await qdrant.upsert(
                collection_name=settings.qdrant_collection,
                points=point_upserts,
                wait=True,
            )
        for point_id, payload in point_updates:
            await qdrant.overwrite_payload(
                collection_name=get_settings().qdrant_collection,
                points=[point_id],
                payload=payload,
                wait=True,
            )

    async def _link_duplicate_content(
        self,
        session,
        qdrant: AsyncQdrantClient,
        document: Document,
        duplicate: Document,
        ledger: QdrantMutationLedger,
    ) -> None:
        existing_parents = (
            await session.scalars(
                select(ParentChunk)
                .where(ParentChunk.document_id == duplicate.id)
                .order_by(ParentChunk.created_at, ParentChunk.id)
            )
        ).all()
        parent_id_map = {parent.id: uuid4() for parent in existing_parents}
        session.add_all(
            [
                ParentChunk(
                    id=parent_id_map[parent.id],
                    document_id=document.id,
                    section_title=parent.section_title,
                    page_number=parent.page_number,
                    content=parent.content,
                )
                for parent in existing_parents
            ]
        )
        document.metadata_json = {
            **(document.metadata_json or {}),
            "content_duplicate_of": str(duplicate.id),
        }

        scroll_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="document_id",
                    match=models.MatchValue(value=str(duplicate.id)),
                )
            ]
        )
        offset: Any = None
        linked_count = 0
        while True:
            points, offset = await qdrant.scroll(
                collection_name=get_settings().qdrant_collection,
                scroll_filter=scroll_filter,
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for point in points:
                point_id = UUID(str(point.id))
                old_payload = dict(point.payload or {})
                old_refs = old_payload.get("source_refs", [])
                new_refs = []
                for old_ref in old_refs:
                    if old_ref.get("document_id") != str(duplicate.id):
                        continue
                    old_parent_id = UUID(str(old_ref["parent_id"]))
                    if old_parent_id not in parent_id_map:
                        continue
                    new_refs.append(
                        {
                            **old_ref,
                            "document_id": str(document.id),
                            "parent_id": str(parent_id_map[old_parent_id]),
                            "filename": document.filename,
                        }
                    )
                if not new_refs:
                    continue
                ledger.previous_payloads.setdefault(point_id, old_payload)
                new_payload = self._payload(
                    str(old_payload.get("chunk_hash", "")),
                    self._merge_references(old_refs, new_refs),
                    text=old_payload.get("text", ""),
                )
                await qdrant.overwrite_payload(
                    collection_name=get_settings().qdrant_collection,
                    points=[point_id],
                    payload=new_payload,
                    wait=True,
                )
                linked_count += 1

            if offset is None:
                break

        if linked_count == 0:
            raise RuntimeError("Duplicate content has no indexed child points to link")

        chunk_hashes = {
            str(payload.get("chunk_hash"))
            for payload in ledger.previous_payloads.values()
            if payload.get("chunk_hash")
        }
        if chunk_hashes:
            rows = (
                await session.scalars(
                    select(ChunkHash).where(ChunkHash.chunk_hash.in_(chunk_hashes))
                )
            ).all()
            for row in rows:
                if str(document.id) not in row.source_document_ids:
                    row.source_document_ids = [*row.source_document_ids, str(document.id)]

    async def _redact_elements(self, elements: list[ParsedElement]) -> list[ParsedElement]:
        result: list[ParsedElement] = []
        for element in elements:
            text = await asyncio.to_thread(self.redactor.redact, element.text)
            section = element.section_title
            if section:
                section = await asyncio.to_thread(self.redactor.redact, section)
            result.append(
                ParsedElement(
                    category=element.category,
                    text=text,
                    section_title=section,
                    page_number=element.page_number,
                )
            )
        return result

    @staticmethod
    def _reference(document: Document, child: ChildDraft) -> dict[str, Any]:
        return {
            "document_id": str(document.id),
            "parent_id": str(child.parent_id),
            "filename": document.filename,
            "section_title": child.section_title,
            "page_number": child.page_number,
        }

    @staticmethod
    def _merge_references(
        existing: list[dict[str, Any]], additions: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        merged = list(existing)
        seen = {
            (
                ref.get("document_id"),
                ref.get("parent_id"),
                ref.get("section_title"),
                ref.get("page_number"),
            )
            for ref in existing
        }
        for ref in additions:
            identity = (
                ref.get("document_id"),
                ref.get("parent_id"),
                ref.get("section_title"),
                ref.get("page_number"),
            )
            if identity not in seen:
                merged.append(ref)
                seen.add(identity)
        return merged

    @staticmethod
    def _payload(
        chunk_hash: str,
        references: list[dict[str, Any]],
        text: str = "",
    ) -> dict[str, Any]:
        refs = IngestionPipeline._merge_references([], references)
        document_ids = list(dict.fromkeys(ref["document_id"] for ref in refs))
        filenames = list(dict.fromkeys(ref["filename"] for ref in refs))
        sections = list(dict.fromkeys(ref["section_title"] for ref in refs if ref["section_title"]))
        pages = list(dict.fromkeys(ref["page_number"] for ref in refs if ref["page_number"] is not None))
        parent_ids = list(dict.fromkeys(ref["parent_id"] for ref in refs))
        return {
            "chunk_hash": chunk_hash,
            "source_document_ids": document_ids,
            "document_id": document_ids[0] if len(document_ids) == 1 else document_ids,
            "parent_id": parent_ids[0] if len(parent_ids) == 1 else parent_ids,
            "parent_ids": parent_ids,
            "filename": filenames[0] if len(filenames) == 1 else filenames,
            "section_title": sections[0] if len(sections) == 1 else sections,
            "page_number": pages[0] if len(pages) == 1 else pages,
            "source_refs": refs,
            "text": text,
        }

    async def _retrieve_points(
        self,
        qdrant: AsyncQdrantClient,
        point_ids: list[UUID],
    ) -> dict[UUID, Any]:
        if not point_ids:
            return {}
        points = await qdrant.retrieve(
            collection_name=get_settings().qdrant_collection,
            ids=point_ids,
            with_payload=True,
            with_vectors=False,
        )
        return {UUID(str(point.id)): point for point in points}

    async def _rollback_qdrant(
        self,
        qdrant: AsyncQdrantClient,
        ledger: QdrantMutationLedger,
    ) -> None:
        collection = get_settings().qdrant_collection
        for point_id, payload in ledger.previous_payloads.items():
            try:
                await qdrant.overwrite_payload(
                    collection_name=collection,
                    points=[point_id],
                    payload=payload,
                    wait=True,
                )
            except Exception:  # noqa: BLE001 - rollback restoration is best-effort
                logger.error("Could not restore Qdrant payload for point %s", point_id)
        if ledger.new_point_ids:
            try:
                await qdrant.delete(
                    collection_name=collection,
                    points_selector=models.PointIdsList(points=list(ledger.new_point_ids)),
                    wait=True,
                )
            except Exception:  # noqa: BLE001 - rollback cleanup is best-effort
                logger.error("Could not remove newly indexed Qdrant points")
