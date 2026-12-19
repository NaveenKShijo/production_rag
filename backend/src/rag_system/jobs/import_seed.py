"""Import the configured GCS seed prefix into the shared corpus."""
import asyncio
from pathlib import Path
from uuid import uuid4

from sqlalchemy import select

from rag_system.api.documents import delete_owned_document
from rag_system.config import get_settings
from rag_system.db.models import Document
from rag_system.db.session import SessionFactory
from rag_system.ingestion.pipeline import sha256_hex
from rag_system.jobs.tasks import enqueue
from rag_system.storage import gcs


async def main() -> None:
    settings = get_settings()
    prefix = settings.gcs_seed_prefix
    reserved = ("uploads/", "managed-seed/")
    if not prefix or not prefix.endswith("/") or any(
        prefix.startswith(path) or path.startswith(prefix) for path in reserved
    ):
        raise ValueError("GCS_SEED_PREFIX must be a separate nonempty prefix ending in /")
    blobs = await asyncio.to_thread(lambda: list(gcs.bucket().list_blobs(prefix=settings.gcs_seed_prefix)))
    for blob in blobs:
        if blob.name.endswith("/") or Path(blob.name).suffix.casefold() not in {".pdf", ".docx", ".txt"}:
            continue
        async with SessionFactory() as session:
            old = await session.scalar(select(Document).where(
                Document.scope == "shared", Document.metadata_json["seed_source"].astext == blob.name
            ))
            if old and old.metadata_json.get("seed_generation") == str(blob.generation):
                continue
            content = await asyncio.to_thread(blob.download_as_bytes, if_generation_match=blob.generation)
            if not content or len(content) > settings.max_upload_bytes:
                print(f"Skipping empty or oversized object: {blob.name}")
                continue
            # Give each source a distinct identity even when the content is identical.
            file_hash = sha256_hex(b"shared\0" + blob.name.encode() + b"\0" + content)
            document_id = uuid4()
            object_name = f"managed-seed/{document_id}"
            await asyncio.to_thread(gcs.upload, object_name, content, blob.content_type)
            if old:
                await delete_owned_document(session, old.id, "shared")
            document = Document(id=document_id, scope="shared", filename=Path(blob.name).name,
                                file_hash=file_hash, object_name=object_name, status="pending",
                                metadata_json={"seed_source": blob.name, "seed_generation": str(blob.generation)})
            session.add(document)
            await session.commit()
            try:
                await asyncio.to_thread(enqueue, document_id)
            except Exception:  # noqa: BLE001 - maintenance will retry publishing
                print(f"Pending, will be queued by maintenance: {blob.name}")
            print(f"Registered: {blob.name}")


if __name__ == "__main__":
    asyncio.run(main())
