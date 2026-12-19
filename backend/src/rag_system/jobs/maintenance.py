"""Run periodically to republish lost jobs and remove expired session documents."""
import asyncio
import logging
from datetime import UTC, datetime, timedelta

from sqlalchemy import delete, or_, select, text

from rag_system.api.documents import delete_owned_document
from rag_system.config import get_settings
from rag_system.db.models import BrowserSession, Document
from rag_system.db.session import SessionFactory
from rag_system.jobs.tasks import enqueue, lock_key

logger = logging.getLogger(__name__)


async def maintain() -> None:
    now = datetime.now(UTC)
    cutoff = now - timedelta(days=get_settings().session_retention_days)
    async with SessionFactory() as session:
        scopes = list((await session.scalars(
            select(BrowserSession.token_hash).where(BrowserSession.last_active < cutoff)
        )).all())
    for scope in scopes:
        while True:
            async with SessionFactory() as session:
                await session.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": lock_key("activity:" + scope)})
                await session.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": lock_key(scope)})
                active = await session.scalar(select(BrowserSession.last_active).where(BrowserSession.token_hash == scope))
                if active is None or active >= cutoff:
                    break
                document_id = await session.scalar(select(Document.id).where(Document.scope == scope).limit(1))
                if document_id is None:
                    await session.execute(delete(BrowserSession).where(BrowserSession.token_hash == scope, BrowserSession.last_active < cutoff))
                    await session.commit()
                    break
                await delete_owned_document(session, document_id, scope)
    async with SessionFactory() as session:
        # Republish infrequently; duplicate messages are serialized by the scope lock.
        docs = list((await session.scalars(
            select(Document).where(
                Document.status.in_(["pending", "processing"]),
                Document.object_name.is_not(None),
                or_(Document.queued_at.is_(None), Document.queued_at < now - timedelta(minutes=10)),
            ).with_for_update(skip_locked=True)
        )).all())
        for document in docs:
            try:
                await asyncio.to_thread(enqueue, document.id)
                document.queued_at = now
            except Exception:
                logger.exception("Unable to republish %s", document.id)
        await session.commit()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(maintain())
