"""Anonymous browser session capabilities."""
import hashlib
import re
from typing import Annotated

from fastapi import Depends, Header, HTTPException
from sqlalchemy import func, text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from rag_system.db.models import BrowserSession
from rag_system.db.session import get_session
from rag_system.jobs.tasks import lock_key


async def browser_scope(
    db: Annotated[AsyncSession, Depends(get_session)],
    token: Annotated[str | None, Header(alias="X-Session-Token")] = None,
) -> str:
    if not token or not re.fullmatch(r"[0-9a-f]{64}", token):
        raise HTTPException(status_code=401, detail="A valid browser session is required")
    scope = hashlib.sha256(token.encode()).hexdigest()
    await db.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": lock_key("activity:" + scope)})
    statement = insert(BrowserSession).values(token_hash=scope).on_conflict_do_update(
        index_elements=[BrowserSession.token_hash], set_={"last_active": func.now()}
    )
    await db.execute(statement)
    await db.commit()
    return scope
