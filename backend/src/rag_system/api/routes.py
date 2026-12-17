from fastapi import APIRouter, HTTPException, status
from httpx import HTTPError
from qdrant_client import AsyncQdrantClient
from qdrant_client.http.exceptions import ApiException, ResponseHandlingException
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from rag_system.db.qdrant_setup import create_qdrant_client
from rag_system.db.session import SessionFactory

router = APIRouter()


@router.get("/api/v1/health", tags=["health"])
async def health() -> dict[str, str]:
    checks: dict[str, str] = {}
    try:
        async with SessionFactory() as session:
            await session.execute(text("SELECT 1"))
        checks["postgres"] = "ok"
    except SQLAlchemyError:
        checks["postgres"] = "unavailable"

    client: AsyncQdrantClient = create_qdrant_client()
    try:
        await client.get_collections()
        checks["qdrant"] = "ok"
    except (ApiException, ResponseHandlingException, HTTPError):
        checks["qdrant"] = "unavailable"
    finally:
        await client.close()

    if any(result != "ok" for result in checks.values()):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"status": "degraded", "services": checks},
        )
    return {"status": "ok", **checks}
