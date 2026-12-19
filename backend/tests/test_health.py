from unittest.mock import AsyncMock

import httpx
from fastapi.testclient import TestClient

from rag_system.api import routes
from rag_system.api.main import app


class HealthySessionContext:
    async def __aenter__(self):
        session = AsyncMock()
        session.execute.return_value = None
        return session

    async def __aexit__(self, exc_type, exc, traceback):
        return False


def test_health_returns_200_when_both_databases_are_reachable(monkeypatch):
    qdrant = AsyncMock()
    qdrant.get_collections.return_value = object()
    monkeypatch.setattr(routes, "SessionFactory", lambda: HealthySessionContext())
    monkeypatch.setattr(routes, "create_qdrant_client", lambda: qdrant)

    response = TestClient(app).get("/api/v1/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "postgres": "ok", "qdrant": "ok"}
    qdrant.close.assert_awaited_once()


def test_health_returns_503_when_qdrant_is_unreachable(monkeypatch):
    qdrant = AsyncMock()
    qdrant.get_collections.side_effect = httpx.ConnectError("unavailable")
    monkeypatch.setattr(routes, "SessionFactory", lambda: HealthySessionContext())
    monkeypatch.setattr(routes, "create_qdrant_client", lambda: qdrant)

    response = TestClient(app).get("/api/v1/health")

    assert response.status_code == 503
    assert response.json()["detail"] == {
        "status": "degraded",
        "services": {"postgres": "ok", "qdrant": "unavailable"},
    }
    qdrant.close.assert_awaited_once()


def test_cors_preflight_allows_local_vite_origin():
    response = TestClient(app).options(
        "/api/v1/query",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert "POST" in response.headers["access-control-allow-methods"]
    assert response.headers.get("access-control-allow-credentials") is None
