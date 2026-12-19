from datetime import UTC, datetime
from uuid import uuid4

from fastapi.testclient import TestClient

from rag_system.api import documents
from rag_system.api.auth import browser_scope
from rag_system.api.main import app
from rag_system.db.models import Document
from rag_system.db.session import get_session
from rag_system.ingestion.pipeline import sha256_hex


class FakeSession:
    def __init__(self, existing=None):
        self.existing = existing
        self.added = None

    async def scalar(self, statement):
        return self.existing

    def add(self, value):
        self.added = value
        value.id = value.id or uuid4()
        value.created_at = datetime.now(UTC)

    async def commit(self):
        return None

    async def refresh(self, value):
        return None

    async def rollback(self):
        return None


class DeleteSession:
    def __init__(self, document, chunk_rows):
        self.document = document
        self.chunk_rows = chunk_rows
        self.deleted = []

    async def execute(self, *args, **kwargs):
        return None

    async def get(self, model, document_id):
        return self.document

    async def scalars(self, statement):
        return type("Result", (), {"all": lambda _: self.chunk_rows})()

    async def delete(self, row):
        self.deleted.append(row)

    async def commit(self):
        return None

    async def rollback(self):
        return None


class ListSession:
    def __init__(self, documents):
        self.documents = documents

    async def scalars(self, statement):
        return type("Result", (), {"all": lambda _: self.documents})()


def _client(session):
    async def override_session():
        yield session

    app.dependency_overrides[get_session] = override_session
    app.dependency_overrides[browser_scope] = lambda: "test-session"
    return TestClient(app)


def test_upload_registers_document_and_schedules_ingestion(monkeypatch):
    session = FakeSession()
    client = _client(session)
    calls = []

    monkeypatch.setattr(documents.gcs, "upload", lambda *args: calls.append(args))
    monkeypatch.setattr(documents, "enqueue", lambda *args: calls.append(args))
    try:
        response = client.post(
            "/api/v1/documents/upload",
            files={"file": ("notes.txt", b"Revenue is 10.", "text/plain")},
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 202
    assert response.json()["status"] == "pending"
    assert session.added.filename == "notes.txt"
    assert len(calls) == 2
    assert calls[0][1] == b"Revenue is 10."
    assert calls[1] == (session.added.id,)


def test_binary_duplicate_returns_existing_document_without_reprocessing(monkeypatch):
    existing = Document(
        id=uuid4(),
        scope="test-session",
        filename="original.txt",
        file_hash=sha256_hex(b"same bytes"),
        status="indexed",
        created_at=datetime.now(UTC),
        metadata_json={},
    )
    session = FakeSession(existing=existing)
    client = _client(session)
    monkeypatch.setattr(documents.gcs, "upload", lambda *args: (_ for _ in ()).throw(AssertionError()))
    try:
        response = client.post(
            "/api/v1/documents/upload",
            files={"file": ("copy.txt", b"same bytes", "text/plain")},
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json()["duplicate_file"] is True
    assert response.json()["id"] == str(existing.id)


def test_list_documents_returns_ingestion_status():
    document = Document(
        id=uuid4(),
        scope="test-session",
        filename="indexed.pdf",
        file_hash="1" * 64,
        status="indexed",
        created_at=datetime.now(UTC),
        metadata_json={},
    )
    client = _client(ListSession([document]))
    try:
        response = client.get("/api/v1/documents")
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 200
    assert response.json()[0]["status"] == "indexed"
    assert response.json()[0]["filename"] == "indexed.pdf"


def test_unsupported_document_format_is_rejected():
    client = _client(FakeSession())
    try:
        response = client.post(
            "/api/v1/documents/upload",
            files={"file": ("archive.zip", b"content", "application/zip")},
        )
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 415


def test_delete_removes_only_selected_document_reference_from_shared_point(monkeypatch):
    from unittest.mock import AsyncMock

    document_id, other_id, point_id = uuid4(), uuid4(), uuid4()
    document = Document(
        id=document_id,
        scope="test-session",
        filename="source.pdf",
        file_hash="0" * 64,
        status="indexed",
        created_at=datetime.now(UTC),
        metadata_json={},
    )
    chunk = type(
        "ChunkRow",
        (),
        {
            "chunk_hash": "a" * 64,
            "qdrant_point_id": point_id,
            "source_document_ids": [str(document_id), str(other_id)],
        },
    )()
    point = type(
        "Point",
        (),
        {
            "id": point_id,
            "payload": {
                "chunk_hash": chunk.chunk_hash,
                "text": "safe child text",
                "source_refs": [
                    {
                        "document_id": str(document_id),
                        "parent_id": str(uuid4()),
                        "filename": "source.pdf",
                        "section_title": "Intro",
                        "page_number": 1,
                    },
                    {
                        "document_id": str(other_id),
                        "parent_id": str(uuid4()),
                        "filename": "other.pdf",
                        "section_title": "Intro",
                        "page_number": 1,
                    },
                ],
            },
        },
    )()
    qdrant = AsyncMock()
    qdrant.retrieve.return_value = [point]
    qdrant.scroll.return_value = ([], None)
    session = DeleteSession(document, [chunk])
    client = _client(session)
    monkeypatch.setattr(documents, "create_qdrant_client", lambda: qdrant)
    try:
        response = client.delete(f"/api/v1/documents/{document_id}")
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 204
    assert chunk.source_document_ids == [str(other_id)]
    updated = qdrant.overwrite_payload.await_args.kwargs["payload"]
    assert updated["source_document_ids"] == [str(other_id)]
    assert all(ref["document_id"] != str(document_id) for ref in updated["source_refs"])
    qdrant.delete.assert_not_awaited()
    qdrant.close.assert_awaited_once()


def test_delete_rejects_other_session_document(monkeypatch):
    from unittest.mock import Mock

    document = Document(id=uuid4(), scope="another-session", filename="private.txt",
                        file_hash="a" * 64, status="indexed", metadata_json={})
    client = _client(DeleteSession(document, []))
    qdrant = Mock()
    monkeypatch.setattr(documents, "create_qdrant_client", qdrant)
    try:
        response = client.delete(f"/api/v1/documents/{document.id}")
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 404
    qdrant.assert_not_called()
