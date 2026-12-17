from uuid import uuid4

from fastapi.testclient import TestClient

from rag_system.api import query
from rag_system.api.main import app
from rag_system.db.session import get_session
from rag_system.retrieval.service import QueryCitation, QueryResult


def test_query_endpoint_returns_structured_answer_and_citations(monkeypatch):
    document_id = uuid4()
    service_result = QueryResult(
        answer="Revenue was 42 [doc 1].",
        abstained=False,
        citations=(
            QueryCitation(
                doc_id=1,
                filename="annual.pdf",
                page_number=3,
                section_title="Financials",
                snippet="Revenue was 42.",
                score=0.91,
            ),
        ),
    )
    calls = {}

    class FakeService:
        def __init__(self, session):
            calls["session"] = session

        async def query(self, text, *, chat_history=None, document_ids=None):
            calls["query"] = text
            calls["history"] = chat_history
            calls["documents"] = document_ids
            return service_result

    async def override_session():
        yield object()

    app.dependency_overrides[get_session] = override_session
    monkeypatch.setattr(query, "QueryService", FakeService)
    try:
        response = TestClient(app).post(
            "/api/v1/query",
            json={
                "query": "How much was revenue?",
                "chat_history": [{"role": "user", "content": "Tell me about finance."}],
                "document_ids": [str(document_id)],
            },
        )
    finally:
        app.dependency_overrides.clear()

    assert response.status_code == 200
    assert response.json() == {
        "answer": "Revenue was 42 [doc 1].",
        "abstained": False,
        "citations": [
            {
                "doc_id": 1,
                "filename": "annual.pdf",
                "page_number": 3,
                "section_title": "Financials",
                "snippet": "Revenue was 42.",
                "score": 0.91,
            }
        ],
    }
    assert calls["query"] == "How much was revenue?"
    assert calls["history"] == [{"role": "user", "content": "Tell me about finance."}]
    assert calls["documents"] == [document_id]


def test_query_endpoint_validates_empty_query():
    response = TestClient(app).post("/api/v1/query", json={"query": ""})
    assert response.status_code == 422

