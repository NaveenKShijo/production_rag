from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from rag_system.ingestion.reconcile import reconcile_document


@pytest.mark.asyncio
async def test_reconcile_removes_only_uncommitted_reference():
    doc_id, other_id, point_id = uuid4(), uuid4(), uuid4()
    refs = [
        {"document_id": str(doc_id), "parent_id": str(uuid4()), "filename": "a.txt",
         "section_title": None, "page_number": None},
        {"document_id": str(other_id), "parent_id": str(uuid4()), "filename": "b.txt",
         "section_title": None, "page_number": None},
    ]
    point = SimpleNamespace(id=point_id, payload={"source_refs": refs, "text": "text", "chunk_hash": "hash"})
    qdrant = SimpleNamespace(scroll=AsyncMock(return_value=([point], None)),
                             overwrite_payload=AsyncMock(), delete=AsyncMock())
    session = SimpleNamespace(scalar=AsyncMock(return_value=SimpleNamespace(source_document_ids=[str(other_id)])))
    await reconcile_document(session, qdrant, doc_id)
    payload = qdrant.overwrite_payload.await_args.kwargs["payload"]
    assert payload["source_document_ids"] == [str(other_id)]
    qdrant.delete.assert_not_awaited()


@pytest.mark.asyncio
async def test_reconcile_deletes_point_with_no_committed_references():
    doc_id = uuid4()
    point = SimpleNamespace(id=uuid4(), payload={"source_refs": [{"document_id": str(doc_id)}]})
    qdrant = SimpleNamespace(scroll=AsyncMock(return_value=([point], None)),
                             overwrite_payload=AsyncMock(), delete=AsyncMock())
    session = SimpleNamespace(scalar=AsyncMock(return_value=None))
    await reconcile_document(session, qdrant, doc_id)
    qdrant.delete.assert_awaited_once()
    qdrant.overwrite_payload.assert_not_awaited()
