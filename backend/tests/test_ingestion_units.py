from types import SimpleNamespace
from uuid import uuid4

import pytest
from pydantic import SecretStr

from rag_system.ingestion import embedding
from rag_system.ingestion.chunker import build_child_chunks, build_parent_chunks, token_count
from rag_system.ingestion.normalization import clean_elements, normalize_text
from rag_system.ingestion.parser import UnstructuredParser
from rag_system.ingestion.pii import PiiRedactor
from rag_system.ingestion.pipeline import IngestionPipeline
from rag_system.ingestion.types import ParentDraft, ParsedElement


def test_normalization_repairs_ligatures_hyphenated_wrap_and_noise():
    text = normalize_text("o\ufb03ce re-\nport\r\n  second   line")
    assert text == "office report\nsecond line"

    cleaned = clean_elements(
        [
            ParsedElement("Header", "Confidential"),
            ParsedElement("Title", "Quarterly Report", page_number=1),
            ParsedElement("Paragraph", "Revenue rose.", page_number=1),
            ParsedElement("PageNumber", "1", page_number=1),
        ]
    )
    assert [element.category for element in cleaned] == ["Title", "Paragraph"]
    assert cleaned[1].section_title == "Quarterly Report"


@pytest.mark.asyncio
async def test_unstructured_parser_uses_hi_res_table_and_page_options():
    class FakeGeneral:
        request = None

        async def partition_async(self, *, request):
            self.request = request
            return SimpleNamespace(
                elements=[
                    {"type": "Title", "text": "Revenue", "metadata": {"page_number": 1}},
                    {"type": "Header", "text": "Report title", "metadata": {}},
                    {
                        "type": "Table",
                        "text": "revenue 10",
                        "metadata": {
                            "page_number": 2,
                            "text_as_html": "<table><tr><td>Revenue</td><td>10</td></tr></table>",
                        },
                    },
                ]
            )

    class FakeClient:
        instance = None

        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.general = FakeGeneral()
            FakeClient.instance = self

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            return False

    parser = UnstructuredParser(
        api_key="local-test-key",
        api_url="https://parser.test",
        client_factory=FakeClient,
    )
    elements = await parser.parse("report.pdf", b"sample")
    partition_params = FakeClient.instance.general.request.partition_parameters
    assert partition_params.strategy == "hi_res"
    assert partition_params.pdf_infer_table_structure is True
    assert partition_params.split_pdf_page is True
    assert partition_params.files.file_name == "report.pdf"
    assert elements[1].category == "Header"
    assert elements[2].text.startswith("<table>")
    assert elements[2].section_title == "Revenue"
    assert elements[2].page_number == 2


def test_pii_redactor_covers_email_phone_ssn_and_card_locally():
    source = (
        "Email alice@example.com; phone +1 212-555-0100; "
        "SSN 219-09-9999; card 4111 1111 1111 1111."
    )
    redacted = PiiRedactor().redact(source)
    for secret in (
        "alice@example.com",
        "212-555-0100",
        "219-09-9999",
        "4111 1111 1111 1111",
    ):
        assert secret not in redacted
    assert redacted.count("[REDACTED]") == 4


def test_parent_chunk_preserves_table_and_children_add_source_context():
    table_html = "<table><tr><td>Q1</td><td>10</td></tr></table>"
    parents = build_parent_chunks(
        [ParsedElement("Table", table_html, "Revenue", 1)]
    )
    assert len(parents) == 1
    assert parents[0].content == table_html
    child = build_child_chunks(parents[0], "annual.pdf")[0]
    assert child.content == "[Document: annual.pdf | Section: Revenue] " + table_html


def test_child_splits_use_sentence_boundaries_and_overlap():
    parent = ParentDraft(
        id=uuid4(),
        section_title="Overview",
        page_number=1,
        content=" ".join(
            f"Sentence {number} contains several useful words for retrieval."
            for number in range(90)
        ),
    )
    children = build_child_chunks(parent, "manual.txt")
    assert len(children) > 1
    assert all(token_count(child.content) <= 260 for child in children)
    last_sentence = children[0].content.split("Sentence ")[-1].split(". ")[0]
    assert f"Sentence {last_sentence}" in children[1].content


def test_chunk_dedup_reference_merge_is_idempotent():
    first = {
        "document_id": "doc-a",
        "parent_id": "parent-a",
        "filename": "a.txt",
        "section_title": "Intro",
        "page_number": 1,
    }
    second = {**first, "document_id": "doc-b", "parent_id": "parent-b", "filename": "b.txt"}
    merged = IngestionPipeline._merge_references([first], [first, second])
    assert merged == [first, second]


@pytest.mark.asyncio
async def test_content_dedup_links_existing_qdrant_points_and_clones_parent_refs():
    from unittest.mock import AsyncMock

    original_id, new_id, parent_id = uuid4(), uuid4(), uuid4()
    original = SimpleNamespace(id=original_id)
    duplicate = SimpleNamespace(
        id=new_id,
        filename="copy.pdf",
        metadata_json={},
    )
    parent = SimpleNamespace(
        id=parent_id,
        content="A redacted parent passage.",
        section_title="Intro",
        page_number=1,
    )
    chunk_hash_row = SimpleNamespace(
        chunk_hash="abc",
        source_document_ids=[str(original_id)],
    )
    parent_result = SimpleNamespace(all=lambda: [parent])
    hash_result = SimpleNamespace(all=lambda: [chunk_hash_row])
    session = SimpleNamespace(
        scalars=AsyncMock(side_effect=[parent_result, hash_result]),
        add_all=lambda rows: setattr(session, "cloned", rows),
    )
    point = SimpleNamespace(
        id=uuid4(),
        payload={
            "chunk_hash": "abc",
            "text": "[Document: original.pdf | Section: Intro] A redacted child.",
            "source_refs": [
                {
                    "document_id": str(original_id),
                    "parent_id": str(parent_id),
                    "filename": "original.pdf",
                    "section_title": "Intro",
                    "page_number": 1,
                }
            ],
        },
    )
    qdrant = SimpleNamespace(
        scroll=AsyncMock(return_value=([point], None)),
        overwrite_payload=AsyncMock(),
    )
    from rag_system.ingestion.pipeline import QdrantMutationLedger

    ledger = QdrantMutationLedger()
    pipeline = object.__new__(IngestionPipeline)

    await pipeline._link_duplicate_content(session, qdrant, duplicate, original, ledger)

    assert duplicate.metadata_json["content_duplicate_of"] == str(original_id)
    assert session.cloned[0].document_id == new_id
    updated_payload = qdrant.overwrite_payload.await_args.kwargs["payload"]
    assert updated_payload["source_document_ids"] == [str(original_id), str(new_id)]
    assert updated_payload["source_refs"][1]["parent_id"] == str(session.cloned[0].id)
    assert chunk_hash_row.source_document_ids == [str(original_id), str(new_id)]


@pytest.mark.asyncio
async def test_new_children_embed_and_upsert_dense_sparse_points():
    from unittest.mock import AsyncMock, Mock

    class Redactor:
        def redact(self, text):
            return text.replace("secret@example.com", "[REDACTED]")

    class Embedder:
        async def embed_documents(self, texts):
            self.texts = texts
            return [[0.01] * 1024 for _ in texts]

    document = SimpleNamespace(id=uuid4(), filename="report.txt", scope="test-session")
    session = SimpleNamespace(
        add=Mock(),
        add_all=Mock(),
        scalars=AsyncMock(return_value=SimpleNamespace(all=list)),
    )
    qdrant = SimpleNamespace(
        retrieve=AsyncMock(return_value=[]),
        upsert=AsyncMock(),
        overwrite_payload=AsyncMock(),
    )
    pipeline = object.__new__(IngestionPipeline)
    pipeline.redactor = Redactor()
    pipeline.embedder = Embedder()

    from rag_system.ingestion.pipeline import QdrantMutationLedger

    ledger = QdrantMutationLedger()
    await pipeline._index_new_content(
        session=session,
        qdrant=qdrant,
        document=document,
        elements=[ParsedElement("Paragraph", "Contact secret@example.com for details.", "Contacts", 1)],
        ledger=ledger,
    )

    points = qdrant.upsert.await_args.kwargs["points"]
    assert len(points) == 1
    assert points[0].vector["bm25"].text == pipeline.embedder.texts[0]
    assert points[0].vector["bm25"].model == "Qdrant/bm25"
    assert "secret@example.com" not in points[0].payload["text"]
    assert points[0].payload["filename"] == "report.txt"
    assert str(document.id) in points[0].payload["source_document_ids"]
    assert session.add_all.call_count == 1
    assert session.add.call_count == 1


@pytest.mark.asyncio
async def test_voyage_adapter_sends_document_input_and_orders_embeddings(monkeypatch):
    import httpx

    from rag_system.ingestion.embedding import VoyageEmbeddingClient

    requests = []

    def handler(request):
        import json

        body = json.loads(request.content)
        requests.append((request.headers, body))
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.2] * 1024},
                    {"index": 0, "embedding": [0.1] * 1024},
                ]
            },
        )

    settings = SimpleNamespace(
        voyage_api_key=SecretStr("local-test-secret"),
        voyage_api_url="https://voyage.test/v1/embeddings",
        voyage_embedding_model="voyage-3",
        voyage_embedding_batch_size=32,
        voyage_embedding_batch_delay_seconds=0.0,
        voyage_embedding_rate_limit_retries=5,
        qdrant_dense_vector_size=1024,
    )
    monkeypatch.setattr(embedding, "get_settings", lambda: settings)
    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        vectors = await VoyageEmbeddingClient(http_client).embed_documents(["first", "second"])
    finally:
        await http_client.aclose()

    assert vectors == [[0.1] * 1024, [0.2] * 1024]
    headers, body = requests[0]
    assert headers["authorization"] == "Bearer local-test-secret"
    assert body == {"input": ["first", "second"], "model": "voyage-3", "input_type": "document"}


@pytest.mark.asyncio
async def test_pipeline_completes_document_and_persists_parent_and_child_index():
    from unittest.mock import AsyncMock

    from rag_system.db.models import Document, ParentChunk
    from rag_system.ingestion.pipeline import IngestionPipeline

    document = SimpleNamespace(
        id=uuid4(),
        filename="report.txt",
        scope="test-session",
        status="pending",
        error_message=None,
        content_hash=None,
        metadata_json={},
    )

    class Session:
        def __init__(self):
            self.parents = []
            self.chunks = []

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, traceback):
            return False

        async def get(self, model, item_id):
            return document if model is Document and item_id == document.id else None

        async def scalar(self, statement):
            return None

        async def scalars(self, statement):
            return SimpleNamespace(all=list)

        def add_all(self, rows):
            self.parents.extend(rows)

        def add(self, row):
            self.chunks.append(row)

        async def commit(self):
            return None

        async def rollback(self):
            return None

    class Parser:
        async def parse(self, filename, content, **kwargs):
            assert filename == "report.txt"
            assert content == b"document bytes"
            assert kwargs["saved_job"] is None
            await kwargs["save_job"]({"id": "job-1", "api_url": "https://transform.test/api/v2"})
            return [ParsedElement("Paragraph", "Revenue is 10.", "Finance", 1)]

    class Redactor:
        def redact(self, text):
            return text

    class Embedder:
        async def embed_documents(self, texts):
            assert len(texts) == 1
            return [[0.03] * 1024]

    session = Session()
    qdrant = AsyncMock()
    qdrant.retrieve.return_value = []
    pipeline = IngestionPipeline(
        parser=Parser(),
        redactor=Redactor(),
        embedder=Embedder(),
        session_factory=lambda: session,
        qdrant_factory=lambda: qdrant,
    )

    await pipeline.ingest(document.id, b"document bytes")

    assert document.status == "indexed"
    assert document.metadata_json["unstructured_transform_job"]["id"] == "job-1"
    assert len(document.content_hash) == 64
    assert len(session.parents) == 1
    assert isinstance(session.parents[0], ParentChunk)
    assert session.parents[0].content == "Revenue is 10."
    assert len(session.chunks) == 1
    qdrant.upsert.assert_awaited_once()
    qdrant.close.assert_awaited_once()
