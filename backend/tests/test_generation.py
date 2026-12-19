import json
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from pydantic import SecretStr

from rag_system.generation import client as generation_client
from rag_system.generation import generator as generation
from rag_system.generation.client import GroqChatClient
from rag_system.generation.generator import (
    ABSTENTION_MESSAGE,
    GroundedGenerator,
    build_xml_context,
)
from rag_system.observability import tracing
from rag_system.retrieval import service
from rag_system.retrieval.rewriter import QueryRewriter
from rag_system.retrieval.types import HydratedPassage, RankedChild, RetrievedChild


@pytest.fixture(autouse=True)
def _disable_live_tracing(monkeypatch):
    monkeypatch.setattr(tracing, "_get_langfuse_client", lambda: None)


def _passage(content="Revenue was 42 & <confidential>."):
    from uuid import uuid4

    return HydratedPassage(
        parent_id=uuid4(),
        document_id=uuid4(),
        filename='annual "report".pdf',
        page_number=3,
        section_title="Financials & outlook",
        content=content,
        score=0.91,
    )


def _query_service(monkeypatch, llm, passages):
    child = RetrievedChild("point-1", "Revenue was 42.", 0.9, {})
    monkeypatch.setattr(service, "hydrate_parents", AsyncMock(return_value=passages))
    monkeypatch.setattr(service, "get_settings", lambda: SimpleNamespace(rerank_threshold=0.35))
    return service.QueryService(
        SimpleNamespace(),
        search=SimpleNamespace(search=AsyncMock(return_value=[child])),
        reranker=SimpleNamespace(rerank=AsyncMock(return_value=[RankedChild(child, 0.9)])),
        rewriter=SimpleNamespace(rewrite=AsyncMock(return_value="What was revenue?")),
        generator=GroundedGenerator(llm),
    )


def _capture_observations(monkeypatch):
    records = []

    @contextmanager
    def capture(name, **kwargs):
        record = {"name": name, **kwargs}
        records.append(record)
        yield SimpleNamespace(update=lambda **fields: record.update(fields))

    monkeypatch.setattr(generation, "observation", capture)
    monkeypatch.setattr(service, "observation", capture)
    return records


@pytest.mark.asyncio
async def test_grounded_generator_escapes_untrusted_xml_and_accepts_valid_citation():
    passage = _passage()
    llm = SimpleNamespace(
        complete=AsyncMock(
            return_value=json.dumps(
                {
                    "answer": "Revenue was 42 [doc 1].",
                    "abstained": False,
                    "citations": [1],
                }
            )
        )
    )

    result = await GroundedGenerator(llm).generate("What was revenue?", [passage])

    assert result.answer == "Revenue was 42 [doc 1]."
    assert result.abstained is False
    assert result.cited_doc_ids == (1,)
    llm.complete.assert_awaited_once()
    user_prompt = llm.complete.await_args.args[0][1]["content"]
    assert "annual &quot;report&quot;.pdf" in user_prompt
    assert "&lt;confidential&gt;" in user_prompt
    assert "Revenue was 42 &amp;" in user_prompt


@pytest.mark.asyncio
async def test_grounded_generator_abstains_on_invalid_or_uncited_output():
    passage = _passage()
    llm = SimpleNamespace(
        complete=AsyncMock(
            return_value=json.dumps(
                {"answer": "The answer is 42.", "abstained": False, "citations": []}
            )
        )
    )
    result = await GroundedGenerator(llm).generate("question", [passage])
    assert result.abstained is True
    assert result.answer == ABSTENTION_MESSAGE
    assert result.cited_doc_ids == ()
    assert result.abstention_reason == "missing_inline_citations"
    assert llm.complete.await_count == 2


@pytest.mark.asyncio
async def test_query_retries_missing_inline_citations_and_returns_cited_answer(monkeypatch):
    observations = _capture_observations(monkeypatch)
    first_response = json.dumps(
        {"answer": "Revenue was 42.", "abstained": False, "citations": [1, 2]}
    )
    repaired_response = json.dumps({"answer": "Revenue was 42 [doc 1].", "abstained": False})
    llm = SimpleNamespace(complete=AsyncMock(side_effect=[first_response, repaired_response]))
    passages = [_passage("Revenue was 42."), _passage("Other context.")]

    result = await _query_service(monkeypatch, llm, passages).query("What was revenue?")

    assert result.abstained is False
    assert result.answer == "Revenue was 42 [doc 1]."
    assert [citation.doc_id for citation in result.citations] == [1]
    assert llm.complete.await_count == 2
    first_messages = llm.complete.await_args_list[0].args[0]
    retry_messages = llm.complete.await_args_list[1].args[0]
    assert (
        '"answer": "The contract includes enterprise support [doc 1]."'
        in first_messages[0]["content"]
    )
    assert '"abstained": false' in first_messages[0]["content"]
    assert retry_messages[:2] == first_messages
    assert retry_messages[2] == {"role": "assistant", "content": first_response}
    assert "inline citations" in retry_messages[3]["content"]

    validations = [item for item in observations if item["name"] == "generation_validation"]
    assert [item["input"]["attempt"] for item in validations] == [1, 2]
    assert validations[0]["output"]["reason"] == "missing_inline_citations"
    assert validations[1]["output"] == {"accepted": True, "inline_citation_ids": [1]}
    assert any(item["name"] == "generation_citation_retry" for item in observations)
    decision = next(item for item in observations if item["name"] == "abstention_decision")
    assert decision["output"] == {"abstained": False}


@pytest.mark.asyncio
async def test_query_reports_missing_inline_citations_after_one_unsuccessful_retry(monkeypatch):
    observations = _capture_observations(monkeypatch)
    uncited_response = json.dumps(
        {"answer": "Revenue was 42.", "abstained": False, "citations": [1]}
    )
    llm = SimpleNamespace(complete=AsyncMock(return_value=uncited_response))

    result = await _query_service(monkeypatch, llm, [_passage()]).query("What was revenue?")

    assert result.abstained is True
    assert result.answer == ABSTENTION_MESSAGE
    assert result.citations == ()
    assert llm.complete.await_count == 2
    decision = next(item for item in observations if item["name"] == "abstention_decision")
    assert decision["input"]["reason"] == "missing_inline_citations"
    assert decision["metadata"]["reason"] == "missing_inline_citations"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("retry_response", "expected_reason"),
    [
        ('{"answer": "", "abstained": true}', "model_abstained"),
        ('{"answer": "Revenue was 42 [doc 9].", "abstained": false}', "unknown_inline_document_id"),
        ("invalid JSON", "invalid_json"),
    ],
)
async def test_query_reports_the_final_reason_after_citation_retry(
    monkeypatch, retry_response, expected_reason
):
    observations = _capture_observations(monkeypatch)
    first_response = '{"answer": "Revenue was 42.", "abstained": false}'
    llm = SimpleNamespace(complete=AsyncMock(side_effect=[first_response, retry_response]))

    result = await _query_service(monkeypatch, llm, [_passage()]).query("What was revenue?")

    assert result.abstained is True
    assert llm.complete.await_count == 2
    validations = [item for item in observations if item["name"] == "generation_validation"]
    assert validations[0]["output"]["reason"] == "missing_inline_citations"
    assert validations[1]["output"]["reason"] == expected_reason
    decision = next(item for item in observations if item["name"] == "abstention_decision")
    assert decision["input"]["reason"] == expected_reason


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("response", "expected_reason"),
    [
        ('{"answer": "", "abstained": true}', "model_abstained"),
        ('{"answer": "Revenue was 42 [doc 9].", "abstained": false}', "unknown_inline_document_id"),
        ("invalid JSON", "invalid_json"),
    ],
)
async def test_query_preserves_other_validation_reasons_without_retry(
    monkeypatch, response, expected_reason
):
    observations = _capture_observations(monkeypatch)
    llm = SimpleNamespace(complete=AsyncMock(return_value=response))

    result = await _query_service(monkeypatch, llm, [_passage()]).query("What was revenue?")

    assert result.abstained is True
    llm.complete.assert_awaited_once()
    decision = next(item for item in observations if item["name"] == "abstention_decision")
    assert decision["input"]["reason"] == expected_reason


@pytest.mark.asyncio
async def test_grounded_generator_uses_inline_ids_when_model_lists_extra_citations():
    llm = SimpleNamespace(
        complete=AsyncMock(
            return_value=json.dumps(
                {"answer": "Revenue was 42 [doc 1].", "abstained": False, "citations": [1, 2]}
            )
        )
    )

    result = await GroundedGenerator(llm).generate("question", [_passage(), _passage()])

    assert result.abstained is False
    assert result.cited_doc_ids == (1,)
    llm.complete.assert_awaited_once()


@pytest.mark.asyncio
async def test_query_rewriter_only_calls_llm_when_history_is_available():
    llm = SimpleNamespace(complete=AsyncMock(return_value='{"query":"Revenue in 2025"}'))
    rewriter = QueryRewriter(llm)

    assert await rewriter.rewrite("What about next year?", None) == "What about next year?"
    llm.complete.assert_not_awaited()
    rewritten = await rewriter.rewrite(
        "What about next year?",
        [{"role": "user", "content": "What was revenue in 2024?"}],
    )
    assert rewritten == "Revenue in 2025"
    llm.complete.assert_awaited_once()


def test_xml_context_uses_sequential_document_ids():
    xml, doc_ids = build_xml_context([_passage(), _passage("Second source")])
    assert 'id="1"' in xml
    assert 'id="2"' in xml
    assert doc_ids == {1, 2}


@pytest.mark.asyncio
async def test_groq_client_uses_configured_model_and_json_chat_endpoint(monkeypatch):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"answer":"ok"}'}}]},
        )

    monkeypatch.setattr(
        generation_client,
        "get_settings",
        lambda: SimpleNamespace(
            llm_api_key=SecretStr("test-key"),
            llm_api_base_url="https://groq.test/openai/v1",
            llm_model="openai/gpt-oss-120b",
        ),
    )
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    try:
        response = await GroqChatClient(client).complete(
            [{"role": "user", "content": "Return JSON"}]
        )
    finally:
        await client.aclose()

    assert response == '{"answer":"ok"}'
    assert str(requests[0].url) == "https://groq.test/openai/v1/chat/completions"
    assert requests[0].headers["authorization"] == "Bearer test-key"
    assert json.loads(requests[0].content) == {
        "model": "openai/gpt-oss-120b",
        "messages": [{"role": "user", "content": "Return JSON"}],
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
    }
