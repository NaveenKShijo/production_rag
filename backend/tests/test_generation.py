import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from pydantic import SecretStr

from rag_system.generation import client as generation_client
from rag_system.generation.client import GroqChatClient
from rag_system.generation.generator import (
    ABSTENTION_MESSAGE,
    GroundedGenerator,
    build_xml_context,
)
from rag_system.retrieval.rewriter import QueryRewriter
from rag_system.retrieval.types import HydratedPassage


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
