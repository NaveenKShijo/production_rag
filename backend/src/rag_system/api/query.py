from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status
from httpx import HTTPError
from pydantic import BaseModel, ConfigDict, Field
from qdrant_client.http.exceptions import ApiException, ResponseHandlingException
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from rag_system.api.auth import browser_scope
from rag_system.db.models import Document
from rag_system.db.session import get_session
from rag_system.generation.client import LLMConfigurationError, LLMProviderError
from rag_system.generation.generator import ABSTENTION_MESSAGE
from rag_system.ingestion.embedding import EmbeddingConfigurationError, EmbeddingProviderError
from rag_system.retrieval.reranker import RerankerConfigurationError, RerankerProviderError
from rag_system.retrieval.service import QueryService

router = APIRouter(prefix="/api/v1/query", tags=["query"])


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=20_000)


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=10_000)
    chat_history: list[ChatMessage] | None = Field(default=None, max_length=40)
    document_ids: list[UUID] | None = Field(default=None, max_length=500)


class CitationResponse(BaseModel):
    doc_id: int = Field(ge=1)
    filename: str
    page_number: int | None
    section_title: str | None
    snippet: str
    score: float = Field(ge=0.0, le=1.0)


class QueryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    answer: str
    abstained: bool
    citations: list[CitationResponse]


@router.post("", response_model=QueryResponse)
async def query_documents(
    body: QueryRequest,
    session: Annotated[AsyncSession, Depends(get_session)],
    scope: Annotated[str, Depends(browser_scope)],
) -> QueryResponse:
    allowed = list((await session.scalars(
        select(Document.id).where(Document.scope.in_(["shared", scope]), Document.status == "indexed")
    )).all())
    if body.document_ids is not None:
        if not set(body.document_ids).issubset(set(allowed)):
            raise HTTPException(status_code=404, detail="Document not found")
        allowed = list(dict.fromkeys(body.document_ids))
    if not allowed:
        return QueryResponse(answer=ABSTENTION_MESSAGE, abstained=True, citations=[])
    service = QueryService(session)
    try:
        result = await service.query(
            body.query,
            chat_history=(
                [message.model_dump() for message in body.chat_history]
                if body.chat_history is not None
                else None
            ),
            document_ids=allowed,
        )
    except (EmbeddingConfigurationError, RerankerConfigurationError, LLMConfigurationError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except (EmbeddingProviderError, RerankerProviderError, LLMProviderError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="A configured AI provider could not complete the query",
        ) from exc
    except (SQLAlchemyError, ApiException, ResponseHandlingException, HTTPError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="A retrieval database is unavailable",
        ) from exc
    return QueryResponse(
        answer=result.answer,
        abstained=result.abstained,
        citations=[
            CitationResponse(
                doc_id=citation.doc_id,
                filename=citation.filename,
                page_number=citation.page_number,
                section_title=citation.section_title,
                snippet=citation.snippet,
                score=citation.score,
            )
            for citation in result.citations
        ],
    )
