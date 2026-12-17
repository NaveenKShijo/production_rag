from dataclasses import dataclass
from typing import Any
from uuid import UUID


@dataclass(frozen=True, slots=True)
class RetrievedChild:
    point_id: str
    text: str
    score: float
    payload: dict[str, Any]


@dataclass(frozen=True, slots=True)
class RankedChild:
    child: RetrievedChild
    score: float


@dataclass(frozen=True, slots=True)
class HydratedPassage:
    parent_id: UUID
    document_id: UUID
    filename: str
    page_number: int | None
    section_title: str | None
    content: str
    score: float
    snippet: str = ""
