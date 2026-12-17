from dataclasses import dataclass
from uuid import UUID


@dataclass(frozen=True, slots=True)
class ParsedElement:
    category: str
    text: str
    section_title: str | None = None
    page_number: int | None = None


@dataclass(frozen=True, slots=True)
class ParentDraft:
    id: UUID
    content: str
    section_title: str | None
    page_number: int | None


@dataclass(frozen=True, slots=True)
class ChildDraft:
    parent_id: UUID
    content: str
    section_title: str | None
    page_number: int | None
