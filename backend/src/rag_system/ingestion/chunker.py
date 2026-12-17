import re
from uuid import uuid4

from rag_system.ingestion.types import ChildDraft, ParentDraft, ParsedElement

PARENT_TARGET_TOKENS = 900
PARENT_MAX_TOKENS = 1_000
CHILD_TARGET_TOKENS = 250
CHILD_OVERLAP_TOKENS = 32

_TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")
_TABLE = re.compile(r"(<table\b.*?</table\s*>)", re.IGNORECASE | re.DOTALL)


def token_count(text: str) -> int:
    """Estimate model tokens from lexical and punctuation units."""
    return len(_TOKEN.findall(text))


def build_parent_chunks(elements: list[ParsedElement]) -> list[ParentDraft]:
    parents: list[ParentDraft] = []
    current: list[str] = []
    current_section: str | None = None
    current_page: int | None = None
    current_tokens = 0

    def flush() -> None:
        nonlocal current, current_section, current_page, current_tokens
        if current:
            parents.append(
                ParentDraft(
                    id=uuid4(),
                    content="\n\n".join(current),
                    section_title=current_section,
                    page_number=current_page,
                )
            )
        current = []
        current_section = None
        current_page = None
        current_tokens = 0

    for element in elements:
        is_table = element.category.casefold() == "table"
        units = [element.text] if is_table else _split_to_parent_units(element.text)
        for unit in units:
            unit_tokens = token_count(unit)
            metadata_changed = current and (
                current_section != element.section_title or current_page != element.page_number
            )
            at_target = current_tokens >= PARENT_TARGET_TOKENS
            over_max = current_tokens + unit_tokens > PARENT_MAX_TOKENS
            if current and (metadata_changed or over_max or at_target):
                flush()
            if is_table and current:
                flush()
            current_section = element.section_title
            current_page = element.page_number
            current.append(unit)
            current_tokens += unit_tokens
            if is_table:
                flush()
    flush()
    return parents


def build_child_chunks(parent: ParentDraft, filename: str) -> list[ChildDraft]:
    prefix = f"[Document: {filename} | Section: {parent.section_title or 'Untitled'}] "
    children: list[ChildDraft] = []
    parts = _TABLE.split(parent.content)
    for part in parts:
        if not part.strip():
            continue
        if part.lstrip().lower().startswith("<table"):
            text = part.strip()
            chunks = [text]
        else:
            chunks = _split_text_with_overlap(part.strip())
        for chunk in chunks:
            children.append(
                ChildDraft(
                    parent_id=parent.id,
                    content=prefix + chunk,
                    section_title=parent.section_title,
                    page_number=parent.page_number,
                )
            )
    return children


def _split_to_parent_units(text: str) -> list[str]:
    units: list[str] = []
    for sentence in _sentences(text):
        if token_count(sentence) <= PARENT_TARGET_TOKENS:
            units.append(sentence)
        else:
            units.extend(_split_words(sentence, PARENT_TARGET_TOKENS))
    return units


def _split_text_with_overlap(text: str) -> list[str]:
    sentences: list[str] = []
    for sentence in _sentences(text):
        if token_count(sentence) <= CHILD_TARGET_TOKENS:
            sentences.append(sentence)
        else:
            sentences.extend(_split_words(sentence, CHILD_TARGET_TOKENS))

    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0
    for sentence in sentences:
        sentence_tokens = token_count(sentence)
        if current and current_tokens + sentence_tokens > CHILD_TARGET_TOKENS:
            chunks.append(" ".join(current))
            overlap: list[str] = []
            overlap_tokens = 0
            for prior in reversed(current):
                prior_tokens = token_count(prior)
                if overlap and overlap_tokens + prior_tokens > CHILD_OVERLAP_TOKENS:
                    break
                if not overlap and prior_tokens > CHILD_OVERLAP_TOKENS:
                    overlap = _tail_words(prior, CHILD_OVERLAP_TOKENS)
                    overlap_tokens = token_count(" ".join(overlap))
                    break
                overlap.insert(0, prior)
                overlap_tokens += prior_tokens
            current = overlap
            current_tokens = overlap_tokens
            while current and current_tokens + sentence_tokens > CHILD_TARGET_TOKENS:
                current_tokens -= token_count(current.pop(0))
        current.append(sentence)
        current_tokens += sentence_tokens
    if current:
        chunks.append(" ".join(current))
    return chunks


def _sentences(text: str) -> list[str]:
    return [piece.strip() for piece in _SENTENCE_BOUNDARY.split(text.strip()) if piece.strip()]


def _split_words(text: str, max_tokens: int) -> list[str]:
    words = text.split()
    chunks: list[str] = []
    current: list[str] = []
    for word in words:
        if current and token_count(" ".join([*current, word])) > max_tokens:
            chunks.append(" ".join(current))
            current = []
        current.append(word)
    if current:
        chunks.append(" ".join(current))
    return chunks


def _tail_words(text: str, max_tokens: int) -> list[str]:
    words = text.split()
    tail: list[str] = []
    for word in reversed(words):
        if tail and token_count(" ".join([word, *reversed(tail)])) > max_tokens:
            break
        tail.insert(0, word)
    return tail
