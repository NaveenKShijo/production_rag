import re
import unicodedata

from rag_system.ingestion.types import ParsedElement

_BROKEN_HYPHEN = re.compile(r"(?<=[A-Za-z])[-\u00ad]\s*\n\s*(?=[a-z])")
_LINE_ENDINGS = re.compile(r"\r\n?| | ")
_WHITESPACE = re.compile(r"[\t\f\v ]+")
_NOISE_CATEGORIES = {"header", "footer", "pagenumber"}


def normalize_text(text: str) -> str:
    """Normalize Unicode and common PDF line-wrap artifacts without changing case."""
    text = unicodedata.normalize("NFKC", text)
    text = _LINE_ENDINGS.sub("\n", text)
    text = _BROKEN_HYPHEN.sub("", text)
    lines = [_WHITESPACE.sub(" ", line).strip() for line in text.split("\n")]
    return "\n".join(line for line in lines if line)


def clean_elements(elements: list[ParsedElement]) -> list[ParsedElement]:
    cleaned: list[ParsedElement] = []
    active_section: str | None = None
    for element in elements:
        category = element.category.strip()
        if category.casefold().replace("_", "") in _NOISE_CATEGORIES:
            continue

        content = normalize_text(element.text)
        if not content:
            continue
        if category.casefold() == "title":
            active_section = content
        section_title = active_section or element.section_title
        cleaned.append(
            ParsedElement(
                category=category,
                text=content,
                section_title=normalize_text(section_title) if section_title else None,
                page_number=element.page_number,
            )
        )
    return cleaned


def normalized_document_text(elements: list[ParsedElement]) -> str:
    return "\n\n".join(element.text for element in elements)
