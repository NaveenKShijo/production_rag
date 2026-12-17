from collections.abc import Callable
from typing import Any

from unstructured_client import UnstructuredClient
from unstructured_client.models import operations, shared

from rag_system.config import get_settings
from rag_system.ingestion.normalization import normalize_text
from rag_system.ingestion.types import ParsedElement


class IngestionConfigurationError(RuntimeError):
    """Raised when an ingestion integration is missing required configuration."""


class UnstructuredParser:
    def __init__(
        self,
        api_key: str | None = None,
        api_url: str | None = None,
        client_factory: Callable[..., UnstructuredClient] = UnstructuredClient,
    ) -> None:
        settings = get_settings()
        self.api_key = api_key or (
            settings.unstructured_api_key.get_secret_value()
            if settings.unstructured_api_key
            else None
        )
        self.api_url = api_url or settings.unstructured_api_url
        self.client_factory = client_factory

    async def parse(self, filename: str, content: bytes) -> list[ParsedElement]:
        if not self.api_key or not self.api_url:
            raise IngestionConfigurationError(
                "UNSTRUCTURED_API_KEY and UNSTRUCTURED_API_URL must be configured"
            )

        request = operations.PartitionRequest(
            partition_parameters=shared.PartitionParameters(
                files=shared.Files(content=content, fileName=filename),
                strategy="hi_res",
                pdf_infer_table_structure=True,
                split_pdf_page=True,
                skip_infer_table_types=[],
            )
        )
        async with self.client_factory(
            api_key_auth=self.api_key,
            server_url=self.api_url,
        ) as client:
            response = await client.general.partition_async(request=request)

        elements = response.elements or []
        parsed: list[ParsedElement] = []
        active_section: str | None = None
        for raw_element in elements:
            parsed_element = self._to_element(raw_element, active_section)
            if parsed_element.category.casefold() == "title" and parsed_element.text:
                active_section = normalize_text(parsed_element.text)
                parsed_element = ParsedElement(
                    category=parsed_element.category,
                    text=parsed_element.text,
                    section_title=active_section,
                    page_number=parsed_element.page_number,
                )
            parsed.append(parsed_element)
        return parsed

    @staticmethod
    def _to_element(raw: dict[str, Any], active_section: str | None) -> ParsedElement:
        category = str(raw.get("type") or raw.get("category") or "Text")
        text = str(raw.get("text") or "")
        metadata = raw.get("metadata") or {}
        if not isinstance(metadata, dict):
            metadata = getattr(metadata, "model_dump", dict)()
        if category.casefold() == "table":
            text = str(metadata.get("text_as_html") or text)
        page_value = metadata.get("page_number")
        try:
            page_number = int(page_value) if page_value is not None else None
        except (TypeError, ValueError):
            page_number = None
        return ParsedElement(
            category=category,
            text=text,
            section_title=active_section,
            page_number=page_number,
        )
