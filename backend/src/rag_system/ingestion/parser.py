import asyncio
import logging
import mimetypes
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import quote, urlsplit, urlunsplit

import httpx
from unstructured_client import UnstructuredClient
from unstructured_client.models import errors, operations, shared

from rag_system.config import get_settings
from rag_system.ingestion.normalization import normalize_text
from rag_system.ingestion.types import ParsedElement

logger = logging.getLogger(__name__)
TransformJob = dict[str, str]
SaveTransformJob = Callable[[TransformJob | None], Awaitable[None]]


class IngestionConfigurationError(RuntimeError):
    """Raised when an ingestion integration is missing required configuration."""


class TransformSubmissionUnknownError(RuntimeError):
    """A submission may have created a job, so it must not be submitted automatically again."""


class TransformJobFailedError(RuntimeError):
    """A Transform job ended without a complete document."""


class UnstructuredParser:
    def __init__(
        self,
        api_key: str | None = None,
        api_url: str | None = None,
        client_factory: Callable[..., UnstructuredClient] = UnstructuredClient,
        transform_client_factory: Callable[..., httpx.AsyncClient] = httpx.AsyncClient,
    ) -> None:
        settings = get_settings()
        self.api_key = api_key or (
            settings.unstructured_api_key.get_secret_value()
            if settings.unstructured_api_key
            else None
        )
        self.api_url = api_url or settings.unstructured_api_url
        self.client_factory = client_factory
        self.transform_client_factory = transform_client_factory

    async def parse(
        self,
        filename: str,
        content: bytes,
        *,
        saved_job: TransformJob | None = None,
        save_job: SaveTransformJob | None = None,
    ) -> list[ParsedElement]:
        if not self.api_key or not self.api_url:
            raise IngestionConfigurationError(
                "UNSTRUCTURED_API_KEY and UNSTRUCTURED_API_URL must be configured"
            )

        transform_url = self._transform_v2_url(self.api_url)
        if transform_url:
            elements = await self._parse_transform(
                transform_url, filename, content, saved_job=saved_job, save_job=save_job
            )
            return self._convert_elements(elements)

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
            try:
                response = await client.general.partition_async(request=request)
            except errors.SDKError as exc:
                if exc.status_code in {401, 403}:
                    raise IngestionConfigurationError(
                        "Unstructured rejected the API key; check the key and API endpoint."
                    ) from exc
                raise

        return self._convert_elements(response.elements or [])

    @staticmethod
    def _transform_v2_url(api_url: str) -> str | None:
        parts = urlsplit(api_url)
        path = parts.path.rstrip("/")
        if path.endswith("/api/v2/parse"):
            path = path[: -len("/parse")]
        if not path.endswith("/api/v2"):
            return None
        return urlunsplit((parts.scheme, parts.netloc, path, "", ""))

    async def _parse_transform(
        self,
        api_url: str,
        filename: str,
        content: bytes,
        *,
        saved_job: TransformJob | None,
        save_job: SaveTransformJob | None,
    ) -> list[dict[str, Any]]:
        headers = {"unstructured-api-key": self.api_key, "Prefer": "wait=0"}
        async with self.transform_client_factory(headers=headers, timeout=60.0) as client:
            job_id = None
            if isinstance(saved_job, dict) and saved_job.get("api_url") == api_url:
                job_id = saved_job.get("id")

            if job_id:
                logger.info("Resuming Unstructured Transform job %s", job_id)
                result = await self._poll_transform(client, api_url, job_id, save_job)
                if result is not None:
                    return result
                if save_job:
                    await save_job(None)

            try:
                response = await client.post(
                    f"{api_url}/parse",
                    params={"include": "table_html"},
                    data={"output": "elements"},
                    files={"input": (filename, content, mimetypes.guess_type(filename)[0])},
                )
            except httpx.RequestError as exc:
                raise TransformSubmissionUnknownError(
                    "The Transform submission may have created a job; check the Transform "
                    "dashboard before retrying."
                ) from exc
            if response.status_code >= 500:
                raise TransformSubmissionUnknownError(
                    "Transform returned a server error after submission; check the Transform "
                    "dashboard before retrying."
                )
            self._check_transform_auth(response)
            response.raise_for_status()
            try:
                payload = response.json()
            except ValueError as exc:
                raise TransformSubmissionUnknownError(
                    "Transform returned an invalid response; check the dashboard before retrying."
                ) from exc
            if not isinstance(payload, dict) or not isinstance(payload.get("id"), str):
                raise TransformSubmissionUnknownError(
                    "Transform returned no job ID; check the Transform dashboard before retrying."
                )
            job_id = payload["id"]
            logger.info("Unstructured Transform job %s submitted", job_id)
            if save_job:
                try:
                    await save_job({"id": job_id, "api_url": api_url})
                except Exception as exc:
                    raise TransformSubmissionUnknownError(
                        f"Transform job {job_id} was created but its ID could not be saved."
                    ) from exc
            if payload.get("status") in {"completed", "completed_with_warnings"}:
                try:
                    return self._transform_elements(payload)
                except TransformJobFailedError:
                    if save_job:
                        await save_job(None)
                    raise
            if payload.get("status") not in {"queued", "processing"}:
                raise TransformJobFailedError("Transform returned an unexpected job status.")
            result = await self._poll_transform(client, api_url, job_id, save_job)
            if result is None:
                raise TransformJobFailedError("The new Transform job result expired.")
            return result

    async def _poll_transform(
        self, client: httpx.AsyncClient, api_url: str, job_id: str, save_job: SaveTransformJob | None
    ) -> list[dict[str, Any]] | None:
        deadline = asyncio.get_running_loop().time() + 90 * 60
        while True:
            response = await client.get(
                f"{api_url}/jobs/{quote(job_id, safe='')}",
                params={"output": "elements", "include": "table_html"},
            )
            if response.status_code == 410:
                return None
            self._check_transform_auth(response)
            response.raise_for_status()
            payload = response.json()
            status = payload.get("status")
            if status in {"completed", "completed_with_warnings"}:
                result = payload.get("result")
                try:
                    if not isinstance(result, dict):
                        raise TransformJobFailedError("Transform returned no document result.")
                    return self._transform_elements(result)
                except TransformJobFailedError:
                    if save_job:
                        await save_job(None)
                    raise
            if status in {"failed", "cancelled"}:
                if save_job:
                    await save_job(None)
                raise TransformJobFailedError(f"Transform job {job_id} {status}.")
            if status not in {"queued", "processing"}:
                raise TransformJobFailedError("Transform returned an unexpected job status.")
            if asyncio.get_running_loop().time() >= deadline:
                raise TimeoutError(f"Transform job {job_id} is still processing.")
            await asyncio.sleep(5)

    @staticmethod
    def _check_transform_auth(response: httpx.Response) -> None:
        if response.status_code in {401, 403}:
            raise IngestionConfigurationError(
                "Unstructured rejected the API key; check the key and API endpoint."
            )

    @staticmethod
    def _transform_elements(payload: dict[str, Any]) -> list[dict[str, Any]]:
        if payload.get("failed_pages"):
            raise TransformJobFailedError("Transform could not process every page of the document.")
        if payload.get("warnings") or payload.get("degraded_pages"):
            logger.warning("Transform returned document processing warnings")
        elements = payload.get("elements")
        if not isinstance(elements, list) or not all(isinstance(item, dict) for item in elements):
            raise TransformJobFailedError("Transform returned an invalid elements result.")
        return elements

    def _convert_elements(self, elements: list[dict[str, Any]]) -> list[ParsedElement]:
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
