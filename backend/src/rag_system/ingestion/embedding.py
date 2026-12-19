import asyncio
import logging
import math
import random
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from rag_system.config import get_settings

logger = logging.getLogger(__name__)


class EmbeddingConfigurationError(RuntimeError):
    """Raised when Voyage credentials are not configured."""


class EmbeddingProviderError(RuntimeError):
    """Raised when Voyage fails or returns an invalid embedding response."""


class EmbeddingRateLimitError(EmbeddingProviderError):
    """Raised when a Voyage rate limit persists after the configured retries."""


def _retry_after_seconds(value: str | None) -> float | None:
    if not value:
        return None
    try:
        delay = float(value)
    except ValueError:
        try:
            target = parsedate_to_datetime(value)
            if target.tzinfo is None:
                target = target.replace(tzinfo=UTC)
            delay = (target - datetime.now(UTC)).total_seconds()
        except (TypeError, ValueError, OverflowError):
            return None
    return max(delay, 0.0) if math.isfinite(delay) else None


def _rate_limit_kind(response: httpx.Response) -> str:
    try:
        body = response.json()
    except ValueError:
        return "unspecified limit"
    if not isinstance(body, dict):
        return "unspecified limit"
    detail = body.get("detail") or body.get("error") or body.get("message")
    if isinstance(detail, dict):
        detail = detail.get("message") or detail.get("detail")
    message = detail.lower() if isinstance(detail, str) else ""
    if "token" in message and ("per minute" in message or "tpm" in message):
        return "tokens per minute"
    if "request" in message and ("per minute" in message or "rpm" in message):
        return "requests per minute"
    if any(word in message for word in ("quota", "billing", "balance")):
        return "quota or billing"
    return "unspecified limit"


class VoyageEmbeddingClient:
    """Small async HTTP adapter for Voyage embeddings with explicit request fields."""

    def __init__(self, http_client: httpx.AsyncClient | None = None) -> None:
        self.settings = get_settings()
        self.http_client = http_client

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return await self._embed(texts, input_type="document")

    async def embed_query(self, query: str) -> list[float]:
        vectors = await self._embed([query], input_type="query")
        return vectors[0]

    async def _embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        if not texts:
            return []
        if self.settings.voyage_api_key is None:
            raise EmbeddingConfigurationError("VOYAGE_API_KEY must be configured")

        owns_client = self.http_client is None
        client = self.http_client or httpx.AsyncClient(timeout=90.0)
        try:
            vectors: list[list[float]] = []
            batch_size = self.settings.voyage_embedding_batch_size
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                response = await self._post_batch(client, batch, input_type)
                if response.is_error:
                    raise EmbeddingProviderError(
                        f"Voyage embeddings request failed with HTTP {response.status_code}"
                    )
                try:
                    body: Any = response.json()
                except ValueError as exc:
                    raise EmbeddingProviderError(
                        "Voyage embeddings response was not valid JSON"
                    ) from exc
                data = body.get("data") if isinstance(body, dict) else None
                if not isinstance(data, list):
                    raise EmbeddingProviderError("Voyage embeddings response did not contain data")
                try:
                    ordered = sorted(data, key=lambda item: int(item["index"]))
                    batch_vectors = [item["embedding"] for item in ordered]
                except (KeyError, TypeError, ValueError) as exc:
                    raise EmbeddingProviderError(
                        "Voyage embeddings response contained invalid vectors"
                    ) from exc
                if len(batch_vectors) != len(batch):
                    raise EmbeddingProviderError("Voyage returned a different number of embeddings")
                if any(
                    not isinstance(vector, list)
                    or len(vector) != self.settings.qdrant_dense_vector_size
                    or any(
                        not isinstance(value, (int, float))
                        or isinstance(value, bool)
                        or not math.isfinite(value)
                        for value in vector
                    )
                    for vector in batch_vectors
                ):
                    raise EmbeddingProviderError(
                        "Voyage embedding dimensions do not match Qdrant settings"
                    )
                vectors.extend(batch_vectors)
                if (
                    input_type == "document"
                    and start + batch_size < len(texts)
                    and self.settings.voyage_embedding_batch_delay_seconds > 0
                ):
                    await asyncio.sleep(self.settings.voyage_embedding_batch_delay_seconds)
            return vectors
        except httpx.HTTPError as exc:
            raise EmbeddingProviderError("Voyage embeddings request failed") from exc
        finally:
            if owns_client:
                await client.aclose()

    async def _post_batch(
        self, client: httpx.AsyncClient, batch: list[str], input_type: str
    ) -> httpx.Response:
        max_retries = (
            self.settings.voyage_embedding_rate_limit_retries if input_type == "document" else 0
        )
        for attempt in range(max_retries + 1):
            response = await client.post(
                self.settings.voyage_api_url,
                headers={"Authorization": f"Bearer {self.settings.voyage_api_key.get_secret_value()}"},
                json={
                    "input": batch,
                    "model": self.settings.voyage_embedding_model,
                    "input_type": input_type,
                },
            )
            if response.status_code != 429:
                return response

            kind = _rate_limit_kind(response)
            retry_after = _retry_after_seconds(response.headers.get("retry-after"))
            if attempt == max_retries or (retry_after is not None and retry_after > 120):
                retry_hint = f" Retry-After: {retry_after:.0f} seconds." if retry_after else ""
                raise EmbeddingRateLimitError(
                    f"Voyage rate limited a batch of {len(batch)} texts ({kind}); "
                    f"check the Voyage account limits and billing.{retry_hint}"
                )
            delay = max(min(5.0 * 2**attempt, 60.0), retry_after or 0.0)
            delay += random.uniform(0.0, 1.0)
            logger.warning(
                "Voyage rate limited a batch of %d texts (%s); retry %d/%d in %.1f seconds",
                len(batch), kind, attempt + 1, max_retries, delay,
            )
            await asyncio.sleep(delay)
        raise AssertionError("Unreachable retry loop")
