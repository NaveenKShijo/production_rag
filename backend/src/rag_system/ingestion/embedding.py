import math
from typing import Any

import httpx

from rag_system.config import get_settings


class EmbeddingConfigurationError(RuntimeError):
    """Raised when Voyage credentials are not configured."""


class EmbeddingProviderError(RuntimeError):
    """Raised when Voyage fails or returns an invalid embedding response."""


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
            for start in range(0, len(texts), 128):
                batch = texts[start : start + 128]
                response = await client.post(
                    self.settings.voyage_api_url,
                    headers={
                        "Authorization": (
                            f"Bearer {self.settings.voyage_api_key.get_secret_value()}"
                        )
                    },
                    json={
                        "input": batch,
                        "model": self.settings.voyage_embedding_model,
                        "input_type": input_type,
                    },
                )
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
            return vectors
        except httpx.HTTPError as exc:
            raise EmbeddingProviderError("Voyage embeddings request failed") from exc
        finally:
            if owns_client:
                await client.aclose()
