from typing import Any

import httpx

from rag_system.config import get_settings


class EmbeddingConfigurationError(RuntimeError):
    """Raised when Voyage credentials are not configured."""


class VoyageEmbeddingClient:
    """Small async HTTP adapter for Voyage embeddings with explicit request fields."""

    def __init__(self, http_client: httpx.AsyncClient | None = None) -> None:
        self.settings = get_settings()
        self.http_client = http_client

    async def embed_documents(self, texts: list[str]) -> list[list[float]]:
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
                        "input_type": "document",
                    },
                )
                if response.is_error:
                    raise RuntimeError(
                        f"Voyage embeddings request failed with HTTP {response.status_code}"
                    )
                data: Any = response.json().get("data")
                if not isinstance(data, list):
                    raise TypeError("Voyage embeddings response did not contain data")
                ordered = sorted(data, key=lambda item: int(item["index"]))
                batch_vectors = [item["embedding"] for item in ordered]
                if len(batch_vectors) != len(batch):
                    raise RuntimeError("Voyage returned a different number of embeddings")
                if any(len(vector) != self.settings.qdrant_dense_vector_size for vector in batch_vectors):
                    raise RuntimeError("Voyage embedding dimensions do not match Qdrant settings")
                vectors.extend(batch_vectors)
            return vectors
        finally:
            if owns_client:
                await client.aclose()
