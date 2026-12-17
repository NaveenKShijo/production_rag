from typing import Any

import httpx

from rag_system.config import get_settings
from rag_system.retrieval.types import RankedChild, RetrievedChild


class RerankerConfigurationError(RuntimeError):
    """Raised when Voyage reranking credentials are missing."""


class RerankerProviderError(RuntimeError):
    """Raised when Voyage reranking fails or returns an invalid response."""


class VoyageReranker:
    def __init__(self, http_client: httpx.AsyncClient | None = None) -> None:
        self.settings = get_settings()
        self.http_client = http_client

    async def rerank(
        self,
        query: str,
        candidates: list[RetrievedChild],
        top_k: int = 5,
    ) -> list[RankedChild]:
        if not candidates:
            return []
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        if self.settings.voyage_api_key is None:
            raise RerankerConfigurationError("VOYAGE_API_KEY must be configured")

        owns_client = self.http_client is None
        client = self.http_client or httpx.AsyncClient(timeout=60.0)
        try:
            response = await client.post(
                self.settings.voyage_rerank_api_url,
                headers={
                    "Authorization": f"Bearer {self.settings.voyage_api_key.get_secret_value()}"
                },
                json={
                    "query": query,
                    "documents": [candidate.text for candidate in candidates],
                    "model": self.settings.voyage_rerank_model,
                    "top_k": min(top_k, len(candidates)),
                    "return_documents": False,
                },
            )
            if response.is_error:
                raise RerankerProviderError(
                    f"Voyage reranking request failed with HTTP {response.status_code}"
                )
            body: Any = response.json()
            data = body.get("data") if isinstance(body, dict) else None
            if not isinstance(data, list):
                raise RerankerProviderError("Voyage reranking response did not contain data")

            ranked: list[RankedChild] = []
            seen_indexes: set[int] = set()
            for item in data:
                if not isinstance(item, dict):
                    raise RerankerProviderError(
                        "Voyage reranking response contained an invalid result"
                    )
                try:
                    index = int(item["index"])
                    score = float(item["relevance_score"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise RerankerProviderError(
                        "Voyage reranking response contained an invalid result"
                    ) from exc
                if index < 0 or index >= len(candidates):
                    raise RerankerProviderError(
                        "Voyage reranking response contained an invalid candidate index"
                    )
                if index in seen_indexes:
                    raise RerankerProviderError(
                        "Voyage reranking response duplicated a candidate index"
                    )
                seen_indexes.add(index)
                if not 0.0 <= score <= 1.0:
                    raise RerankerProviderError(
                        "Voyage reranking response contained an out-of-range score"
                    )
                ranked.append(RankedChild(child=candidates[index], score=score))
            ranked.sort(key=lambda result: result.score, reverse=True)
            return ranked[:top_k]
        except httpx.HTTPError as exc:
            raise RerankerProviderError("Voyage reranking request failed") from exc
        except ValueError as exc:
            raise RerankerProviderError("Voyage reranking response was not valid JSON") from exc
        finally:
            if owns_client:
                await client.aclose()
