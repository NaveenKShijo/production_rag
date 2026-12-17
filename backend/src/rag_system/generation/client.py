from typing import Any

import httpx

from rag_system.config import get_settings


class LLMConfigurationError(RuntimeError):
    """Raised when the configured generation provider has no API key."""


class LLMProviderError(RuntimeError):
    """Raised when the generation provider fails or returns an invalid response."""


class GroqChatClient:
    """Minimal asynchronous OpenAI-compatible chat client for Groq."""

    def __init__(self, http_client: httpx.AsyncClient | None = None) -> None:
        self.settings = get_settings()
        self.http_client = http_client

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
    ) -> str:
        if self.settings.llm_api_key is None:
            raise LLMConfigurationError("LLM_API_KEY must be configured")

        owns_client = self.http_client is None
        client = self.http_client or httpx.AsyncClient(timeout=90.0)
        endpoint = f"{self.settings.llm_api_base_url.rstrip('/')}/chat/completions"
        try:
            response = await client.post(
                endpoint,
                headers={
                    "Authorization": f"Bearer {self.settings.llm_api_key.get_secret_value()}"
                },
                json={
                    "model": self.settings.llm_model,
                    "messages": messages,
                    "temperature": temperature,
                    "response_format": {"type": "json_object"},
                },
            )
            if response.is_error:
                raise LLMProviderError(
                    f"Generation provider request failed with HTTP {response.status_code}"
                )
            body: Any = response.json()
            content = body["choices"][0]["message"]["content"]
            if isinstance(content, list):
                content = "".join(
                    item.get("text", "") for item in content if isinstance(item, dict)
                )
            if not isinstance(content, str) or not content.strip():
                raise LLMProviderError("Generation provider returned an empty response")
            return content.strip()
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
            raise LLMProviderError("Generation provider request failed") from exc
        finally:
            if owns_client:
                await client.aclose()
