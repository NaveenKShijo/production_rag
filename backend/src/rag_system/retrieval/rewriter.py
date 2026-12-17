import html
import json
from typing import Protocol


class ChatCompletion(Protocol):
    async def complete(self, messages: list[dict[str, str]], *, temperature: float = 0.0) -> str:
        ...


class QueryRewriter:
    """Turn a follow-up into a standalone search query without answering it."""

    def __init__(self, llm: ChatCompletion) -> None:
        self.llm = llm

    async def rewrite(
        self,
        query: str,
        chat_history: list[dict[str, str]] | None,
    ) -> str:
        if not chat_history:
            return query.strip()

        history = chat_history[-12:]
        transcript = "\n".join(
            f"{message['role']}: {html.escape(message['content'])}" for message in history
        )
        rewritten = await self.llm.complete(
            [
                {
                    "role": "system",
                    "content": (
                        "Rewrite the current user question as one concise, standalone search query. "
                        "Use chat history only to resolve references and omitted context. Do not "
                        "answer the question, add facts, or include commentary. Return a JSON "
                        "object with one string field named query containing the rewritten query."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"<history>\n{transcript}\n</history>\n"
                        f"<question>{html.escape(query)}</question>"
                    ),
                },
            ],
            temperature=0.0,
        )
        try:
            parsed = json.loads(rewritten)
        except json.JSONDecodeError:
            return query.strip()
        cleaned = parsed.get("query") if isinstance(parsed, dict) else None
        return cleaned.strip() if isinstance(cleaned, str) and cleaned.strip() else query.strip()
