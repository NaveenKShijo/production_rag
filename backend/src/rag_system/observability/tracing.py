"""Small, failure-isolated Langfuse tracing helpers."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from time import perf_counter
from typing import Any

from rag_system.config import get_settings

logger = logging.getLogger(__name__)


class _NoopObservation:
    def update(self, **_: Any) -> None:
        return


@lru_cache(maxsize=1)
def _get_langfuse_client() -> Any | None:
    settings = get_settings()
    if settings.langfuse_public_key is None or settings.langfuse_secret_key is None:
        return None
    try:
        from langfuse import Langfuse

        options: dict[str, Any] = {
            "public_key": settings.langfuse_public_key.get_secret_value(),
            "secret_key": settings.langfuse_secret_key.get_secret_value(),
        }
        if settings.langfuse_host:
            options["base_url"] = settings.langfuse_host
        return Langfuse(**options)
    except Exception:
        # Telemetry setup must never prevent a user query from running.
        logger.warning("Langfuse initialization failed; tracing is disabled", exc_info=True)
        return None


@contextmanager
def observation(
    name: str,
    *,
    as_type: str = "span",
    input: Any = None,
    metadata: dict[str, Any] | None = None,
) -> Iterator[Any]:
    """Create a Langfuse observation when configured, or a cheap no-op otherwise."""
    client = _get_langfuse_client()
    if client is None:
        yield _NoopObservation()
        return

    started = perf_counter()
    try:
        context = client.start_as_current_observation(
            as_type=as_type,
            name=name,
            input=input,
            metadata=metadata,
        )
        span = context.__enter__()
    except Exception:
        logger.warning("Langfuse observation could not be started", exc_info=True)
        yield _NoopObservation()
        return

    try:
        yield span
    except BaseException as exc:
        try:
            span.update(
                level="ERROR",
                status_message=type(exc).__name__,
                metadata={"duration_ms": round((perf_counter() - started) * 1000, 2)},
            )
        except Exception:
            logger.debug("Langfuse error metadata could not be recorded", exc_info=True)
        try:
            context.__exit__(type(exc), exc, exc.__traceback__)
        except Exception:
            logger.debug("Langfuse observation could not be closed", exc_info=True)
        raise
    else:
        try:
            span.update(metadata={"duration_ms": round((perf_counter() - started) * 1000, 2)})
        except Exception:
            logger.debug("Langfuse observation metadata could not be recorded", exc_info=True)
        try:
            context.__exit__(None, None, None)
        except Exception:
            # SDK/network failures are deliberately isolated from the request.
            logger.debug("Langfuse observation could not be closed", exc_info=True)
