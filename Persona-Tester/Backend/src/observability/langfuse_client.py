"""Small, safe wrapper around Langfuse.

Langfuse is optional for this project. These helpers intentionally degrade to
no-ops when the package is missing, disabled, or misconfigured.
"""

from __future__ import annotations

import hashlib
import logging
import os
from contextlib import contextmanager, nullcontext
from typing import Any, ContextManager, Dict, Iterator, List, Optional

logger = logging.getLogger(__name__)

_TRUTHY = {"1", "true", "yes", "on"}
_FALSEY = {"0", "false", "no", "off", ""}
_client: Any = None
_client_init_attempted = False
_client_init_error_logged = False


class _NoopObservation:
    id: Optional[str] = None
    trace_id: Optional[str] = None

    def update(self, **_: Any) -> None:
        return None

    def end(self, **_: Any) -> None:
        return None

    def set_trace_as_public(self) -> None:
        return None


def _env_flag(name: str, default: bool = False) -> bool:
    raw = str(os.getenv(name, "")).strip().lower()
    if raw in _TRUTHY:
        return True
    if raw in _FALSEY:
        return False
    return default


def _credentials_present() -> bool:
    return bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))


def langfuse_enabled() -> bool:
    """Return True only when Langfuse should be used."""
    return _env_flag("LANGFUSE_ENABLED", default=False) and _credentials_present()


def _normalize_langfuse_env() -> None:
    # Langfuse SDK v3+ uses LANGFUSE_BASE_URL. Keep LANGFUSE_HOST working for
    # older local notes/configs without forcing users to duplicate values.
    if not os.getenv("LANGFUSE_BASE_URL") and os.getenv("LANGFUSE_HOST"):
        os.environ["LANGFUSE_BASE_URL"] = os.getenv("LANGFUSE_HOST", "")


def _get_client() -> Any:
    global _client, _client_init_attempted, _client_init_error_logged

    if not langfuse_enabled():
        return None
    if _client is not None:
        return _client
    if _client_init_attempted:
        return None

    _client_init_attempted = True
    _normalize_langfuse_env()
    try:
        from langfuse import get_client

        _client = get_client()
        return _client
    except Exception as exc:  # pragma: no cover - depends on optional package/env
        if not _client_init_error_logged:
            logger.warning("Langfuse disabled: %s", exc)
            _client_init_error_logged = True
        return None


def langfuse_trace_id(seed: str) -> str:
    """Create a deterministic 32-hex trace id from an external execution id."""
    return hashlib.md5(seed.encode("utf-8")).hexdigest()


def langfuse_trace_url(trace_id: Optional[str] = None) -> Optional[str]:
    client = _get_client()
    if client is not None and hasattr(client, "get_trace_url"):
        try:
            url = client.get_trace_url(trace_id=trace_id) if trace_id else client.get_trace_url()
            if url:
                return url
        except Exception:
            pass

    project_id = os.getenv("LANGFUSE_PROJECT_ID")
    base_url = os.getenv("LANGFUSE_BASE_URL") or os.getenv("LANGFUSE_HOST")
    if trace_id and project_id and base_url:
        return f"{base_url.rstrip('/')}/project/{project_id}/traces/{trace_id}"
    return None


def langfuse_update_current_trace(**kwargs: Any) -> None:
    # Legacy v3 API. langfuse v4 removed update_current_trace in favour of the
    # propagate_attributes context manager (see langfuse_trace_attributes). Kept
    # as a no-op-safe shim so older call sites do not crash on v4.
    client = _get_client()
    if client is None or not hasattr(client, "update_current_trace"):
        return None
    try:
        clean = {key: value for key, value in kwargs.items() if value is not None}
        if clean:
            client.update_current_trace(**clean)
    except Exception as exc:
        logger.debug("Langfuse trace update skipped: %s", exc)
    return None


def langfuse_trace_attributes(
    *,
    name: Optional[str] = None,
    user_id: Optional[str] = None,
    session_id: Optional[str] = None,
    tags: Optional[List[str]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> ContextManager[Any]:
    """Return a context manager that sets trace-level attributes (langfuse v4).

    v4 has no ``update_current_trace``; trace name/session/user/tags are set via
    the module-level ``propagate_attributes`` context manager, which stamps the
    currently active span and every child span created inside it. Enter it as
    early as possible inside the run span. Degrades to a ``nullcontext`` when
    Langfuse is disabled or the SDK lacks the API.
    """
    client = _get_client()
    if client is None:
        return nullcontext()
    try:
        from langfuse import propagate_attributes
    except Exception:
        return nullcontext()

    # propagate_attributes requires metadata values to be strings.
    str_metadata: Optional[Dict[str, str]] = None
    if metadata:
        str_metadata = {str(k): str(v) for k, v in metadata.items() if v is not None} or None

    kwargs: Dict[str, Any] = {
        "trace_name": name,
        "user_id": user_id,
        "session_id": session_id,
        "tags": list(tags) if tags else None,
        "metadata": str_metadata,
    }
    kwargs = {key: value for key, value in kwargs.items() if value is not None}
    if not kwargs:
        return nullcontext()
    try:
        return propagate_attributes(**kwargs)
    except Exception as exc:
        logger.debug("Langfuse trace attributes skipped: %s", exc)
        return nullcontext()


def langfuse_update_observation(observation: Any, **kwargs: Any) -> None:
    if observation is None:
        return None
    try:
        clean = {key: value for key, value in kwargs.items() if value is not None}
        if clean and hasattr(observation, "update"):
            observation.update(**clean)
    except Exception as exc:
        logger.debug("Langfuse observation update skipped: %s", exc)
    return None


@contextmanager
def langfuse_observation(
    name: str,
    *,
    as_type: str = "span",
    trace_id: Optional[str] = None,
    input: Any = None,
    metadata: Optional[Dict[str, Any]] = None,
    model: Optional[str] = None,
    level: Optional[str] = None,
    status_message: Optional[str] = None,
) -> Iterator[Any]:
    client = _get_client()
    if client is None or not hasattr(client, "start_as_current_observation"):
        yield _NoopObservation()
        return

    kwargs: Dict[str, Any] = {
        "as_type": as_type,
        "name": name,
        "input": input,
        "metadata": metadata,
        "model": model,
        "level": level,
        "status_message": status_message,
    }
    kwargs = {key: value for key, value in kwargs.items() if value is not None}
    if trace_id:
        kwargs["trace_context"] = {
            "trace_id": trace_id,
            "parent_span_id": "0000000000000000",
        }

    try:
        observation_context = client.start_as_current_observation(**kwargs)
    except Exception as exc:  # pragma: no cover - depends on optional package/env
        logger.debug("Langfuse observation skipped: %s", exc)
        yield _NoopObservation()
        return

    with observation_context as observation:
        yield observation


def langfuse_flush() -> None:
    client = _get_client()
    if client is None or not hasattr(client, "flush"):
        return None
    try:
        client.flush()
    except Exception as exc:
        logger.debug("Langfuse flush skipped: %s", exc)
    return None
