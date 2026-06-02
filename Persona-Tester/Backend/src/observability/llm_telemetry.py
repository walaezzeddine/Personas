"""Cost, token-usage and quality-score helpers layered on top of langfuse_client.

The thin wrapper in ``langfuse_client`` knows how to open/close observations but
never reports *how many tokens* a call used or *what it cost* — so Langfuse shows
$0 for every trace. This module fills that gap:

* ``record_generation_usage`` extracts token usage from an LLM response and
  attaches ``usage_details`` (and optionally ``cost_details``) to a Langfuse
  generation, so Langfuse can attribute cost using the per-model prices.
* ``score_current_run`` emits run-level quality scores (success / pass-rate /
  status) on the active trace.

Cloud-only: there is no local aggregation here. Every helper degrades to a
no-op when Langfuse is disabled, missing, or misconfigured.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Optional

from .langfuse_client import _get_client

logger = logging.getLogger(__name__)

_TRUTHY = {"1", "true", "yes", "on"}

# USD per 1M tokens. These are reference rates — verify against your provider's
# (and, for Kimi-K2.6, your Azure deployment's) actual pricing. Langfuse also
# has its own per-model price table configured in the project settings; when
# LANGFUSE_SEND_EXPLICIT_COSTS is false we let Langfuse compute cost from those
# and only send token usage. The table below is used when explicit cost details
# are requested.
_MODEL_PRICES_USD_PER_1M: Dict[str, Dict[str, Dict[str, float]]] = {
    "openai": {
        "kimi-k2.6": {"input": 0.60, "output": 2.50},
        "gpt-4o": {"input": 2.50, "output": 10.00},
        "gpt-4o-mini": {"input": 0.15, "output": 0.60},
        "gpt-4.1-mini": {"input": 0.40, "output": 1.60},
    },
    "groq": {
        "llama-3.3-70b-versatile": {"input": 0.59, "output": 0.79},
    },
    "github": {
        "gpt-4o-mini": {"input": 0.15, "output": 0.60},
        "openai/gpt-4o-mini": {"input": 0.15, "output": 0.60},
        "gpt-4.1-mini": {"input": 0.40, "output": 1.60},
        "openai/gpt-4.1-mini": {"input": 0.40, "output": 1.60},
    },
    "google": {
        "gemini-1.5-flash": {"input": 0.075, "output": 0.30},
    },
    "ollama": {"*": {"input": 0.0, "output": 0.0}},
}


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in _TRUTHY


def should_send_explicit_costs() -> bool:
    """When true, send computed ``cost_details`` instead of relying on Langfuse's
    own per-model price table."""
    return _env_bool("LANGFUSE_SEND_EXPLICIT_COSTS", False)


def _pricing_for(provider: str, model: str) -> Optional[Dict[str, float]]:
    table = _MODEL_PRICES_USD_PER_1M.get(str(provider or "").strip().lower())
    if not table:
        return None
    key = str(model or "").strip().lower()
    return table.get(key) or table.get(key.removeprefix("openai/")) or table.get("*")


def extract_token_usage(response: Any) -> Dict[str, Optional[int]]:
    """Best-effort input/output/total token extraction across LLM response shapes
    (LangChain ``usage_metadata``, OpenAI ``response_metadata.token_usage``,
    Gemini candidate counts, or a plain dict)."""
    candidates = []
    try:
        usage_metadata = getattr(response, "usage_metadata", None)
        if usage_metadata:
            candidates.append(usage_metadata)
        meta = getattr(response, "response_metadata", None)
        if isinstance(meta, dict):
            for key in ("token_usage", "usage"):
                if meta.get(key):
                    candidates.append(meta[key])
        if isinstance(response, dict):
            for key in ("usage", "usage_metadata"):
                if response.get(key):
                    candidates.append(response[key])
    except Exception:
        pass

    def read(usage: Any, *names: str) -> Optional[int]:
        for name in names:
            try:
                value = usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
            except Exception:
                value = None
            if value is not None:
                try:
                    return int(value)
                except (TypeError, ValueError):
                    continue
        return None

    merged: Dict[str, Optional[int]] = {"input": None, "output": None, "total": None}
    for usage in candidates:
        values = {
            "input": read(usage, "input_tokens", "prompt_tokens", "prompt_token_count"),
            "output": read(usage, "output_tokens", "completion_tokens", "completion_token_count", "candidates_token_count"),
            "total": read(usage, "total_tokens", "total_token_count"),
        }
        for key, value in values.items():
            if merged[key] is None and value is not None:
                merged[key] = value

    if merged["total"] is None:
        known = [value for value in (merged["input"], merged["output"]) if value is not None]
        merged["total"] = sum(known) if known else None
    return merged


def estimate_cost_for_usage(
    provider: str,
    model: str,
    input_tokens: Optional[int],
    output_tokens: Optional[int],
) -> Optional[float]:
    prices = _pricing_for(provider, model)
    if not prices:
        return None
    input_price = prices.get("input")
    output_price = prices.get("output")
    if input_price is None or output_price is None:
        return None
    if input_tokens is None and output_tokens is None:
        return None
    cost = ((int(input_tokens or 0) * input_price) + (int(output_tokens or 0) * output_price)) / 1_000_000.0
    return round(cost, 6)


def _usage_details(usage: Dict[str, Optional[int]]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for key in ("input", "output", "total"):
        if usage.get(key) is not None:
            out[key] = int(usage[key])
    return out


def _cost_details(
    provider: str,
    model: str,
    usage: Dict[str, Optional[int]],
    total_cost: Optional[float],
) -> Dict[str, float]:
    if total_cost is None:
        return {}
    details: Dict[str, float] = {}
    prices = _pricing_for(provider, model)
    if prices and usage.get("input") is not None and usage.get("output") is not None:
        if prices.get("input") is not None:
            details["input"] = round((int(usage["input"]) * prices["input"]) / 1_000_000.0, 6)
        if prices.get("output") is not None:
            details["output"] = round((int(usage["output"]) * prices["output"]) / 1_000_000.0, 6)
    details["total"] = round(float(total_cost), 6)
    return details


def record_generation_usage(
    observation: Any,
    response: Any,
    *,
    provider: str,
    model: str,
    output: Any = None,
    level: Optional[str] = None,
    status_message: Optional[str] = None,
) -> Dict[str, Any]:
    """Attach token usage (+ optional USD cost) to a Langfuse generation.

    Returns ``{"usage": {...}, "cost_usd": float|None}`` so callers can log or
    aggregate locally. Safe to call with a Noop observation / when Langfuse is
    disabled — it simply returns the parsed usage without sending anything.
    """
    usage = extract_token_usage(response)
    cost = estimate_cost_for_usage(provider, model, usage.get("input"), usage.get("output"))

    if observation is None or not hasattr(observation, "update"):
        return {"usage": usage, "cost_usd": cost}

    payload: Dict[str, Any] = {}
    usage_details = _usage_details(usage)
    if usage_details:
        payload["usage_details"] = usage_details
    if cost is not None and should_send_explicit_costs():
        cost_details = _cost_details(provider, model, usage, cost)
        if cost_details:
            payload["cost_details"] = cost_details
    if output is not None:
        payload["output"] = output
    if level is not None:
        payload["level"] = level
    if status_message is not None:
        payload["status_message"] = status_message

    if payload:
        try:
            observation.update(**payload)
        except Exception as exc:
            logger.debug("Langfuse usage/cost update skipped: %s", exc)
    return {"usage": usage, "cost_usd": cost}


class RunSpan:
    """A manually started/stopped run observation.

    Lets a long method open a root span without wrapping its whole body in a
    ``with`` block — call ``end()`` from a ``finally``. While open, the span is
    the current Langfuse context, so nested generations attach beneath it and
    ``langfuse_update_current_trace`` / ``score_current_run`` target its trace.
    """

    def __init__(self, context_manager: Any = None, observation: Any = None) -> None:
        self._context_manager = context_manager
        self.observation = observation

    def end(self) -> None:
        if self._context_manager is None:
            return
        try:
            self._context_manager.__exit__(None, None, None)
        except Exception as exc:
            logger.debug("Langfuse run span close skipped: %s", exc)
        finally:
            self._context_manager = None


def start_run_span(
    name: str,
    *,
    as_type: str = "agent",
    input: Any = None,
    metadata: Optional[Dict[str, Any]] = None,
    trace_id: Optional[str] = None,
) -> RunSpan:
    """Open a root run observation that stays current until ``RunSpan.end()``."""
    client = _get_client()
    if client is None or not hasattr(client, "start_as_current_observation"):
        return RunSpan()
    kwargs: Dict[str, Any] = {"as_type": as_type, "name": name}
    if input is not None:
        kwargs["input"] = input
    if metadata is not None:
        kwargs["metadata"] = metadata
    if trace_id:
        kwargs["trace_context"] = {"trace_id": trace_id, "parent_span_id": "0000000000000000"}
    try:
        context_manager = client.start_as_current_observation(**kwargs)
        observation = context_manager.__enter__()
        return RunSpan(context_manager, observation)
    except Exception as exc:
        logger.debug("Langfuse run span start skipped: %s", exc)
        return RunSpan()


def score_current_run(
    *,
    success: bool,
    pass_rate: Optional[float] = None,
    status: str = "",
    comment: str = "",
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Emit run-level quality scores on the current Langfuse trace.

    Adds ``run_success`` (boolean), and optionally ``run_pass_rate`` (numeric)
    and ``run_status`` (categorical). No-op when Langfuse is disabled.
    """
    client = _get_client()
    if client is None or not hasattr(client, "score_current_trace"):
        return
    clean_metadata = {key: value for key, value in (metadata or {}).items() if value is not None} or None
    try:
        client.score_current_trace(
            name="run_success",
            value=1.0 if success else 0.0,
            data_type="BOOLEAN",
            comment=comment or None,
            metadata=clean_metadata,
        )
        if pass_rate is not None:
            client.score_current_trace(
                name="run_pass_rate",
                value=round(float(pass_rate), 6),
                data_type="NUMERIC",
                metadata=clean_metadata,
            )
        if status:
            client.score_current_trace(
                name="run_status",
                value=str(status),
                data_type="CATEGORICAL",
                metadata=clean_metadata,
            )
    except Exception as exc:
        logger.debug("Langfuse run scoring skipped: %s", exc)
