"""A duck-typed Anthropic-client wrapper for agentmeshai.Agent(client=...).

agentmeshai.agent.Agent only ever calls `self.client.messages.create(**request)`
(see agentmeshai/agent.py:_call_model) -- it never imports or type-checks
`anthropic.Anthropic` itself. That makes the client argument a clean
integration point for context_optimizer with zero changes to agentmeshai:
swap in an object whose `.messages.create(**kwargs)` runs
`context_optimizer.optimizer.prepare()` on the request before forwarding it
to the real client.

This module also independently records real usage (including
cache_creation_input_tokens / cache_read_input_tokens) for every call. That
is deliberate, not redundant with agentmeshai's own EventLog.total_cost_usd:
agentmeshai's CostTracker.estimate() only ever reads `input_tokens` and
`output_tokens` from a priced event (see agentmeshai/event_log.py and
agent.py's _normalize_response, which only carries those two fields into the
event payload) -- it has no concept of cache pricing at all. Trusting it for
a raw-vs-optimized cost comparison would silently ignore prompt caching
entirely, which is the exact thing this comparison is trying to measure.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from context_optimizer import optimizer


@dataclass
class UsageRecorder:
    """Accumulates real per-call usage (all four token fields) across every
    node in one orchestration run."""

    calls: list[dict] = field(default_factory=list)

    def record(self, *, agent_name: str, model: str, usage: Any) -> None:
        self.calls.append(
            {
                "agent_name": agent_name,
                "model": model,
                "input_tokens": getattr(usage, "input_tokens", 0) or 0,
                "output_tokens": getattr(usage, "output_tokens", 0) or 0,
                "cache_creation_input_tokens": getattr(usage, "cache_creation_input_tokens", 0) or 0,
                "cache_read_input_tokens": getattr(usage, "cache_read_input_tokens", 0) or 0,
            }
        )


class _MessagesProxy:
    def __init__(
        self,
        real_client: Any,
        recorder: UsageRecorder,
        agent_name: str,
        use_optimizer: bool,
        telemetry_db_path: Optional[str],
    ) -> None:
        self._real_client = real_client
        self._recorder = recorder
        self._agent_name = agent_name
        self._use_optimizer = use_optimizer
        self._telemetry_db_path = telemetry_db_path

    def create(self, **kwargs: Any) -> Any:
        if self._use_optimizer:
            prepared = optimizer.prepare(
                messages=kwargs["messages"],
                tools=kwargs.get("tools"),
                system=kwargs.get("system"),
                client=self._real_client,
                telemetry_db_path=self._telemetry_db_path,
            )
            kwargs = {**kwargs, **prepared}
            kwargs = {k: v for k, v in kwargs.items() if v is not None}

        response = self._real_client.messages.create(**kwargs)
        self._recorder.record(
            agent_name=self._agent_name,
            model=kwargs.get("model", "?"),
            usage=getattr(response, "usage", None),
        )
        return response


class InstrumentedClient:
    """Wraps a real anthropic.Anthropic() client for one agentmeshai node.

    Every agentmeshai.agent.Agent instance takes its own `client=`, so build
    one InstrumentedClient per node (see pipeline.py's agent_factory) --
    that's what lets `agent_name` on each recorded call be accurate.
    """

    def __init__(
        self,
        real_client: Any,
        recorder: UsageRecorder,
        agent_name: str,
        *,
        use_optimizer: bool,
        telemetry_db_path: Optional[str] = None,
    ) -> None:
        self.messages = _MessagesProxy(
            real_client, recorder, agent_name, use_optimizer, telemetry_db_path
        )
