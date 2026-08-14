"""The single-agent execution loop.

:class:`Agent` is where the other modules meet: it drives a conversation with
the model, resolves tool calls through the registry, cache, and executor, and
submits to the guards before every step. Everything it does is recorded to an
:class:`~agentmeshai.event_log.EventLog`, and that recording is enough to
replay the whole run without issuing a single real call.

Two invariants make replay work, and both are load-bearing:

* **The model response is normalized to a plain dict before anything else
  touches it.** The loop, the message history, and the request hash all read
  that dict, never the SDK object — so a replayed turn builds a
  byte-identical next request and therefore hashes identically.
* **A :class:`~agentmeshai.event_log.ReplayLog` is consulted as an oracle,
  never used as the run's log.** The replayed run writes its own fresh event
  log, so a replay produces the same event sequence as the original rather
  than the original's events plus its own.
"""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Callable, Iterable, Optional, Union

from .event_log import (
    EventLog,
    PathLike,
    ReplayDivergenceError,
    ReplayLog,
    ReplayMismatchError,
    hash_input,
)
from .guardrails import (
    ApprovalRequiredError,
    BudgetExceededError,
    BudgetGuard,
    PermissionDeniedError,
    PermissionGuard,
)
from .models import (
    AgentConfig,
    Event,
    EventType,
    RunState,
    RunStatus,
    ToolResult,
)
from .registry import (
    SafeToolExecutor,
    ToolCache,
    ToolNotFoundError,
    ToolRegistry,
    requires_approval,
)

__all__ = ["Agent", "DEFAULT_MAX_TOKENS"]

#: Output ceiling for a single model call. Comfortably below the threshold
#: where a non-streaming request risks an HTTP timeout.
DEFAULT_MAX_TOKENS = 16_000


class Agent:
    """Runs one agent to completion, recording everything it does.

    Attributes:
        config: The agent's configuration.
        registry: Tools this agent can call.
        budget_guard: Ceilings enforced before every model call.
        permission_guard: Allowlist enforced before every tool call.
        executor: Runs tools without letting their failures escape.
        cache: Reuses tool results within a single run.
    """

    def __init__(
        self,
        config: AgentConfig,
        tool_registry: ToolRegistry,
        *,
        client: Any = None,
        allowed_tools: Optional[list[str]] = None,
        cache: Optional[ToolCache] = None,
        event_log_path: Optional[PathLike] = None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        extra_request_params: Optional[dict[str, Any]] = None,
        time_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        """Build an agent.

        Args:
            config: Name, model, prompt, ceilings, and gated tool names.
            tool_registry: Tools available to this agent.
            client: An Anthropic client. Constructed on first use when
                omitted, so importing this module never needs credentials.
            allowed_tools: Tool allowlist. ``None`` permits every registered
                tool.
            cache: Tool result cache. A fresh one is created when omitted;
                pass ``ToolCache(default_ttl_seconds=0)`` to disable reuse.
            event_log_path: JSONL file to record runs to. Recording is what
                makes a run replayable later.
            max_tokens: Output ceiling per model call.
            extra_request_params: Merged into every request — the place to
                opt into ``thinking``, ``output_config``, and similar,
                which the framework deliberately does not impose.
            time_fn: Monotonic clock, injectable for tests.
            sleep_fn: Sleep used for tool retry backoff, injectable for tests.
        """
        self.config = config
        self.registry = tool_registry
        self.cache = cache if cache is not None else ToolCache()
        self.event_log_path = event_log_path
        self.max_tokens = max_tokens
        self.extra_request_params = dict(extra_request_params or {})

        self.budget_guard = BudgetGuard(
            max_cost_usd=config.max_cost_usd,
            max_steps=config.max_steps,
            max_wall_clock_seconds=config.max_wall_clock_seconds,
        )
        self.permission_guard = PermissionGuard(allowed_tools)
        self.executor = SafeToolExecutor(
            config.requires_approval_for, sleep_fn=sleep_fn
        )

        self._client = client
        self._time_fn = time_fn

    # -- client ------------------------------------------------------------

    @property
    def client(self) -> Any:
        """The Anthropic client, constructed on first access if needed."""
        if self._client is None:
            import anthropic  # imported lazily: no credentials needed to import

            self._client = anthropic.Anthropic()
        return self._client

    # -- public API --------------------------------------------------------

    def run(
        self,
        goal: str,
        run_id: Optional[str] = None,
        *,
        replay_from: Optional[PathLike] = None,
    ) -> RunState:
        """Run the agent until it answers, is halted, or needs approval.

        Args:
            goal: What the agent should accomplish.
            run_id: Id for this run. Generated when omitted.
            replay_from: A JSONL recording to replay instead of making real
                calls. Model and tool responses are served from the
                recording, so the run reproduces without touching the
                network.

        Returns:
            The final :class:`~agentmeshai.models.RunState`. A run halted by
            a guard comes back as a well-formed state — ``BUDGET_EXCEEDED``,
            ``FAILED``, or ``WAITING_APPROVAL`` — rather than an exception.

        Raises:
            ReplayDivergenceError: If a replay makes a recorded call more
                often than the recording holds it.
            ReplayMismatchError: If a replay makes a call the recording
                never held. Both propagate deliberately — a diverged replay
                is not a run outcome, it is a broken premise.
        """
        state = RunState(
            goal=goal,
            status=RunStatus.RUNNING,
            run_id=run_id or str(uuid.uuid4()),
        )
        replay = ReplayLog(replay_from) if replay_from is not None else None
        # The replay log is an oracle, not this run's log: a replayed run
        # records its own events so the event sequence matches the original.
        log = EventLog(
            path=None if replay is not None else self.event_log_path,
            run_id=state.run_id,
        )
        started = self._time_fn()

        self._log(log, EventType.AGENT_START, {"goal": goal})

        try:
            self._loop(goal, state, log, replay, started)
        except (ReplayDivergenceError, ReplayMismatchError):
            # Ordered before the generic handler on purpose: a diverged
            # replay must surface to the caller, never be recorded as an
            # ordinary agent failure and swallowed.
            raise
        except Exception as exc:  # noqa: BLE001 - recorded as AGENT_ERROR
            self._log(
                log,
                EventType.AGENT_ERROR,
                {"error": f"{type(exc).__name__}: {exc}"},
            )
            state.status = RunStatus.FAILED

        return self._finalize(state, log)

    # -- the loop ----------------------------------------------------------

    def _loop(
        self,
        goal: str,
        state: RunState,
        log: EventLog,
        replay: Optional[ReplayLog],
        started: float,
    ) -> None:
        """Drive the conversation until the run reaches a terminal state."""
        messages: list[dict[str, Any]] = [{"role": "user", "content": goal}]
        tools = self.registry.to_anthropic_tools()
        step = 0

        while True:
            try:
                self.budget_guard.check(
                    log.total_cost_usd, step, self._time_fn() - started
                )
            except BudgetExceededError as err:
                # The guard's payload is already event-shaped; log it as-is.
                self._log(log, err.event_type, err.to_payload())
                state.status = RunStatus.BUDGET_EXCEEDED
                return

            response = self._call_model(messages, tools, log, replay)
            step += 1

            if response.get("stop_reason") != "tool_use":
                state.final_answer = _text_of(response)
                self._log(
                    log,
                    EventType.AGENT_COMPLETE,
                    {"final_answer": state.final_answer, "steps": step},
                )
                state.status = RunStatus.COMPLETE
                return

            messages.append({"role": "assistant", "content": response["content"]})

            tool_results: list[dict[str, Any]] = []
            for block in response["content"]:
                if block.get("type") != "tool_use":
                    continue

                outcome = self._handle_tool_use(block, state, log, replay)
                if outcome is None:
                    return  # halted: permission denied or awaiting approval
                tool_results.append(outcome)

            messages.append({"role": "user", "content": tool_results})

    def _handle_tool_use(
        self,
        block: dict[str, Any],
        state: RunState,
        log: EventLog,
        replay: Optional[ReplayLog],
    ) -> Optional[dict[str, Any]]:
        """Resolve one tool_use block.

        Returns:
            A ``tool_result`` content block to send back to the model, or
            ``None`` if the run must stop here.
        """
        name = block.get("name", "")
        params = block.get("input") or {}

        try:
            self.permission_guard.check(name)
        except PermissionDeniedError as err:
            self._log(log, err.event_type, err.to_payload())
            state.status = RunStatus.FAILED
            return None

        call_event = self._log(
            log,
            EventType.TOOL_CALL,
            {"tool_name": name, "params": params, "tool_use_id": block.get("id")},
        )

        result = self._resolve_tool(name, params, replay)

        if requires_approval(result):
            # Same convention as the executor: one definition of "needs a
            # human", carried across module boundaries by the ToolResult.
            err = ApprovalRequiredError.from_result(result, params)
            self._log(log, err.event_type, err.to_payload(), parent=call_event)
            state.status = RunStatus.WAITING_APPROVAL
            return None

        self._log(
            log,
            EventType.TOOL_RESULT,
            {
                "tool_name": name,
                "input_hash": _tool_hash(name, params),
                "response": {"result": result.result, "error": result.error},
                "latency_ms": result.latency_ms,
            },
            parent=call_event,
        )

        return {
            "type": "tool_result",
            "tool_use_id": block.get("id"),
            "content": _stringify(
                result.error if result.error is not None else result.result
            ),
            "is_error": result.error is not None,
        }

    # -- model calls -------------------------------------------------------

    def _call_model(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        log: EventLog,
        replay: Optional[ReplayLog],
    ) -> dict[str, Any]:
        """Issue one model call — or serve it from the recording — and log it."""
        request: dict[str, Any] = {
            "model": self.config.model,
            "max_tokens": self.max_tokens,
            "system": self.config.system_prompt,
            "messages": messages,
        }
        if tools:
            request["tools"] = tools
        request.update(self.extra_request_params)

        input_hash = hash_input(request)
        # Logged before the call so a crash mid-flight still leaves a trace.
        # It carries no `input_hash` key: only the outcome event below is
        # indexed for replay, so each logical call has exactly one recorded
        # response and exhaustion counting stays honest.
        request_event = self._log(
            log,
            EventType.LLM_CALL,
            {
                "phase": "request",
                "model": self.config.model,
                "request_hash": input_hash,
                "message_count": len(messages),
            },
        )

        if replay is not None:
            response = replay.get_recorded_response(
                EventType.LLM_CALL, input_hash
            )
        else:
            response = _normalize_response(self.client.messages.create(**request))

        usage = response.get("usage") or {}
        self._log(
            log,
            EventType.LLM_CALL,
            {
                "phase": "response",
                "model": self.config.model,
                "input_hash": input_hash,
                "response": response,
                "input_tokens": usage.get("input_tokens", 0),
                "output_tokens": usage.get("output_tokens", 0),
                "stop_reason": response.get("stop_reason"),
            },
            parent=request_event,
        )
        return response

    # -- tools -------------------------------------------------------------

    def _resolve_tool(
        self,
        name: str,
        params: dict[str, Any],
        replay: Optional[ReplayLog],
    ) -> ToolResult:
        """Produce a tool result from the recording, the cache, or the tool."""
        if replay is not None:
            recorded = replay.get_recorded_response(
                EventType.TOOL_RESULT, _tool_hash(name, params)
            )
            return ToolResult(
                tool_name=name,
                result=recorded.get("result"),
                error=recorded.get("error"),
                latency_ms=0.0,
            )

        gated = name in self.executor.requires_confirmation
        # The cache must never answer for a gated tool, or an earlier
        # approved call would silently authorize a later one.
        if not gated and self.cache.has(name, params):
            return ToolResult(
                tool_name=name,
                result=self.cache.get(name, params),
                error=None,
                latency_ms=0.0,
            )

        try:
            func = self.registry.get(name)
        except ToolNotFoundError as exc:
            return ToolResult(
                tool_name=name, result=None, error=str(exc), latency_ms=0.0
            )

        result = self.executor.execute(func, params, tool_name=name)
        if not gated and result.error is None:
            self.cache.set(name, params, result.result)
        return result

    # -- bookkeeping -------------------------------------------------------

    def _log(
        self,
        log: EventLog,
        event_type: EventType,
        payload: dict[str, Any],
        *,
        parent: Optional[Event] = None,
    ) -> Event:
        """Append an event for this agent and return it."""
        event = Event(
            type=event_type,
            agent_name=self.config.name,
            payload=payload,
            parent_event_id=parent.id if parent is not None else None,
        )
        log.append(event)
        return event

    def _finalize(self, state: RunState, log: EventLog) -> RunState:
        """Copy the log's events and cost onto the run state."""
        state.events = log.get_events()
        state.total_cost_usd = log.total_cost_usd
        return state

    def __repr__(self) -> str:
        return (
            f"Agent(name={self.config.name!r}, model={self.config.model!r}, "
            f"tools={self.registry.names()})"
        )


# --------------------------------------------------------------------------
# Response handling
# --------------------------------------------------------------------------


def _normalize_response(response: Any) -> dict[str, Any]:
    """Reduce an SDK response to the plain dict the loop and replay share.

    Only the blocks the loop acts on are kept. Anything else the model
    returns (thinking blocks, server-tool blocks) is dropped rather than
    guessed at.

    Args:
        response: A Messages API response object.

    Returns:
        A JSON-safe dict with ``content``, ``stop_reason``, ``model``, and
        ``usage``.
    """
    content: list[dict[str, Any]] = []
    for block in getattr(response, "content", []) or []:
        block_type = getattr(block, "type", None)
        if block_type == "text":
            content.append({"type": "text", "text": block.text})
        elif block_type == "tool_use":
            content.append(
                {
                    "type": "tool_use",
                    "id": block.id,
                    "name": block.name,
                    "input": dict(block.input or {}),
                }
            )

    usage = getattr(response, "usage", None)
    return {
        "content": content,
        "stop_reason": getattr(response, "stop_reason", None),
        "model": getattr(response, "model", None),
        "usage": {
            "input_tokens": getattr(usage, "input_tokens", 0) if usage else 0,
            "output_tokens": getattr(usage, "output_tokens", 0) if usage else 0,
        },
    }


def _text_of(response: dict[str, Any]) -> str:
    """Join the text blocks of a normalized response."""
    return "".join(
        block.get("text", "")
        for block in response.get("content", [])
        if block.get("type") == "text"
    )


def _tool_hash(name: str, params: dict[str, Any]) -> str:
    """Return the replay key for a tool call."""
    return hash_input({"tool_name": name, "params": params})


def _stringify(value: Any) -> str:
    """Render a tool result as the string the API expects."""
    if isinstance(value, str):
        return value
    return json.dumps(value, default=str)
