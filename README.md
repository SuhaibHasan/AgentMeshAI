# agentmeshai

A lightweight multi-agent orchestration framework for building systems of
LLM agents that you can actually trust in production.

## Why

LangChain, CrewAI, and AutoGen make it easy to get multiple agents talking
to each other. They make it much harder to answer the questions that
matter once you're not just demoing:

- **What exactly happened, and can I make it happen again?** Runs are
  built around an append-only event log, so a run can be deterministically
  replayed from its recorded events instead of re-invoking non-deterministic
  LLM and tool calls.
- **Where did my code stop matching what it used to do?** Replay doesn't
  just reproduce a past run — it tells you the exact point where current
  code stops matching recorded behavior. Divergence detection, not just
  replay.
- **Can a human step in before something irreversible happens?** Approval
  gates are a first-class part of agent configuration, not something you
  bolt on with callbacks. Any tool can be marked as requiring explicit
  human sign-off before it executes.
- **What stops an agent loop from burning through your budget?** Every
  agent is configured with hard ceilings on cost, step count, and wall-clock
  time. Exceeding one halts the run rather than degrading gracefully into a
  runaway bill.

agentmeshai keeps its dependency footprint minimal: the `anthropic` SDK
plus the Python standard library. No other agent framework is pulled in.

## Status

Early days. Implemented so far: the core data models; the event log —
append-only recording, JSONL persistence, deterministic replay, and cost
tracking; the tool registry — schema/implementation registration, Anthropic
`tools` rendering, a TTL result cache, and an executor that turns tool
failures into results instead of exceptions; the guardrails — hard budget
ceilings, tool allowlists, and approval gating; and the single-agent loop,
which ties all of the above together, can replay a recorded run without
issuing a call, and can pause for human sign-off and resume afterwards; and
the orchestrator — a task DAG whose independent nodes run concurrently,
passing each node's answer into its dependents' goals.

Every agent in an orchestrated run records into one shared event log, so
the whole multi-agent execution is a single ordered, replayable sequence
rather than a pile of per-agent logs that cannot be reassembled. Events stay
attributable per node through their run ids, and a global budget ceiling
applies on top of each agent's own.

A run that hits a gated tool returns `WAITING_APPROVAL` without executing
it, and `ApprovalManager` queues the request for a reviewer.
`Agent.resume(state, approved=...)` continues from there — rebuilding the
conversation from the event log rather than from memory, so a pause
survives a process restart. A denial is fed back to the model as a failed
tool result explaining what happened, so it can route around the refusal
instead of the run simply dying.

Guardrail breaches raise structured exceptions rather than bare messages —
each carries the limit or tool involved and the run state at the breach, and
renders itself as an event payload via `to_payload()`. Approval has exactly
one definition across the codebase: `registry.requires_approval()` decides
whether an outcome needs sign-off, and `ApprovalRequiredError` carries the
`ToolResult` that predicate accepted rather than re-deriving the condition.

The recording convention behind replay is deliberately small: an event's
payload carries the hash of its inputs under `input_hash` and the value the
call returned under `response`. During replay, `ReplayLog` serves those
recorded responses back keyed by `(event type, input hash)`, so a past run
reproduces without issuing a single real call.

Replay is strict in both directions. A call whose inputs match nothing in the
recording raises `ReplayMismatchError` rather than falling through to the
network; a call that matches but has already consumed every response recorded
for that key raises `ReplayDivergenceError`, carrying the run id, sequence
number, and recorded-vs-requested counts of the step where the two runs parted
ways. Passing `on_exhaustion="repeat_last"` restores the lenient behavior — an
explicit choice, never a silent default.

```python
from agentmeshai.event_log import EventLog, ReplayLog, hash_input
from agentmeshai.models import Event, EventType

log = EventLog("runs/run-a.jsonl", run_id="run-a")
log.append(Event(
    type=EventType.LLM_CALL,
    agent_name="researcher",
    payload={
        "model": "claude-opus-5",
        "input_tokens": 1200,
        "output_tokens": 350,
        "input_hash": hash_input({"model": "claude-opus-5", "prompt": prompt}),
        "response": answer,
    },
))
log.total_cost_usd  # priced automatically from the token counts

replay = ReplayLog("runs/run-a.jsonl")
replay.get_recorded_response(EventType.LLM_CALL, some_hash)  # -> answer
```

## Project layout

```
agentmeshai/
  agentmeshai/
    __init__.py
    models.py        # core dataclasses: ToolSchema, Event, AgentConfig, RunState, ...
    registry.py       # tool registry
    agent.py          # single-agent execution
    orchestrator.py    # multi-agent orchestration
    event_log.py       # append-only event log / deterministic replay
    guardrails.py       # approval gates and budget enforcement
  tests/
    __init__.py
  pyproject.toml
  README.md
  .gitignore
```

## Installing

```bash
pip install -e ".[dev]"
```

## Running tests

```bash
pytest
```
