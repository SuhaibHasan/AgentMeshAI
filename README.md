# agentmeshai

A lightweight multi-agent orchestration framework for building systems of
LLM agents that you can actually trust in production.

## Why

LangChain, CrewAI, and AutoGen make it easy to get multiple agents talking
to each other. They make it much harder to answer three questions that
matter once you're not just demoing:

- **What exactly happened, and can I make it happen again?** Runs are
  built around an append-only event log, so a run can be deterministically
  replayed from its recorded events instead of re-invoking non-deterministic
  LLM and tool calls.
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

Early days. The core data models and the event log — append-only recording,
JSONL persistence, deterministic replay, and cost tracking — are implemented.
The agent, orchestrator, registry, and guardrail modules are still stubs.

The recording convention behind replay is deliberately small: an event's
payload carries the hash of its inputs under `input_hash` and the value the
call returned under `response`. During replay, `ReplayLog` serves those
recorded responses back keyed by `(event type, input hash)`, so a past run
reproduces without issuing a single real call — and a call that doesn't match
the recording raises rather than silently falling through to the network.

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
