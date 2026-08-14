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

This is early scaffolding: core data models are defined, but agent,
orchestrator, registry, event log, and guardrail logic are not yet
implemented.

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
