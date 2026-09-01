# agentmeshai

A lightweight multi-agent orchestration framework for LLM agents, built
around the things that get hard once a run is more than a demo: reproducing
what happened, stopping a runaway loop, and putting a human in the way of an
irreversible action.

**Status: early, and not production-hardened.** The design is settled and
the behavior is well covered by tests, but see [Limitations](#limitations)
before putting it near real traffic.

## Why

LangChain, CrewAI, and AutoGen make it easy to get multiple agents talking
to each other. They make it harder to answer the questions that matter once
you're not just demoing — these four are what this framework is actually
for:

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
  agent has ceilings on cost, step count, and wall-clock time, an
  orchestration has a global ceiling on top, and a structural iteration cap
  applies even when every ceiling is unset. Ceilings are checked before each
  call, so spend is bounded by what is already in flight — a call in
  progress cannot be un-spent.

agentmeshai keeps its dependency footprint minimal: the `anthropic` SDK
plus the Python standard library. No other agent framework is pulled in.

## What works

- **Event log** — append-only recording, JSONL persistence, per-model cost
  tracking, deterministic replay, and divergence detection.
  → [`docs/event-log.md`](docs/event-log.md)
- **Tool registry** — schema/implementation registration, Anthropic `tools`
  rendering, a TTL result cache, and an executor that turns tool failures
  into results instead of exceptions.
  → [`docs/registry.md`](docs/registry.md)
- **Guardrails** — per-agent and global budget ceilings, tool allowlists,
  and approval gating, all raising structured errors that double as event
  payloads.
  → [`docs/guardrails.md`](docs/guardrails.md)
- **Agent** — the single-agent loop, replayable, and pausable for human
  sign-off with a resume that rebuilds the conversation from the event log
  rather than from memory (so a pause survives a process restart). A model
  refusal ends the run `FAILED` with its own event type, never reported as
  a successful completion.
  → [`docs/agent.md`](docs/agent.md)
- **Orchestrator** — a task DAG whose independent nodes run concurrently,
  passing each node's answer into its dependents' goals, recording into one
  shared log that the whole multi-agent run can be replayed and resumed from.
  → [`docs/orchestrator.md`](docs/orchestrator.md)

## Documentation

Full capability reference, one page per module, with runnable snippets
verified against the actual code: **[`docs/`](docs/README.md)**.

For complete, working programs rather than snippets — a 3-node research
pipeline and an approval-gated pipeline with pause/resume — see
[`examples/`](examples/README.md).

## Limitations

Known and deliberate, so you can judge whether this fits:

- **Thinly exercised against the real API.** The suite is 280 tests, but
  only four of them (`tests/test_integration.py`, opt-in via
  `AGENTMESHAI_INTEGRATION=1`) make real calls. Everything else runs
  against a fake client.
- **No framework-level retries on model calls.** The SDK itself retries
  `429`/`5xx`/connection errors twice by default (`max_retries=2`); once
  those are exhausted the whole run ends `FAILED` with no
  `SafeToolExecutor`-style retry+backoff layer of its own. Tool calls get
  that treatment, model calls don't.
- **No streaming**, so a single call is bounded by the non-streaming
  timeout. Long outputs need `max_tokens` kept modest.
- **Approvals are in-memory.** `ApprovalManager` does not survive a restart;
  production wants a database or queue behind it.
- **Budget ceilings bound new work, not work in flight.** A concurrent wave
  can overshoot by up to the cost of the calls already running.
- **No async.** Concurrency is threads, which is fine for IO-bound agent
  work but is not `asyncio`.
- **Cost figures are list-price estimates** from a hardcoded table in
  `event_log.py`, not billed amounts. Update it as prices change.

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
    event_log.py      # append-only event log, cost tracking, deterministic replay
    registry.py        # tool registry, result cache, safe execution
    guardrails.py       # budget/permission guards, approval flow
    agent.py             # single-agent execution loop
    orchestrator.py       # multi-agent DAG coordination
  docs/                  # capability reference, one page per module — see docs/README.md
  examples/               # runnable end-to-end programs — see examples/README.md
  tests/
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
