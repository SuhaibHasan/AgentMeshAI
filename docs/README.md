# agentmeshai documentation

Reference documentation for each capability, grounded in the actual code —
every signature below was pulled from `inspect.signature` against the
installed package, and the runnable snippets were executed against it
before being written down. If something here and the code disagree, the
code is right; open an issue.

For the pitch and current limitations, see the [top-level README](../README.md).
For end-to-end runnable programs, see [`../examples/`](../examples/).

## Capability map

| Doc | Module | What it covers |
|---|---|---|
| [`event-log.md`](event-log.md) | `agentmeshai.event_log` | Append-only recording, JSONL persistence, per-model cost tracking, deterministic replay, divergence detection |
| [`registry.md`](registry.md) | `agentmeshai.registry` | Tool registration, the Anthropic `tools` wire format, result caching, safe (non-raising, retrying) execution |
| [`guardrails.md`](guardrails.md) | `agentmeshai.guardrails` | Budget ceilings, tool allowlists, human approval gates, the queue that tracks paused calls |
| [`agent.md`](agent.md) | `agentmeshai.agent` | The single-agent loop: what happens on every iteration, pausing for approval, resuming, replaying a recorded run |
| [`orchestrator.md`](orchestrator.md) | `agentmeshai.orchestrator` | Multi-agent DAGs: dependency graphs, concurrent waves, a global budget on top of per-agent ones, orchestration-level replay and resume |

## Reading order

If you're new to the repo:

1. **`event-log.md`** first — every other module either writes to this or
   reads structured errors shaped for it. The replay/divergence model here
   is the thing the rest of the framework is built around.
2. **`registry.md`** and **`guardrails.md`** — the two things an `Agent`
   composes together.
3. **`agent.md`** — how a single run actually proceeds, step by step.
4. **`orchestrator.md`** — last, because it's `Agent` run many times over a
   dependency graph, sharing one log; nothing in it is a new primitive.

## Module layout

```
agentmeshai/
  models.py         # ToolSchema, ToolResult, EventType, Event, AgentConfig, RunState, RunStatus
  event_log.py       # EventLog, ReplayLog, CostTracker, hash_input
  registry.py        # ToolRegistry, ToolCache, SafeToolExecutor
  guardrails.py       # BudgetGuard, PermissionGuard, ApprovalManager, structured exceptions
  agent.py           # Agent — the single-agent loop
  orchestrator.py     # Orchestrator, TaskNode — the multi-agent DAG
```
