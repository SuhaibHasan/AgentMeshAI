# coder / tester / auditor: a real multi-agent pipeline, with a real bug found along the way

A three-node `agentmeshai.orchestrator.Orchestrator` DAG -- coder writes a
small user-registration/login module, tester writes and runs a real pytest
suite against it, auditor does a real security review of the result -- run
twice, once with plain `anthropic.Anthropic()` clients and once with every
node's client wrapped in [`context_optimizer`](https://github.com/SuhaibHasan/CompactAI),
to measure what compression + prompt caching actually cost or save on a
genuinely different shape of workload than CompactAI's own eval harness:
**three short, independent agent conversations sharing one task**, instead
of one long-running loop.

```
coder  --->  tester  --->  auditor
(writes         (writes+runs      (real security
user_auth.py)    pytest)           review)
```

## Why this exists

`context_optimizer` had already been validated 12 times live inside its own
repo (three structurally different single-agent tasks, ~52-66% consistent
cost reduction). The open question was whether that held up on a genuinely
different framework and a genuinely different shape: a *multi*-agent
pipeline, built with someone else's orchestration code, where compression
has to survive contact with a wire format `context_optimizer` was never
written against.

`agentmeshai.agent.Agent` takes an `Any`-typed `client` and only ever calls
`self.client.messages.create(**request)` -- no changes to agentmeshai were
needed. `optimized_client.py`'s `InstrumentedClient` is a small wrapper
implementing that same `.messages.create(**kwargs)` shape, which runs
`context_optimizer.optimizer.prepare()` on the request before forwarding it
to the real client. `pipeline.py`'s `build_orchestrator(use_optimizer=...)`
builds the identical graph either way, swapping which client each node's
`Agent` gets via `Orchestrator`'s `agent_factory` hook.

**One more thing this had to get right independently:** agentmeshai's own
`EventLog.total_cost_usd` only ever reads `usage.input_tokens` /
`usage.output_tokens` off a response (see `agent.py`'s `_normalize_response`)
-- it has no concept of `cache_creation_input_tokens` /
`cache_read_input_tokens` at all, so it would silently miss prompt caching
entirely. `run_comparison.py` records real usage (all four fields)
independently in the client wrapper and computes cost itself, rather than
trusting either framework's built-in tracker.

## A real bug this pipeline found, in context_optimizer itself

The first two live attempts (kept in `results/run_before_fix_1_incomplete.json`
and `run_before_fix_4_incomplete.json`) had the **optimized arm's tester
node blow through its per-agent step budget** -- first at 15 steps, then
again at a raised 25 steps -- while the raw arm finished the identical task
in 4-8 steps every time.

Digging into the actual event log (not just the aggregate numbers) showed
why: the tester wrote a 50-test suite, ran it, and got back **only** `50
passed in 2.77s` -- every individual test name had been stripped by
`context_optimizer`'s pytest compressor, which collapsed any fully-green run
down to just the summary line (`context_optimizer/compressors/pytest_compressor.py`,
by design at the time -- "drops passing-test progress output"). With no way
to verify those 50 tests were the ones it had actually just written, the
tester didn't trust the terse result and spent turn after turn trying
different ways to re-inspect output that could never show it what it was
looking for (`cat -A`, `sed`, `awk`, writing a scratch file to sanity-check
pytest itself, `echo hello123` as a literal sanity check) -- burning through
the entire step budget before the auditor ever got to run.

That's a real, reproduced finding about the rule-based compressor, not
something specific to this framework: an aggregate pass count is not always
a substitute for the actual list of what ran, specifically when the caller
needs to verify its own work. **Fixed upstream** in `context_optimizer`
(commit `3fd6695`, "Fix pytest_compressor dropping every test name on a
fully-green run") -- a fully-green run now keeps every passed test's name,
stripped of the percentage/box-drawing noise, only losing the aggregate-only
shortcut for the specific all-green case. Re-verified against the exact
real output that triggered the bug, then against CompactAI's full
6-transcript live eval suite (still 6/6 matching conclusions, including both
existing all-green transcripts). See that repo's `results.md` and this
directory's own before/after runs for the paper trail.

## Results: 3 runs, after the fix, same code every time

Two runs before the fix (`run_before_fix_2.json`, `run_before_fix_3.json`)
completed without hitting the bug and aren't included below -- mixing
pre-fix and post-fix runs into one distribution would violate the same
same-code discipline CompactAI's own eval methodology insists on elsewhere.
`run1.json` / `run2.json` / `run3.json` are three independent runs, all on
the fixed compressor, all three nodes reaching `COMPLETE` on both arms every
time:

| Run | Raw cost | Optimized cost | Cost reduction | Raw calls | Opt calls |
|---|---|---|---|---|---|
| 1 | $0.2767 | $0.2779 | -0.4% | 9 | 11 |
| 2 | $0.4824 | $0.3828 | +20.7% | 15 | 15 |
| 3 | $0.3080 | $0.3482 | -13.1% | 10 | 12 |

Mean **+2.4%** (median -0.4%, stdev 17.0pp), aggregate reduction (total
optimized spend vs. total raw spend, all 6 arms) **+5.5%**. Total spend on
these 3 valid runs: **$2.08**. All 3 nodes reached `COMPLETE` on both arms,
every run.

**This is a real, honest negative result, and it's structurally
explicable, not just noise.** CompactAI's own single-agent evals (orderlib,
schedkit, exprlang) saw consistent 52-66% reductions by running one agent
for 10-20 turns, giving prompt caching's ~1.25x write cost many turns to
amortize against 0.1x-priced cache reads. This pipeline instead runs
**three separate, short conversations** -- coder, tester, and auditor each
start a fresh history and typically finish in well under 10 calls. That
structure hits caching's economics on both sides at once: there's rarely
enough runway within any single node's short run for its own cache writes
to pay themselves back, and the well-established "optimized arm needs a
few more turns" pattern (present here too -- see the calls column) eats a
much bigger fraction of a 4-9 turn budget than it does of a 15-20 turn one.
Compression itself still clearly works -- raw `input_tokens` dropped
60-85%+ uncached in every run -- the caching half of the story just doesn't
have the runway to pay for itself here the way it does in a long-running
single agent loop.

## Running it

Needs `context_optimizer` installed (`pip install -e /path/to/CompactAI`)
alongside this package, and a live `ANTHROPIC_API_KEY`:

```bash
python -m demos.coder_tester_auditor.run_comparison [--out-dir <dir>] [--json-out <path>]
```

Makes real, billed API calls -- two full 3-agent orchestrations. Prints a
per-node cost/call breakdown for each arm, the aggregate comparison, and
both arms' auditor security findings in full.

## Files

- `tools.py` -- `write_file` / `run_command`, workdir-scoped, shared by
  every node via one `ToolRegistry`.
- `optimized_client.py` -- `InstrumentedClient`, the `context_optimizer`
  integration point, and `UsageRecorder`, the independent real-usage
  capture described above.
- `pipeline.py` -- the actual graph: `AgentConfig`s, goal templates, and
  `build_orchestrator(use_optimizer=...)`.
- `run_comparison.py` -- the driver: builds both arms, runs them, computes
  real cost from `UsageRecorder`, prints the report.
- `results/` -- raw JSON from every live run, pre- and post-fix.

## What this doesn't prove yet

- **3 runs is a real but small sample** -- 17.0pp of stdev on 3 runs is a
  wide interval; more runs would tighten it, though the structural
  explanation above doesn't depend on the exact mean being any particular
  sign.
- **One task, one model.** All runs used Claude Sonnet 5 on this one
  coder/tester/auditor task. A pipeline whose nodes run longer
  individually (more back-and-forth per agent) would be a fairer test of
  whether the "short conversations don't amortize caching" explanation
  actually holds, versus something else specific to this task.
- **The security findings themselves are worth reading, not just the cost
  number.** Both arms' auditors, across every run, found real, reasoned
  issues in the coder's actual `user_auth.py` (missing length validation on
  the login path enabling a pre-auth DoS was the most consistent finding,
  showing up independently across multiple runs) -- see any `results/*.json`
  for the full text.
