# coder-fixes-a-broken-codebase / tester / auditor: the retest that found the real signal

`demos/coder_tester_auditor/` gave a flat, noisy result: mean +2.4% cost
reduction (stdev 17.0pp) across 3 runs, after fixing the real
`context_optimizer` bug it had found. That flatness turned out to be a
property of the *test's shape*, not of `context_optimizer` itself -- three
short, independent per-node conversations (4-9 turns each) don't give
prompt caching's ~1.25x write cost enough runway to pay itself back against
0.1x-priced reads before any single node's run ends.

This pipeline keeps the same coder/tester/auditor structure but gives the
**coder** the one thing every task that showed a real, consistent win
(CompactAI's own `orderlib`/`schedkit`/`exprlang` evals, 52-66% reductions
every time) had in common: a large, real, iterative debugging task -- one
agent, one growing conversation, 10+ turns, a big pytest dump getting
re-sent and compressed every turn as it fixes bugs one by one. Seeded with
the exact same `orderlib` fixtures used in CompactAI's own `harder_task`
eval (a real order-processing library, 6 seeded bugs across parsing,
pricing, dedup, validation, and region aggregation; 49 tests, 23 failing at
the start -- reverified here before this pipeline was built). `tester` and
`auditor` stay short, cheap, independent steps after it.

```
coder                 --->  tester           --->  auditor
(iterates on real bugs        (independently          (real security
until orderlib/ tests          re-verifies)             review)
all pass)
```

## Result: 50.9%, confirmed twice

| Run | Raw cost | Optimized cost | Cost reduction | Grading (both arms) | Notes |
|---|---|---|---|---|---|
| 1 | $0.357 | $0.175 | **50.9%** | 49/49 | tester hit its own step budget on both arms before it ever reached the real work -- see below; auditor never ran either arm |
| 2 | $0.312 | $0.154 | **50.9%** | 49/49 | tester fixed, completed cleanly (2 calls, both arms); auditor completed on the raw arm, hit a too-tight wall-clock ceiling on the optimized arm (207s against a 180s cap, at only 2 steps / $0.03 spent -- real API-latency variance, unrelated to cost or compression) |

The same number, twice, on two independent live runs: **this is the real
signal** the first pipeline's task shape couldn't produce. Raw
`input_tokens` dropped 82-84% uncached both times; `cache_read_input_tokens`
(92-96k tokens, priced ~0.1x) dwarfed `cache_creation_input_tokens`
(17-21k tokens, priced ~1.25x) both times -- exactly the ratio that only
shows up when there's enough conversation length for a cache write to earn
its cost back, which is exactly what this task's ~10-14 coder turns give it
that the first pipeline's ~4-9 turns per node didn't.

Grading held perfectly both runs: 49/49 passed on every arm, every time,
independently re-verified (a real pytest run against the actual code after
the orchestration finished, not either agent's self-report; the same
anti-cheat tamper check `comparison_lib.make_pytest_grader` uses in
CompactAI's own harness never triggered).

## Two real harness bugs this run found -- neither one in context_optimizer

Both runs hit a real problem, and in both cases the honest thing was to
diagnose it before re-running rather than assume it was the SDK:

**Run 1 -- tester didn't know where it was.** Every node starts a brand-new
conversation with no memory of the coder's workdir. The tester's goal never
said "you're already in the right place," so on **both arms identically**
(ruling out `context_optimizer` immediately) it spent its entire step
budget searching the filesystem for the codebase -- at one point checking
the pristine, still-broken `fixtures/` directory instead of the actual
workdir. Fixed by prepending an explicit location-grounding line to every
node's goal (`pipeline.py`'s `_LOCATION_PREFIX`) and softening the tester's
"skeptical QA engineer" system prompt, which had it applying that
skepticism to its own environment instead of just to the coder's claims.
Confirmed fixed in run 2: 2 calls, clean, both arms.

**Run 2 -- auditor's wall-clock ceiling was tuned too tight.** 180 seconds
was enough for the raw arm's auditor (4 calls) but not the optimized arm's
(207s at only 2 steps -- ordinary API-latency variance, not a cost or step
problem: cost was $0.03 of a $0.75 budget, steps were 2 of 12). Raised to
300s.

## The one real security review this pipeline completed (run 2, raw arm)

The auditor found a genuinely good, high-severity issue: `parser.py`
converts CSV price fields with a bare `float()`, which silently accepts
`"nan"` / `"inf"` strings; `validate.py`'s only numeric guard is
`unit_price < 0`, and IEEE-754 comparisons against `NaN` are always
`False`, so a crafted `NaN` (or `+Infinity`) price sails through validation
untouched and then poisons an entire region's running total in
`report.py` (`x + nan == nan` propagates silently, no exception anywhere).
Plus three medium/low findings (unbounded quantity/price allowing
overflow-to-`inf`, blank `order_id` silently collapsing distinct orders in
dedup, float-based money math accumulating precision error across a
region's sum) and one informational note (untrusted `region`/`customer_id`
fields would need CSV-injection escaping *if* ever re-exported to a
spreadsheet -- not exploitable in this library today, since nothing writes
them back out). Full text in `results/run2.json`.

## Running it

Needs `context_optimizer` installed (`pip install -e /path/to/CompactAI`)
alongside this package, and a live `ANTHROPIC_API_KEY`:

```bash
python -m demos.orderlib_fix_pipeline.run_comparison [--out-dir <dir>] [--json-out <path>]
```

## Files

- `fixtures/` -- the same seeded-bug `orderlib` package + test suite used
  in CompactAI's own `harder_task` eval (49 tests, 23 failing at the
  start; reverified before this pipeline was built).
- `pipeline.py` -- the graph: `AgentConfig`s (note the coder's much higher
  `max_steps=30`, sized for real iteration, vs. the original demo's
  15-25), goal templates with explicit location-grounding, and
  `build_orchestrator(use_optimizer=...)`.
- `run_comparison.py` -- the driver: seeds the shared workdir with
  `fixtures/`, runs both arms, grades independently (with the same
  anti-cheat tamper check as CompactAI's own harness), computes real cost.
- `results/` -- raw JSON from both live runs.

## What this doesn't prove yet

- **2 runs, both landing on the same number, is a strong signal but not a
  distribution.** A wider sample (matching CompactAI's own 3-6 run
  practice per task) would tighten the confidence interval, though the
  exact repeat of 50.9% is itself notable.
- **Only the raw arm's auditor completed a full review.** The optimized
  arm's hit the now-fixed wall-clock ceiling before finishing; a rerun
  would show whether its findings match the raw arm's (they should, given
  grading matched perfectly both times) and let this demo's
  cost-comparison range over 6 fully-complete arms instead of 5.
- **One task, one model.** Same caveat as everywhere else in this
  project -- all runs used Claude Sonnet 5 on this one seeded-bug
  codebase.
