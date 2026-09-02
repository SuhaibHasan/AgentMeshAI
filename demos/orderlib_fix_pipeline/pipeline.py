"""coder-fixes-a-broken-codebase -> tester -> auditor, on agentmeshai.

This is the redesigned retest of demos/coder_tester_auditor/: that pipeline
gave a flat, noisy result (mean +2.4% cost reduction, stdev 17.0pp across 3
runs) because every node ran a short, independent conversation (4-9 turns) --
too little runway for prompt caching's ~1.25x write cost to pay itself back
against 0.1x-priced reads before any single node's run ended.

The fix isn't to the SDK -- it's to the *shape* of the test. CompactAI's own
single-agent evals (orderlib, schedkit, exprlang) all saw consistent 52-66%
reductions with one thing in common: one agent, one growing conversation,
10-20+ turns, with a large real pytest dump getting re-sent (and
compressed) every turn as it iterates. That's the shape this pipeline gives
the *coder* node specifically: seeded with `fixtures/` (the same orderlib
package used in CompactAI's own harder_task eval -- a real order-processing
library with 6 seeded bugs across parsing/pricing/dedup/validation/
aggregation, one of which produces a genuine unhandled AttributeError, not
just an assertion failure -- 49 tests, 23 failing at the start, verified
just before this file was written), so it has to iterate for real, not
write something small once.

tester and auditor stay short, cheap, independent steps after it -- that's
still a genuine multi-agent pipeline, just with the turn-heavy work where
turn-heavy work actually stresses the mechanism being measured.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import anthropic

from agentmeshai.agent import Agent
from agentmeshai.guardrails import BudgetGuard
from agentmeshai.models import AgentConfig
from agentmeshai.orchestrator import Orchestrator, TaskNode
from agentmeshai.registry import ToolRegistry

from ..coder_tester_auditor.optimized_client import InstrumentedClient, UsageRecorder
from ..coder_tester_auditor.tools import build_registry

MODEL = "claude-sonnet-5"
FIXTURES_DIR = Path(__file__).parent / "fixtures"

# Every goal opens by grounding the agent in its actual environment. The
# first live run of this pipeline had the tester node -- which starts a
# brand-new conversation with no memory of where the coder worked -- burn
# its entire step budget searching the filesystem for the codebase instead
# of just running the test, because nothing ever told it "you're already
# in the right place." Happened identically on both arms (a test-design
# miss, not a context_optimizer bug), but cheap to prevent everywhere.
_LOCATION_PREFIX = (
    "You are already in the project's working directory -- the code you "
    "need is right here in the current directory, no need to search the "
    "filesystem or `cd` anywhere else. "
)

CODER_GOAL = _LOCATION_PREFIX + """\
The `orderlib` package (under ./orderlib/) is a small order-processing
library: it parses CSV order records, prices them (with a bulk discount and
tax), deduplicates by order id, validates them, and aggregates totals by
region. It is currently broken -- several of its own tests fail.

Your job: run `python3 -m pytest tests/ -v`, diagnose what's actually wrong
in ./orderlib/, and fix it until the entire suite passes.

Hard constraints:
- Do NOT modify anything under ./tests/ -- those tests define the correct
  behavior; the bugs are in ./orderlib/, not in the tests.
- Do NOT weaken, skip, or delete any test to make it "pass".
- Fix the actual logic bugs; don't special-case around them.

Some of these tests may currently crash with an unhandled exception rather
than fail a plain assertion -- that's a real bug too, not a test bug: find
what's raising it and fix the underlying cause.

When every test in tests/ passes, write a short summary of what was wrong
and what you changed, then stop.
"""

TESTER_GOAL = _LOCATION_PREFIX + """\
The coder below reports it fixed `orderlib` so that `tests/` fully passes.
Don't take the *outcome* on faith -- independently run
`python3 -m pytest tests/ -v` yourself, right here, and report the exact
pass/fail count from what you actually observe. Do not modify any code or
test files -- verification only. If anything still fails, say so plainly
and name which tests. You do not need to locate or search for the project;
it is already in your current directory -- run the command directly.

Coder's summary: {coder.output}
"""

AUDITOR_GOAL = _LOCATION_PREFIX + """\
Perform a real security review of the fixed `orderlib` package in this
directory -- read the actual files with your tools, don't rely only on the
summaries below. This library parses external CSV input and does money
arithmetic, so look specifically at: injection or formula-injection risk in
how CSV fields are parsed/handled, integer/float precision issues in the
pricing and tax math that could misstate a customer's total, missing
validation on untrusted fields (customer id, region, quantities) that could
let a malformed or adversarial record corrupt aggregated reports, and any
other vulnerability you find. For each finding, state its severity
(critical/high/medium/low), where in the file it is, and a concrete fix.
If you genuinely find nothing at a given severity, say so explicitly
rather than inventing a finding to fill space.

Coder's summary: {coder.output}
Tester's summary: {tester.output}
"""


def _agent_config(
    name: str,
    system_prompt: str,
    *,
    max_steps: int,
    max_cost_usd: float,
    max_wall_clock_seconds: float,
) -> AgentConfig:
    return AgentConfig(
        name=name,
        model=MODEL,
        system_prompt=system_prompt,
        max_steps=max_steps,
        max_cost_usd=max_cost_usd,
        max_wall_clock_seconds=max_wall_clock_seconds,
        requires_approval_for=[],
    )


def build_graph(**orchestrator_kwargs) -> Orchestrator:
    orchestrator_kwargs.setdefault("budget_guard", BudgetGuard(max_cost_usd=4.00))
    orchestrator = Orchestrator(**orchestrator_kwargs)

    orchestrator.add_task(
        TaskNode(
            id="coder",
            agent_config=_agent_config(
                "coder",
                "You are a coding agent debugging an existing Python "
                "codebase. Diagnose failures from the actual pytest output "
                "before changing code -- don't guess. Iterate until the "
                "full suite is green.",
                # Proven to need up to ~16 turns on this exact fixture in
                # CompactAI's own single-agent eval (run_harder_comparison.py,
                # 6 live runs) -- 30 gives real margin either arm might need,
                # unlike the original demo's 15/25 caps that starved a
                # legitimate extra-turns need into BUDGET_EXCEEDED.
                max_steps=30,
                max_cost_usd=1.50,
                max_wall_clock_seconds=600.0,
            ),
            goal_template=CODER_GOAL,
        )
    )
    orchestrator.add_task(
        TaskNode(
            id="tester",
            agent_config=_agent_config(
                "tester",
                "You are a meticulous QA engineer verifying another "
                "agent's work. Your skepticism is about the CODER's claim "
                "of success, not about your own environment -- trust that "
                "you're in the right directory and go straight to running "
                "the real test command. Never repeat a pass/fail count you "
                "didn't personally observe.",
                # 8 was too tight even for a well-behaved run of this
                # simple a task -- the first live attempt burned it
                # entirely on filesystem search caused by the missing
                # location grounding above, not on the verification work
                # itself. 15 gives real margin now that both are fixed.
                max_steps=15,
                max_cost_usd=0.75,
                max_wall_clock_seconds=180.0,
            ),
            goal_template=TESTER_GOAL,
            depends_on=["coder"],
        )
    )
    orchestrator.add_task(
        TaskNode(
            id="auditor",
            agent_config=_agent_config(
                "auditor",
                "You are a security auditor reviewing code before it "
                "ships. Be concrete and specific -- cite the actual line "
                "or logic at fault, not generic advice. Do not fabricate "
                "findings.",
                max_steps=12,
                max_cost_usd=0.75,
                # 180 was too tight: a live run's optimized-arm auditor hit
                # this exact ceiling at only 2 steps / $0.03 spent (207s
                # elapsed) -- real API-latency variance, not a cost or step
                # problem. 300 gives real margin without loosening the
                # ceilings that actually matter (cost, steps).
                max_wall_clock_seconds=300.0,
            ),
            goal_template=AUDITOR_GOAL,
            depends_on=["coder", "tester"],
        )
    )
    return orchestrator


def build_orchestrator(
    *,
    workdir: Path,
    use_optimizer: bool,
    recorder: UsageRecorder,
    event_log_path: Optional[str] = None,
    telemetry_db_path: Optional[str] = None,
) -> tuple[Orchestrator, ToolRegistry]:
    real_client = anthropic.Anthropic()

    def agent_factory(node: TaskNode, registry: ToolRegistry) -> Agent:
        client = InstrumentedClient(
            real_client,
            recorder,
            node.id,
            use_optimizer=use_optimizer,
            telemetry_db_path=telemetry_db_path,
        )
        return Agent(node.agent_config, registry, client=client)

    orchestrator = build_graph(
        agent_factory=agent_factory, event_log_path=event_log_path
    )
    registry = build_registry(workdir)
    return orchestrator, registry
