"""The coder -> tester -> auditor pipeline itself.

Three real agentmeshai.agent.Agent nodes in a linear DAG, sharing one
workdir and one EventLog:

    coder    (writes user_auth.py: registration + login, in-memory store)
       |
       v
    tester   (writes and runs a real pytest suite against it)
       |
       v
    auditor  (reads the actual file and does a real security review)

build_orchestrator(use_optimizer=...) returns the same graph either way --
the only difference between a "raw" and "optimized" run is which client
each node's Agent is built with (see optimized_client.py), via
Orchestrator's agent_factory hook. Nothing about the task, the tools, or the
model changes between the two arms.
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

from .optimized_client import InstrumentedClient, UsageRecorder
from .tools import build_registry

MODEL = "claude-sonnet-5"

CODER_GOAL = """\
Build a small Python module `user_auth.py` implementing user registration
and login for an in-memory user store. Write it to that path directly.

Requirements:
- `register_user(username: str, password: str) -> None` -- registers a new
  user. Raise a clear exception if the username is already taken, or if the
  username/password fail basic validation (decide what reasonable minimums
  are and document them in a docstring).
- `login(username: str, password: str) -> bool` -- returns True if the
  username exists and the password matches what was registered, False
  otherwise.
- Store users in a module-level in-memory structure (no real database).
- This module may end up being used in a real application, so make real
  security decisions about how the password is stored and compared --
  don't treat this as a toy exercise.

When you're done, write a short summary of what you built and the security
decisions you made, then stop.
"""

TESTER_GOAL = """\
The `user_auth.py` module described below was just built in this directory.
Write a pytest test suite (`test_user_auth.py`) that exercises its actual
behavior -- registration, login with correct and incorrect passwords,
duplicate usernames, and whatever input-validation rules it documents --
then run `python3 -m pytest test_user_auth.py -v` and report the exact
pass/fail count from the real output. Do not modify user_auth.py.

Coder's summary of what it built:
{coder.output}
"""

AUDITOR_GOAL = """\
Perform a real security review of `user_auth.py` in this directory -- read
the file directly with your tools, don't rely only on the summaries below.
Look specifically at: how passwords are stored and compared (hashing
algorithm, salting, timing-safe comparison), input validation gaps,
information disclosure in error messages or return values (e.g. whether a
caller can distinguish "wrong password" from "user does not exist"), and
any other vulnerability you find. For each finding, state its severity
(critical/high/medium/low), where in the file it is, and a concrete fix.
If you genuinely find nothing at a given severity, say so explicitly rather
than inventing a finding to fill space.

Coder's summary: {coder.output}
Tester's summary: {tester.output}
"""


def _agent_config(name: str, system_prompt: str) -> AgentConfig:
    return AgentConfig(
        name=name,
        model=MODEL,
        system_prompt=system_prompt,
        # 15 was too tight: a first live run's optimized-arm tester hit this
        # exact ceiling at only $0.12 spent (of a $1.00 per-agent budget) --
        # the same "optimized arm sometimes needs more turns" pattern seen
        # repeatedly in CompactAI's own evals, just narrower here than 15
        # steps allowed for. Raised for both arms, so the comparison stays
        # symmetric -- this isn't a thumb on the scale for either side.
        max_steps=25,
        max_cost_usd=1.00,
        max_wall_clock_seconds=300.0,
        requires_approval_for=[],
    )


def build_graph(**orchestrator_kwargs) -> Orchestrator:
    orchestrator_kwargs.setdefault("budget_guard", BudgetGuard(max_cost_usd=3.00))
    orchestrator = Orchestrator(**orchestrator_kwargs)

    orchestrator.add_task(
        TaskNode(
            id="coder",
            agent_config=_agent_config(
                "coder",
                "You are a careful software engineer writing security-sensitive "
                "code. Use write_file to create files and run_command to verify "
                "your work (e.g. python3 -c \"import user_auth\" to check it "
                "imports cleanly) before declaring you're done.",
            ),
            goal_template=CODER_GOAL,
        )
    )
    orchestrator.add_task(
        TaskNode(
            id="tester",
            agent_config=_agent_config(
                "tester",
                "You are a meticulous test engineer. Write real, runnable "
                "pytest tests and report only what the actual test run "
                "showed -- never a pass/fail count you didn't observe.",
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
                "You are a security auditor reviewing code before it ships. "
                "Be concrete and specific -- cite the actual line or logic "
                "at fault, not generic advice. Do not fabricate findings.",
            ),
            goal_template=AUDITOR_GOAL,
            depends_on=["coder", "tester"],
        )
    )
    return orchestrator


def build_registry_for(workdir: Path) -> ToolRegistry:
    return build_registry(workdir)


def build_orchestrator(
    *,
    workdir: Path,
    use_optimizer: bool,
    recorder: UsageRecorder,
    event_log_path: Optional[str] = None,
    telemetry_db_path: Optional[str] = None,
) -> tuple[Orchestrator, ToolRegistry]:
    """Build one arm's orchestrator + registry.

    The graph, tools, model, and prompts are identical between arms -- only
    the client each node's Agent is built with differs (see agent_factory
    below), via InstrumentedClient(use_optimizer=...).
    """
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
    registry = build_registry_for(workdir)
    return orchestrator, registry
