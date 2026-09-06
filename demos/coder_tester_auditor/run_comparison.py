#!/usr/bin/env python3
"""Run the coder/tester/auditor pipeline twice -- once with raw agentmeshai
clients, once with every node's client wrapped in context_optimizer -- and
report real cost, computed independently of agentmeshai's own (cache-blind)
EventLog.total_cost_usd. See optimized_client.py's module docstring for why
that independence matters.

Needs a live ANTHROPIC_API_KEY. Usage:

    python demos/coder_tester_auditor/run_comparison.py [--out-dir <dir>] [--json-out <path>]
"""
from __future__ import annotations

import argparse
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from agentmeshai.models import RunStatus

from .optimized_client import UsageRecorder
from .pipeline import build_orchestrator

# Current official per-million-token pricing (verified against
# platform.claude.com pricing this session) -- deliberately NOT reused from
# agentmeshai.event_log.DEFAULT_PRICING, whose claude-sonnet-5 entry
# ($3/$15) is stale against the current $2/$10 rate. This script computes
# its own real cost from raw usage rather than trusting either framework's
# built-in tracker.
PRICING_PER_MTOK = {
    "claude-sonnet-5": {"input": 2.00, "output": 10.00},
    "claude-opus-5": {"input": 5.00, "output": 25.00},
    "claude-haiku-4-5": {"input": 1.00, "output": 5.00},
}
CACHE_WRITE_MULTIPLIER = 1.25
CACHE_READ_MULTIPLIER = 0.1


def estimate_cost_usd_for(calls: list) -> float:
    total = 0.0
    for call in calls:
        rates = PRICING_PER_MTOK.get(call["model"])
        if rates is None:
            raise KeyError(
                f"No pricing entry for model {call['model']!r} -- add one to "
                f"PRICING_PER_MTOK before trusting this comparison's cost numbers."
            )
        total += (
            call["input_tokens"] * rates["input"]
            + call["output_tokens"] * rates["output"]
            + call["cache_creation_input_tokens"] * rates["input"] * CACHE_WRITE_MULTIPLIER
            + call["cache_read_input_tokens"] * rates["input"] * CACHE_READ_MULTIPLIER
        ) / 1_000_000
    return total


def usage_totals(recorder: UsageRecorder) -> dict:
    totals = {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
    }
    for call in recorder.calls:
        for key in totals:
            totals[key] += call[key]
    return totals


def run_arm(*, label: str, use_optimizer: bool, base_dir: Path) -> dict:
    workdir = base_dir / label
    workdir.mkdir(parents=True, exist_ok=True)
    recorder = UsageRecorder()

    orchestrator, registry = build_orchestrator(
        workdir=workdir,
        use_optimizer=use_optimizer,
        recorder=recorder,
        event_log_path=str(base_dir / f"{label}.jsonl"),
    )

    print(f"\n=== Running arm: {label} (optimizer={'ON' if use_optimizer else 'OFF'}) ===")
    results = orchestrator.run(registry, run_id=label)

    # orchestrator.run() blocks until the whole graph finishes -- there's no
    # per-node progress to print mid-run, so this loop only reports final
    # status. Per-node call/cost breakdown below groups the recorder's
    # already-tagged calls (each carries the agent_name that made it) after
    # the fact instead.
    per_node = {}
    for node_id in ("coder", "tester", "auditor"):
        state = results.get(node_id)
        if state is None:
            print(f"  [{node_id}] did not run")
            per_node[node_id] = {"status": "NOT_RUN", "final_answer": None, "calls": 0, "cost_usd": 0.0}
            continue
        node_calls = [c for c in recorder.calls if c["agent_name"] == node_id]
        node_cost = estimate_cost_usd_for(node_calls)
        print(f"  [{node_id}] status={state.status.value} calls={len(node_calls)} cost=${node_cost:.6f}")
        per_node[node_id] = {
            "status": state.status.value,
            "final_answer": state.final_answer,
            "calls": len(node_calls),
            "cost_usd": node_cost,
        }

    cost_usd = estimate_cost_usd_for(recorder.calls)
    totals = usage_totals(recorder)
    print(f"  estimated real cost: ${cost_usd:.6f}  (calls={len(recorder.calls)})")

    return {
        "label": label,
        "use_optimizer": use_optimizer,
        "workdir": str(workdir),
        "per_node": per_node,
        "usage_totals": totals,
        "cost_usd": cost_usd,
        "call_count": len(recorder.calls),
        "all_complete": all(
            per_node[n]["status"] == "COMPLETE" for n in ("coder", "tester", "auditor")
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    base_dir = Path(args.out_dir) if args.out_dir else Path(tempfile.mkdtemp(prefix="coder_tester_auditor_"))
    base_dir.mkdir(parents=True, exist_ok=True)
    print(f"Building both arms under: {base_dir}")

    raw_result = run_arm(label="arm_raw", use_optimizer=False, base_dir=base_dir)
    opt_result = run_arm(label="arm_optimized", use_optimizer=True, base_dir=base_dir)

    print("\n" + "=" * 72)
    print("COMPARISON REPORT")
    print("=" * 72)
    print(f"{'estimated cost':28}${raw_result['cost_usd']:<13.6f}${opt_result['cost_usd']:<13.6f}")
    if raw_result["cost_usd"]:
        reduction = 100 * (1 - opt_result["cost_usd"] / raw_result["cost_usd"])
        print(f"{'  -> cost reduction':28}{reduction:.1f}%")
    print()
    for key in (
        "input_tokens",
        "output_tokens",
        "cache_creation_input_tokens",
        "cache_read_input_tokens",
    ):
        r = raw_result["usage_totals"][key]
        o = opt_result["usage_totals"][key]
        print(f"{key:32}{r:>12}{o:>12}{o - r:>12}")
    print(f"{'all three nodes COMPLETE':32}{str(raw_result['all_complete']):>12}{str(opt_result['all_complete']):>12}")

    print("\n--- auditor's security findings (raw arm) ---")
    print(raw_result["per_node"]["auditor"]["final_answer"] or "(auditor did not complete)")
    print("\n--- auditor's security findings (optimized arm) ---")
    print(opt_result["per_node"]["auditor"]["final_answer"] or "(auditor did not complete)")

    if args.json_out:
        summary = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "raw": raw_result,
            "optimized": opt_result,
        }
        Path(args.json_out).write_text(json.dumps(summary, indent=2) + "\n")
        print(f"\nJSON summary written to: {args.json_out}")


if __name__ == "__main__":
    main()
