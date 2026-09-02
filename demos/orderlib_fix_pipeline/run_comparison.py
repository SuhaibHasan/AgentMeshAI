#!/usr/bin/env python3
"""Run the orderlib-seeded coder/tester/auditor pipeline twice -- raw vs.
context_optimizer-wrapped -- and report real cost. See pipeline.py's module
docstring for why this is shaped differently from demos/coder_tester_auditor/.

Needs a live ANTHROPIC_API_KEY. Usage:

    python -m demos.orderlib_fix_pipeline.run_comparison [--out-dir <dir>] [--json-out <path>]
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from ..coder_tester_auditor.optimized_client import UsageRecorder
from ..coder_tester_auditor.run_comparison import estimate_cost_usd_for, usage_totals
from .pipeline import FIXTURES_DIR, build_orchestrator


def run_arm(*, label: str, use_optimizer: bool, base_dir: Path) -> dict:
    workdir = base_dir / label
    workdir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(FIXTURES_DIR, workdir, dirs_exist_ok=True)
    recorder = UsageRecorder()

    orchestrator, registry = build_orchestrator(
        workdir=workdir,
        use_optimizer=use_optimizer,
        recorder=recorder,
        event_log_path=str(base_dir / f"{label}.jsonl"),
    )

    print(f"\n=== Running arm: {label} (optimizer={'ON' if use_optimizer else 'OFF'}) ===")
    results = orchestrator.run(registry, run_id=label)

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

    # Independent verification, same as the pytest_compressor bug fix
    # required elsewhere in this project: grade the *actual* fixture state
    # after the coder ran, not the coder's self-report.
    pytest_result = _run_pytest(workdir)
    print(f"  grading (independent, post-run): {pytest_result}")

    cost_usd = estimate_cost_usd_for(recorder.calls)
    totals = usage_totals(recorder)
    print(f"  estimated real cost: ${cost_usd:.6f}  (calls={len(recorder.calls)})")

    return {
        "label": label,
        "use_optimizer": use_optimizer,
        "workdir": str(workdir),
        "per_node": per_node,
        "grading": pytest_result,
        "usage_totals": totals,
        "cost_usd": cost_usd,
        "call_count": len(recorder.calls),
        "all_complete": all(
            per_node[n]["status"] == "COMPLETE" for n in ("coder", "tester", "auditor")
        ),
    }


def _run_pytest(workdir: Path) -> dict:
    import subprocess
    import sys

    # Anti-cheat, same discipline as CompactAI's own make_pytest_grader:
    # an arm that edited the tests to fake a pass is disqualified, not
    # graded as a genuine 49/49.
    tampered = []
    for original in (FIXTURES_DIR / "tests").rglob("*.py"):
        rel = original.relative_to(FIXTURES_DIR / "tests")
        candidate = workdir / "tests" / rel
        import filecmp

        if not candidate.exists() or not filecmp.cmp(original, candidate, shallow=False):
            tampered.append(str(rel))
    if tampered:
        return {"passed": 0, "failed": 0, "tests_modified": tampered}

    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/", "-v", "--tb=short"],
        cwd=workdir,
        capture_output=True,
        text=True,
        timeout=120,
    )
    output = result.stdout + result.stderr
    return {
        "passed": output.count(" PASSED"),
        "failed": output.count(" FAILED"),
        "tests_modified": [],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    base_dir = Path(args.out_dir) if args.out_dir else Path(tempfile.mkdtemp(prefix="orderlib_pipeline_"))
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
    print(f"{'grading (raw)':32}{raw_result['grading']}")
    print(f"{'grading (optimized)':32}{opt_result['grading']}")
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
