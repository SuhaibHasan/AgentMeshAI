"""Shared tools for the coder/tester/auditor pipeline: write_file and
run_command, both scoped to one workdir shared by every node in the graph
(the coder writes into it, the tester and auditor read/execute against the
same files)."""
from __future__ import annotations

import subprocess
from pathlib import Path

from agentmeshai.models import ToolSchema
from agentmeshai.registry import ToolRegistry

COMMAND_TIMEOUT_SECONDS = 120


def build_registry(workdir: Path) -> ToolRegistry:
    registry = ToolRegistry()

    def write_file(path: str, content: str) -> str:
        target = (workdir / path).resolve()
        if not str(target).startswith(str(workdir.resolve())):
            return f"Error: path {path!r} escapes the project directory."
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
        return f"Wrote {path} ({len(content)} bytes)."

    def run_command(command: str) -> str:
        try:
            result = subprocess.run(
                command,
                shell=True,
                cwd=workdir,
                capture_output=True,
                text=True,
                timeout=COMMAND_TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired:
            return f"Error: command timed out after {COMMAND_TIMEOUT_SECONDS}s."
        return f"$ {command}\n(exit code {result.returncode})\n{result.stdout}{result.stderr}"

    registry.register(
        ToolSchema(
            name="write_file",
            description="Write (create or overwrite) a file, relative to the project directory.",
            params={
                "path": {"type": "string", "description": "Relative file path."},
                "content": {"type": "string", "description": "Full file content to write."},
            },
            required=["path", "content"],
        ),
        write_file,
    )
    registry.register(
        ToolSchema(
            name="run_command",
            description="Run a shell command in the project directory and return its output.",
            params={
                "command": {"type": "string", "description": "The shell command to run."},
            },
            required=["command"],
        ),
        run_command,
    )
    return registry
