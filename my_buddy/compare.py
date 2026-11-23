"""Helpers for `my_buddy compare`: whole-file vs diff editing on the same request.

The request flow itself lives in cli.handle_request(); this module only copies the workspace,
runs the check command, turns each run into a row and saves the rows.
"""

from __future__ import annotations

import json
import shlex
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from my_buddy.config import data_dir
from my_buddy.llm import ChatResult

# Not copied into the temporary workspaces: harness data and bulky, regenerable folders.
COPY_IGNORE = shutil.ignore_patterns(".my_buddy", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache")

UNAVAILABLE = "unavailable"


def copy_workspace(source: Path, dest: Path) -> Path:
    """Copy the workspace to dest (which must not exist yet). The source is only read."""
    shutil.copytree(source, dest, symlinks=True, ignore=COPY_IGNORE)
    return dest


@dataclass
class CheckResult:
    status: str  # "pass", "fail" or "not run"
    detail: str | None = None


def run_check(command: str, cwd: Path, timeout: float) -> CheckResult:
    """Run the check command in cwd (no shell). Passes on exit code 0."""
    try:
        args = shlex.split(command)
    except ValueError as exc:
        return CheckResult("fail", f"bad check command: {exc}")
    if not args:
        return CheckResult("fail", "empty check command")
    try:
        proc = subprocess.run(args, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    except FileNotFoundError:
        return CheckResult("fail", f"command not found: {args[0]}")
    except subprocess.TimeoutExpired:
        return CheckResult("fail", f"timed out after {timeout:g}s")
    if proc.returncode == 0:
        return CheckResult("pass", "exit code 0")
    tail = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or [""]
    return CheckResult("fail", f"exit code {proc.returncode}" + (f": {tail[0]}" if tail[0] else ""))


def _total(values):
    return None if not values or any(v is None for v in values) else sum(values)


def make_row(mode: str, applied: bool, reason: str | None, check: CheckResult,
             results: list[ChatResult]) -> dict:
    """One comparison row. Missing measurements are None (shown as "unavailable")."""
    cost = _total([r.cost_usd for r in results])
    return {
        "mode": mode,
        "applied": applied,
        "reason": reason,
        "check": check.status,
        "check_detail": check.detail,
        "output_tokens": _total([r.completion_tokens for r in results]),
        "input_tokens": _total([r.prompt_tokens for r in results]),
        "elapsed_s": round(sum(r.elapsed_s for r in results), 3) if results else None,
        "attempts": len(results) or None,  # model calls: 1, plus diff-mode fix attempts
        "cost_usd": cost,
    }


def short_reason(reason: str | None, limit: int = 40) -> str:
    """A table-sized version of a failure reason (the full text is saved in compare.jsonl)."""
    text = (reason or "").strip()
    line = text.splitlines()[0] if text else "unknown"
    if len(line) > limit and ": " in line and len(line.split(": ", 1)[0]) >= 10:
        line = line.split(": ", 1)[0]
    return line if len(line) <= limit else line[: limit - 1] + "…"


def show(value, fmt: str = "{}") -> str:
    return UNAVAILABLE if value is None else fmt.format(value)


def save_rows(rows: list[dict], model: str, request: str, path: Path | None = None) -> Path:
    """Append each row to .my_buddy/compare.jsonl with a timestamp, the model and the request."""
    path = path or data_dir() / "compare.jsonl"
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(path, "a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps({"time": stamp, "model": model, "request": request, **row}) + "\n")
    return path
