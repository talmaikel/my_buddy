"""`my_buddy bench`: give several models the same request on the same files and compare the results.

Each model works on a clean copy of the workspace as it was at a git revision. Only after every run
has stopped are the acceptance tests copied into the sandbox and run against each saved version, so
no model can see them.
"""

from __future__ import annotations

import io
import json
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path
from typing import Callable, Optional

from rich.console import Console
from rich.markup import escape
from rich.table import Table

from my_buddy import agent, sandbox, search, semantic
from my_buddy.compare import UNAVAILABLE, show
from my_buddy.config import data_dir
from my_buddy.llm import ChatResult, OpenRouterClient
from my_buddy.workspace import Workspace

ACCEPTANCE_DIR = search.HIDDEN_DIR
ACCEPTANCE_TEST = "acceptance/test_acceptance.py"
_SKIP_WHEN_SAVING = shutil.ignore_patterns("__pycache__", ".pytest_cache", sandbox.REPORT_FILE)


class BenchError(ValueError):
    """The benchmark cannot start."""


def _git(folder: Path, *args: str) -> bytes:
    try:
        proc = subprocess.run(["git", "-C", str(folder), *args], capture_output=True, timeout=60)
    except FileNotFoundError:
        raise BenchError("git is not installed") from None
    if proc.returncode != 0:
        raise BenchError(f"git {args[0]} failed: {proc.stderr.decode(errors='replace').strip()}")
    return proc.stdout


def checkout_revision(workspace: Workspace, revision: str, dest: Path) -> Path:
    """Write the workspace as it was at `revision` into the folder `dest`."""
    top = Path(_git(workspace.root, "rev-parse", "--show-toplevel").decode().strip())
    prefix = _git(workspace.root, "rev-parse", "--show-prefix").decode().strip().rstrip("/")
    commit = _git(top, "rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}").decode().strip()
    archive = _git(top, "archive", "--format=tar", f"{commit}:{prefix}" if prefix else commit)
    dest.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(dest, filter="data")  # refuses paths and links that leave dest
    # If the workspace contains the acceptance tests, the model must still not get them.
    if ACCEPTANCE_DIR.is_relative_to(workspace.root):
        shutil.rmtree(dest / ACCEPTANCE_DIR.relative_to(workspace.root), ignore_errors=True)
    return dest


def saved_dir(model: str, taken: set[Path]) -> Path:
    """.my_buddy/bench/<model>/, with the "/" of a model ID replaced. A repeated model gets -2, -3."""
    name = re.sub(r"[^A-Za-z0-9._-]", "_", model).strip(".") or "model"
    path = data_dir() / "bench" / name
    number = 2
    while path in taken:
        path = data_dir() / "bench" / f"{name}-{number}"
        number += 1
    return path


def describe_tests(result: sandbox.SuiteResult) -> str:
    if result.status == sandbox.UNVERIFIED:
        return f"unverified: {result.reason}"
    total = result.passed + result.failed
    return f"{result.status} {result.passed}/{total}"


def _total(results: list[ChatResult], name: str):
    values = [getattr(r, name) for r in results]
    return None if not values or any(v is None for v in values) else sum(values)


def run_model(
    client: OpenRouterClient, workspace: Workspace, revision: str, model: str, request: str,
    max_calls: int, test_timeout: float, console: Console, save_to: Path,
    on_call: Optional[Callable[[ChatResult, int], None]] = None,
) -> tuple[Optional[dict], Optional[str]]:
    """One model on a fresh copy. Returns (row, None), or (None, why the model cannot be used)."""
    with tempfile.TemporaryDirectory(prefix="my_buddy-bench-") as tmp:
        copy = Workspace(checkout_revision(workspace, revision, Path(tmp).resolve() / "workspace"))
        start = time.perf_counter()
        run = agent.run_agent(client, copy, model, request, console, auto=True, max_calls=max_calls,
                              on_call=on_call, test_timeout=test_timeout)
        elapsed = time.perf_counter() - start
        semantic.cache_path(copy).unlink(missing_ok=True)  # the copy is about to be deleted
        if not run.results:  # not even the first call worked: unavailable, no tool support, ...
            return None, run.stop_reason

        # The result of the finished files, whether or not the model ran the tests itself.
        tests = sandbox.run_tests(copy.root, test_timeout)
        shutil.rmtree(save_to, ignore_errors=True)
        shutil.copytree(copy.root, save_to, symlinks=True, ignore=_SKIP_WHEN_SAVING)

    return {
        "model": model,
        "visible_tests": describe_tests(tests),
        "acceptance": "not run",
        "acceptance_failures": [],
        "model_calls": run.model_calls,
        "elapsed_s": round(elapsed, 3),
        "input_tokens": _total(run.results, "prompt_tokens"),
        "output_tokens": _total(run.results, "completion_tokens"),
        "cost_usd": _total(run.results, "cost_usd"),
        "stopped": run.stop_reason,
        "saved_to": str(save_to),
    }, None


def skipped_row(model: str, reason: str) -> dict:
    return {
        "model": model, "visible_tests": "not run", "acceptance": "not run", "acceptance_failures": [],
        "model_calls": 0, "elapsed_s": None, "input_tokens": None, "output_tokens": None,
        "cost_usd": None, "stopped": reason, "saved_to": None,
    }


def run_acceptance(saved: Path, timeout: float) -> sandbox.SuiteResult:
    """Run the acceptance tests against a saved version, in the sandbox (no network, no secrets)."""
    with tempfile.TemporaryDirectory(prefix="my_buddy-acceptance-") as tmp:
        stage = Path(tmp).resolve() / "stage"
        shutil.copytree(saved, stage / "program", symlinks=True)
        shutil.copytree(ACCEPTANCE_DIR, stage / "acceptance", ignore=_SKIP_WHEN_SAVING)
        # The one variable the container gets: where the program is inside it. Not a secret.
        return sandbox.run_tests(
            stage, timeout, tests=[ACCEPTANCE_TEST], env={"MY_BUDDY_PROGRAM_DIR": "/work/program"}
        )


def run_bench(
    client: OpenRouterClient, workspace: Workspace, revision: str, models: list[str], request: str,
    max_calls: int, test_timeout: float, console: Console,
    choose_model: Callable[[str, str], Optional[str]],
    on_call: Optional[Callable[[ChatResult, int], None]] = None,
) -> list[dict]:
    """Run every model in order, then the acceptance tests on each saved version.

    `choose_model(model, reason)` is asked for a replacement when a model cannot be used;
    None skips it.
    """
    # Fail before spending anything if the revision or the acceptance tests are missing.
    with tempfile.TemporaryDirectory(prefix="my_buddy-bench-") as tmp:
        checkout_revision(workspace, revision, Path(tmp).resolve() / "workspace")
    if not (ACCEPTANCE_DIR / "test_acceptance.py").is_file():
        raise BenchError(f"acceptance test not found in {ACCEPTANCE_DIR}")

    rows: list[dict] = []
    taken: set[Path] = set()
    for model in models:
        while True:
            console.rule(escape(model))
            save_to = saved_dir(model, taken)
            row, problem = run_model(client, workspace, revision, model, request, max_calls,
                                     test_timeout, console, save_to, on_call)
            if row:
                taken.add(save_to)
                console.print(f"stopped: {escape(row['stopped'])} | visible tests: "
                              f"{escape(row['visible_tests'])} | saved to {escape(str(save_to))}")
                break
            console.print(f"[red]{escape(model)} cannot be used:[/] {escape(problem)}")
            replacement = choose_model(model, problem)
            if not replacement:
                row = skipped_row(model, problem)
                break
            model = replacement
        rows.append(row)

    console.rule("acceptance tests")
    for row in rows:
        if row["saved_to"] is None:
            continue
        result = run_acceptance(Path(row["saved_to"]), test_timeout)
        row["acceptance"] = describe_tests(result)
        row["acceptance_failures"] = [f"{name}: {message}" for name, message in result.failures]
        console.print(escape(f"{row['model']}: {row['acceptance']}"))
        for failure in row["acceptance_failures"]:
            console.print(f"  [red]FAILED[/] {escape(failure)}")
    return rows


def table(rows: list[dict]) -> Table:
    result = Table(title="bench")
    result.add_column("model ID", overflow="fold")
    result.add_column("visible tests")
    result.add_column("acceptance")
    for column in ("model\ncalls", "elapsed\ns", "input\ntokens", "output\ntokens", "cost"):
        result.add_column(column, justify="right")
    for row in rows:
        cost = UNAVAILABLE if row["cost_usd"] is None else f"${row['cost_usd']:.6f}"
        result.add_row(
            escape(row["model"]), escape(row["visible_tests"]), escape(row["acceptance"]),
            str(row["model_calls"]), show(row["elapsed_s"], "{:.1f}"),
            show(row["input_tokens"]), show(row["output_tokens"]), cost,
        )
    return result


def save_rows(rows: list[dict], revision: str, request: str, max_calls: int) -> Path:
    """Append each row to .my_buddy/bench.jsonl."""
    path = data_dir() / "bench.jsonl"
    shared = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "revision": revision,
              "max_calls": max_calls, "request": request}
    with open(path, "a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps({**shared, **row}) + "\n")
    return path
