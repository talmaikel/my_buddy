"""Run the workspace tests in a throwaway Docker container with no network and no secrets.

The container gets a temporary copy of the workspace (never the .env file) and no environment
variables from this machine. The copy is deleted afterwards, so nothing the code writes is kept.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import uuid
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from my_buddy.workspace import IGNORED_DIRS

IMAGE = "my_buddy-sandbox"
DOCKERFILE_DIR = Path(__file__).resolve().parent.parent / "sandbox"
TEST_COMMAND = ["python", "-m", "pytest", "-q"]
DEFAULT_TIMEOUT_S = 60.0
BUILD_TIMEOUT_S = 600
REPORT_FILE = ".my_buddy_junit.xml"  # pytest's machine-readable results, written inside the copy
OUTPUT_LIMIT = 4000  # characters of test output kept for the model (the end is the useful part)

PASSED, FAILED, UNVERIFIED = "passed", "failed", "unverified"


@dataclass
class SuiteResult:
    """One run of the test suite. `reason` says why it could not verify anything."""

    status: str  # PASSED, FAILED or UNVERIFIED
    exit_code: int | None = None
    passed: int = 0
    failed: int = 0
    failures: list[tuple[str, str]] = field(default_factory=list)  # (test name, error message)
    output: str = ""
    reason: str | None = None

    @property
    def command(self) -> str:
        return " ".join(TEST_COMMAND)

    @property
    def summary(self) -> str:
        if self.status == UNVERIFIED:
            return f"edit unverified: {self.reason}"
        return f"tests {self.status}: {self.passed} passed, {self.failed} failed"

    def report(self) -> str:
        """The text sent back to the model."""
        lines = [self.summary, f"command: {self.command}",
                 f"exit status: {'none' if self.exit_code is None else self.exit_code}"]
        lines += [f"FAILED {name}: {message}" for name, message in self.failures]
        if self.output.strip():
            lines += ["output:", self.output.strip()]
        return "\n".join(lines)


def unverified(reason: str, exit_code: int | None = None, output: str = "") -> SuiteResult:
    return SuiteResult(UNVERIFIED, exit_code, output=output[-OUTPUT_LIMIT:], reason=reason)


def _docker(args: list[str], timeout: float) -> subprocess.CompletedProcess:
    return subprocess.run(["docker", *args], capture_output=True, text=True, errors="replace", timeout=timeout)


def ensure_image(log: Callable[[str], None]) -> str | None:
    """Build the sandbox image if it is missing. Returns why it cannot be used, or None."""
    try:
        if _docker(["info"], 30).returncode != 0:
            return "Docker is not running (start Docker and try again)"
        if _docker(["image", "inspect", IMAGE], 30).returncode == 0:
            return None
        log(f"building the {IMAGE} image (first run only, needs network) ...")
        build = _docker(["build", "-t", IMAGE, str(DOCKERFILE_DIR)], BUILD_TIMEOUT_S)
    except FileNotFoundError:
        return "Docker is not installed"
    except subprocess.TimeoutExpired:
        return "Docker did not answer in time"
    if build.returncode != 0:
        return f"could not build the {IMAGE} image: {_last_line(build.stderr)}"
    return None


def _last_line(text: str) -> str:
    return (text.strip().splitlines() or ["unknown error"])[-1]


def _skip(folder: str, names: list[str]) -> list[str]:
    """Names copytree must leave out: secrets (.env, .env.local ...) and bulky or private folders."""
    return [n for n in names if n.lower().startswith(".env") or n.lower() in IGNORED_DIRS]


def copy_for_testing(source: Path, dest: Path) -> Path:
    # Links are copied as links: nothing outside the workspace is pulled into the container.
    shutil.copytree(source, dest, symlinks=True, ignore=_skip)
    return dest


def _run_command(copy: Path, name: str, tests: list[str] = [], env: dict[str, str] | None = None) -> list[str]:
    variables = [arg for key, value in (env or {}).items() for arg in ("-e", f"{key}={value}")]
    user = ["--user", f"{os.getuid()}:{os.getgid()}"] if hasattr(os, "getuid") else []
    return [
        "run", "--rm", "--network", "none", "--name", name, *user, *variables,
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--memory", "512m", "--pids-limit", "256",
        "-v", f"{copy}:/work", "-w", "/work", IMAGE,
        *TEST_COMMAND, *tests, f"--junitxml={REPORT_FILE}",
    ]


def run_tests(
    root: Path, timeout: float = DEFAULT_TIMEOUT_S, log: Callable[[str], None] = lambda message: None,
    tests: list[str] = [], env: dict[str, str] | None = None,
) -> SuiteResult:
    """Run the test suite on a copy of the workspace at `root`. Never raises for a bad run.

    `tests` limits the run to those paths. `env` sets variables in the container; nothing from this
    machine's environment is passed in.
    """
    problem = ensure_image(log)
    if problem:
        return unverified(problem)
    try:
        with tempfile.TemporaryDirectory(prefix="my_buddy-test-") as tmp:
            copy = copy_for_testing(root, Path(tmp).resolve() / "work")
            report = copy / REPORT_FILE
            report.unlink(missing_ok=True)
            name = f"my_buddy-test-{uuid.uuid4().hex[:12]}"
            finished = False
            try:
                proc = _docker(_run_command(copy, name, tests, env), timeout)
                finished = True
            except subprocess.TimeoutExpired:
                return unverified(f"the tests timed out after {timeout:g}s")
            finally:
                if not finished:  # stopping the docker client does not stop the container
                    _docker(["rm", "-f", name], 30)
            return read_result(proc.returncode, proc.stdout + proc.stderr, report)
    except (OSError, shutil.Error, subprocess.TimeoutExpired) as exc:
        return unverified(f"the test command could not run: {exc}")


def read_result(exit_code: int, output: str, report: Path) -> SuiteResult:
    """Turn pytest's exit code and XML report into a SuiteResult."""
    if exit_code in (125, 126, 127):  # Docker's own codes: the command never started
        return unverified(f"the test command could not run: {_last_line(output)}", exit_code, output)
    cases = []
    if report.is_file() and not report.is_symlink():  # the tests must not point us at a host file
        try:
            cases = list(ElementTree.parse(report).iter("testcase"))
        except ElementTree.ParseError:
            pass
    passed, failures = 0, []
    for case in cases:
        problem = case.find("failure")
        if problem is None:
            problem = case.find("error")
        if problem is not None:
            name = "::".join(part for part in (case.get("classname"), case.get("name")) if part)
            failures.append((name, _error_message(problem)))
        elif case.find("skipped") is None:
            passed += 1

    result = SuiteResult(FAILED, exit_code, passed, len(failures), failures, output[-OUTPUT_LIMIT:])
    if failures:
        return result
    if exit_code == 5 or (exit_code == 0 and not passed):
        return unverified("no tests ran", exit_code, output)
    if exit_code != 0:
        return unverified(f"the test command exited with status {exit_code}", exit_code, output)
    result.status = PASSED
    return result


def _error_message(problem: ElementTree.Element) -> str:
    """The error in a few lines. Import and syntax errors keep it in the traceback's "E " lines."""
    message = (problem.get("message") or "").strip()
    if message == "collection failure":
        errors = [line[1:].strip() for line in (problem.text or "").splitlines() if line.startswith("E ")]
        message = "\n".join(errors) or message
    return "\n".join(message.splitlines()[:5])[:500]
