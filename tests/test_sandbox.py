"""Test running in agent mode, with a fake model and a fake test runner (no Docker, no network)."""

import json
import shutil
import subprocess

import pytest

from my_buddy import agent, cli, sandbox, tools
from my_buddy.sandbox import run_tests as real_run_tests  # before conftest replaces it
from my_buddy.workspace import Workspace
from tests.test_agent import ORIGINAL, PATCH, FakeClient, call

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is required to apply diffs")

REPAIR = """--- a/recipe.py
+++ b/recipe.py
@@ -1,2 +1,2 @@
 def scale(amount, factor):
-    return round(amount * factor, 2)
+    return round(amount * factor, 3)
"""
TEST_PATCH = """--- a/tests/test_recipe.py
+++ b/tests/test_recipe.py
@@ -1 +1 @@
-assert False
+assert True
"""

PASS = sandbox.SuiteResult(sandbox.PASSED, 0, passed=3)
FAIL = sandbox.SuiteResult(sandbox.FAILED, 1, passed=2, failed=1,
                           failures=[("tests.test_recipe::test_scale", "assert 0.33 == 0.333")])


class FakeRunner:
    def __init__(self, *results):
        self.results = results
        self.seen = []  # recipe.py as it was at each run

    def __call__(self, root, timeout, log=None):
        self.seen.append((root / "recipe.py").read_text())
        return self.results[min(len(self.seen), len(self.results)) - 1]


@pytest.fixture
def ws(tmp_path):
    (tmp_path / "recipe.py").write_text(ORIGINAL)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_recipe.py").write_text("assert False\n")
    return Workspace(tmp_path)


def edit_replies(*patches):
    replies = [[call("c0", "read_file", path="recipe.py")]]
    replies += [[call(f"c{i}", "apply_diff", patch=p)] for i, p in enumerate(patches, 1)]
    return FakeClient(*replies, "Done.")


def run(client, ws, runner):
    return agent.run_agent(client, ws, "fake/model", "round", cli.console, auto=True, test_runner=runner)


def last_tool_message(client):
    return [m for m in client.calls[-1] if m["role"] == "tool"][-1]["content"]


def test_passing_tests_after_an_edit(ws, capsys):
    client, runner = edit_replies(PATCH), FakeRunner(PASS)
    result = run(client, ws, runner)
    assert result.tests.status == "passed" and len(runner.seen) == 1
    assert "tests passed: 3 passed, 0 failed" in last_tool_message(client)
    assert "exit status: 0" in last_tool_message(client)
    assert "python -m pytest -q" in capsys.readouterr().out


def test_failure_is_sent_to_the_model_and_repaired(ws, capsys):
    client, runner = edit_replies(PATCH, REPAIR), FakeRunner(FAIL, PASS)
    result = run(client, ws, runner)
    first_report = [m for m in client.calls[2] if m["role"] == "tool"][-1]["content"]
    assert "exit status: 1" in first_report
    assert "tests.test_recipe::test_scale: assert 0.33 == 0.333" in first_report
    assert len(runner.seen) == 2 and ", 3)" in runner.seen[1]
    assert result.tests.status == "passed"
    assert "FAILED tests.test_recipe::test_scale" in capsys.readouterr().out


@pytest.mark.parametrize("patch", [
    TEST_PATCH,
    TEST_PATCH.replace("tests/", "TESTS/"),
    "--- /dev/null\n+++ b/conftest.py\n@@ -0,0 +1 @@\n+collect_ignore = ['tests']\n",
])
def test_patch_to_tests_is_rejected(ws, patch):
    ctx = tools.ToolContext(ws, cli.console, auto=True)
    output = tools.run_tool("apply_diff", json.dumps({"patch": patch}), ctx)
    assert output.startswith("error: tests and test configuration cannot be changed")
    assert (ws.root / "tests" / "test_recipe.py").read_text() == "assert False\n"
    assert not (ws.root / "conftest.py").exists() and ctx.last_tests is None


def test_run_tests_tool_takes_no_arguments(ws):
    ctx = tools.ToolContext(ws, cli.console, test_runner=FakeRunner(PASS))
    for arguments in ("", "{}"):
        assert tools.run_tool("run_tests", arguments, ctx).startswith("tests passed")


def test_timeout_leaves_the_edit_unverified(ws, monkeypatch, capsys):
    commands = []

    def fake_docker(args, timeout):
        commands.append(args)
        if args[0] == "run":
            raise subprocess.TimeoutExpired("docker", timeout)
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(sandbox, "_docker", fake_docker)
    monkeypatch.setattr(sandbox, "run_tests", real_run_tests)
    monkeypatch.setattr(cli, "log_run", lambda record: None)
    cli.handle_request(edit_replies(PATCH), ws, "fake/model", "round", True, mode="agent", test_timeout=5)
    out = capsys.readouterr().out
    assert "edit unverified: the tests timed out after 5s" in out
    assert "edit verified" not in out
    assert commands[-1][:2] == ["rm", "-f"]  # the container is stopped


def test_docker_not_running(ws, monkeypatch):
    monkeypatch.setattr(sandbox, "_docker", lambda args, timeout: subprocess.CompletedProcess(args, 1, "", "no"))
    assert real_run_tests(ws.root).summary.startswith("edit unverified: Docker is not running")


def test_missing_image_is_built(monkeypatch):
    commands = []

    def fake_docker(args, timeout):
        commands.append(args[0])
        return subprocess.CompletedProcess(args, 1 if args[0] == "image" else 0, "", "")

    monkeypatch.setattr(sandbox, "_docker", fake_docker)
    assert sandbox.ensure_image(lambda message: None) is None
    assert commands == ["info", "image", "build"]


def test_container_has_no_network_environment_or_secrets(tmp_path):
    source = tmp_path / "ws"
    source.mkdir()
    for name in ("recipe.py", ".env", ".ENV.local"):
        (source / name).write_text("x")
    copy = sandbox.copy_for_testing(source, tmp_path / "copy")
    assert [p.name for p in copy.iterdir()] == ["recipe.py"]
    command = sandbox._run_command(copy, "name")
    assert command[command.index("--network") + 1] == "none"
    assert not {"-e", "--env", "--env-file"} & set(command)


@pytest.mark.parametrize("exit_code, xml, status, reason", [
    (0, "<testsuite><testcase name='a'/></testsuite>", "passed", None),
    (5, "<testsuite/>", "unverified", "no tests ran"),
    (0, "<testsuite><testcase name='a'><skipped/></testcase></testsuite>", "unverified", "no tests ran"),
    (1, "<testsuite><testcase name='a'><failure message='boom'/></testcase></testsuite>", "failed", None),
    (3, None, "unverified", "the test command exited with status 3"),
])
def test_read_result(tmp_path, exit_code, xml, status, reason):
    report = tmp_path / "report.xml"
    if xml:
        report.write_text(xml)
    result = sandbox.read_result(exit_code, "", report)
    assert (result.status, result.reason) == (status, reason)
