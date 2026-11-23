"""Tests for `my_buddy compare` (no network: a fake model answers per edit mode)."""

import json
import shlex
import shutil
import sys

import pytest

from my_buddy import cli, compare, diff_edit, whole_file
from my_buddy.llm import ChatResult
from my_buddy.workspace import Workspace

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is required for diff mode")

ORIGINAL = "def scale(amount, factor):\n    return amount * factor\n\n\nprint(scale(2, 3))\n"
ROUNDED = ORIGINAL.replace("return amount * factor", "return round(amount * factor, 2)")

WHOLE_REPLY = f"FILE: recipe.py\n```python\n{ROUNDED}```\nRounded the result.\n"
DIFF_REPLY = """```diff
--- a/recipe.py
+++ b/recipe.py
@@ -1,5 +1,5 @@
 def scale(amount, factor):
-    return amount * factor
+    return round(amount * factor, 2)
 
 
 print(scale(2, 3))
```
"""
BAD_DIFF_REPLY = DIFF_REPLY.replace(" print(scale(2, 3))", " print(scale(9, 9))")

# Passes only if recipe.py contains the rounding change.
CHECK_ROUNDED = (
    f"{shlex.quote(sys.executable)} -c "
    + shlex.quote("import sys; sys.exit(0 if 'round(' in open('recipe.py').read() else 1)")
)
CHECK_ALWAYS_PASSES = f"{shlex.quote(sys.executable)} -c pass"


class ModeAwareClient:
    """Answers with the whole-file or the diff reply depending on the system prompt it gets."""

    def __init__(self, whole_reply, diff_reply, cost_usd=0.001):
        self.whole_reply, self.diff_reply, self.cost_usd = whole_reply, diff_reply, cost_usd
        self.calls = []

    def chat(self, model, messages, tools=None, temperature=0.0):
        self.calls.append(messages)
        system = messages[0]["content"]
        assert system in (whole_file.SYSTEM_PROMPT, diff_edit.SYSTEM_PROMPT)
        reply = self.whole_reply if system == whole_file.SYSTEM_PROMPT else self.diff_reply
        return ChatResult(message={"role": "assistant", "content": reply}, model=model,
                          prompt_tokens=100, completion_tokens=50, cost_usd=self.cost_usd, elapsed_s=0.5)


@pytest.fixture(autouse=True)
def no_run_log(monkeypatch):
    monkeypatch.setattr(cli, "log_run", lambda record: None)


@pytest.fixture
def ws(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    (root / "recipe.py").write_text(ORIGINAL)
    return Workspace(root)


@pytest.fixture(autouse=True)
def wide_console(monkeypatch):
    monkeypatch.setattr(cli.console, "width", 160)


def by_mode(rows):
    return {row["mode"]: row for row in rows}


def test_both_modes_succeed(ws, tmp_path, capsys):
    client = ModeAwareClient(WHOLE_REPLY, DIFF_REPLY)
    rows = by_mode(cli.run_compare(client, ws, "fake/model", "round the result", CHECK_ROUNDED))

    assert (ws.root / "recipe.py").read_text() == ORIGINAL  # real workspace untouched
    for mode in ("whole", "diff"):
        row = rows[mode]
        assert row["applied"] is True and row["reason"] is None
        assert row["check"] == "pass"
        assert row["output_tokens"] == 50 and row["input_tokens"] == 100
        assert row["elapsed_s"] == 0.5 and row["attempts"] == 1 and row["cost_usd"] == 0.001
    assert len(client.calls) == 2

    # Table and JSON lines.
    cli.console.print(cli.compare_table(list(rows.values()), "fake/model"))
    out = capsys.readouterr().out
    assert "whole" in out and "diff" in out and "pass" in out and "$0.001000" in out
    log = tmp_path / "compare.jsonl"
    compare.save_rows(list(rows.values()), "fake/model", "round the result", log)
    saved = [json.loads(line) for line in log.read_text().splitlines()]
    assert [r["mode"] for r in saved] == ["whole", "diff"]
    assert all(r["model"] == "fake/model" and r["request"] == "round the result" and r["time"] for r in saved)


def test_diff_that_never_applies_is_a_failed_edit(ws, capsys):
    client = ModeAwareClient(WHOLE_REPLY, BAD_DIFF_REPLY, cost_usd=None)
    # The check would pass on the untouched copy, but a diff that never applied is still a failure.
    rows = by_mode(cli.run_compare(client, ws, "fake/model", "round the result", CHECK_ALWAYS_PASSES))

    assert (ws.root / "recipe.py").read_text() == ORIGINAL
    diff = rows["diff"]
    assert diff["applied"] is False
    assert "git apply --check failed" in diff["reason"]
    assert diff["check"] == "not run"
    assert diff["attempts"] == 2  # first try plus one fix attempt
    assert diff["cost_usd"] is None
    assert rows["whole"]["applied"] is True and rows["whole"]["check"] == "pass"

    cli.console.print(cli.compare_table(list(rows.values()), "fake/model"))
    out = capsys.readouterr().out
    assert "not run" in out and "unavailable" in out and "no (git apply --check failed)" in out


def test_check_failure_and_timeout(tmp_path):
    fail = f"{shlex.quote(sys.executable)} -c " + shlex.quote("import sys; sys.exit(3)")
    assert compare.run_check(fail, tmp_path, 10).status == "fail"
    slow = f"{shlex.quote(sys.executable)} -c " + shlex.quote("import time; time.sleep(5)")
    result = compare.run_check(slow, tmp_path, 1)
    assert result.status == "fail" and "timed out" in result.detail
    assert compare.run_check("no-such-command-xyz", tmp_path, 5).detail == "command not found: no-such-command-xyz"


def test_short_reason():
    assert compare.short_reason("git apply --check failed: error: patch failed: recipe.py:1\nmore") == \
        "git apply --check failed"
    assert compare.short_reason("file changed since the model read it: recipe.py") == \
        "file changed since the model read it"
    assert compare.short_reason(None) == "unknown"
    assert len(compare.short_reason("x" * 100)) == 40


def test_make_row_with_no_calls_is_unavailable():
    row = compare.make_row("diff", False, "model call failed", compare.CheckResult("not run"), [])
    assert row["output_tokens"] is None and row["elapsed_s"] is None and row["attempts"] is None
    assert compare.show(row["cost_usd"], "${:.6f}") == "unavailable"
