"""Tests for the unified-diff edit mode (no network: a fake model returns canned replies)."""

import shutil
import subprocess

import pytest

from my_buddy import cli, diff_edit
from my_buddy.llm import ChatResult
from my_buddy.workspace import Workspace

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is required for diff mode")

ORIGINAL = "def scale(amount, factor):\n    return amount * factor\n\n\nprint(scale(2, 3))\n"

VALID_PATCH = """```diff
--- a/recipe.py
+++ b/recipe.py
@@ -1,5 +1,5 @@
 def scale(amount, factor):
-    return amount * factor
+    return round(amount * factor, 2)


 print(scale(2, 3))
```
Rounded the result to two decimals.
"""


class FakeClient:
    """Returns fixed replies in order (the last one repeats). `during_call` runs while the 'model' thinks."""

    def __init__(self, reply, during_call=None, cost_usd=None):
        self.replies = [reply] if isinstance(reply, str) else list(reply)
        self.during_call = during_call
        self.cost_usd = cost_usd
        self.calls = []

    def chat(self, model, messages, tools=None, temperature=0.0):
        self.calls.append(messages)
        if self.during_call:
            self.during_call()
        reply = self.replies[min(len(self.calls), len(self.replies)) - 1]
        return ChatResult(message={"role": "assistant", "content": reply}, model=model,
                          prompt_tokens=10, completion_tokens=20, cost_usd=self.cost_usd, elapsed_s=0.1)


@pytest.fixture
def logged(monkeypatch):
    records = []
    monkeypatch.setattr(cli, "log_run", records.append)
    return records


@pytest.fixture
def ws(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    (root / "recipe.py").write_text(ORIGINAL)
    return Workspace(root)


def run(client, ws, max_fix_attempts=1):
    cli.handle_request(client, ws, "fake/model", "round the result", auto_yes=True, mode="diff",
                       max_fix_attempts=max_fix_attempts)


def test_valid_patch_is_applied(ws, logged, capsys):
    client = FakeClient(VALID_PATCH)
    run(client, ws)
    assert (ws.root / "recipe.py").read_text() == ORIGINAL.replace(
        "return amount * factor", "return round(amount * factor, 2)"
    )
    assert logged[0]["mode"] == "diff"
    out = capsys.readouterr().out
    assert "output tokens=20" in out and "calls=1" in out and "cost=unavailable" in out
    assert len(client.calls) == 1
    # The model saw the raw file (no line numbers) and its hash.
    user = client.calls[0][1]["content"]
    assert "```\n" + ORIGINAL + "```" in user
    assert " | " not in user
    assert " | " not in client.calls[0][0]["content"]
    assert diff_edit.sha256_bytes(ORIGINAL.encode()) in user


def test_new_file_from_dev_null_is_created(ws, logged):
    reply = "```diff\n--- /dev/null\n+++ b/units.py\n@@ -0,0 +1,2 @@\n+TSP_ML = 5\n+TBSP_ML = 15\n```\n"
    run(FakeClient(reply), ws)
    assert (ws.root / "units.py").read_text() == "TSP_ML = 5\nTBSP_ML = 15\n"


def test_patch_with_wrong_context_is_rejected(ws, logged, capsys):
    reply = VALID_PATCH.replace(" print(scale(2, 3))", " print(scale(9, 9))")
    run(FakeClient(reply), ws)
    assert (ws.root / "recipe.py").read_text() == ORIGINAL
    assert "git apply --check failed" in capsys.readouterr().out


def test_file_edited_after_model_read_it_is_rejected(ws, logged, capsys):
    edited = ORIGINAL + "# edited by the developer\n"
    client = FakeClient(VALID_PATCH, during_call=lambda: (ws.root / "recipe.py").write_text(edited))
    run(client, ws, max_fix_attempts=0)
    assert (ws.root / "recipe.py").read_text() == edited
    assert "file changed since the model read it: recipe.py" in capsys.readouterr().out


def test_patch_outside_workspace_is_rejected(ws, logged, capsys):
    reply = "```diff\n--- /dev/null\n+++ b/../outside.py\n@@ -0,0 +1 @@\n+print('escaped')\n```\n"
    run(FakeClient(reply), ws)
    assert not (ws.root.parent / "outside.py").exists()
    assert (ws.root / "recipe.py").read_text() == ORIGINAL
    assert "path escapes the workspace: ../outside.py" in capsys.readouterr().out


def test_all_or_nothing_when_one_file_fails(ws, logged):
    good = VALID_PATCH.split("```diff\n")[1].split("```")[0]
    bad = "--- a/missing.py\n+++ b/missing.py\n@@ -1 +1 @@\n-x = 1\n+x = 2\n"
    run(FakeClient(f"```diff\n{good}{bad}```\n"), ws)
    assert (ws.root / "recipe.py").read_text() == ORIGINAL
    assert not (ws.root / "missing.py").exists()


def test_reply_without_diff_block_is_a_clear_error():
    with pytest.raises(diff_edit.ReplyFormatError, match="no ```diff fenced block"):
        diff_edit.parse_reply("Sure! Here is the code:\n```python\nprint(1)\n```")


def test_reply_without_diff_block_changes_nothing(ws, logged, capsys):
    run(FakeClient("I would change the return line."), ws)
    assert (ws.root / "recipe.py").read_text() == ORIGINAL
    assert "Could not use the reply" in capsys.readouterr().out


def test_workspace_inside_a_parent_git_repo(tmp_path, logged):
    """The demo workspace lives inside the harness repo: patch paths stay workspace-relative."""
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    root = tmp_path / "ws"
    root.mkdir()
    (root / "recipe.py").write_text(ORIGINAL)
    run(FakeClient(VALID_PATCH), Workspace(root))
    assert "round(amount * factor, 2)" in (root / "recipe.py").read_text()


def test_default_mode_depends_on_workspace(tmp_path):
    assert cli.pick_mode(Workspace(tmp_path), None) == "whole"
    (tmp_path / "recipe.py").write_text(ORIGINAL)
    assert cli.pick_mode(Workspace(tmp_path), None) == "agent"
    assert cli.pick_mode(Workspace(tmp_path), "whole") == "whole"


# --- repair_patch: line-number prefixes and whitespace-only blank lines --------------------------

LONG = "".join(f"VALUE_{i} = {i}\n" for i in range(1, 61))


def test_line_number_prefixes_are_repaired(ws, logged, capsys):
    (ws.root / "recipe.py").write_text(LONG)
    reply = (
        "```diff\n--- a/recipe.py\n+++ b/recipe.py\n@@ -50,7 +50,7 @@\n"
        "  50 | VALUE_50 = 50\n  51 | VALUE_51 = 51\n  52 | VALUE_52 = 52\n"
        "-  53 | VALUE_53 = 53\n+  53 | VALUE_53 = 530\n"
        "  54 | VALUE_54 = 54\n  55 | VALUE_55 = 55\n  56 | VALUE_56 = 56\n```\n"
    )
    run(FakeClient(reply), ws)
    assert (ws.root / "recipe.py").read_text() == LONG.replace("VALUE_53 = 53\n", "VALUE_53 = 530\n")
    out = capsys.readouterr().out
    assert "patch repaired: removed line-number prefixes from 8 line(s)" in out
    assert "patched recipe.py" in out


INDENTED = (
    "def scale(amount, factor):\n"
    "    result = amount * factor\n"
    "    \n"
    "    return result\n"
    "\n"
    "\n"
    "print(scale(2, 3))\n"
)


def test_empty_context_lines_get_the_files_spaces(ws, logged, capsys):
    # One blank context line written as " " and one written as a completely empty line.
    for blank in (" ", ""):
        (ws.root / "recipe.py").write_text(INDENTED)
        reply = (
            "```diff\n--- a/recipe.py\n+++ b/recipe.py\n@@ -1,5 +1,5 @@\n"
            " def scale(amount, factor):\n"
            "-    result = amount * factor\n"
            "+    result = round(amount * factor, 2)\n"
            f"{blank}\n"
            "     return result\n"
            " \n```\n"
        )
        run(FakeClient(reply), ws)
        assert (ws.root / "recipe.py").read_text() == INDENTED.replace(
            "amount * factor\n", "round(amount * factor, 2)\n"
        )
        assert "patch repaired: restored the exact file text (whitespace) of 1 line(s)" in capsys.readouterr().out


def test_really_different_code_is_rejected(ws, logged, capsys):
    (ws.root / "recipe.py").write_text(INDENTED)
    reply = (
        "```diff\n--- a/recipe.py\n+++ b/recipe.py\n@@ -1,4 +1,4 @@\n"
        " def scale(amount, factor):\n"
        "-    result = amount * factor * 10\n"
        "+    result = round(amount * factor, 2)\n"
        "\n"
        "     return result\n```\n"
    )
    run(FakeClient(reply), ws)
    assert (ws.root / "recipe.py").read_text() == INDENTED
    out = capsys.readouterr().out
    assert "git apply --check failed" in out
    assert "does not match the file" in out
    assert "patch repaired" not in out


TWICE = (
    "def a():\n    x = 1\n    \n    return x\n\n\n"
    "def b():\n    x = 1\n    \n    return x\n"
)
AMBIGUOUS = (
    "--- a/recipe.py\n+++ b/recipe.py\n@@ -5,3 +5,3 @@\n"
    "     x = 1\n\n-    return x\n+    return x + 1\n"
)


def test_ambiguous_match_is_rejected(ws, logged, capsys):
    (ws.root / "recipe.py").write_text(TWICE)
    snap = diff_edit.take_snapshot(ws)
    with pytest.raises(diff_edit.PatchError, match="ambiguous: it matches lines 2 and 8"):
        diff_edit.repair_patch(AMBIGUOUS, snap)

    run(FakeClient(f"```diff\n{AMBIGUOUS}```\n"), ws)
    assert (ws.root / "recipe.py").read_text() == TWICE
    out = capsys.readouterr().out
    assert "git apply --check failed" in out and "ambiguous" in out


def test_closest_match_to_stated_line_wins(ws):
    (ws.root / "recipe.py").write_text(TWICE)
    patch = AMBIGUOUS.replace("@@ -5,3 +5,3 @@", "@@ -7,3 +7,3 @@")
    repaired, fixes = diff_edit.repair_patch(patch, diff_edit.take_snapshot(ws))
    assert "@@ -8,3 +8,3 @@\n     x = 1\n     \n-    return x\n" in repaired
    assert any("whitespace" in f for f in fixes)


def test_new_file_hunks_are_left_alone(ws):
    patch = "--- /dev/null\n+++ b/units.py\n@@ -0,0 +1,1 @@\n+  1 | TSP_ML = 5\n"
    repaired, fixes = diff_edit.repair_patch(patch, diff_edit.take_snapshot(ws))
    assert repaired == "diff --git a/units.py b/units.py\nnew file mode 100644\n" + patch
    assert fixes == ["added 1 'diff --git' line(s)"]


# --- self-correction retry --------------------------------------------------------------------

BAD_PATCH = VALID_PATCH.replace(" print(scale(2, 3))", " print(scale(9, 9))")


def test_prompt_example_has_no_placeholder_lines():
    prompt = diff_edit.SYSTEM_PROMPT
    example = prompt.split("```diff\n", 1)[1].split("```", 1)[0]
    for placeholder in ("unchanged context line", "removed line", "added line"):
        assert placeholder not in example
    assert "<BLANK>" not in prompt
    assert "--- a/greet.py" in prompt and "FORMAT EXAMPLE ONLY" in prompt
    assert "\n \n def greet(name):\n" in prompt  # blank context lines are a single space


def test_bad_patch_then_good_patch_is_applied(ws, logged, capsys):
    client = FakeClient([BAD_PATCH, VALID_PATCH], cost_usd=0.001)
    run(client, ws)
    assert "round(amount * factor, 2)" in (ws.root / "recipe.py").read_text()
    out = capsys.readouterr().out
    assert "retrying with the error (attempt 2/2)" in out
    assert "output tokens=40" in out and "input tokens=20" in out
    assert "time=0.20s" in out and "calls=2" in out and "cost=$0.002000" in out
    # The follow-up is in the same conversation: it carries the first reply, the git error and
    # the current file.
    follow_up = client.calls[1]
    assert follow_up[:2] == client.calls[0]
    assert follow_up[2] == {"role": "assistant", "content": BAD_PATCH}
    assert "git apply --check failed" in follow_up[3]["content"]
    assert "FILE: recipe.py\n" in follow_up[3]["content"] and ORIGINAL in follow_up[3]["content"]
    # Every call is logged.
    assert [r["call"] for r in logged] == [1, 2]
    assert [r["outcome"] for r in logged] == ["rejected", "applied"]
    assert "git apply --check failed" in logged[0]["error"] and logged[1]["error"] is None


def test_two_bad_replies_change_nothing_and_report_failure(ws, logged, capsys):
    client = FakeClient([BAD_PATCH, "I would round it, but no diff here."])
    run(client, ws)
    assert (ws.root / "recipe.py").read_text() == ORIGINAL
    out = capsys.readouterr().out
    assert "retrying with the error (attempt 2/2)" in out
    assert "Edit failed after 2 model call(s)" in out and "no ```diff fenced block" in out
    assert "calls=2" in out and "cost=unavailable" in out
    assert len(client.calls) == 2 and len(logged) == 2


def test_parse_error_retry_sends_every_file(ws, logged):
    client = FakeClient(["no diff at all", VALID_PATCH])
    run(client, ws)
    fix = client.calls[1][3]["content"]
    assert "no ```diff fenced block" in fix and ORIGINAL in fix
    assert "round(amount * factor, 2)" in (ws.root / "recipe.py").read_text()


def test_max_fix_attempts_limits_calls(ws, logged, capsys):
    client = FakeClient(BAD_PATCH)
    run(client, ws, max_fix_attempts=2)
    out = capsys.readouterr().out
    assert len(client.calls) == 3 and "attempt 3/3" in out and "calls=3" in out
    assert (ws.root / "recipe.py").read_text() == ORIGINAL


@pytest.mark.parametrize("second_file", [
    "--- a/formatter.py\n+++ b/formatter.py\n@@ -1,9 +1,9 @@\n def show(x):\n-    print(x)\n+    print(f\"{x} g\")\n",
    "--- /dev/null\n+++ b/weight.py\n@@ -0,0 +1,7 @@\n+TOTAL = 0\n",
])
def test_two_file_patch_with_wrong_hunk_counts(ws, second_file):
    (ws.root / "formatter.py").write_text("def show(x):\n    print(x)\n")
    patch = (
        "--- a/recipe.py\n+++ b/recipe.py\n@@ -1,9 +1,9 @@\n def scale(amount, factor):\n"
        "-    return amount * factor\n+    return round(amount * factor, 2)\n \n"
    ) + second_file
    snapshot = diff_edit.take_snapshot(ws)
    checked = diff_edit.check_patch(ws, patch, snapshot)
    diff_edit.apply_patch(ws, checked.patch, snapshot)
    assert "round(" in (ws.root / "recipe.py").read_text()
    if "weight.py" in second_file:
        assert (ws.root / "weight.py").read_text() == "TOTAL = 0\n"
    else:
        assert 'print(f"{x} g")' in (ws.root / "formatter.py").read_text()
