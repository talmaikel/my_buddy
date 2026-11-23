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
    """Returns a fixed reply. `during_call` runs while the 'model' is thinking."""

    def __init__(self, reply: str, during_call=None):
        self.reply = reply
        self.during_call = during_call
        self.calls = []

    def chat(self, model, messages, tools=None, temperature=0.0):
        self.calls.append(messages)
        if self.during_call:
            self.during_call()
        return ChatResult(message={"role": "assistant", "content": self.reply}, model=model,
                          prompt_tokens=10, completion_tokens=20, cost_usd=None, elapsed_s=0.1)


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


def run(client, ws):
    cli.handle_request(client, ws, "fake/model", "round the result", auto_yes=True, mode="diff")


def test_valid_patch_is_applied(ws, logged, capsys):
    client = FakeClient(VALID_PATCH)
    run(client, ws)
    assert (ws.root / "recipe.py").read_text() == ORIGINAL.replace(
        "return amount * factor", "return round(amount * factor, 2)"
    )
    assert logged[0]["mode"] == "diff"
    out = capsys.readouterr().out
    assert "output tokens=20" in out and "cost=unavailable" in out
    # The model saw line numbers and the file hash.
    user = client.calls[0][1]["content"]
    assert "   1 | def scale(amount, factor):" in user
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
    run(client, ws)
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
    assert cli.pick_mode(Workspace(tmp_path), None) == "diff"
    assert cli.pick_mode(Workspace(tmp_path), "whole") == "whole"
