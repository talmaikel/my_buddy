"""Tests for `my_buddy undo`."""

import json
import shutil

import pytest
from typer.testing import CliRunner

from my_buddy import cli, tools, undo
from my_buddy.workspace import Workspace
from tests.test_agent import ORIGINAL, PATCH, FakeClient

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is required to apply diffs")

NEW_FILE = "--- /dev/null\n+++ b/units.py\n@@ -0,0 +1 @@\n+TSP_ML = 5\n"
PATCHED = ORIGINAL.replace("amount * factor", "round(amount * factor, 2)")


@pytest.fixture
def ws(tmp_path):
    (tmp_path / "recipe.py").write_text(ORIGINAL)
    return Workspace(tmp_path)


def agent_edit(ws, patch):
    ctx = tools.ToolContext(ws, cli.console, auto=True)
    tools.run_tool("read_file", '{"path": "recipe.py"}', ctx)
    output = tools.run_tool("apply_diff", json.dumps({"patch": patch}), ctx)
    assert output.startswith("applied to"), output


def run_undo(ws, *options):
    return CliRunner().invoke(cli.app, ["undo", "-w", str(ws.root), *options])


def test_undo_restores_a_changed_file(ws):
    agent_edit(ws, PATCH)
    result = run_undo(ws)
    assert result.exit_code == 0, result.output
    assert result.output.strip() == "restored recipe.py"
    assert (ws.root / "recipe.py").read_text() == ORIGINAL


def test_undo_deletes_a_created_file(ws):
    agent_edit(ws, NEW_FILE)
    result = run_undo(ws)
    assert result.output.strip() == "deleted units.py"
    assert not (ws.root / "units.py").exists()
    assert (ws.root / "recipe.py").read_text() == ORIGINAL


def test_two_edits_are_undone_one_after_another(ws):
    agent_edit(ws, PATCH)
    agent_edit(ws, NEW_FILE)
    assert run_undo(ws).output.strip() == "deleted units.py"
    assert (ws.root / "recipe.py").read_text() == PATCHED
    assert run_undo(ws).output.strip() == "restored recipe.py"
    assert (ws.root / "recipe.py").read_text() == ORIGINAL
    assert run_undo(ws).output.strip() == "nothing to undo"


def test_a_file_changed_since_the_edit_is_refused(ws):
    agent_edit(ws, PATCH + NEW_FILE)
    (ws.root / "recipe.py").write_text("# my own change\n")
    result = run_undo(ws)
    assert result.exit_code == 1
    assert "changed since the edit: recipe.py" in result.output
    # Nothing changed, not even the file that still matched, and the edit is still saved.
    assert (ws.root / "recipe.py").read_text() == "# my own change\n"
    assert (ws.root / "units.py").exists()
    assert len(undo._edits(ws)) == 1


def test_force_undoes_over_later_changes(ws):
    agent_edit(ws, PATCH)
    (ws.root / "recipe.py").write_text("# my own change\n")
    result = run_undo(ws, "--force")
    assert result.exit_code == 0, result.output
    assert (ws.root / "recipe.py").read_text() == ORIGINAL
    assert undo._edits(ws) == []


def test_nothing_to_undo(ws):
    result = run_undo(ws)
    assert result.exit_code == 0 and result.output.strip() == "nothing to undo"


@pytest.mark.parametrize("mode, reply", [
    ("whole", f"FILE: recipe.py\n```python\n{PATCHED}```\nFILE: pkg/units.py\n```python\nTSP_ML = 5\n```\n"),
    ("diff", f"```diff\n{PATCH}{NEW_FILE.replace('units.py', 'pkg/units.py')}```\n"),
])
def test_whole_file_and_diff_edits_can_be_undone(ws, monkeypatch, mode, reply):
    monkeypatch.setattr(cli, "log_run", lambda record: None)
    cli.handle_request(FakeClient(reply), ws, "fake/model", "x", auto_yes=True, mode=mode)
    assert (ws.root / "pkg" / "units.py").exists()
    assert undo.undo_last(ws) == (["recipe.py"], ["pkg/units.py"])
    assert (ws.root / "recipe.py").read_text() == ORIGINAL


def test_a_rejected_patch_saves_nothing(ws):
    ctx = tools.ToolContext(ws, cli.console, auto=True)
    tools.run_tool("read_file", '{"path": "recipe.py"}', ctx)
    bad = PATCH.replace("amount * factor\n+", "something else\n+")
    assert tools.run_tool("apply_diff", json.dumps({"patch": bad}), ctx).startswith("error: ")
    assert undo.undo_last(ws) is None


def test_each_workspace_has_its_own_edits(ws, tmp_path_factory):
    agent_edit(ws, PATCH)
    other = Workspace(tmp_path_factory.mktemp("other"))
    assert undo.undo_last(other) is None
    assert undo.undo_dir(other) != undo.undo_dir(ws)
