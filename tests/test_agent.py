"""Tests for agent mode (no network: a fake model returns canned tool calls)."""

import json
import shutil

import pytest

from my_buddy import agent, cli, tools
from my_buddy.llm import ChatResult, LLMError
from my_buddy.workspace import Workspace

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is required to apply diffs")

ORIGINAL = "def scale(amount, factor):\n    return amount * factor\n"
PATCH = """--- a/recipe.py
+++ b/recipe.py
@@ -1,2 +1,2 @@
 def scale(amount, factor):
-    return amount * factor
+    return round(amount * factor, 2)
"""


def call(call_id, name, **arguments):
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)}}


class FakeClient:
    """Returns fixed messages in order (the last one repeats). An exception instance is raised."""

    def __init__(self, *replies):
        self.replies = replies
        self.calls = []

    def chat(self, model, messages, tools=None, temperature=0.0):
        self.calls.append(list(messages))
        reply = self.replies[min(len(self.calls), len(self.replies)) - 1]
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, str):
            message = {"role": "assistant", "content": reply}
        else:
            message = {"role": "assistant", "content": None, "tool_calls": reply}
        return ChatResult(message=message, model=model, prompt_tokens=10, completion_tokens=20,
                          elapsed_s=0.1)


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


def run(client, ws, auto=True, max_calls=10):
    return agent.run_agent(client, ws, "fake/model", "round the result", cli.console, auto, max_calls)


def tool_messages(client):
    return [m for m in client.calls[-1] if m["role"] == "tool"]


def test_read_patch_finish(ws):
    client = FakeClient([call("c1", "read_file", path="recipe.py")],
                        [call("c2", "apply_diff", patch=PATCH)], "Done.")
    result = run(client, ws)
    assert "round(" in (ws.root / "recipe.py").read_text()
    assert (result.model_calls, result.stop_reason) == (3, "model finished")
    assert result.files_changed == ["recipe.py"]
    assert result.final_message == "Done."
    assert [m["tool_call_id"] for m in tool_messages(client)] == ["c1", "c2"]
    first_user = client.calls[0][1]["content"]
    assert "recipe.py" not in first_user and "return amount" not in first_user


def test_read_outside_workspace_is_refused(ws):
    (ws.root.parent / "outside.py").write_text("SECRET = 1\n")
    client = FakeClient([call("c1", "read_file", path="../outside.py")], "ok")
    run(client, ws)
    assert tool_messages(client)[0]["content"] == "error: path escapes the workspace: ../outside.py"
    assert "SECRET" not in json.dumps(client.calls)


def test_patch_of_unread_file_is_rejected(ws):
    client = FakeClient([call("c1", "apply_diff", patch=PATCH)], "ok")
    result = run(client, ws)
    assert tool_messages(client)[0]["content"] == "error: read the file before editing it"
    assert (ws.root / "recipe.py").read_text() == ORIGINAL
    assert result.files_changed == []


def test_git_header_cannot_touch_unread_file(ws):
    (ws.root / "other.py").write_text("x = 1\n")
    sneaky = PATCH + "diff --git a/other.py b/other.py\nold mode 100644\nnew mode 100755\n"
    ctx = tools.ToolContext(ws, cli.console, auto=True)
    tools.run_tool("read_file", '{"path": "recipe.py"}', ctx)
    output = tools.run_tool("apply_diff", json.dumps({"patch": sneaky}), ctx)
    assert output == "error: read the file before editing it"


def test_rejected_by_user(ws, monkeypatch):
    monkeypatch.setattr(tools.Confirm, "ask", lambda *args, **kwargs: False)
    client = FakeClient([call("c1", "read_file", path="recipe.py")],
                        [call("c2", "apply_diff", patch=PATCH)], "ok")
    run(client, ws, auto=False)
    assert tool_messages(client)[1]["content"] == "error: the user rejected this patch"
    assert (ws.root / "recipe.py").read_text() == ORIGINAL


def test_file_changed_after_read_is_not_patched(ws):
    ctx = tools.ToolContext(ws, cli.console, auto=True)
    tools.run_tool("read_file", '{"path": "./recipe.py"}', ctx)
    (ws.root / "recipe.py").write_text(ORIGINAL + "# edited\n")
    output = tools.run_tool("apply_diff", json.dumps({"patch": PATCH}), ctx)
    assert output == "error: file changed since the model read it: recipe.py"


def test_call_limit(ws):
    client = FakeClient([call("c1", "read_file", path="recipe.py")])
    result = run(client, ws, max_calls=4)
    assert len(client.calls) == 4
    assert (result.model_calls, result.stop_reason) == (4, "call limit reached")


@pytest.mark.parametrize("name, arguments", [
    ("read_file", "{not json"), ("read_file", "[]"), ("read_file", "{}"),
    ("read_file", '{"path": 3}'), ("delete_file", "{}"),
])
def test_bad_calls_return_errors(ws, name, arguments):
    ctx = tools.ToolContext(ws, cli.console)
    assert tools.run_tool(name, arguments, ctx).startswith("error: ")


def test_secret_file_is_refused_in_any_case(ws):
    (ws.root / ".env").write_text("KEY=1\n")
    ctx = tools.ToolContext(ws, cli.console)
    assert tools.run_tool("read_file", '{"path": ".ENV"}', ctx) == "error: path is not accessible: .ENV"


def test_summary_and_log(ws, logged, capsys):
    cli.handle_request(FakeClient("Nothing to do."), ws, "fake/model", "hi", True, mode="agent")
    out = capsys.readouterr().out
    assert "call limit: 10 | model calls: 1 | stopped: model finished" in out
    assert [r["mode"] for r in logged] == ["agent"]


def test_model_without_tools(ws, logged, capsys):
    error = LLMError('HTTP 404: {"error":{"message":"No endpoints found that support tool use."}}')
    outcome = cli.handle_request(FakeClient(error), ws, "fake/model", "hi", True, mode="agent")
    assert outcome.reason.startswith("model error: ")
    assert "does not support tool calling" in capsys.readouterr().out


def test_agent_is_default_for_existing_project(ws, tmp_path):
    assert cli.pick_mode(ws, None) == "agent"


@pytest.mark.parametrize("context", [
    "",  # the file's line holds only 4 spaces, the model writes an empty line
    " ",
])
def test_empty_context_line_matches_whitespace_only_line(ws, context):
    (ws.root / "recipe.py").write_text("def f():\n    a = 1\n    \n    return a\n")
    patch = f"--- a/recipe.py\n+++ b/recipe.py\n@@ -2,3 +2,3 @@\n     a = 1\n{context}\n-    return a\n+    return a + 1\n"
    ctx = tools.ToolContext(ws, cli.console, auto=True)
    tools.run_tool("read_file", '{"path": "recipe.py"}', ctx)
    assert tools.run_tool("apply_diff", json.dumps({"patch": patch}), ctx).startswith("applied to recipe.py")
    assert (ws.root / "recipe.py").read_text() == "def f():\n    a = 1\n    \n    return a + 1\n"
