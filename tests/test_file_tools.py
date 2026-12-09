"""Tests for the list_files, read_lines and search_text tools."""

import json
import shutil

import pytest

from my_buddy import agent, cli, tools
from my_buddy.workspace import Workspace
from tests.test_agent import FakeClient, call
from tests.test_tracing import by_name, exporter, spans  # noqa: F401  (pytest fixtures)

pytestmark = pytest.mark.skipif(shutil.which("grep") is None, reason="grep is required")

EXCLUDED = [
    ".env", ".env.local", "prod.env", ".git/config", ".venv/lib.py", "venv/lib.py",
    "lib/site-packages/dep.py", "node_modules/dep.js", "__pycache__/a.py", ".pytest_cache/v",
    ".my_buddy/runs.jsonl", "old.pyc",
]


@pytest.fixture
def ws(tmp_path):
    root = tmp_path / "ws"
    for rel, text in [("recipe.py", "one\ntwo needle\nthree\nfour\n"), ("pkg/util.py", "needle = 1\n"),
                      *((rel, "needle\n") for rel in EXCLUDED)]:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    (tmp_path / "outside.py").write_text("needle SECRET\n")
    (root / "link_out.py").symlink_to(tmp_path / "outside.py")
    (root / "link_env.txt").symlink_to(root / ".env")
    return Workspace(root)


def run(ws, name, **arguments):
    return tools.run_tool(name, json.dumps(arguments), tools.ToolContext(ws, cli.console))


def test_list_files_returns_relative_paths_without_excluded_ones(ws):
    assert run(ws, "list_files").splitlines() == ["pkg/util.py", "recipe.py"]
    assert tools.run_tool("list_files", "", tools.ToolContext(ws, cli.console)) == run(ws, "list_files")


def test_list_files_of_a_sub_folder(ws):
    assert run(ws, "list_files", path="pkg") == "pkg/util.py"


def test_search_hits_have_path_line_number_and_line(ws):
    assert run(ws, "search_text", query="needle").splitlines() == [
        "pkg/util.py:1: needle = 1",
        "recipe.py:2: two needle",
    ]


def test_search_says_when_nothing_matches(ws):
    assert run(ws, "search_text", query="haystack") == "no matches for 'haystack'"


@pytest.mark.parametrize("query", ["a.*b", "-r", "[x]", "$(touch pwned)"])
def test_search_query_is_plain_text(ws, query):
    (ws.root / "odd.txt").write_text(f"aXXb\n{query}\n")
    assert run(ws, "search_text", query=query) == f"odd.txt:2: {query}"
    assert not (ws.root / "pwned").exists()


def test_read_lines_returns_the_range(ws):
    assert run(ws, "read_lines", path="recipe.py", start_line=2, end_line=3) == "two needle\nthree\n"
    assert run(ws, "read_lines", path="recipe.py", start_line=4, end_line=99) == "four\n"


@pytest.mark.parametrize("start, end", [(0, 2), (3, 2), (9, 10), ("1", 2), (True, 2)])
def test_read_lines_refuses_bad_ranges(ws, start, end):
    assert run(ws, "read_lines", path="recipe.py", start_line=start, end_line=end).startswith("error: ")


def test_read_lines_allows_a_following_patch(ws):
    ctx = tools.ToolContext(ws, cli.console, auto=True)
    tools.run_tool("read_lines", '{"path": "recipe.py", "start_line": 1, "end_line": 4}', ctx)
    patch = "--- a/recipe.py\n+++ b/recipe.py\n@@ -3,2 +3,2 @@\n three\n-four\n+5\n"
    assert tools.run_tool("apply_diff", json.dumps({"patch": patch}), ctx).startswith("applied to recipe.py")


@pytest.mark.parametrize("name, arguments", [
    ("list_files", {"path": ".."}),
    ("list_files", {"path": "/etc"}),
    ("read_lines", {"path": "../outside.py", "start_line": 1, "end_line": 1}),
    ("read_lines", {"path": "link_out.py", "start_line": 1, "end_line": 1}),
])
def test_paths_outside_the_workspace_are_refused(ws, name, arguments):
    output = run(ws, name, **arguments)
    assert output.startswith("error: ") and "SECRET" not in output and "outside.py\n" not in output


@pytest.mark.parametrize("path", [".git", "venv", "lib/site-packages", "node_modules"])
def test_excluded_folders_cannot_be_listed(ws, path):
    assert run(ws, "list_files", path=path) == f"error: path is not accessible: {path}"


def test_new_tools_are_traced_with_arguments_and_result(ws, spans):  # noqa: F811
    client = FakeClient([call("c1", "list_files"),
                         call("c2", "search_text", query="needle"),
                         call("c3", "read_lines", path="recipe.py", start_line=2, end_line=2)], "Done.")
    agent.run_agent(client, ws, "fake/model", "find the needle", cli.console)
    expected = {"list_files": "pkg/util.py", "search_text": "recipe.py:2: two needle", "read_lines": "two needle"}
    for name, text in expected.items():
        [span] = by_name(spans, name)
        assert text in json.loads(span.attributes["traceloop.entity.output"])
    [search_span] = by_name(spans, "search_text")
    assert json.loads(search_span.attributes["traceloop.entity.input"]) == '{"query": "needle"}'
