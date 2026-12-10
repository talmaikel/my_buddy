"""Tools the model may call in agent mode (OpenAI-compatible "tools" / "tool_calls" format).

Every call is validated before it runs, and every problem comes back as an "error: ..." string
so the model can react. Nothing is raised to the caller.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from rich.console import Console
from rich.markup import escape
from rich.prompt import Confirm
from rich.syntax import Syntax

from my_buddy import diff_edit, sandbox, search, semantic, undo
from my_buddy.workspace import Workspace, WorkspaceError

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Return the content of one file in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Path relative to the workspace."}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "apply_diff",
            "description": "Apply a unified diff to the workspace. All files change or none does.",
            "parameters": {
                "type": "object",
                "properties": {
                    "patch": {
                        "type": "string",
                        "description": "Unified diff with '--- a/<path>' and '+++ b/<path>' headers "
                        "('--- /dev/null' for a new file) and 3 lines of context.",
                    }
                },
                "required": ["patch"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": f"Run the project's tests ({' '.join(sandbox.TEST_COMMAND)}) and return the "
            "output and exit status.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List the files in the workspace, or under one folder of it, as relative paths.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Folder to list (default: all)."}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_lines",
            "description": "Return only lines start_line to end_line (both included, counted from 1) of a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path relative to the workspace."},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path", "start_line", "end_line"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_text",
            "description": "Search the workspace files for plain text. Returns 'path:line_number: line' hits.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Text to find (not a pattern)."}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "semantic_search",
            "description": f"Find the {semantic.TOP_K} Python functions closest in meaning to a description. "
            "Returns 'path:start_line-end_line name (score)'; read those lines with read_lines.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "What the code you want does."}},
                "required": ["query"],
            },
        },
    },
]

# Files that decide what is tested. The model may read them but never change them.
_PROTECTED_DIR = "tests"
_PROTECTED_FILES = {"conftest.py", "pytest.ini", ".pytest.ini", "pytest.toml", ".pytest.toml"}

# git can change a file named only on this line (mode changes, empty files, binary patches).
_GIT_HEADER = re.compile(r"^diff --git a/(?P<old>.+?) b/(?P<new>.+)$")


@dataclass
class ToolContext:
    """State of one agent run. `snapshot` holds exactly the files the model has read."""

    workspace: Workspace
    console: Console
    auto: bool = False
    snapshot: diff_edit.Snapshot = field(default_factory=diff_edit.Snapshot)
    files_changed: list[str] = field(default_factory=list)
    test_timeout: float = sandbox.DEFAULT_TIMEOUT_S
    test_runner: Optional[Callable] = None  # (root, timeout, log) -> SuiteResult; default: Docker
    last_tests: Optional[sandbox.SuiteResult] = None  # result for the files as they are now


class ToolError(ValueError):
    """A tool call that cannot be carried out. The message is sent back to the model."""


def run_tool(name: str, arguments_json: str, ctx: ToolContext) -> str:
    """Validate and run one tool call. Returns the result, or a string starting with "error: "."""
    try:
        if name not in _HANDLERS:
            raise ToolError(f"unknown tool {name!r}. Available tools: {', '.join(_HANDLERS)}")
        handler, required, optional = _HANDLERS[name]
        try:
            # A tool with no required argument may be called with an empty string.
            arguments = {} if not required and not arguments_json else json.loads(arguments_json)
        except (TypeError, ValueError) as exc:
            raise ToolError(f"arguments are not valid JSON: {exc}") from None
        if not isinstance(arguments, dict):
            raise ToolError("arguments must be a JSON object")
        for key, kind in required.items():
            if not _is_a(arguments.get(key), kind) or arguments[key] == "":
                raise ToolError(f"missing required {_TYPE_NAMES[kind]} argument: {key}")
        given = {key: arguments[key] for key in optional if arguments.get(key) is not None}
        for key, value in given.items():
            if not _is_a(value, optional[key]):
                raise ToolError(f"argument {key} must be a {_TYPE_NAMES[optional[key]]}")
        return handler(*(arguments[key] for key in required), ctx, **given)
    except Exception as exc:  # the model must get an answer for every tool call
        return f"error: {exc}"


_TYPE_NAMES = {str: "string", int: "integer"}


def _is_a(value, kind: type) -> bool:
    return isinstance(value, kind) and not isinstance(value, bool)  # True is not a line number


def _remember(ctx: ToolContext, rel: str) -> None:
    """Record the current version of a file in the snapshot (or forget a file that is gone)."""
    full = ctx.workspace.resolve(rel)
    if not full.is_file():
        ctx.snapshot.texts.pop(rel, None)
        ctx.snapshot.hashes.pop(rel, None)
        return
    data = full.read_bytes()
    ctx.snapshot.hashes[rel] = diff_edit.sha256_bytes(data)
    ctx.snapshot.texts[rel] = data.decode("utf-8", errors="replace")


def _read_file(path: str, ctx: ToolContext) -> str:
    full = ctx.workspace.resolve(path)
    rel = Path(path).as_posix()  # "./recipe.py" -> "recipe.py", the form patches use
    _remember(ctx, rel)
    if not full.is_file():
        raise ToolError(f"file not found: {path}")
    return ctx.snapshot.texts[rel]


def _list_files(ctx: ToolContext, path: str = ".") -> str:
    files = search.visible_files(ctx.workspace, path or ".")
    return "\n".join(files) if files else "no files"


def _read_lines(path: str, start_line: int, end_line: int, ctx: ToolContext) -> str:
    if start_line < 1 or end_line < start_line:
        raise ToolError("start_line must be at least 1 and end_line must not be before it")
    # Counts as reading the file: apply_diff may edit it, and checks the whole file is unchanged.
    lines = _read_file(path, ctx).split("\n")
    if lines[-1] == "":
        lines.pop()
    if start_line > len(lines):
        raise ToolError(f"{path} has only {len(lines)} lines")
    return "\n".join(lines[start_line - 1:end_line]) + "\n"


def _search_text(query: str, ctx: ToolContext) -> str:
    if "\n" in query:
        raise ToolError("query must be a single line")
    hits = search.search_text(ctx.workspace, query)
    if not hits:
        return f"no matches for {query!r}"
    more = len(hits) - search.MAX_HITS
    if more > 0:
        hits = hits[:search.MAX_HITS] + [f"({more} more matches not shown; search for something longer)"]
    return "\n".join(hits)


def _semantic_search(query: str, ctx: ToolContext) -> str:
    with ctx.console.status("searching the code index ..."):
        found = semantic.semantic_search(ctx.workspace, query)
    if not found:
        return "no Python code to search"
    return "\n".join(f"{b.path}:{b.start_line}-{b.end_line} {b.name} ({score:.3f})" for b, score in found)


def touched_paths(patch: str) -> list[str]:
    """Every path the patch names, including those on "diff --git" lines."""
    paths, _ = diff_edit.patch_paths(patch)
    for line in patch.splitlines():
        if line.startswith("diff --git "):
            match = _GIT_HEADER.match(line)
            if not match:
                raise ToolError(f"unsupported patch header: {line}")
            paths += [p for p in match.group("old", "new") if p not in paths]
    return paths


def is_protected(workspace: Workspace, rel: str) -> bool:
    """Whether a path is a test or test configuration. Case and links cannot get around it."""
    full = workspace.resolve(rel)
    for parts in (Path(rel).parts, full.relative_to(workspace.root).parts):
        lowered = [part.lower() for part in parts]
        if _PROTECTED_DIR in lowered[:-1] or (lowered and lowered[-1] in _PROTECTED_FILES):
            return True
    return False


def run_suite(ctx: ToolContext) -> sandbox.SuiteResult:
    """Run the tests, show the developer what happened and remember the result."""
    runner = ctx.test_runner or sandbox.run_tests
    command = " ".join(sandbox.TEST_COMMAND)
    ctx.console.print(f"[bold]running tests:[/] {command}  [dim](timeout {ctx.test_timeout:g}s)[/]")
    with ctx.console.status("running tests in the sandbox ...") as status:
        result = runner(ctx.workspace.root, ctx.test_timeout,
                        log=lambda message: status.update(escape(message)))
    color = {sandbox.PASSED: "green", sandbox.FAILED: "red"}.get(result.status, "yellow")
    ctx.console.print(f"[{color}]{escape(result.summary)}[/]")
    for name, message in result.failures:
        ctx.console.print(f"  [red]FAILED[/] {escape(name)}: {escape(message)}")
    ctx.last_tests = result
    return result


def _run_tests(ctx: ToolContext) -> str:
    return run_suite(ctx).report()


def _apply_diff(patch: str, ctx: ToolContext) -> str:
    if patch.lstrip().startswith("```"):  # some models wrap the argument in a fence
        patch = diff_edit.parse_reply(patch.lstrip())
    if not patch.endswith("\n"):
        patch += "\n"

    paths = touched_paths(patch)
    for rel in paths:
        full = ctx.workspace.resolve(rel)
        if is_protected(ctx.workspace, rel):
            raise ToolError(
                f"tests and test configuration cannot be changed: {rel}. No files were changed. "
                "Fix the program instead."
            )
        if rel not in ctx.snapshot.hashes and full.exists():
            raise ToolError("read the file before editing it")

    checked = diff_edit.check_patch(ctx.workspace, patch, ctx.snapshot)
    if not ctx.auto:
        ctx.console.print(Syntax(checked.patch, "diff", word_wrap=True))
        if checked.repairs:
            ctx.console.print(f"[yellow]patch repaired: {escape('; '.join(checked.repairs))}[/]")
        try:
            accepted = Confirm.ask("Apply this patch?", console=ctx.console, default=True)
        except EOFError:
            accepted = False
        if not accepted:
            raise ToolError("the user rejected this patch")
    # Checks run again here: a file may have changed while we waited for confirmation.
    with undo.recording(ctx.workspace, paths):
        diff_edit.apply_patch(ctx.workspace, checked.patch, ctx.snapshot)

    for rel in paths:
        _remember(ctx, rel)  # the model wrote this version, so it may patch it again
        if rel not in ctx.files_changed:
            ctx.files_changed.append(rel)
    # Every applied edit is tested right away, so no edit is left unchecked by the call limit.
    try:
        report = run_suite(ctx).report()
    except Exception as exc:  # the patch is applied, so the model must not be told it failed
        ctx.last_tests = sandbox.unverified(f"the test command could not run: {exc}")
        ctx.console.print(f"[yellow]{escape(ctx.last_tests.summary)}[/]")
        report = ctx.last_tests.report()
    return f"applied to {', '.join(paths)}\n{report}"


# tool name -> (function, required arguments in the function's order, optional arguments)
_HANDLERS = {
    "read_file": (_read_file, {"path": str}, {}),
    "apply_diff": (_apply_diff, {"patch": str}, {}),
    "run_tests": (_run_tests, {}, {}),
    "list_files": (_list_files, {}, {"path": str}),
    "read_lines": (_read_lines, {"path": str, "start_line": int, "end_line": int}, {}),
    "search_text": (_search_text, {"query": str}, {}),
    "semantic_search": (_semantic_search, {"query": str}, {}),
}
