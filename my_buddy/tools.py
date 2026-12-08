"""Tools the model may call in agent mode (OpenAI-compatible "tools" / "tool_calls" format).

Every call is validated before it runs, and every problem comes back as an "error: ..." string
so the model can react. Nothing is raised to the caller.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from rich.console import Console
from rich.markup import escape
from rich.prompt import Confirm
from rich.syntax import Syntax

from my_buddy import diff_edit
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
]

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


class ToolError(ValueError):
    """A tool call that cannot be carried out. The message is sent back to the model."""


def run_tool(name: str, arguments_json: str, ctx: ToolContext) -> str:
    """Validate and run one tool call. Returns the result, or a string starting with "error: "."""
    try:
        if name not in _HANDLERS:
            raise ToolError(f"unknown tool {name!r}. Available tools: {', '.join(_HANDLERS)}")
        handler, required = _HANDLERS[name]
        try:
            arguments = json.loads(arguments_json)
        except (TypeError, ValueError) as exc:
            raise ToolError(f"arguments are not valid JSON: {exc}") from None
        if not isinstance(arguments, dict):
            raise ToolError("arguments must be a JSON object")
        if not isinstance(arguments.get(required), str) or not arguments[required]:
            raise ToolError(f"missing required string argument: {required}")
        return handler(arguments[required], ctx)
    except Exception as exc:  # the model must get an answer for every tool call
        return f"error: {exc}"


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


def _apply_diff(patch: str, ctx: ToolContext) -> str:
    if patch.lstrip().startswith("```"):  # some models wrap the argument in a fence
        patch = diff_edit.parse_reply(patch.lstrip())
    if not patch.endswith("\n"):
        patch += "\n"

    paths = touched_paths(patch)
    for rel in paths:
        full = ctx.workspace.resolve(rel)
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
    diff_edit.apply_patch(ctx.workspace, checked.patch, ctx.snapshot)

    for rel in paths:
        _remember(ctx, rel)  # the model wrote this version, so it may patch it again
        if rel not in ctx.files_changed:
            ctx.files_changed.append(rel)
    return f"applied to {', '.join(paths)}"


# tool name -> (function, its one required argument)
_HANDLERS = {"read_file": (_read_file, "path"), "apply_diff": (_apply_diff, "patch")}
