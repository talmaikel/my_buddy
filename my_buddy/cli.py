"""Command-line interface for my_buddy.

    my_buddy chat  [--workspace PATH] [--model ID] [--mode whole|diff]   interactive session (default)
    my_buddy ask   "request" [--workspace PATH] ...                     one request, then exit
    my_buddy models                                  check models on OpenRouter
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.syntax import Syntax
from rich.table import Table

from my_buddy import NAME, __version__, diff_edit, whole_file
from my_buddy.config import Settings, data_dir
from my_buddy.llm import ChatResult, LLMError, OpenRouterClient
from my_buddy.workspace import Workspace, WorkspaceError

console = Console()
app = typer.Typer(
    name=NAME,
    help=f"{NAME}: a terminal coding assistant. Open it on a project folder, pick a model, "
    "and type what you want to build or change.",
    add_completion=False,
    no_args_is_help=False,
)

WorkspaceOpt = typer.Option(Path("."), "--workspace", "-w", help="Project folder the model may read and change.")
ModelOpt = typer.Option(None, "--model", "-m", help="OpenRouter model ID (asks if omitted).")
YesOpt = typer.Option(False, "--yes", "-y", help="Write files without asking for confirmation.")
ModeOpt = typer.Option(
    None, "--mode", help="Edit mode: 'whole' (model returns whole files) or 'diff' (model returns a unified diff). "
    "Default: diff when the workspace already has files, whole when it is empty.",
)

MODES = ("whole", "diff")


# ---------------------------------------------------------------- helpers

def banner(workspace: Workspace, model: str, mode: str = "whole") -> None:
    console.print(
        Panel.fit(
            f"[bold magenta]{NAME}[/] v{__version__}  -  your terminal coding buddy\n"
            f"workspace: [cyan]{workspace.root}[/]\n"
            f"model:     [green]{model}[/]\n"
            f"mode:      [yellow]{mode}[/]\n"
            "type a request, or /help for commands",
            border_style="magenta",
        )
    )


def pick_mode(workspace: Workspace, given: Optional[str]) -> str:
    """Use the given mode, or default to diff for an existing project and whole for an empty one."""
    if given is None:
        return "diff" if workspace.list_files() else "whole"
    if given not in MODES:
        console.print(f"[red]Unknown mode {given!r}. Use one of: {', '.join(MODES)}.[/]")
        raise typer.Exit(2)
    return given


def pick_model(settings: Settings, given: Optional[str]) -> str:
    if given:
        return given
    if settings.default_model:
        return settings.default_model
    console.print("[bold]Choose a model:[/]")
    for i, model_id in enumerate(settings.models, 1):
        console.print(f"  {i}. {model_id}")
    answer = Prompt.ask("Number or any OpenRouter model ID", default="1")
    if answer.isdigit() and 1 <= int(answer) <= len(settings.models):
        return settings.models[int(answer) - 1]
    return answer.strip()


def print_stats(result: ChatResult) -> None:
    def fmt(value, suffix=""):
        return "unavailable" if value is None else f"{value}{suffix}"

    cost = "unavailable" if result.cost_usd is None else f"${result.cost_usd:.6f}"
    console.print(
        f"[dim]model={result.model}  output tokens={fmt(result.completion_tokens)}  "
        f"input tokens={fmt(result.prompt_tokens)}  time={result.elapsed_s:.2f}s  "
        f"attempts={result.attempts}  cost={cost}[/]"
    )


def log_run(record: dict) -> None:
    """Append one JSON line per model call to .my_buddy/runs.jsonl (outside the workspace)."""
    with open(data_dir() / "runs.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def call_model(
    client: OpenRouterClient, model: str, messages: list[dict], request: str, log_mode: str
) -> ChatResult:
    """One model call: show a spinner, print the stats line and log the run."""
    with console.status(f"[magenta]{NAME}[/] is thinking with {model} ..."):
        result = client.chat(model, messages)
    print_stats(result)
    log_run(
        {
            "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "mode": log_mode,
            "model": result.model,
            "request": request,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "cost_usd": result.cost_usd,
            "elapsed_s": round(result.elapsed_s, 3),
            "attempts": result.attempts,
        }
    )
    return result


def handle_request(
    client: OpenRouterClient, workspace: Workspace, model: str, request: str, auto_yes: bool,
    mode: str = "whole",
) -> None:
    """Send one request in the chosen edit mode."""
    if mode == "diff":
        handle_diff_request(client, workspace, model, request, auto_yes)
    else:
        handle_whole_file_request(client, workspace, model, request, auto_yes)


def handle_whole_file_request(
    client: OpenRouterClient, workspace: Workspace, model: str, request: str, auto_yes: bool
) -> None:
    """Milestone 1 flow: send request + current files, receive whole files, write them."""
    messages = whole_file.build_messages(workspace, request)
    result = call_model(client, model, messages, request, "whole_file")

    try:
        edits = whole_file.parse_reply(result.content)
    except whole_file.ReplyFormatError as exc:
        console.print(f"[red]Could not use the reply:[/] {exc}. No files were changed.")
        console.print(Panel(result.content or "(empty reply)", title="raw reply"))
        return

    for edit in edits:
        try:
            workspace.resolve(edit.path)
        except WorkspaceError as exc:
            console.print(f"[red]Rejected reply:[/] {exc}. No files were changed.")
            return
        console.print(Syntax(edit.content, "python", line_numbers=True, word_wrap=True))
        console.print(f"[bold]{edit.path}[/]: {len(edit.content.splitlines())} lines")

    note = whole_file.explanation(result.content)
    if note:
        console.print(Panel(note, title="model notes", border_style="dim"))

    if not auto_yes and not Confirm.ask(f"Write {len(edits)} file(s) to the workspace?", default=True):
        console.print("Skipped. No files were changed.")
        return
    for edit in edits:
        workspace.write_text(edit.path, edit.content)
        console.print(f"[green]wrote[/] {edit.path}")


def handle_diff_request(
    client: OpenRouterClient, workspace: Workspace, model: str, request: str, auto_yes: bool
) -> None:
    """Milestone 2 flow: send request + numbered, hashed files, receive a unified diff, apply it."""
    snapshot = diff_edit.take_snapshot(workspace)  # hashes of exactly what the model is shown
    messages = diff_edit.build_messages(workspace, request, snapshot)
    result = call_model(client, model, messages, request, "diff")

    try:
        patch = diff_edit.parse_reply(result.content)
    except diff_edit.ReplyFormatError as exc:
        console.print(f"[red]Could not use the reply:[/] {exc}. No files were changed.")
        console.print(Panel(result.content or "(empty reply)", title="raw reply"))
        return

    console.print(Syntax(patch, "diff", word_wrap=True))
    note = diff_edit.explanation(result.content)
    if note:
        console.print(Panel(note, title="model notes", border_style="dim"))

    try:
        paths = diff_edit.validate_patch(workspace, patch, snapshot)
    except diff_edit.PatchError as exc:
        console.print(f"[red]Rejected patch:[/] {exc}. No files were changed.")
        return

    if not auto_yes and not Confirm.ask(f"Apply the patch to {len(paths)} file(s)?", default=True):
        console.print("Skipped. No files were changed.")
        return
    try:
        # Checks run again here: a file may have changed while we waited for confirmation.
        diff_edit.apply_patch(workspace, patch, snapshot)
    except diff_edit.PatchError as exc:
        console.print(f"[red]Rejected patch:[/] {exc}. No files were changed.")
        return
    for rel in paths:
        console.print(f"[green]patched[/] {rel}")


def open_session(workspace_path: Path, model: Optional[str]) -> tuple[Settings, OpenRouterClient, Workspace, str]:
    settings = Settings.load()
    try:
        workspace = Workspace(workspace_path)
        client = OpenRouterClient(settings)
    except (WorkspaceError, LLMError) as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1)
    return settings, client, workspace, pick_model(settings, model)


# ---------------------------------------------------------------- commands

HELP_TEXT = """[bold]Commands inside a session[/]
  /help           show this help
  /files          list files in the workspace
  /model [ID]     switch model (asks if no ID is given)
  /mode [MODE]    switch edit mode: whole or diff (shows the current mode if none is given)
  /exit           quit
Anything else is sent to the model as a request."""


@app.command()
def chat(
    workspace: Path = WorkspaceOpt,
    model: Optional[str] = ModelOpt,
    yes: bool = YesOpt,
    mode: Optional[str] = ModeOpt,
) -> None:
    """Start an interactive session in a workspace folder."""
    settings, client, ws, model_id = open_session(workspace, model)
    edit_mode = pick_mode(ws, mode)
    banner(ws, model_id, edit_mode)
    while True:
        try:
            line = Prompt.ask(f"[bold magenta]{NAME}[/]").strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            break
        if not line:
            continue
        if line in ("/exit", "/quit"):
            break
        if line == "/help":
            console.print(HELP_TEXT)
        elif line == "/files":
            console.print("\n".join(ws.list_files()) or "(workspace is empty)")
        elif line == "/mode" or line.startswith("/mode "):
            arg = line[len("/mode"):].strip()
            if not arg:
                console.print(f"mode: [yellow]{edit_mode}[/]  (use /mode whole or /mode diff)")
            elif arg in MODES:
                edit_mode = arg
                console.print(f"mode: [yellow]{edit_mode}[/]")
            else:
                console.print(f"Unknown mode {arg!r}. Use one of: {', '.join(MODES)}.")
        elif line.startswith("/model"):
            arg = line[len("/model"):].strip()
            model_id = arg or pick_model(Settings(api_key=None, default_model=None, models=settings.models), None)
            console.print(f"model: [green]{model_id}[/]")
        elif line.startswith("/"):
            console.print(f"Unknown command {line}. Type /help.")
        else:
            try:
                handle_request(client, ws, model_id, line, yes, edit_mode)
            except LLMError as exc:
                console.print(f"[red]Model call failed:[/] {exc}")
    console.print(f"Bye from {NAME}!")


@app.command()
def ask(
    request: str = typer.Argument(..., help="What you want to build or change."),
    workspace: Path = WorkspaceOpt,
    model: Optional[str] = ModelOpt,
    yes: bool = YesOpt,
    mode: Optional[str] = ModeOpt,
) -> None:
    """Send a single request and exit (handy for scripted comparisons)."""
    _, client, ws, model_id = open_session(workspace, model)
    edit_mode = pick_mode(ws, mode)
    banner(ws, model_id, edit_mode)
    try:
        handle_request(client, ws, model_id, request, yes, edit_mode)
    except LLMError as exc:
        console.print(f"[red]Model call failed:[/] {exc}")
        raise typer.Exit(1)


@app.command()
def models(
    check: Optional[str] = typer.Argument(None, help="Model ID to check. Omit to show the cheapest tool-capable models."),
    limit: int = typer.Option(15, help="How many models to list."),
) -> None:
    """Check prices and tool support on OpenRouter."""
    settings = Settings.load()
    try:
        data = OpenRouterClient(settings).list_models()
    except (LLMError, Exception) as exc:  # network or auth problem
        console.print(f"[red]Could not fetch the model list:[/] {exc}")
        raise typer.Exit(1)

    def per_million(price: str | None) -> float:
        try:
            return float(price or 0) * 1_000_000
        except ValueError:
            return float("inf")

    rows = data
    if check:
        rows = [m for m in data if m.get("id") == check]
        if not rows:
            console.print(f"[red]{check} is not available on OpenRouter.[/]")
            raise typer.Exit(1)
    else:
        rows = [m for m in data if "tools" in (m.get("supported_parameters") or [])]
        rows.sort(key=lambda m: per_million(m.get("pricing", {}).get("completion")))
        rows = rows[:limit]

    table = Table(title="OpenRouter models (USD per 1M tokens)")
    for col in ("model ID", "input $", "output $", "context", "tools"):
        table.add_column(col)
    for m in rows:
        pricing = m.get("pricing", {})
        table.add_row(
            m.get("id", "?"),
            f"{per_million(pricing.get('prompt')):.3f}",
            f"{per_million(pricing.get('completion')):.3f}",
            str(m.get("context_length", "?")),
            "yes" if "tools" in (m.get("supported_parameters") or []) else "[red]no[/]",
        )
    console.print(table)


@app.callback(invoke_without_command=True)
def main(ctx: typer.Context) -> None:
    """my_buddy: a terminal coding assistant."""
    if ctx.invoked_subcommand is None:
        ctx.invoke(chat, workspace=Path("."), model=None, yes=False, mode=None)


if __name__ == "__main__":
    app()
