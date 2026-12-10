"""Command-line interface for my_buddy.

    my_buddy chat  [--workspace PATH] [--model ID] [--mode agent|whole|diff] [--max-calls N] [--auto] [--test-timeout S]
                                                     interactive session (default)
    my_buddy ask   "request" [--workspace PATH] ...                     one request, then exit
    my_buddy compare "request" --check "COMMAND" ...  whole-file vs diff editing on temporary copies
    my_buddy models                                  check models on OpenRouter
    my_buddy undo [--workspace PATH] [--force]        revert the last edit the harness applied
    my_buddy search "query" [--workspace PATH]        semantic code search
    my_buddy search-eval [--workspace PATH]           compare grep and semantic search
    my_buddy bench --revision REV --models A,B --request-file FILE [--max-calls N]
                                                     same request, several models, acceptance tests
"""

from __future__ import annotations

import json
import re
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.syntax import Syntax
from rich.table import Table

from my_buddy import NAME, __version__, agent, bench, compare as cmp, diff_edit, lookup_eval, sandbox, semantic, tracing, undo, whole_file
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
FixOpt = typer.Option(
    1, "--max-fix-attempts", min=0,
    help="Diff mode: how many times the model may fix a patch that failed, after seeing the error.",
)
ModeOpt = typer.Option(
    None, "--mode", help="Edit mode: 'agent' (model reads and patches files with tool calls), 'whole' (model "
    "returns whole files) or 'diff' (model returns a unified diff). "
    "Default: agent when the workspace already has files, whole when it is empty.",
)
MaxCallsOpt = typer.Option(10, "--max-calls", min=1, help="Agent mode: most model calls for one request.")
AutoOpt = typer.Option(False, "--auto", help="Apply patches without asking.")
TestTimeoutOpt = typer.Option(
    sandbox.DEFAULT_TIMEOUT_S, "--test-timeout", min=1, help="Agent mode: seconds before a test run is stopped.",
)

MODES = ("agent", "whole", "diff")
COMPARE_MODES = ("whole", "diff")

# How OpenRouter words "this model cannot take tools".
_NO_TOOL_SUPPORT = re.compile(r"support[^.\"]*\btool|\btools?\b[^.\"]*not supported", re.IGNORECASE)


@dataclass
class EditOutcome:
    """What one request did: whether the edit was written, why not, and every model call made."""

    applied: bool
    reason: str | None = None
    results: list[ChatResult] = field(default_factory=list)


# ---------------------------------------------------------------- helpers

def banner(workspace: Workspace, model: str, mode: str = "whole", max_calls: int = 10,
           test_timeout: float = sandbox.DEFAULT_TIMEOUT_S) -> None:
    console.print(
        Panel.fit(
            f"[bold magenta]{NAME}[/] v{__version__}  -  your terminal coding buddy\n"
            f"workspace: [cyan]{workspace.root}[/]\n"
            f"model:     [green]{model}[/]\n"
            f"mode:      [yellow]{mode}[/]\n"
            f"max calls: {max_calls}\n"
            f"test timeout: {test_timeout:g}s\n"
            "type a request, or /help for commands",
            border_style="magenta",
        )
    )


def pick_mode(workspace: Workspace, given: Optional[str]) -> str:
    """Use the given mode, or default to agent for an existing project and whole for an empty one."""
    if given is None:
        return "agent" if workspace.list_files() else "whole"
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


def print_total_stats(results: list[ChatResult]) -> None:
    """One stats line summed over every model call of an edit (first try plus fix attempts).

    A token count or cost is shown as unavailable if any call did not report it.
    """
    def total(values):
        return None if any(v is None for v in values) else sum(values)

    out_tokens = total([r.completion_tokens for r in results])
    in_tokens = total([r.prompt_tokens for r in results])
    cost = total([r.cost_usd for r in results])
    elapsed = sum(r.elapsed_s for r in results)
    console.print(
        f"[dim]model={results[-1].model}  "
        f"output tokens={'unavailable' if out_tokens is None else out_tokens}  "
        f"input tokens={'unavailable' if in_tokens is None else in_tokens}  "
        f"time={elapsed:.2f}s  calls={len(results)}  "
        f"cost={'unavailable' if cost is None else f'${cost:.6f}'}[/]"
    )


def log_run(record: dict) -> None:
    """Append one JSON line per model call to .my_buddy/runs.jsonl (outside the workspace)."""
    with open(data_dir() / "runs.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


def log_call(result: ChatResult, request: str, log_mode: str, **extra) -> None:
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
            **extra,
        }
    )


def ask_model(client: OpenRouterClient, model: str, messages: list[dict]) -> ChatResult:
    with console.status(f"[magenta]{NAME}[/] is thinking with {model} ..."):
        return client.chat(model, messages)


def call_model(
    client: OpenRouterClient, model: str, messages: list[dict], request: str, log_mode: str
) -> ChatResult:
    """One model call: show a spinner, print the stats line and log the run."""
    result = ask_model(client, model, messages)
    print_stats(result)
    log_call(result, request, log_mode)
    return result


def handle_request(
    client: OpenRouterClient, workspace: Workspace, model: str, request: str, auto_yes: bool,
    mode: str = "whole", max_fix_attempts: int = 1, max_calls: int = 10,
    test_timeout: float = sandbox.DEFAULT_TIMEOUT_S,
) -> EditOutcome:
    """Send one request in the chosen edit mode."""
    if mode == "agent":
        return handle_agent_request(client, workspace, model, request, auto_yes, max_calls, test_timeout)
    if mode == "diff":
        return handle_diff_request(client, workspace, model, request, auto_yes, max_fix_attempts)
    return handle_whole_file_request(client, workspace, model, request, auto_yes)


def handle_agent_request(
    client: OpenRouterClient, workspace: Workspace, model: str, request: str, auto: bool,
    max_calls: int = 10, test_timeout: float = sandbox.DEFAULT_TIMEOUT_S,
) -> EditOutcome:
    """Milestone 3 flow: the model reads and patches files with tool calls."""
    def log(result: ChatResult, call: int) -> None:
        names = [(c.get("function") or {}).get("name") for c in result.tool_calls]
        log_call(result, request, "agent", call=call, tool_calls=names)

    run = agent.run_agent(client, workspace, model, request, console, auto, max_calls, on_call=log,
                          test_timeout=test_timeout)
    if run.final_message:
        console.print(Panel(escape(run.final_message), title="model notes", border_style="dim"))
    if run.files_changed:
        console.print(f"changed: {escape(', '.join(run.files_changed))}")
        print_verdict(run.tests)
    else:
        console.print("No files were changed.")
    if _NO_TOOL_SUPPORT.search(run.stop_reason):
        console.print(
            f"[red]{escape(model)} does not support tool calling.[/] Choose another model with /model "
            f"or --model ('{NAME} models' lists tool-capable ones), or use --mode diff."
        )
    console.print(f"call limit: {run.limit} | model calls: {run.model_calls} | stopped: {escape(run.stop_reason)}")
    if run.results:
        print_total_stats(run.results)
    else:
        console.print("[dim]output tokens=unavailable  input tokens=unavailable  "
                      "time=unavailable  cost=unavailable[/]")
    failed = bool(run.files_changed) and run.tests.status == sandbox.FAILED
    return EditOutcome(bool(run.files_changed), "tests failed" if failed else run.stop_reason, run.results)


def print_verdict(tests: sandbox.SuiteResult) -> None:
    """Whether the edit is verified. Only a passing test run counts as success."""
    if tests.status == sandbox.PASSED:
        console.print(f"[green]edit verified: {tests.passed} test(s) passed[/]")
    elif tests.status == sandbox.FAILED:
        console.print(f"[red]edit failed the tests: {tests.failed} failed, {tests.passed} passed[/]")
    else:
        console.print(f"[yellow]{escape(tests.summary)}[/]")


def handle_whole_file_request(
    client: OpenRouterClient, workspace: Workspace, model: str, request: str, auto_yes: bool
) -> EditOutcome:
    """Milestone 1 flow: send request + current files, receive whole files, write them."""
    messages = whole_file.build_messages(workspace, request)
    result = ask_model(client, model, messages)
    print_stats(result)
    outcome = whole_file_attempt(workspace, result, auto_yes)
    outcome.results = [result]
    log_call(result, request, "whole_file", outcome="applied" if outcome.applied else "rejected",
             error=outcome.reason)
    return outcome


def whole_file_attempt(workspace: Workspace, result: ChatResult, auto_yes: bool) -> EditOutcome:
    try:
        edits = whole_file.parse_reply(result.content)
    except whole_file.ReplyFormatError as exc:
        console.print(f"[red]Could not use the reply:[/] {escape(str(exc))}. No files were changed.")
        console.print(Panel(escape(result.content or "(empty reply)"), title="raw reply"))
        return EditOutcome(False, str(exc))

    for edit in edits:
        try:
            workspace.resolve(edit.path)
        except WorkspaceError as exc:
            console.print(f"[red]Rejected reply:[/] {escape(str(exc))}. No files were changed.")
            return EditOutcome(False, str(exc))
        console.print(Syntax(edit.content, "python", line_numbers=True, word_wrap=True))
        console.print(f"[bold]{edit.path}[/]: {len(edit.content.splitlines())} lines")

    note = whole_file.explanation(result.content)
    if note:
        console.print(Panel(escape(note), title="model notes", border_style="dim"))

    if not auto_yes and not Confirm.ask(f"Write {len(edits)} file(s) to the workspace?", default=True):
        console.print("Skipped. No files were changed.")
        return EditOutcome(False, "skipped by the user")
    with undo.recording(workspace, [edit.path for edit in edits]):
        for edit in edits:
            workspace.write_text(edit.path, edit.content)
            console.print(f"[green]wrote[/] {edit.path}")
    return EditOutcome(True)


def handle_diff_request(
    client: OpenRouterClient, workspace: Workspace, model: str, request: str, auto_yes: bool,
    max_fix_attempts: int = 1,
) -> EditOutcome:
    """Milestone 2 flow: send request + hashed files, receive a unified diff, apply it.

    If the reply cannot be parsed or the patch fails a check, the model gets the exact error and
    the current files in the same conversation, up to `max_fix_attempts` more times.
    """
    snapshot = diff_edit.take_snapshot(workspace)  # hashes of exactly what the model is shown
    messages = diff_edit.build_messages(workspace, request, snapshot)
    total_calls = 1 + max(max_fix_attempts, 0)
    results: list[ChatResult] = []
    try:
        for call in range(1, total_calls + 1):
            if call > 1:
                console.print(f"[yellow]retrying with the error (attempt {call}/{total_calls})[/]")
            result = ask_model(client, model, messages)
            results.append(result)
            outcome, error, patch = diff_attempt(workspace, snapshot, result, auto_yes)
            log_call(result, request, "diff", call=call, outcome=outcome, error=error)
            if outcome == "applied":
                return EditOutcome(True, None, results)
            if outcome == "skipped":
                return EditOutcome(False, "skipped by the user", results)
            if call < total_calls:
                # The follow-up shows the current files, so later patches are checked against them.
                snapshot = diff_edit.take_snapshot(workspace)
                messages = messages + [
                    {"role": "assistant", "content": result.content},
                    diff_edit.build_fix_message(error, patch, snapshot),
                ]
        console.print(
            f"[red]Edit failed after {len(results)} model call(s).[/] Last error: {escape(error)}. "
            "No files were changed."
        )
        return EditOutcome(False, error, results)
    finally:
        if results:
            print_total_stats(results)


def diff_attempt(
    workspace: Workspace, snapshot: diff_edit.Snapshot, result: ChatResult, auto_yes: bool
) -> tuple[str, str | None, str | None]:
    """Parse, check, confirm and apply one reply. Returns (outcome, error, patch text if parsed)."""
    try:
        patch = diff_edit.parse_reply(result.content)
    except diff_edit.ReplyFormatError as exc:
        console.print(f"[red]Could not use the reply:[/] {escape(str(exc))}. No files were changed.")
        console.print(Panel(escape(result.content or "(empty reply)"), title="raw reply"))
        return "rejected", str(exc), None

    console.print(Syntax(patch, "diff", word_wrap=True))
    note = diff_edit.explanation(result.content)
    if note:
        console.print(Panel(escape(note), title="model notes", border_style="dim"))

    try:
        checked = diff_edit.check_patch(workspace, patch, snapshot)
    except diff_edit.PatchError as exc:
        console.print(f"[red]Rejected patch:[/] {escape(str(exc))}. No files were changed.")
        return "rejected", str(exc), patch
    if checked.repairs:
        console.print(f"[yellow]patch repaired: {escape('; '.join(checked.repairs))}[/]")

    if not auto_yes and not Confirm.ask(f"Apply the patch to {len(checked.paths)} file(s)?", default=True):
        console.print("Skipped. No files were changed.")
        return "skipped", None, patch
    try:
        # Checks run again here: a file may have changed while we waited for confirmation.
        with undo.recording(workspace, checked.paths):
            diff_edit.apply_patch(workspace, checked.patch, snapshot)
    except diff_edit.PatchError as exc:
        console.print(f"[red]Rejected patch:[/] {escape(str(exc))}. No files were changed.")
        return "rejected", str(exc), patch
    for rel in checked.paths:
        console.print(f"[green]patched[/] {rel}")
    return "applied", None, patch


def open_session(workspace_path: Path, model: Optional[str]) -> tuple[Settings, OpenRouterClient, Workspace, str]:
    settings = Settings.load()
    try:
        workspace = Workspace(workspace_path)
        client = OpenRouterClient(settings)
    except (WorkspaceError, LLMError) as exc:
        console.print(f"[red]{exc}[/]")
        raise typer.Exit(1)
    if tracing.init():  # after Settings.load(), which reads .env
        console.print("[dim]tracing agent runs to Respan[/]")
    return settings, client, workspace, pick_model(settings, model)


def run_compare(
    client: OpenRouterClient, workspace: Workspace, model: str, request: str, check: str,
    timeout: float = 30, max_fix_attempts: int = 1,
) -> list[dict]:
    """Run the request once per edit mode, each on its own temporary copy of the workspace.

    The real workspace is only read. Edits are applied without prompts; the check command runs
    in a copy only if that mode's edit was applied.
    """
    rows = []
    with tempfile.TemporaryDirectory(prefix="my_buddy-compare-") as tmp:
        for mode in COMPARE_MODES:
            copy = Workspace(cmp.copy_workspace(workspace.root, Path(tmp) / mode))
            console.rule(f"[bold]{mode}[/] mode  ({copy.root})")
            try:
                outcome = handle_request(client, copy, model, request, auto_yes=True, mode=mode,
                                         max_fix_attempts=max_fix_attempts)
            except LLMError as exc:
                console.print(f"[red]Model call failed:[/] {escape(str(exc))}")
                outcome = EditOutcome(False, f"model call failed: {exc}")
            if outcome.applied:
                result = cmp.run_check(check, copy.root, timeout)
                console.print(f"check: [{'green' if result.status == 'pass' else 'red'}]{result.status}[/]"
                              f" ({escape(result.detail or '')})")
            else:
                result = cmp.CheckResult("not run", "edit was not applied")
            rows.append(cmp.make_row(mode, outcome.applied, outcome.reason, result, outcome.results))
    return rows


def compare_table(rows: list[dict], model: str) -> Table:
    table = Table(title=f"whole-file vs diff  ({model})")
    table.add_column("mode", no_wrap=True)
    table.add_column("edit applied")
    table.add_column("check", no_wrap=True)
    for col in ("output\ntokens", "input\ntokens", "elapsed\ns", "attempts", "cost"):
        table.add_column(col, justify="right")
    colors = {"pass": "green", "fail": "red", "not run": "yellow"}
    for row in rows:
        applied = "[green]yes[/]" if row["applied"] else f"[red]no[/] ({escape(cmp.short_reason(row['reason']))})"
        table.add_row(
            row["mode"],
            applied,
            f"[{colors[row['check']]}]{row['check']}[/]",
            cmp.show(row["output_tokens"]),
            cmp.show(row["input_tokens"]),
            cmp.show(row["elapsed_s"], "{:.2f}"),
            cmp.show(row["attempts"]),
            cmp.show(row["cost_usd"], "${:.6f}"),
        )
    return table


# ---------------------------------------------------------------- commands

HELP_TEXT = """[bold]Commands inside a session[/]
  /help           show this help
  /files          list files in the workspace
  /model [ID]     switch model (asks if no ID is given)
  /mode [MODE]    switch edit mode: agent, whole or diff (shows the current mode if none is given)
  /auto on|off    apply patches without asking (shows the current setting if none is given)
  /exit           quit
Anything else is sent to the model as a request."""


@app.command()
def chat(
    workspace: Path = WorkspaceOpt,
    model: Optional[str] = ModelOpt,
    yes: bool = YesOpt,
    mode: Optional[str] = ModeOpt,
    max_fix_attempts: int = FixOpt,
    max_calls: int = MaxCallsOpt,
    auto: bool = AutoOpt,
    test_timeout: float = TestTimeoutOpt,
) -> None:
    """Start an interactive session in a workspace folder."""
    settings, client, ws, model_id = open_session(workspace, model)
    edit_mode = pick_mode(ws, mode)
    banner(ws, model_id, edit_mode, max_calls, test_timeout)
    auto_apply = yes or auto
    try:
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
                    console.print(f"mode: [yellow]{edit_mode}[/]  (use /mode agent, whole or diff)")
                elif arg in MODES:
                    edit_mode = arg
                    console.print(f"mode: [yellow]{edit_mode}[/]")
                else:
                    console.print(f"Unknown mode {arg!r}. Use one of: {', '.join(MODES)}.")
            elif line == "/auto" or line.startswith("/auto "):
                arg = line[len("/auto"):].strip()
                if arg in ("on", "off"):
                    auto_apply = arg == "on"
                elif arg:
                    console.print("Use /auto on or /auto off.")
                console.print(f"auto: [yellow]{'on' if auto_apply else 'off'}[/]")
            elif line.startswith("/model"):
                arg = line[len("/model"):].strip()
                model_id = arg or pick_model(Settings(api_key=None, default_model=None, models=settings.models), None)
                console.print(f"model: [green]{model_id}[/]")
            elif line.startswith("/"):
                console.print(f"Unknown command {line}. Type /help.")
            else:
                try:
                    handle_request(client, ws, model_id, line, auto_apply, edit_mode, max_fix_attempts, max_calls,
                                       test_timeout)
                except LLMError as exc:
                    console.print(f"[red]Model call failed:[/] {exc}")
    finally:
        tracing.flush()
    console.print(f"Bye from {NAME}!")


@app.command()
def ask(
    request: str = typer.Argument(..., help="What you want to build or change."),
    workspace: Path = WorkspaceOpt,
    model: Optional[str] = ModelOpt,
    yes: bool = YesOpt,
    mode: Optional[str] = ModeOpt,
    max_fix_attempts: int = FixOpt,
    max_calls: int = MaxCallsOpt,
    auto: bool = AutoOpt,
    test_timeout: float = TestTimeoutOpt,
) -> None:
    """Send a single request and exit (handy for scripted comparisons)."""
    _, client, ws, model_id = open_session(workspace, model)
    edit_mode = pick_mode(ws, mode)
    banner(ws, model_id, edit_mode, max_calls, test_timeout)
    try:
        outcome = handle_request(client, ws, model_id, request, yes or auto, edit_mode, max_fix_attempts,
                                 max_calls, test_timeout)
    except LLMError as exc:
        console.print(f"[red]Model call failed:[/] {exc}")
        raise typer.Exit(1)
    finally:
        tracing.flush()
    if (outcome.reason or "").startswith(("model error:", "tests failed")):
        raise typer.Exit(1)


@app.command(name="compare")
def compare_cmd(
    request: str = typer.Argument(..., help="The change to make, sent once per edit mode."),
    check: str = typer.Option(..., "--check", help='Command run in each copy after the edit, e.g. "python -m pytest -q". Passes on exit code 0.'),
    workspace: Path = WorkspaceOpt,
    model: Optional[str] = ModelOpt,
    timeout: float = typer.Option(30, "--timeout", min=1, help="Seconds before the check command is stopped."),
    max_fix_attempts: int = FixOpt,
) -> None:
    """Measure whole-file editing against diff editing on the same request (real workspace untouched)."""
    _, client, ws, model_id = open_session(workspace, model)
    rows = run_compare(client, ws, model_id, request, check, timeout, max_fix_attempts)
    console.print(compare_table(rows, model_id))
    path = cmp.save_rows(rows, model_id, request)
    console.print(f"[dim]saved to {path}[/]")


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


def open_workspace(path: Path) -> Workspace:
    """A workspace for commands that need no model or API key."""
    try:
        return Workspace(path)
    except WorkspaceError as exc:
        console.print(f"[red]{escape(str(exc))}[/]")
        raise typer.Exit(1)


def print_plain(text: str) -> None:
    """Print as is: names such as <module> or [x] are not rich markup, and lines are not wrapped."""
    console.print(text, markup=False, highlight=False, soft_wrap=True)


@app.command(name="search")
def search_cmd(
    query: str = typer.Argument(..., help="What the code you are looking for does."),
    workspace: Path = WorkspaceOpt,
) -> None:
    """Find the 3 functions or blocks closest in meaning to a query."""
    found = semantic.semantic_search(open_workspace(workspace), query)
    if not found:
        print_plain("no Python code to search")
    for block, score in found:
        print_plain(lookup_eval.describe(block, score))


@app.command(name="search-eval")
def search_eval(workspace: Path = WorkspaceOpt) -> None:
    """Compare grep and semantic search on the questions in evals/lookup_questions.json."""
    ws = open_workspace(workspace)
    try:
        questions = lookup_eval.load_questions(lookup_eval.QUESTIONS_FILE)
    except ValueError as exc:
        console.print(f"[red]{escape(str(exc))}[/]")
        raise typer.Exit(1)
    print_plain(f"index ready in {lookup_eval.prepare(ws):.2f}s (not part of the lookup times)")

    methods = {"grep": lookup_eval.grep_lookup, "semantic": lookup_eval.semantic_lookup}
    hits = dict.fromkeys(methods, 0)
    seconds = dict.fromkeys(methods, 0.0)
    for number, question in enumerate(questions, 1):
        console.rule(f"question {number}")
        print_plain(f"question:      {question.question}")
        print_plain(f"marked answer: {question.answer_path} {question.answer_function}")
        print_plain(f"grep terms:    {', '.join(repr(term) for term in question.grep_terms)}")
        print_plain(f"wording:       {question.wording!r}")
        for method, lookup in methods.items():
            result = lookup(ws, question)
            found = any(lookup_eval.is_answer(block, question) for block in result.blocks)
            hits[method] += found
            seconds[method] += result.seconds
            print_plain(f"\n{method}: {'HIT' if found else 'miss'}")
            for i, block in enumerate(result.blocks):
                score = None if result.scores is None else result.scores[i]
                mark = "  <- answer" if lookup_eval.is_answer(block, question) else ""
                print_plain(f"  {i + 1}. {lookup_eval.describe(block, score)}{mark}")
            if not result.blocks:
                print_plain("  no matches")

    console.rule("summary")
    for method in methods:
        print_plain(f"{method:<9} hits: {hits[method]}/{len(questions)}   lookup time: {seconds[method]:.3f}s")


def choose_another_model(model: str, reason: str) -> Optional[str]:
    """Ask for a replacement for a model that cannot be used. Enter skips it."""
    if _NO_TOOL_SUPPORT.search(reason):
        console.print(f"{escape(model)} does not support tool calling ('{NAME} models' lists models that do).")
    try:
        return Prompt.ask("Another model ID (Enter to skip)", default="", show_default=False).strip() or None
    except EOFError:
        return None


@app.command(name="bench")
def bench_cmd(
    revision: str = typer.Option(..., "--revision", help="Git revision of the workspace every model starts from."),
    models_list: str = typer.Option(..., "--models", help="Model IDs separated by commas, run in this order."),
    request_file: Path = typer.Option(..., "--request-file", help="Text file with the request."),
    max_calls: int = MaxCallsOpt,
    workspace: Path = typer.Option(
        Path(__file__).resolve().parent.parent / "workspace", "--workspace", "-w",
        help="Project folder to benchmark (default: the demo workspace).",
    ),
    test_timeout: float = TestTimeoutOpt,
) -> None:
    """Run one request with several models and check each result with the acceptance tests."""
    model_ids = [m.strip() for m in models_list.split(",") if m.strip()]
    try:
        request = request_file.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError) as exc:
        console.print(f"[red]Cannot read the request file:[/] {escape(str(exc))}")
        raise typer.Exit(1)
    if not model_ids or not request:
        console.print("[red]Give at least one model and a request file that is not empty.[/]")
        raise typer.Exit(2)
    ws = open_workspace(workspace)
    try:
        client = OpenRouterClient(Settings.load())
    except LLMError as exc:
        console.print(f"[red]{escape(str(exc))}[/]")
        raise typer.Exit(1)
    tracing.init()

    def log(result: ChatResult, call: int) -> None:
        log_call(result, request, "bench", call=call)

    try:
        rows = bench.run_bench(client, ws, revision, model_ids, request, max_calls, test_timeout, console,
                               choose_another_model, on_call=log)
    except bench.BenchError as exc:
        console.print(f"[red]{escape(str(exc))}[/]")
        raise typer.Exit(1)
    finally:
        tracing.flush()
    console.print(bench.table(rows))
    console.print(f"[dim]saved to {bench.save_rows(rows, revision, request, max_calls)}[/]")


@app.command(name="undo")
def undo_cmd(
    workspace: Path = WorkspaceOpt,
    force: bool = typer.Option(False, "--force", help="Undo even if files changed since the edit."),
) -> None:
    """Revert the last edit the harness applied. Run it again to revert the one before."""
    ws = open_workspace(workspace)
    try:
        undone = undo.undo_last(ws, force)
    except undo.UndoError as exc:
        console.print(f"[red]{escape(str(exc))}[/]")
        raise typer.Exit(1)
    if undone is None:
        print_plain("nothing to undo")
        return
    restored, deleted = undone
    for rel in restored:
        print_plain(f"restored {rel}")
    for rel in deleted:
        print_plain(f"deleted {rel}")


@app.callback(invoke_without_command=True)
def main(ctx: typer.Context) -> None:
    """my_buddy: a terminal coding assistant."""
    if ctx.invoked_subcommand is None:
        ctx.invoke(chat, workspace=Path("."), model=None, yes=False, mode=None, max_fix_attempts=1,
                   max_calls=10, auto=False, test_timeout=sandbox.DEFAULT_TIMEOUT_S)


if __name__ == "__main__":
    app()
