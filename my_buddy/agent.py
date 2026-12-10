"""Agent mode: the model reads and edits files through tool calls until it is done."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable, Optional

from rich.console import Console
from rich.markup import escape

from my_buddy import NAME, sandbox, tools, tracing
from my_buddy.llm import ChatResult, LLMError, OpenRouterClient
from my_buddy.workspace import Workspace

SYSTEM_PROMPT = """You are my_buddy, a careful coding assistant working inside a project folder (the workspace).
Write clean, runnable Python 3 code that uses only the standard library unless told otherwise.

You work through these tools:
- list_files(path): lists the files in the workspace; path (a sub-folder) is optional.
- search_text(query): finds plain text in the workspace and returns "path:line_number: line" hits.
- semantic_search(query): finds the Python functions closest in meaning to a description, for when
  you do not know the exact text. Returns "path:start_line-end_line name (score)"; read those lines
  with read_lines.
- read_file(path): returns the content of a file.
- read_lines(path, start_line, end_line): returns only that range of lines.
- apply_diff(patch): applies a unified diff. Either every file in it changes or none does.
- run_tests(): runs the project's tests and returns the output and exit status.

Rules:
- You are not given the file names. Before reading any whole file, locate the relevant code with
  search_text (and list_files).
- Read only the files or line ranges the search points to: prefer read_lines around a hit, and use
  read_file only when you need the whole file.
- Read a file with read_file or read_lines before you edit it.
- Every edit must be a unified diff sent to apply_diff: "--- a/<path>" and "+++ b/<path>" headers
  ("--- /dev/null" for a new file), "@@ -start,count +start,count @@" hunks and 3 lines of
  unchanged context copied exactly from the file.
- If a tool returns "error: ...", fix the cause and try again. If the user rejected a patch,
  do not send the same patch again.
- The tests run automatically after every applied patch and the result is in the tool reply. If a
  test fails, fix the program. You cannot change files under tests/ or the test configuration.
- If the reply says "edit unverified", the tests could not check the edit. Say so; do not claim
  that the tests passed.
- When you are done, reply in plain text without tool calls and say briefly what you did.
"""

FINISHED = "model finished"
LIMIT_REACHED = "call limit reached"


@dataclass
class ToolCallRecord:
    name: str
    args: str  # short form, for display
    result: str  # short form, for display


@dataclass
class AgentResult:
    stop_reason: str
    model_calls: int
    limit: int
    tool_calls: list[ToolCallRecord] = field(default_factory=list)
    files_changed: list[str] = field(default_factory=list)
    final_message: str = ""
    results: list[ChatResult] = field(default_factory=list)  # one per successful call, for totals
    tests: Optional[sandbox.SuiteResult] = None  # last test run, for the files as they are now


def build_messages(request: str) -> list[dict]:
    """System prompt + the request. The model finds the files itself with its tools."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Developer request:\n{request}"},
    ]


def _short(text: str, limit: int = 80) -> str:
    line = (text.strip().splitlines() or [""])[0]
    return line if len(line) <= limit else line[: limit - 1] + "…"


def _record(name: str, arguments_json: str, output: str) -> ToolCallRecord:
    try:
        arguments = json.loads(arguments_json)
        if name == "run_tests":
            args = ""
        elif name == "read_file":
            args = _short(arguments["path"])
        else:
            args = f"{len(arguments['patch'].splitlines())}-line patch"
    except (TypeError, ValueError, KeyError, AttributeError):
        args = _short(str(arguments_json))
    if name in ("read_file", "read_lines") and not output.startswith("error: "):
        result = f"{len(output.splitlines())} lines"
    else:
        result = _short(output, 160)
    if name == "apply_diff" and not output.startswith("error: "):
        result = " | ".join(output.splitlines()[:2])  # what was patched and how the tests went
    return ToolCallRecord(name, args, result)


def _model_attributes(model: str, reply: ChatResult) -> dict:
    """What the model call span says about the call (OpenTelemetry GenAI names)."""
    return {
        "llm.request.type": "chat",  # tells Respan to read the model and token fields
        "gen_ai.request.model": model,
        "gen_ai.response.model": reply.model,
        "gen_ai.usage.prompt_tokens": reply.prompt_tokens,
        "gen_ai.usage.completion_tokens": reply.completion_tokens,
        "gen_ai.usage.input_tokens": reply.prompt_tokens,
        "gen_ai.usage.output_tokens": reply.completion_tokens,
    }


def _run_tool_call(call: dict, ctx: tools.ToolContext) -> tuple[str, str, str]:
    """Run one requested tool in its own span. Returns (name, arguments, result for the model)."""
    function = call.get("function") or {}
    name, arguments = function.get("name", ""), function.get("arguments", "")
    output = tracing.traced(
        tracing.tool, name or "unknown_tool", lambda: tools.run_tool(name, arguments, ctx),
        span_input=arguments, output=lambda result: result,
    )
    return name, arguments, output


def run_agent(
    client: OpenRouterClient,
    workspace: Workspace,
    model: str,
    request: str,
    console: Console,
    auto: bool = False,
    max_calls: int = 10,
    on_call: Optional[Callable[[ChatResult, int], None]] = None,
    test_timeout: float = sandbox.DEFAULT_TIMEOUT_S,
    test_runner: Optional[Callable] = None,
) -> AgentResult:
    """Call the model, run the tools it asks for, and repeat until it answers in plain text.

    Never makes more than `max_calls` model calls. `on_call` is run after each reply.
    When tracing is on, the run is one workflow span, each model call a task span, and each tool
    call a tool span under the model call that requested it.
    """
    ctx = tools.ToolContext(workspace, console, auto, test_timeout=test_timeout, test_runner=test_runner)
    messages = build_messages(request)
    run = AgentResult(LIMIT_REACHED, 0, max_calls, files_changed=ctx.files_changed)

    def model_call() -> Optional[ChatResult]:
        """One model call and the tools it asked for. Returns None if the call failed."""
        run.model_calls += 1
        try:
            with console.status(f"[magenta]{NAME}[/] is thinking with {model} ..."):
                reply = client.chat(model, messages, tools=tools.TOOLS)
        except LLMError as exc:
            run.stop_reason = f"model error: {exc}"
            tracing.set_attributes({"gen_ai.request.model": model})
            tracing.set_error(run.stop_reason)
            return None
        tracing.set_attributes(_model_attributes(model, reply))
        run.results.append(reply)
        if on_call:
            on_call(reply, run.model_calls)

        if not reply.tool_calls:
            run.stop_reason = FINISHED
            run.final_message = reply.content
            return reply

        messages.append(reply.message)
        for call in reply.tool_calls:
            name, arguments, output = _run_tool_call(call, ctx)
            record = _record(name, arguments, output)
            run.tool_calls.append(record)
            console.print(f"[cyan]tool:[/] {escape(f'{record.name}({record.args}) → {record.result}')}")
            messages.append({"role": "tool", "tool_call_id": call.get("id"), "content": output})
        return reply

    def loop() -> AgentResult:
        while run.model_calls < max_calls:
            reply = tracing.traced(
                tracing.task, "model_call", model_call, span_input=list(messages),
                output=lambda r: None if r is None else {"content": r.content, "tool_calls": r.tool_calls},
            )
            if reply is None or not reply.tool_calls:
                break
        run.tests = ctx.last_tests
        return run

    return tracing.traced(
        tracing.workflow, "agent_run", loop, span_input=request,
        output=lambda r: {"stopped": r.stop_reason, "model_calls": r.model_calls,
                          "files_changed": r.files_changed, "final_message": r.final_message,
                          "tests": None if r.tests is None else r.tests.summary},
    )
