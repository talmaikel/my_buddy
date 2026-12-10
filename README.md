# my_buddy

`my_buddy` is a terminal coding assistant (a *coding harness*), similar in spirit to Claude Code,
OpenCode or Codex CLI. You open it on a project folder, pick a model, and type what you want to
build or change. The model does the thinking; `my_buddy` is the code that talks to the model,
carries out its requests safely inside the workspace, and reports results.

## Layout

```
my_buddy/      the harness (Python package; compare.py holds the `compare` helpers)
tests/         unit tests for the harness itself
workspace/     the demo project the model builds (a recipe calculator); the only folder the model can touch
samples/       inputs for running the demo program (kept outside the workspace)
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env        # then put your OpenRouter key in .env
```

Python 3.11 or newer is required.

## Usage

```bash
my_buddy chat --workspace workspace            # interactive session, asks for a model
my_buddy chat -w workspace -m openai/gpt-4o-mini
my_buddy ask "add a --servings option" -w workspace -m openai/gpt-4o-mini
my_buddy ask "round the results" -w workspace --mode diff
my_buddy ask "round the results" -w workspace --max-calls 5 --auto   # agent mode, no prompts
my_buddy chat -w workspace --mode whole
my_buddy compare "round the results" -w workspace -m openai/gpt-4o-mini \
    --check "python -m pytest -q" --timeout 30  # whole-file vs diff on the same change
my_buddy models                                 # cheapest tool-capable models on OpenRouter
my_buddy models openai/gpt-4o-mini              # check one model's price and tool support
my_buddy undo -w workspace                      # revert the last edit my_buddy applied
my_buddy --help
```

Inside a session: `/help`, `/files`, `/model [ID]`, `/mode [agent|whole|diff]`, `/auto on|off`,
`/exit`.

### Undoing edits

`my_buddy undo -w WORKSPACE` reverts the last edit the harness applied, in any edit mode: it
restores the files the edit changed, deletes the files it created and prints both. Run it again to
revert the edit before that. In agent mode each applied patch counts as one edit.

If a file was changed after the edit, nothing is undone and the command exits with an error;
`--force` undoes anyway and overwrites those changes. The saved copies are kept per workspace in
`.my_buddy/undo/`.

### Edit modes

`--mode` picks how the model sends its changes (default: `agent` when the workspace already has
files, `whole` when it is empty). The current mode is shown in the banner.

- `agent`: the model is not given any file names. It finds files itself and works through native
  tool calls until it answers in plain text or reaches `--max-calls` (default 10). The tools:
  `list_files(path?)` lists files, `search_text(query)` finds plain text and returns
  `path:line_number: line` hits (it runs `grep -F`, without a shell), `read_file(path)` and
  `read_lines(path, start_line, end_line)` read a file or part of it, `apply_diff(patch)` edits
  and `run_tests()` runs the tests. All of them stay inside the workspace. `list_files` and
  `search_text` skip `.env` files, `.git`, dependencies (`.venv`, `venv`, `site-packages`,
  `node_modules`) and generated files (`__pycache__`, `.pytest_cache`, `*.pyc`, `.my_buddy`);
  no tool can open a `.env` file (`.env`, `.env.local`, `prod.env`, ...). A search shows at most
  200 hits. A patch goes through the same checks and repair as `diff` mode, and
  the model must have read every existing file it changes (`read_lines` counts). Each patch is shown and confirmed unless
  `--auto` (or `--yes`, or `/auto on`) is set. Tool errors go back to the model. It needs a model
  that supports tools (`my_buddy models`).
- `whole`: the model returns the complete content of every file it creates or changes.
- `diff`: the model returns one unified diff (git style, 3 lines of context). It is shown with
  colors before you confirm. Before anything is written, `my_buddy` checks that every path stays
  inside the workspace, that no file changed since the model read it (SHA-256), and that the whole
  patch passes `git apply --check`. If only that git check fails, `my_buddy` tries one repair:
  it strips copied line-number prefixes (`  53 | code`), finds each hunk in the file (ignoring
  trailing whitespace, closest match to the stated line, ambiguous matches rejected), restores the
  exact file text of context/removed lines and recomputes the `@@` numbers. The repaired patch goes
  through every check again; if the repair fails, the original git error is shown. Then it applies
  the patch with `git apply`: either every file is changed or none is.
  If the reply cannot be parsed or the patch fails any check, the model gets one follow-up in the
  same conversation with the exact error and the current content of the files it tried to change,
  and is asked for a corrected diff (`--max-fix-attempts N`, default 1, on `chat` and `ask`). If
  every attempt fails, the edit is reported as failed and nothing is changed.
  Diff mode needs `git` installed; the workspace does not have to be a repo.

Every request prints output tokens, input tokens, elapsed time (including retries) and cost
when OpenRouter reports it; in agent and diff mode these are totals over all model calls, with the number
of calls. Every model call is appended to `.my_buddy/runs.jsonl` (in diff mode with its call
number, outcome and error).

### Comparing whole-file and diff editing

`my_buddy compare "REQUEST" -w WORKSPACE -m MODEL --check "COMMAND" [--timeout 30]
[--max-fix-attempts 1]` measures both edit modes on the same change:

1. The workspace is copied into two fresh temporary folders (`.my_buddy`, `.venv`, `venv`,
   `node_modules` and caches are not copied). The real workspace is never modified.
2. The same request and model run once in `whole` mode and once in `diff` mode, using the normal
   request code; results are applied automatically, without prompts.
3. If a mode's edit was applied, `COMMAND` runs inside that copy (split with `shlex`, no shell,
   stopped after `--timeout` seconds) and passes on exit code 0. If the edit was not applied (for
   diff mode: a parse error, hash mismatch or `git apply --check` failure even after the fix
   attempts), the edit counts as FAILED and the check is shown as `not run`.
4. A table shows one row per mode: edit applied (yes, or no with the reason), check result
   (pass/fail/not run), output tokens, input tokens, elapsed seconds including retries, attempts
   (model calls: 1, plus diff-mode fix attempts) and cost. Missing values show as `unavailable`.
5. The rows are appended to `.my_buddy/compare.jsonl` with a timestamp, the model, the request,
   the full failure reason and the check's exit detail.

### Testing edits (agent mode)

After every applied patch, `my_buddy` runs `python -m pytest -q` on the workspace and prints the
command, how many tests passed and failed, and each failing test with its error. The output and
exit status go back to the model, which can fix the program; the tests then run again. An edit is
reported as verified only if the last run passed.

- The model cannot change files under `tests/`, `conftest.py` or pytest settings files, in the
  first edit or in a repair. Use `--mode diff` to have a model write tests.
- If no tests ran, the command could not run or it timed out, `my_buddy` prints
  `edit unverified: <reason>`. The timeout is `--test-timeout` (seconds, default 60).
- Tests run in Docker (`sandbox/Dockerfile`, image `my_buddy-sandbox`, built automatically the
  first time, which needs network). Each run is `docker run --rm --network none` on a temporary
  copy of the workspace, without `.env*` files or any of your environment variables. Only the
  standard library and pytest are installed there. pytest also gets `--junitxml`, which is how
  results are counted.
- `ask` exits with status 1 if the tests failed.

## Tracing with Respan (optional)

Set `RESPAN_API_KEY` in `.env` to see agent runs in [Respan](https://respan.ai). Model calls still go
straight to OpenRouter; Respan only receives the trace:

```
agent_run (workflow)          request, stop reason, files changed
└─ model_call (task)          model ID, token counts, messages sent, reply
   └─ read_file (tool)        arguments, result sent back to the model
```

The trace holds your request and the content of files the model read. The values of
`OPENROUTER_API_KEY` and `RESPAN_API_KEY`, and strings that look like `sk-...` keys, are replaced
with `[redacted]`. Only agent mode is traced. Without the key, tracing is off.

## Running the harness tests

```bash
pytest
```
