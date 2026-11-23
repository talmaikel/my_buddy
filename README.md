# my_buddy

`my_buddy` is a terminal coding assistant (a *coding harness*), similar in spirit to Claude Code,
OpenCode or Codex CLI. You open it on a project folder, pick a model, and type what you want to
build or change. The model does the thinking; `my_buddy` is the code that talks to the model,
carries out its requests safely inside the workspace, and reports results.

## Layout

```
my_buddy/      the harness (Python package)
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

## Usage

```bash
my_buddy chat --workspace workspace            # interactive session, asks for a model
my_buddy chat -w workspace -m openai/gpt-4o-mini
my_buddy ask "add a --servings option" -w workspace -m openai/gpt-4o-mini
my_buddy ask "round the results" -w workspace --mode diff
my_buddy chat -w workspace --mode whole
my_buddy models                                 # cheapest tool-capable models on OpenRouter
my_buddy models google/gemini-2.5-flash         # check one model's price and tool support
my_buddy --help
```

Inside a session: `/help`, `/files`, `/model [ID]`, `/mode [whole|diff]`, `/exit`.

### Edit modes

`--mode` picks how the model sends its changes (default: `diff` when the workspace already has
files, `whole` when it is empty). The current mode is shown in the banner.

- `whole`: the model returns the complete content of every file it creates or changes.
- `diff`: the model returns one unified diff (git style, 3 lines of context). It is shown with
  colors before you confirm. Before anything is written, `my_buddy` checks that every path stays
  inside the workspace, that no file changed since the model read it (SHA-256), and that the whole
  patch passes `git apply --check`. Then it applies the patch with `git apply`: either every file
  is changed or none is. Diff mode needs `git` installed; the workspace does not have to be a repo.

Every model call prints output tokens, input tokens, elapsed time (including retries) and cost
when OpenRouter reports it, and is appended to `.my_buddy/runs.jsonl`.

## Running the harness tests

```bash
pytest
```
