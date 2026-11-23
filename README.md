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
my_buddy models                                 # cheapest tool-capable models on OpenRouter
my_buddy models google/gemini-2.5-flash         # check one model's price and tool support
my_buddy --help
```

Inside a session: `/help`, `/files`, `/model [ID]`, `/exit`.

Every model call prints output tokens, input tokens, elapsed time (including retries) and cost
when OpenRouter reports it, and is appended to `.my_buddy/runs.jsonl`.

## Running the harness tests

```bash
pytest
```
