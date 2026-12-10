"""Tests for `my_buddy bench` with a fake client and a fake sandbox (no network, no Docker)."""

import json
import shutil
import subprocess

import pytest
from typer.testing import CliRunner

from my_buddy import bench, cli, sandbox
from my_buddy.llm import LLMError
from tests.test_agent import ORIGINAL, PATCH, FakeClient, call

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is required")


class FakeModels:
    """A separate fake conversation for each model ID."""

    def __init__(self, **replies):
        self.models = {name: FakeClient(*r) for name, r in replies.items()}

    def chat(self, model, messages, tools=None, temperature=0.0):
        return self.models[model].chat(model, messages, tools)


def editing_model():
    return [[call("c1", "read_file", path="recipe.py")], [call("c2", "apply_diff", patch=PATCH)], "Done."]


class FakeSandbox:
    """Records what each sandbox run could see."""

    def __init__(self):
        self.visible, self.acceptance = [], []

    def __call__(self, root, timeout, log=None, tests=(), env=None):
        files = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
        if not tests:
            self.visible.append(files)
            return sandbox.SuiteResult(sandbox.PASSED, 0, passed=3)
        program = (root / "program" / "recipe.py").read_text()
        self.acceptance.append({"files": files, "tests": tests, "env": env, "program": program})
        if "round(" in program:
            return sandbox.SuiteResult(sandbox.PASSED, 0, passed=2)
        return sandbox.SuiteResult(sandbox.FAILED, 1, passed=1, failed=1,
                                   failures=[("test_metric", "program exited with status 1")])


@pytest.fixture
def repo(tmp_path):
    """A git repository whose workspace/ has one commit, then an uncommitted change."""
    root = tmp_path / "repo"
    (root / "workspace").mkdir(parents=True)
    (root / "workspace" / "recipe.py").write_text(ORIGINAL)

    def git(*args):
        subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                       check=True, capture_output=True)

    git("init", "-q")
    git("add", ".")
    git("commit", "-qm", "start")
    (root / "workspace" / "recipe.py").write_text("# changed after the commit\n")
    return root


@pytest.fixture
def setup(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(bench, "data_dir", lambda: data)
    fake = FakeSandbox()
    monkeypatch.setattr(sandbox, "run_tests", fake)
    return data, fake


def run(repo, client, models, choose=lambda model, reason: None):
    return bench.run_bench(client, cli.Workspace(repo / "workspace"), "HEAD", models, "round it", 5, 60,
                           cli.console, choose)


def test_both_models_start_from_the_revision_and_are_checked(repo, setup):
    data, fake = setup
    client = FakeModels(**{"a/good": editing_model(), "b/lazy": ["Nothing to do."]})
    good, lazy = run(repo, client, ["a/good", "b/lazy"])

    assert (good["model_calls"], lazy["model_calls"]) == (3, 1)
    assert good["visible_tests"] == "passed 3/3"
    assert good["acceptance"] == "passed 2/2"
    assert lazy["acceptance"] == "failed 1/2"
    assert lazy["acceptance_failures"] == ["test_metric: program exited with status 1"]
    assert (good["input_tokens"], good["output_tokens"], good["cost_usd"]) == (30, 60, None)
    # The second model did not get the first one's edit, and neither got the later change.
    assert (data / "bench" / "b_lazy" / "recipe.py").read_text() == ORIGINAL
    assert "round(" in (data / "bench" / "a_good" / "recipe.py").read_text()
    assert (repo / "workspace" / "recipe.py").read_text() == "# changed after the commit\n"


def test_acceptance_tests_arrive_only_after_both_runs(repo, setup):
    _, fake = setup
    run(repo, FakeModels(a=editing_model(), b=editing_model()), ["a", "b"])
    assert all("acceptance" not in name for files in fake.visible for name in files)
    assert len(fake.acceptance) == 2
    for seen in fake.acceptance:
        assert "acceptance/test_acceptance.py" in seen["files"]
        assert seen["tests"] == ["acceptance/test_acceptance.py"]
        assert seen["env"] == {"MY_BUDDY_PROGRAM_DIR": "/work/program"}


def test_unavailable_model_can_be_replaced(repo, setup, capsys):
    client = FakeModels(gone=[LLMError("HTTP 404: No endpoints found that support tool use.")],
                        other=editing_model())
    asked = []
    [row] = run(repo, client, ["gone"], choose=lambda model, reason: asked.append((model, reason)) or "other")
    assert row["model"] == "other" and row["acceptance"] == "passed 2/2"
    assert asked[0][0] == "gone" and "support tool use" in asked[0][1]
    assert "gone cannot be used" in capsys.readouterr().out


def test_skipped_model_still_gets_a_row(repo, setup):
    _, fake = setup
    [row] = run(repo, FakeModels(gone=[LLMError("HTTP 404: no such model")]), ["gone"])
    assert (row["model"], row["acceptance"], row["visible_tests"]) == ("gone", "not run", "not run")
    assert "no such model" in row["stopped"] and fake.acceptance == []


def test_unknown_revision_stops_before_any_model_call(repo, setup):
    client = FakeModels(a=editing_model())
    with pytest.raises(bench.BenchError):
        bench.run_bench(client, cli.Workspace(repo / "workspace"), "no-such-rev", ["a"], "x", 5, 60,
                        cli.console, lambda *args: None)
    assert client.models["a"].calls == []


def test_command_prints_the_table_and_saves_it(repo, setup, tmp_path, monkeypatch):
    data, _ = setup
    request = tmp_path / "request.txt"
    request.write_text("round the result\n")
    monkeypatch.setattr(cli, "OpenRouterClient", lambda settings: FakeModels(a=editing_model(), b=["ok"]))
    monkeypatch.setattr(cli, "log_run", lambda record: None)
    monkeypatch.setattr(cli.tracing, "init", lambda: False)
    monkeypatch.setattr(cli.console, "_width", 140)
    result = CliRunner().invoke(cli.app, ["bench", "--revision", "HEAD", "--models", "a,b", "--max-calls", "4",
                                          "--request-file", str(request), "-w", str(repo / "workspace")])
    assert result.exit_code == 0, result.output
    assert "unavailable" in result.output  # no cost reported by the fake model
    rows = [json.loads(line) for line in (data / "bench.jsonl").read_text().splitlines()]
    assert [(r["model"], r["max_calls"], r["acceptance"]) for r in rows] == [
        ("a", 4, "passed 2/2"), ("b", 4, "failed 1/2"),
    ]
