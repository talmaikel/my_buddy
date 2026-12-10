"""Tests for `search` and `search-eval`, with the fake embedding function (no model download)."""

import json
import shutil

import pytest
from typer.testing import CliRunner

from my_buddy import cli, lookup_eval, semantic
from my_buddy.workspace import Workspace
from tests.test_semantic import embed, ws  # noqa: F401  (pytest fixtures)

pytestmark = pytest.mark.skipif(shutil.which("grep") is None, reason="grep is required")


def question(path, function, terms, wording):
    return {"question": f"Where is {function}?", "answer": {"path": path, "function": function},
            "grep_terms": terms, "wording": wording}


def names(blocks):
    return [(b.path, b.name) for b in blocks]


def test_grep_hits_are_mapped_to_the_containing_function(ws):  # noqa: F811
    assert names(lookup_eval.grep_blocks(ws, ["cups * 240"])) == [("kitchen.py", "Converter.to_metric")]
    assert names(lookup_eval.grep_blocks(ws, ["LIMIT"])) == [("kitchen.py", "<module>")]


def test_grep_returns_the_first_three_distinct_blocks_and_skips_dependencies(ws):  # noqa: F811
    # "egg" is on two lines of boil_egg, in notes.txt and (skipped) in venv/.
    assert names(lookup_eval.grep_blocks(ws, ["egg"])) == [("kitchen.py", "boil_egg"), ("notes.txt", "<file>")]
    assert len(lookup_eval.grep_blocks(ws, ["e"])) == 3


def test_a_method_counts_as_the_marked_function():
    block = semantic.Block("kitchen.py", "Converter.to_metric", 13, 15, "")
    asked = lookup_eval.Question("?", "kitchen.py", "to_metric", [], "")
    assert lookup_eval.is_answer(block, asked)
    asked.answer_path = "other.py"
    assert not lookup_eval.is_answer(block, asked)


def test_search_command(ws, embed):  # noqa: F811
    result = CliRunner().invoke(cli.app, ["search", "metric", "-w", str(ws.root)])
    assert result.exit_code == 0, result.output
    lines = result.output.strip().splitlines()
    assert len(lines) == 3
    assert lines[0].startswith("kitchen.py:13-15 Converter.to_metric (0.")


def test_search_eval_prints_both_methods_and_totals(ws, embed, tmp_path, monkeypatch):  # noqa: F811
    questions = tmp_path / "questions.json"
    questions.write_text(json.dumps([
        question("kitchen.py", "boil_egg", ["def boil_egg"], "egg"),
        question("order.py", "sort_names", ["no such text"], "sort"),
    ]))
    monkeypatch.setattr(lookup_eval, "QUESTIONS_FILE", questions)
    result = CliRunner().invoke(cli.app, ["search-eval", "-w", str(ws.root)])
    assert result.exit_code == 0, result.output
    for text in ("Where is boil_egg?", "kitchen.py boil_egg", "'def boil_egg'", "'egg'", "no matches", "<- answer"):
        assert text in result.output
    summary = result.output.split("summary")[1]
    assert "grep      hits: 1/2" in summary and "semantic  hits: 2/2" in summary
    assert summary.count("lookup time:") == 2


def test_the_questions_file_has_the_four_questions():
    questions = lookup_eval.load_questions(lookup_eval.QUESTIONS_FILE)
    assert [q.answer_function for q in questions] == [
        "load_recipe", "scale_ingredients", "scale_ingredients",
        "test_quantities_are_rounded_to_two_decimals",
    ]
