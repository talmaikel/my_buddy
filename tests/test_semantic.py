"""Tests for semantic code search, with a small fake embedding function (no model download)."""

import json

import pytest

from my_buddy import agent, cli, semantic, tools
from my_buddy.workspace import Workspace
from tests.test_agent import FakeClient, call
from tests.test_tracing import by_name, exporter, spans  # noqa: F401  (pytest fixtures)

WORDS = ["egg", "metric", "sort"]

KITCHEN = """import os

LIMIT = 3


def boil_egg(minutes):
    return "egg " * minutes


class Converter:
    unit = "ml"

    @staticmethod
    def to_metric(cups):
        return cups * 240  # metric metric
"""


class FakeEmbedder:
    """A vector of word counts. Remembers every text it was asked to embed."""

    def __init__(self):
        self.texts = []

    def __call__(self, texts):
        self.texts += texts
        return [[text.lower().count(word) for word in WORDS] + [0.1] for text in texts]


@pytest.fixture
def embed(monkeypatch, tmp_path):
    fake = FakeEmbedder()
    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(semantic, "data_dir", lambda: data)  # never touch the real cache
    monkeypatch.setattr(semantic, "embed_texts", fake)
    return fake


@pytest.fixture
def ws(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    (root / "kitchen.py").write_text(KITCHEN)
    (root / "order.py").write_text("def sort_names(names):\n    return sorted(names)  # sort\n")
    (root / "venv").mkdir()
    (root / "venv" / "dep.py").write_text("def egg_egg_egg():\n    pass\n")
    (root / "notes.txt").write_text("egg\n")
    return Workspace(root)


def blocks(index, path):
    return sorted((b["start_line"], b["end_line"], b["name"]) for b in index[path]["blocks"])


def test_indexing_finds_functions_and_methods_with_line_ranges(ws, embed):
    index = semantic.update_index(ws)
    assert sorted(index) == ["kitchen.py", "order.py"]  # skipped folders and other files are left out
    assert blocks(index, "kitchen.py") == [
        (1, 3, "<module>"),  # import and constant
        (6, 7, "boil_egg"),
        (10, 11, "<module>"),  # class header
        (13, 15, "Converter.to_metric"),  # starts at the decorator
    ]
    assert blocks(index, "order.py") == [(1, 2, "sort_names")]


def test_each_block_keeps_its_source(ws, embed):
    found = {b["start_line"]: b["source"] for b in semantic.update_index(ws)["kitchen.py"]["blocks"]}
    assert found[6] == 'def boil_egg(minutes):\n    return "egg " * minutes'
    assert found[1] == "import os\n\nLIMIT = 3"
    assert found[10] == 'class Converter:\n    unit = "ml"'


def test_code_around_functions_is_split_into_separate_blocks():
    text = "import sys\n\n\ndef main():\n    pass\n\n\nif __name__ == '__main__':\n    main()\n"
    found = [(b.name, b.start_line, b.end_line) for b in semantic.split_blocks("app.py", text)]
    assert found == [("main", 4, 5), ("<module>", 1, 1), ("<module>", 8, 9)]


def test_a_file_that_does_not_parse_is_one_block():
    [block] = semantic.split_blocks("bad.py", "def broken(:\n    pass\n")
    assert (block.name, block.start_line, block.end_line) == ("<module>", 1, 2)


def test_search_returns_the_three_best_distinct_blocks(ws, embed):
    found = semantic.semantic_search(ws, "metric")
    assert found[0][0].name == "Converter.to_metric"
    assert len({(block.path, block.start_line, block.end_line) for block, _ in found}) == 3
    scores = [score for _, score in found]
    assert scores == sorted(scores, reverse=True)


def test_cache_is_reused_when_nothing_changed(ws, embed):
    first = semantic.update_index(ws)
    saved = semantic.cache_path(ws).stat().st_mtime_ns
    embed.texts.clear()
    assert semantic.update_index(ws) == first
    assert embed.texts == []
    assert semantic.cache_path(ws).stat().st_mtime_ns == saved


def test_a_cache_from_an_older_version_is_rebuilt(ws, embed, monkeypatch):
    semantic.update_index(ws)
    embed.texts.clear()
    monkeypatch.setattr(semantic, "INDEX_VERSION", semantic.INDEX_VERSION + 1)
    semantic.update_index(ws)
    assert embed.texts


def test_an_edit_is_picked_up_and_only_that_file_is_embedded(ws, embed):
    semantic.update_index(ws)
    embed.texts.clear()
    (ws.root / "order.py").write_text("\n\ndef sort_prices(prices):\n    return sorted(prices)\n")
    index = semantic.update_index(ws)
    assert blocks(index, "order.py") == [(3, 4, "sort_prices")]
    assert len(embed.texts) == 1 and embed.texts[0].startswith("order.py sort_prices")


def test_an_added_file_is_picked_up(ws, embed):
    semantic.update_index(ws)
    (ws.root / "new.py").write_text("def fry_egg():\n    pass\n")
    assert "new.py" in semantic.update_index(ws)


def test_a_deleted_file_disappears_from_the_results_and_the_cache(ws, embed):
    semantic.update_index(ws)
    (ws.root / "order.py").unlink()
    assert "order.py" not in [block.path for block, _ in semantic.semantic_search(ws, "sort")]
    assert "order.py" not in json.loads(semantic.cache_path(ws).read_text())["files"]


def test_tool_result_format_and_trace_span(ws, embed, spans):  # noqa: F811
    client = FakeClient([call("c1", "semantic_search", query="metric")], "Done.")
    agent.run_agent(client, ws, "fake/model", "where is the conversion?", cli.console)
    result = [m for m in client.calls[-1] if m["role"] == "tool"][0]["content"]
    assert result.splitlines()[0].startswith("kitchen.py:13-15 Converter.to_metric (0.")
    assert len(result.splitlines()) == 3
    [span] = by_name(spans, "semantic_search")
    assert json.loads(span.attributes["traceloop.entity.input"]) == '{"query": "metric"}'
    assert json.loads(span.attributes["traceloop.entity.output"]) == result


def test_empty_workspace(tmp_path, embed):
    ctx = tools.ToolContext(Workspace(tmp_path), cli.console)
    assert tools.run_tool("semantic_search", '{"query": "egg"}', ctx) == "no Python code to search"
