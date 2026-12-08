"""Tracing tests: spans are collected in memory, nothing is sent to Respan."""

import json
import shutil

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from respan_tracing import RespanTelemetry

from my_buddy import agent, cli, tracing
from my_buddy.llm import LLMError
from my_buddy.workspace import Workspace
from tests.test_agent import FakeClient, call

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git is required to apply diffs")

OPENROUTER_KEY = "sk-or-v1-test-0123456789abcdef"
RESPAN_KEY = "respan-test-key-abcdef"


@pytest.fixture(scope="module")
def exporter():
    with pytest.MonkeyPatch.context() as patch:
        patch.delenv("RESPAN_API_KEY", raising=False)  # no key: the SDK adds no network exporter
        telemetry = RespanTelemetry(app_name="my_buddy", is_auto_instrument=False)
    memory = InMemorySpanExporter()
    telemetry.add_processor(memory, is_batching_enabled=False)
    return memory


@pytest.fixture
def spans(exporter, monkeypatch):
    monkeypatch.setattr(tracing, "_enabled", True)
    monkeypatch.setenv("OPENROUTER_API_KEY", OPENROUTER_KEY)
    monkeypatch.setenv("RESPAN_API_KEY", RESPAN_KEY)
    exporter.clear()
    return exporter


def run(client, tmp_path, request="look"):
    return agent.run_agent(client, Workspace(tmp_path), "fake/model", request, cli.console, auto=True)


def by_name(exporter, prefix):
    found = [s for s in exporter.get_finished_spans() if s.name.startswith(prefix)]
    return sorted(found, key=lambda s: s.start_time)


def test_tool_span_sits_under_its_model_call(spans, tmp_path):
    (tmp_path / "a.py").write_text("x = 1\n")
    result = run(FakeClient([call("c1", "read_file", path="a.py")], "Done."), tmp_path)
    assert result.stop_reason == "model finished"

    [flow] = by_name(spans, "agent_run")
    first, second = by_name(spans, "model_call")
    [read] = by_name(spans, "read_file")
    assert first.parent.span_id == second.parent.span_id == flow.context.span_id
    assert read.parent.span_id == first.context.span_id
    assert first.attributes["gen_ai.request.model"] == "fake/model"
    assert first.attributes["gen_ai.usage.input_tokens"] == 10
    assert first.attributes["gen_ai.usage.output_tokens"] == 20
    assert json.loads(read.attributes["traceloop.entity.input"]) == '{"path": "a.py"}'
    assert json.loads(read.attributes["traceloop.entity.output"]) == "x = 1\n"


def test_keys_are_not_recorded(spans, tmp_path):
    (tmp_path / "config.py").write_text(f"A = '{OPENROUTER_KEY}'\nB = '{RESPAN_KEY}'\n")
    client = FakeClient([call("c1", "read_file", path="config.py")], LLMError(f"HTTP 401: {OPENROUTER_KEY}"))
    run(client, tmp_path, request=f"my key is {RESPAN_KEY}")

    dump = " ".join(s.to_json() for s in spans.get_finished_spans())
    assert "[redacted]" in dump
    assert OPENROUTER_KEY not in dump and RESPAN_KEY not in dump
    # Only the trace is redacted: the model still gets the real file content.
    assert OPENROUTER_KEY in client.calls[-1][-1]["content"]


def test_no_key_means_no_tracing(monkeypatch):
    monkeypatch.setattr(tracing, "_enabled", False)
    monkeypatch.delenv("RESPAN_API_KEY", raising=False)
    assert tracing.init() is False
    tracing.flush()
