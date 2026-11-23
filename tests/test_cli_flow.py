"""End-to-end test of one request using a fake model (no network, no API key)."""

from my_buddy import cli
from my_buddy.llm import ChatResult
from my_buddy.workspace import Workspace


class FakeClient:
    def __init__(self, reply: str):
        self.reply = reply
        self.calls = []

    def chat(self, model, messages, tools=None, temperature=0.0):
        self.calls.append(messages)
        return ChatResult(message={"role": "assistant", "content": self.reply}, model=model,
                          prompt_tokens=10, completion_tokens=20, cost_usd=None, elapsed_s=0.1)


def test_request_writes_whole_file(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "log_run", lambda record: None)
    client = FakeClient("FILE: recipe.py\n```python\nprint('shakshuka')\n```\n")
    cli.handle_request(client, Workspace(tmp_path), "fake/model", "create recipe.py", auto_yes=True)
    assert (tmp_path / "recipe.py").read_text() == "print('shakshuka')\n"


def test_reply_outside_workspace_changes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "log_run", lambda record: None)
    ws_dir = tmp_path / "ws"
    ws_dir.mkdir()
    client = FakeClient("FILE: ../evil.py\n```python\nprint('x')\n```\n")
    cli.handle_request(client, Workspace(ws_dir), "fake/model", "anything", auto_yes=True)
    assert not (tmp_path / "evil.py").exists()
    assert list(ws_dir.iterdir()) == []
