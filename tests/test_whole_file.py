import pytest

from my_buddy import whole_file
from my_buddy.workspace import Workspace

REPLY = """FILE: recipe.py
```python
def main():
    print("hi")
```

FILE: `units.py`
```
TSP_ML = 5
```
Created the scaler and a units module.
"""


def test_parse_reply_extracts_every_file():
    edits = whole_file.parse_reply(REPLY)
    assert [e.path for e in edits] == ["recipe.py", "units.py"]
    assert edits[0].content == 'def main():\n    print("hi")\n'
    assert edits[1].content == "TSP_ML = 5\n"


def test_explanation_is_text_outside_blocks():
    assert whole_file.explanation(REPLY) == "Created the scaler and a units module."


def test_reply_without_file_block_is_an_error():
    with pytest.raises(whole_file.ReplyFormatError):
        whole_file.parse_reply("Sure! Here is some code:\n```python\nprint(1)\n```")


def test_build_messages_includes_current_files(tmp_path):
    (tmp_path / "recipe.py").write_text("print('old')\n")
    messages = whole_file.build_messages(Workspace(tmp_path), "add a --servings flag")
    assert messages[0]["role"] == "system"
    user = messages[1]["content"]
    assert "FILE: recipe.py" in user and "print('old')" in user
    assert user.endswith("add a --servings flag")


def test_build_messages_on_empty_workspace(tmp_path):
    messages = whole_file.build_messages(Workspace(tmp_path), "create recipe.py")
    assert "The workspace is empty." in messages[1]["content"]
