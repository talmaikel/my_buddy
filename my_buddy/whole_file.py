"""Milestone 1 edit mode: the model returns the entire content of every file it writes.

Reply format we ask for (and parse):

    FILE: recipe.py
    ```python
    ...full file content...
    ```
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from my_buddy.workspace import Workspace

SYSTEM_PROMPT = """You are my_buddy, a careful coding assistant working inside a project folder (the workspace).
Write clean, runnable Python 3 code that uses only the standard library unless told otherwise.

Answer with the COMPLETE content of every file you create or change, using exactly this format:

FILE: <path relative to the workspace>
```python
<entire file content>
```

Rules:
- Always return whole files. Never use placeholders such as "... rest unchanged ...".
- Only return files that need to be created or changed.
- After the files, you may add at most three short lines explaining what you did.
"""

# "FILE: path" line, then a fenced block. The fence may carry any language tag.
_FILE_BLOCK = re.compile(
    r"^FILE:\s*`?(?P<path>[^\s`]+)`?\s*\n```[\w+-]*\n(?P<body>.*?)\n```",
    re.MULTILINE | re.DOTALL,
)


@dataclass
class FileEdit:
    path: str
    content: str


class ReplyFormatError(ValueError):
    """The model reply did not contain any file in the expected format."""


def build_messages(workspace: Workspace, request: str) -> list[dict[str, str]]:
    """System prompt + current workspace files + the developer's request."""
    parts = []
    files = workspace.list_files()
    if files:
        parts.append("Current files in the workspace:\n")
        for rel in files:
            parts.append(f"FILE: {rel}\n```\n{workspace.read_text(rel)}\n```\n")
    else:
        parts.append("The workspace is empty.\n")
    parts.append(f"Developer request:\n{request}")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(parts)},
    ]


def parse_reply(text: str) -> list[FileEdit]:
    """Extract every `FILE:` block from the model reply."""
    edits = [
        FileEdit(path=m.group("path"), content=m.group("body").rstrip("\n") + "\n")
        for m in _FILE_BLOCK.finditer(text)
    ]
    if not edits:
        raise ReplyFormatError("the reply has no 'FILE: <path>' block followed by a code block")
    return edits


def explanation(text: str) -> str:
    """Whatever the model wrote outside the file blocks (its short summary)."""
    return _FILE_BLOCK.sub("", text).strip()
