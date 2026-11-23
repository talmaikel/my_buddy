"""Milestone 2 edit mode: the model returns a unified diff instead of whole files.

Reply format we ask for (and parse):

    ```diff
    --- a/recipe.py
    +++ b/recipe.py
    @@ -1,3 +1,4 @@
     ...
    ```

Safety rules before anything is written:
- every path in the patch must pass Workspace.resolve();
- every file the model was shown must still have the SHA-256 it had when the model read it;
- the whole patch must pass `git apply --check`.
Only then is it applied with `git apply`, which is all-or-nothing.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
from dataclasses import dataclass, field

from my_buddy.workspace import Workspace, WorkspaceError

SYSTEM_PROMPT = """You are my_buddy, a careful coding assistant working inside a project folder (the workspace).
Write clean, runnable Python 3 code that uses only the standard library unless told otherwise.

Answer ONLY with a unified diff (git style) inside ONE fenced block, exactly like this:

```diff
--- a/recipe.py
+++ b/recipe.py
@@ -10,7 +10,8 @@ def scale(recipe, factor):
 unchanged context line
 unchanged context line
 unchanged context line
-removed line
+added line
+added line
 unchanged context line
 unchanged context line
 unchanged context line
```

Rules:
- Use "--- a/<path>" and "+++ b/<path>" with paths relative to the workspace.
- To create a new file use "--- /dev/null" and "+++ b/<path>", with one hunk "@@ -0,0 +1,N @@".
- Every hunk starts with "@@ -start,count +start,count @@" and has 3 lines of unchanged context
  before and after the change (fewer only at the start or end of a file).
- Context and removed lines must match the current file EXACTLY, including indentation.
- The files below are shown with line numbers ("  12 | code"). The numbers and the " | " separator
  are NOT part of the file: never copy them into the diff.
- Put the changes for all files in the same diff block. Do not write anything outside the block
  except at most three short lines after it explaining what you did.
"""

# A ```diff (or ```patch) fenced block. The closing fence must be on its own line.
_DIFF_BLOCK = re.compile(r"^```(?:diff|patch)[ \t]*\n(?P<body>.*?)^```[ \t]*$", re.MULTILINE | re.DOTALL)

# Header lines that name a file the patch will read or write.
_PATH_HEADER = re.compile(r"^(?:--- |\+\+\+ |rename from |rename to |copy from |copy to )(?P<path>.*)$")

DEV_NULL = "/dev/null"


class ReplyFormatError(ValueError):
    """The model reply did not contain a diff block in the expected format."""


class PatchError(ValueError):
    """The patch is unsafe or does not apply. No files were changed."""


@dataclass
class Snapshot:
    """What the model was shown: the text of each file and the SHA-256 of its bytes on disk."""

    texts: dict[str, str] = field(default_factory=dict)
    hashes: dict[str, str] = field(default_factory=dict)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def take_snapshot(workspace: Workspace) -> Snapshot:
    """Read every workspace file once and record its SHA-256 (the version the model will see)."""
    snap = Snapshot()
    for rel in workspace.list_files():
        data = workspace.resolve(rel).read_bytes()
        snap.hashes[rel] = sha256_bytes(data)
        snap.texts[rel] = data.decode("utf-8", errors="replace")
    return snap


def number_lines(text: str) -> str:
    lines = text.splitlines()
    width = max(len(str(len(lines))), 4)
    return "\n".join(f"{i:>{width}} | {line}" for i, line in enumerate(lines, 1))


def build_messages(workspace: Workspace, request: str, snapshot: Snapshot | None = None) -> list[dict[str, str]]:
    """System prompt + every current file (with line numbers and SHA-256) + the developer's request.

    Pass the Snapshot you will later give to apply_patch(), so the hashes checked before applying
    are exactly those of the files the model was shown.
    """
    snap = snapshot if snapshot is not None else take_snapshot(workspace)
    parts = []
    if snap.texts:
        parts.append("Current files in the workspace:\n")
        for rel, text in snap.texts.items():
            parts.append(f"FILE: {rel}\nSHA-256: {snap.hashes[rel]}\n```\n{number_lines(text)}\n```\n")
    else:
        parts.append("The workspace is empty.\n")
    parts.append(f"Developer request:\n{request}")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(parts)},
    ]


def parse_reply(text: str) -> str:
    """Return the patch text from the ```diff block(s) of the model reply."""
    bodies = [m.group("body") for m in _DIFF_BLOCK.finditer(text or "")]
    patch = "".join(b if b.endswith("\n") else b + "\n" for b in bodies)
    if not patch.strip():
        raise ReplyFormatError("the reply has no ```diff fenced block with a unified diff in it")
    return patch


def explanation(text: str) -> str:
    """Whatever the model wrote outside the diff block (its short summary)."""
    return _DIFF_BLOCK.sub("", text or "").strip()


def _strip_prefix(raw: str) -> tuple[str, bool]:
    """Clean one header path. Returns (path, had_a_or_b_prefix)."""
    path = raw.split("\t", 1)[0].strip()  # drop an optional timestamp after a tab
    if path.startswith('"'):
        raise PatchError(f"quoted paths are not supported in patches: {path}")
    if path == DEV_NULL:
        return path, True
    if path.startswith(("a/", "b/")):
        return path[2:], True
    return path, False


def patch_paths(patch: str) -> tuple[list[str], int]:
    """Every workspace path the patch names, plus the -p level to give git apply.

    Hunk bodies are skipped, so a removed line that starts with "-- " is not mistaken for a header.
    """
    paths: list[str] = []
    prefixed: list[bool] = []
    lines = patch.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("@@"):
            # Skip the hunk body: context, added and removed lines (and "\ No newline" markers).
            i += 1
            while i < len(lines) and lines[i][:1] in (" ", "+", "-", "\\", ""):
                if lines[i].startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
                    break  # next file header
                i += 1
            continue
        match = _PATH_HEADER.match(line)
        if match:
            path, had_prefix = _strip_prefix(match.group("path"))
            if line.startswith(("--- ", "+++ ")):
                prefixed.append(had_prefix)
            elif line.startswith(("rename ", "copy ")):
                had_prefix = True  # git writes these without a/ b/
            if path != DEV_NULL and path not in paths:
                paths.append(path)
        i += 1
    if not paths:
        raise PatchError("the patch does not name any file (no '--- a/path' / '+++ b/path' headers)")
    if all(prefixed):
        strip = 1
    elif not any(prefixed):
        strip = 0
    else:
        raise PatchError("the patch mixes paths with and without the a/ b/ prefixes")
    return paths, strip


def check_unchanged(workspace: Workspace, snapshot: Snapshot, paths: list[str]) -> None:
    """Stop if any file the model was shown changed (or a patched file appeared) since it was read."""
    for rel, expected in snapshot.hashes.items():
        full = workspace.resolve(rel)
        if not full.is_file() or sha256_bytes(full.read_bytes()) != expected:
            raise PatchError(f"file changed since the model read it: {rel}")
    for rel in paths:
        if rel not in snapshot.hashes and workspace.resolve(rel).exists():
            raise PatchError(f"file changed since the model read it: {rel}")


def _git_apply(workspace: Workspace, patch: str, strip: int, check_only: bool) -> None:
    args = ["git", "apply", f"-p{strip}", "--recount", "--whitespace=nowarn"]
    if check_only:
        args.append("--check")
    # Stop git from finding a repository above the workspace, so git apply always treats the
    # workspace as a plain folder (same behaviour whether or not it sits inside a parent repo).
    env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(workspace.root.parent))
    try:
        proc = subprocess.run(
            args, input=patch, cwd=workspace.root, env=env, capture_output=True, text=True, timeout=30
        )
    except FileNotFoundError:
        raise PatchError("git is not installed, so the patch cannot be checked or applied") from None
    except subprocess.TimeoutExpired:
        raise PatchError("git apply took too long") from None
    if proc.returncode != 0:
        step = "git apply --check" if check_only else "git apply"
        detail = (proc.stderr or proc.stdout).strip() or f"exit code {proc.returncode}"
        raise PatchError(f"{step} failed: {detail}")


def validate_patch(workspace: Workspace, patch: str, snapshot: Snapshot) -> list[str]:
    """Run every safety check without writing anything. Returns the paths the patch touches."""
    paths, strip = patch_paths(patch)
    for rel in paths:
        try:
            workspace.resolve(rel)
        except WorkspaceError as exc:
            raise PatchError(str(exc)) from None
    check_unchanged(workspace, snapshot, paths)
    _git_apply(workspace, patch, strip, check_only=True)
    return paths


def apply_patch(workspace: Workspace, patch: str, snapshot: Snapshot) -> list[str]:
    """Check the whole patch again, then apply it. All or nothing: on error no file is changed."""
    paths = validate_patch(workspace, patch, snapshot)
    _, strip = patch_paths(patch)
    _git_apply(workspace, patch, strip, check_only=False)
    return paths
