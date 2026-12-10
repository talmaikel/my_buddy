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

Answer ONLY with a unified diff (git style) inside ONE fenced block.

FORMAT EXAMPLE ONLY. greet.py is a made-up file, not part of the workspace: never copy this
example's lines into your answer. It changes the print line of this file:
    import sys

    def greet(name):
        print("Hello " + name)


    if __name__ == "__main__":
        greet(sys.argv[1])

```diff
--- a/greet.py
+++ b/greet.py
@@ -1,7 +1,7 @@
 import sys
<BLANK>
 def greet(name):
-    print("Hello " + name)
+    print(f"Hello, {name}!")
<BLANK>
<BLANK>
 if __name__ == "__main__":
```

Rules:
- Use "--- a/<path>" and "+++ b/<path>" with paths relative to the workspace.
- To create a new file use "--- /dev/null" and "+++ b/<path>", with one hunk "@@ -0,0 +1,N @@".
- Every hunk starts with "@@ -start,count +start,count @@" and has 3 lines of unchanged context
  before and after the change (fewer only at the start or end of a file).
- Copy every context and removed line EXACTLY from the file below, character for character:
  the same indentation, and keep the spaces on blank lines that contain spaces.
  An unchanged empty line is written as a single space, as in the example.
- Put the changes for all files in the same diff block. Do not write anything outside the block
  except at most three short lines after it explaining what you did.
"""
# Written as a marker so editors that strip trailing spaces cannot break the example's blank lines.
SYSTEM_PROMPT = SYSTEM_PROMPT.replace("<BLANK>", " ")

# A ```diff (or ```patch) fenced block. The closing fence must be on its own line.
_DIFF_BLOCK = re.compile(r"^```(?:diff|patch)[ \t]*\n(?P<body>.*?)^```[ \t]*$", re.MULTILINE | re.DOTALL)

# Header lines that name a file the patch will read or write.
_PATH_HEADER = re.compile(r"^(?:--- |\+\+\+ |rename from |rename to |copy from |copy to )(?P<path>.*)$")

DEV_NULL = "/dev/null"


class ReplyFormatError(ValueError):
    """The model reply did not contain a diff block in the expected format."""


class PatchError(ValueError):
    """The patch is unsafe or does not apply. No files were changed."""


class GitApplyError(PatchError):
    """`git apply` (or `git apply --check`) rejected the patch."""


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


def build_messages(workspace: Workspace, request: str, snapshot: Snapshot | None = None) -> list[dict[str, str]]:
    """System prompt + every current file (raw content and SHA-256) + the developer's request.

    Pass the Snapshot you will later give to apply_patch(), so the hashes checked before applying
    are exactly those of the files the model was shown.
    """
    snap = snapshot if snapshot is not None else take_snapshot(workspace)
    parts = []
    if snap.texts:
        parts.append("Current files in the workspace:\n")
        for rel, text in snap.texts.items():
            body = text if not text or text.endswith("\n") else text + "\n"
            parts.append(f"FILE: {rel}\nSHA-256: {snap.hashes[rel]}\n```\n{body}```\n")
    else:
        parts.append("The workspace is empty.\n")
    parts.append(f"Developer request:\n{request}")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n".join(parts)},
    ]


def build_fix_message(error: str, patch: str | None, snapshot: Snapshot) -> dict[str, str]:
    """Follow-up user message: the exact error, the current text of the files the patch touched
    (every file if the patch named none we could read), and a request for a corrected diff.

    `snapshot` must be freshly taken: its hashes become the ones the corrected patch is checked against.
    """
    targets: list[str] = []
    if patch:
        try:
            targets, _ = patch_paths(patch)
        except PatchError:
            targets = []
    if not targets:
        targets = list(snapshot.texts)
    parts = [
        "Your diff could not be applied, so no files were changed. The exact error was:",
        f"```\n{error}\n```",
        "Here is the current content of the files you tried to change:\n",
    ]
    for rel in targets:
        if rel in snapshot.texts:
            text = snapshot.texts[rel]
            body = text if not text or text.endswith("\n") else text + "\n"
            parts.append(f"FILE: {rel}\nSHA-256: {snapshot.hashes[rel]}\n```\n{body}```\n")
        else:
            parts.append(f"FILE: {rel}\n(this file does not exist yet)\n")
    parts.append(
        "Send a corrected unified diff of the whole change in ONE ```diff block, following the same "
        "rules. Copy context and removed lines exactly from the file content above."
    )
    return {"role": "user", "content": "\n".join(parts)}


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
        raise GitApplyError(f"{step} failed: {detail}")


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


_HUNK_HEADER = re.compile(
    r"^@@ -(?P<old_start>\d+)(?:,\d+)? \+\d+(?:,\d+)? @@(?P<section>.*)$"
)

# A line-number prefix the model copied from an old prompt format ("  53 | code"), after the sign.
_LINE_NUMBER_PREFIX = re.compile(r"^(?P<sign>[ +-])\s*\d+ \| ?")


def _is_file_header(lines: list[str], i: int) -> bool:
    return lines[i].startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ ")


def _hunk_end(lines: list[str], i: int) -> int:
    """Index just past the hunk body that starts at line i."""
    while i < len(lines) and lines[i][:1] in (" ", "+", "-", "\\", "") and not _is_file_header(lines, i):
        i += 1
    return i


def _file_lines(text: str) -> list[str]:
    """Lines without the "\\n" (a "\\r" from CRLF files is kept, so rewritten lines stay exact)."""
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def _locate(file_lines: list[str], old: list[str], stated_start: int, where: str) -> int:
    """0-based index where `old` occurs in the file (trailing whitespace ignored), closest to stated_start."""
    want = [line.rstrip() for line in old]
    have = [line.rstrip() for line in file_lines]
    n = len(want)
    matches = [p for p in range(len(have) - n + 1) if have[p:p + n] == want]
    if not matches:
        raise PatchError(f"{where} does not match the file, even ignoring trailing whitespace")
    target = max(stated_start - 1, 0)
    matches.sort(key=lambda p: abs(p - target))
    if len(matches) > 1 and abs(matches[0] - target) == abs(matches[1] - target):
        first, second = sorted(matches[:2])
        raise PatchError(
            f"{where} is ambiguous: it matches lines {first + 1} and {second + 1} equally well"
        )
    return matches[0]


def _git_header(old_line: str, new_line: str) -> list[str]:
    """The "diff --git" line for a "--- " / "+++ " pair, or nothing for paths without a/ b/.

    With --recount, git needs it to see where the previous file's last hunk ends; without it the
    next "--- a/path" is read as a removed line.
    """
    old, old_prefixed = _strip_prefix(old_line[4:])
    new, new_prefixed = _strip_prefix(new_line[4:])
    if not (old_prefixed and new_prefixed):
        return []
    header = [f"diff --git a/{new if old == DEV_NULL else old} b/{old if new == DEV_NULL else new}"]
    # After a "diff --git" line, git also wants to be told that a file is created or deleted.
    if old == DEV_NULL:
        header.append("new file mode 100644")
    elif new == DEV_NULL:
        header.append("deleted file mode 100644")
    return header


def repair_patch(patch: str, snapshot: Snapshot) -> tuple[str, list[str]]:
    """Fix common model mistakes, using the snapshot the model was shown.

    - strips line-number prefixes ("  53 | code") from hunk lines, keeping the +/-/space sign;
    - finds each hunk's old side (context + removed lines) in the file, comparing with .rstrip(),
      rewrites those lines with the exact file text and recomputes the @@ numbers;
    - adds a missing "diff --git" line before each file header.
    New files (--- /dev/null) are left as they are. Returns (repaired patch, what was fixed).
    Raises PatchError if a hunk cannot be placed (no match, or two equally close matches).
    """
    lines = patch.splitlines()
    out: list[str] = []
    prefixes = exact = headers = git_headers = 0
    has_git_header = False  # for the file header that comes next
    old_path: str | None = None
    offset = hunk_no = 0
    i = 0
    while i < len(lines):
        line = lines[i]
        if _is_file_header(lines, i):
            path, _ = _strip_prefix(line[4:])
            old_path = None if path == DEV_NULL else path
            offset = hunk_no = 0
            if not has_git_header:
                added = _git_header(line, lines[i + 1])
                out += added
                git_headers += bool(added)
            has_git_header = False
            out += lines[i:i + 2]
            i += 2
            continue
        header = _HUNK_HEADER.match(line)
        if not header:
            has_git_header = has_git_header or line.startswith("diff --git ")
            out.append(line)
            i += 1
            continue
        end = _hunk_end(lines, i + 1)
        body = lines[i + 1:end]
        i = end
        if old_path is None:  # new file (or no header): leave it alone
            out.append(line)
            out += body
            continue
        hunk_no += 1
        where = f"hunk {hunk_no} of {old_path}"
        if old_path not in snapshot.texts:
            raise PatchError(f"{where}: the model was not shown this file")
        file_lines = _file_lines(snapshot.texts[old_path])

        # 1. Line-number prefixes: only when the model copied them on context/removed lines.
        if any(_LINE_NUMBER_PREFIX.match(b) for b in body if b[:1] in (" ", "-")):
            cleaned = []
            for b in body:
                m = _LINE_NUMBER_PREFIX.match(b)
                if m:
                    b = m.group("sign") + b[m.end():]
                    prefixes += 1
                cleaned.append(b)
            body = cleaned

        # 2. Place the old side in the file. A totally empty line is a blank context line; if the
        # hunk only matches without its trailing empty lines, they were separators, not context.
        stated = int(header.group("old_start"))
        while True:
            entries = [(" ", "") if b == "" else (b[0], b[1:]) for b in body]
            old = [text for sign, text in entries if sign in (" ", "-")]
            if not old:
                break
            try:
                pos = _locate(file_lines, old, stated, where)
                break
            except PatchError:
                if body and body[-1] == "":
                    body = body[:-1]
                    continue
                raise
        if not old:  # pure insertion with no context: nothing to anchor, keep as written
            out.append(line)
            out += body
            continue

        # 3. Rewrite context/removed lines with the exact file text and recompute the numbers.
        k = pos
        hunk: list[str] = []
        for sign, text in entries:
            if sign in (" ", "-"):
                if file_lines[k] != text:
                    exact += 1
                text = file_lines[k]
                k += 1
            hunk.append(sign + text)
        new_count = sum(1 for sign, _ in entries if sign in (" ", "+"))
        old_start, old_count = pos + 1, len(old)
        new_start = old_start + offset - (1 if new_count == 0 else 0)
        offset += new_count - old_count
        new_header = f"@@ -{old_start},{old_count} +{new_start},{new_count} @@{header.group('section')}"
        if new_header != line:
            headers += 1
        out.append(new_header)
        out += hunk

    fixes = []
    if prefixes:
        fixes.append(f"removed line-number prefixes from {prefixes} line(s)")
    if exact:
        fixes.append(f"restored the exact file text (whitespace) of {exact} line(s)")
    if headers:
        fixes.append(f"recomputed {headers} hunk header(s)")
    if git_headers:
        fixes.append(f"added {git_headers} 'diff --git' line(s)")
    if not fixes:
        raise PatchError("found nothing to repair")
    return "\n".join(out) + "\n", fixes


@dataclass
class CheckedPatch:
    """A patch that passed every check. `repairs` is empty unless repair_patch() was needed."""

    patch: str
    paths: list[str]
    repairs: list[str] = field(default_factory=list)


def check_patch(workspace: Workspace, patch: str, snapshot: Snapshot) -> CheckedPatch:
    """validate_patch(), and if only `git apply --check` failed, try repair_patch() once.

    The repaired patch goes through every check again. If the repair fails, the original git
    error is reported. Nothing is written here.
    """
    try:
        return CheckedPatch(patch, validate_patch(workspace, patch, snapshot))
    except GitApplyError as original:
        try:
            repaired, fixes = repair_patch(patch, snapshot)
            paths = validate_patch(workspace, repaired, snapshot)
        except PatchError as exc:
            raise GitApplyError(f"{original} (automatic repair failed: {exc})") from None
        return CheckedPatch(repaired, paths, fixes)


def apply_patch(workspace: Workspace, patch: str, snapshot: Snapshot) -> list[str]:
    """Check the whole patch again, then apply it. All or nothing: on error no file is changed."""
    paths = validate_patch(workspace, patch, snapshot)
    _, strip = patch_paths(patch)
    _git_apply(workspace, patch, strip, check_only=False)
    return paths
