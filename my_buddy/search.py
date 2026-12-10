"""Finding files and text for the list_files and search_text tools.

Both see the same files: everything in the workspace except secrets, Git data, dependencies and
generated files.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from my_buddy.workspace import Workspace, WorkspaceError, is_secret_name

SKIPPED_DIRS = {".git", ".venv", "venv", "site-packages", "node_modules", "__pycache__", ".pytest_cache",
                ".my_buddy"}
# The harness's own acceptance tests: never listed, searched or indexed, even if the workspace
# is a folder that contains them.
HIDDEN_DIR = Path(__file__).resolve().parent.parent / "acceptance"
MAX_HITS = 200  # keeps one search from filling the model's context
MAX_LINE = 300
_BATCH = 500  # files per grep call, to stay under the command-line length limit


def _skipped_dir(name: str) -> bool:
    return name.lower() in SKIPPED_DIRS


def _skipped_file(name: str) -> bool:
    return is_secret_name(name) or name.lower().endswith(".pyc") or name.lower() == ".gitkeep"


def _skipped(parts: tuple[str, ...]) -> bool:
    return any(map(_skipped_dir, parts[:-1])) or (bool(parts) and _skipped_file(parts[-1]))


def visible_files(workspace: Workspace, sub_path: str = ".") -> list[str]:
    """Relative paths of the files under `sub_path`, sorted."""
    start = workspace.resolve(sub_path)
    parts = Path(sub_path).parts + start.relative_to(workspace.root).parts
    if any(map(_skipped_dir, parts)):
        raise WorkspaceError(f"path is not accessible: {sub_path}")
    if not start.is_dir():
        raise WorkspaceError(f"folder not found: {sub_path}")

    files = []
    for folder, dirs, names in os.walk(start):  # does not follow linked folders
        dirs[:] = [d for d in dirs if not _skipped_dir(d)]
        for name in names:
            path = Path(folder) / name
            rel = path.relative_to(workspace.root).as_posix()
            try:
                full = workspace.resolve(rel)  # rejects links that leave the workspace
            except WorkspaceError:
                continue
            # A link must not be a way into a skipped file, so check its target too.
            if full.is_relative_to(HIDDEN_DIR):
                continue
            if full.is_file() and not _skipped((name,)) and not _skipped(full.relative_to(workspace.root).parts):
                files.append(rel)
    return sorted(files)


def search_text(workspace: Workspace, query: str) -> list[str]:
    """Lines containing `query` (plain text), as "path:line_number: matching line"."""
    files = visible_files(workspace)
    hits = []
    for i in range(0, len(files), _BATCH):
        # No shell. -F -e: the query is plain text, even if it starts with "-". -I: skip binaries.
        # --null ends the file name with a NUL byte, so a ":" in a name cannot confuse us.
        args = ["grep", "-n", "-H", "-I", "--null", "-F", "-e", query, "--"]
        args += [f"./{rel}" for rel in files[i:i + _BATCH]]
        proc = subprocess.run(args, cwd=workspace.root, capture_output=True, text=True, errors="replace",
                              stdin=subprocess.DEVNULL, timeout=30)
        if proc.returncode not in (0, 1):  # 1 means no match
            raise OSError(f"grep failed: {proc.stderr.strip()}")
        for entry in proc.stdout.split("\n"):
            path, found, rest = entry.partition("\0")
            if found:
                number, _, line = rest.partition(":")
                hits.append(f"{path.removeprefix('./')}:{number}: {line.rstrip()[:MAX_LINE]}")
    return hits
