"""Undo for the edits the harness applies.

Every edit gets its own folder under .my_buddy/undo/<workspace>/ holding the previous content of
the files it changed, the files it created, and a hash of each file as the edit left it.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

from my_buddy.config import data_dir
from my_buddy.workspace import Workspace, WorkspaceError

MANIFEST = "edit.json"


class UndoError(ValueError):
    """The last edit cannot be undone. No files were changed."""


def undo_dir(workspace: Workspace) -> Path:
    """One folder per workspace, in the harness data folder (never inside the workspace)."""
    key = hashlib.sha256(str(workspace.root).encode()).hexdigest()[:16]
    return data_dir() / "undo" / key


def _content(path: Path) -> Optional[bytes]:
    return path.read_bytes() if path.is_file() else None


def _hash(data: Optional[bytes]) -> Optional[str]:
    """None stands for "the file does not exist"."""
    return None if data is None else hashlib.sha256(data).hexdigest()


def _edits(workspace: Workspace) -> list[Path]:
    """Saved edits, oldest first. A folder without a manifest is an unfinished save."""
    folder = undo_dir(workspace)
    if not folder.is_dir():
        return []
    found = [p for p in folder.iterdir() if p.name.isdigit() and (p / MANIFEST).is_file()]
    return sorted(found, key=lambda p: int(p.name))


@contextmanager
def recording(workspace: Workspace, paths: list[str]) -> Iterator[None]:
    """Wrap the code that writes an edit to `paths`.

    The previous content is saved before anything is written. If nothing ends up different (the
    edit was rejected), the saved copy is thrown away.
    """
    files = {workspace.relative(full): full for full in map(workspace.resolve, paths)}
    before = {rel: _content(full) for rel, full in files.items()}

    folder = undo_dir(workspace)
    folder.mkdir(parents=True, exist_ok=True)
    number = max((int(p.name) for p in folder.iterdir() if p.name.isdigit()), default=0) + 1
    edit = folder / f"{number:06d}"
    edit.mkdir()
    for rel, data in before.items():
        if data is not None:
            backup = edit / "files" / rel
            backup.parent.mkdir(parents=True, exist_ok=True)
            backup.write_bytes(data)
    try:
        yield
    finally:  # also after an error halfway: whatever was written can still be undone
        after = {rel: _hash(_content(full)) for rel, full in files.items()}
        touched = [rel for rel in files if after[rel] != _hash(before[rel])]
        if touched:
            manifest = {
                "workspace": str(workspace.root),
                "changed": [rel for rel in touched if before[rel] is not None],
                "created": [rel for rel in touched if before[rel] is None],
                "after": {rel: after[rel] for rel in touched},
            }
            (edit / MANIFEST).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        else:
            shutil.rmtree(edit)


def undo_last(workspace: Workspace, force: bool = False) -> Optional[tuple[list[str], list[str]]]:
    """Revert the most recent saved edit. Returns (restored, deleted), or None if there is none.

    Unless `force` is set, nothing is touched if any file changed after the edit.
    """
    edits = _edits(workspace)
    if not edits:
        return None
    edit = edits[-1]
    try:
        manifest = json.loads((edit / MANIFEST).read_text(encoding="utf-8"))
        changed, created, after = manifest["changed"], manifest["created"], manifest["after"]
        # Read everything before writing anything, so a problem leaves the workspace as it is.
        backups = {rel: (edit / "files" / rel).read_bytes() for rel in changed}
        targets = {rel: workspace.resolve(rel) for rel in [*changed, *created]}
    except (OSError, ValueError, KeyError, TypeError, WorkspaceError) as exc:
        raise UndoError(f"cannot use the saved edit in {edit}: {exc}") from None

    if not force:
        modified = [rel for rel, full in targets.items() if _hash(_content(full)) != after[rel]]
        if modified:
            raise UndoError(
                f"changed since the edit: {', '.join(modified)}. "
                "Nothing was undone; use --force to overwrite those changes."
            )

    for rel, data in backups.items():
        targets[rel].parent.mkdir(parents=True, exist_ok=True)
        targets[rel].write_bytes(data)
    deleted = [rel for rel in created if targets[rel].is_file()]
    for rel in deleted:
        targets[rel].unlink()
    shutil.rmtree(edit)
    return changed, deleted
