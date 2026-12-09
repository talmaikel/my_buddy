"""The workspace: the only folder the model is allowed to read, change or index."""

from __future__ import annotations

from pathlib import Path

# Never shown to the model or touched by it.
IGNORED_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", "node_modules", ".my_buddy"}
IGNORED_FILES = {".env", ".gitkeep"}


def is_secret_name(name: str) -> bool:
    """Whether a file name is a .env file: ".env", ".env.local", "prod.env" ... in any letter case."""
    name = name.lower()
    return name.startswith(".env") or name.endswith(".env")


class WorkspaceError(ValueError):
    """Raised when a path is outside the workspace or otherwise not allowed."""


class Workspace:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        if not self.root.is_dir():
            raise WorkspaceError(f"workspace folder does not exist: {self.root}")

    def resolve(self, rel_path: str) -> Path:
        """Turn a model-supplied relative path into an absolute path inside the workspace.

        Rejects absolute paths, `..` escapes, symlinks pointing outside, and secret/ignored files.
        """
        if not rel_path or rel_path.strip() != rel_path:
            raise WorkspaceError(f"invalid path: {rel_path!r}")
        candidate = Path(rel_path)
        if candidate.is_absolute():
            raise WorkspaceError(f"absolute paths are not allowed: {rel_path}")
        full = (self.root / candidate).resolve()
        if full != self.root and self.root not in full.parents:
            raise WorkspaceError(f"path escapes the workspace: {rel_path}")
        rel_parts = full.relative_to(self.root).parts
        # Compared in lower case: on case-insensitive disks ".ENV" opens ".env".
        if any(part.lower() in IGNORED_DIRS for part in rel_parts) or full.name.lower() in IGNORED_FILES \
                or is_secret_name(full.name):
            raise WorkspaceError(f"path is not accessible: {rel_path}")
        return full

    def relative(self, path: Path) -> str:
        return path.resolve().relative_to(self.root).as_posix()

    def read_text(self, rel_path: str) -> str:
        path = self.resolve(rel_path)
        if not path.is_file():
            raise WorkspaceError(f"file not found: {rel_path}")
        return path.read_text(encoding="utf-8")

    def write_text(self, rel_path: str, content: str) -> Path:
        path = self.resolve(rel_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def list_files(self) -> list[str]:
        """All files in the workspace (relative paths), skipping ignored folders and files."""
        files = []
        for path in sorted(self.root.rglob("*")):
            rel_parts = path.relative_to(self.root).parts
            if any(part in IGNORED_DIRS for part in rel_parts):
                continue
            if path.is_file() and path.name not in IGNORED_FILES:
                rel = path.relative_to(self.root).as_posix()
                try:
                    self.resolve(rel)  # leaves out .env files and links to them or out of the workspace
                except WorkspaceError:
                    continue
                files.append(rel)
        return files
