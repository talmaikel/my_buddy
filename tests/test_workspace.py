import pytest

from my_buddy.workspace import Workspace, WorkspaceError


def test_resolve_inside_workspace(tmp_path):
    ws = Workspace(tmp_path)
    assert ws.resolve("recipe.py") == tmp_path.resolve() / "recipe.py"
    assert ws.resolve("pkg/units.py") == tmp_path.resolve() / "pkg" / "units.py"


@pytest.mark.parametrize("bad", ["../secret.txt", "/etc/passwd", "a/../../x.py", ".env", ".git/config", ""])
def test_resolve_rejects_escapes_and_secrets(tmp_path, bad):
    ws = Workspace(tmp_path)
    with pytest.raises(WorkspaceError):
        ws.resolve(bad)


def test_symlink_escape_is_rejected(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    inside = tmp_path / "ws"
    inside.mkdir()
    (inside / "link").symlink_to(outside)
    with pytest.raises(WorkspaceError):
        Workspace(inside).resolve("link/file.py")


def test_list_files_skips_ignored(tmp_path):
    (tmp_path / "recipe.py").write_text("x = 1\n")
    (tmp_path / ".env").write_text("KEY=secret\n")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "recipe.cpython-310.pyc").write_bytes(b"\0")
    assert Workspace(tmp_path).list_files() == ["recipe.py"]


@pytest.mark.parametrize("name", [".env.local", ".ENV", "prod.env", ".env.example", "config/.env.production"])
def test_every_env_variant_is_refused_and_not_listed(tmp_path, name):
    (tmp_path / name).parent.mkdir(exist_ok=True)
    (tmp_path / name).write_text("KEY=secret\n")
    (tmp_path / "link.txt").symlink_to(tmp_path / name)
    ws = Workspace(tmp_path)
    for path in (name, "link.txt"):
        with pytest.raises(WorkspaceError):
            ws.resolve(path)
    assert ws.list_files() == []
