"""Shared fixtures: no test may start Docker or save undo data in the real .my_buddy/."""

import pytest

from my_buddy import sandbox, undo


@pytest.fixture(autouse=True)
def no_docker(monkeypatch):
    monkeypatch.setattr(sandbox, "run_tests",
                        lambda root, timeout, log=None: sandbox.SuiteResult(sandbox.PASSED, 0, passed=1))


@pytest.fixture(autouse=True)
def temporary_undo_folder(monkeypatch, tmp_path_factory):
    data = tmp_path_factory.mktemp("my_buddy-data")
    monkeypatch.setattr(undo, "data_dir", lambda: data)
