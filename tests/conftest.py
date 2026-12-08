"""Shared fixtures: no test may start Docker."""

import pytest

from my_buddy import sandbox


@pytest.fixture(autouse=True)
def no_docker(monkeypatch):
    monkeypatch.setattr(sandbox, "run_tests",
                        lambda root, timeout, log=None: sandbox.SuiteResult(sandbox.PASSED, 0, passed=1))
