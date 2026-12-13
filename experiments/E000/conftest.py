"""Shared fixtures for the E000 tests."""

import os
from pathlib import Path

import pytest

import idea_adapter


@pytest.fixture(scope="session")
def run_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return the directory of a completed adapter run.

    Set E000_RUN_DIR to test a recorded run, for example runs/E000/run-001. Otherwise the
    adapter runs once into a temporary directory, which takes about two seconds.
    """
    recorded = os.environ.get("E000_RUN_DIR")
    if recorded:
        return Path(recorded).resolve()
    path = tmp_path_factory.mktemp("e000") / "run"
    idea_adapter.run(path)
    return path
