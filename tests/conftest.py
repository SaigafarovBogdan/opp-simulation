"""Shared pytest configuration and helpers for pvzsim Stage 1+ tests."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Callable

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture(scope="session")
def project_root() -> Path:
    """Return the root directory of the pvzsim repository."""
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def run_python_with_hashseed() -> Callable[[str, str], str]:
    """Run inline Python code in a fresh subprocess with a given PYTHONHASHSEED."""

    def _run(code: str, pythonhashseed: str) -> str:
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = str(pythonhashseed)
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            f"{PROJECT_ROOT}{os.pathsep}{existing_pp}"
            if existing_pp
            else str(PROJECT_ROOT)
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(PROJECT_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout.strip()

    return _run
