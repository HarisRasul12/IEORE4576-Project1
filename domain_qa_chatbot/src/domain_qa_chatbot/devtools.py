from __future__ import annotations

import sys

import pytest


def test_main() -> None:
    raise SystemExit(pytest.main(["-q", "evals"]))


def evals_main() -> None:
    raise SystemExit(pytest.main(["-v", "evals"]))
