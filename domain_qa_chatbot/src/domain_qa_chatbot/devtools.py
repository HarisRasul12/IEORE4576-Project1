from __future__ import annotations

import sys

import pytest


def test_main() -> None:
    raise SystemExit(pytest.main(["-q"]))
