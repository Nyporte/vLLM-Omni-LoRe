"""Shared fixtures; every test in this suite runs on CUDA."""

from __future__ import annotations

import pytest
import torch
from benchmarks import REPORT


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if torch.cuda.is_available():
        return
    skip = pytest.mark.skip(reason="the LoRe Stage 1 suite requires a CUDA GPU")
    for item in items:
        item.add_marker(skip)


@pytest.fixture(autouse=True)
def _seed() -> None:
    torch.manual_seed(0)


@pytest.fixture
def device() -> torch.device:
    return torch.device("cuda")


def pytest_terminal_summary(terminalreporter: pytest.TerminalReporter) -> None:
    if not REPORT:
        return
    terminalreporter.section("LoRe GPU micro-benchmarks")
    width = max(len(name) for name, _ in REPORT)
    for name, value in REPORT:
        terminalreporter.write_line(f"{name:<{width}}  {value}")
