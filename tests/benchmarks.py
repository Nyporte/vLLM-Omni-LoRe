"""Benchmark result registry printed in the pytest terminal summary."""

from __future__ import annotations

REPORT: list[tuple[str, str]] = []


def report(name: str, value: str) -> None:
    REPORT.append((name, value))
