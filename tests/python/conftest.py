"""Keep timing assertions out of ordinary correctness runs."""

import os

import pytest


def pytest_collection_modifyitems(items):
    if os.environ.get("METALSCI_PERF") != "1":
        skip = pytest.mark.skip(
            reason="set METALSCI_PERF=1 to run timing gates"
        )
        for item in items:
            if item.get_closest_marker("perf"):
                item.add_marker(skip)
