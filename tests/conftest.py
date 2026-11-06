"""Test-wide isolation: journeys and the browser secret go to a temporary directory."""
import os
import tempfile


def pytest_configure(config):
    runtime = tempfile.mkdtemp(prefix="qatarone-test-runtime-")
    os.environ.setdefault("QATARONE_DB", os.path.join(runtime, "journeys.sqlite3"))
