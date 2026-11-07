"""Shared test setup: no network, no real model, an isolated SQLite file, and a fixed "today"."""
import os
import tempfile
from datetime import date

import pytest

os.environ["QATARONE_SKIP_HEALTH"] = "1"
os.environ["QATARONE_ENV_FILE"] = "off"       # never use a developer's .env (and its token) in tests
os.environ["QATARONE_WEB_RAG"] = "0"         # no network in tests; web tests switch it on with a fake fetcher
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"

FIXED_TODAY = date(2026, 11, 6)


class _FrozenDate(date):
    @classmethod
    def today(cls):
        return FIXED_TODAY


@pytest.fixture
def offline_app(monkeypatch, tmp_path):
    """The Gradio app module wired to a temp database with live AI switched off (deterministic rules)."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("QATARONE_DB", str(tmp_path / "journeys.db"))
    import documents
    import llm
    monkeypatch.setattr(documents, "date", _FrozenDate)
    llm.set_client(None)
    import app
    yield app
    llm.set_client(None)


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: runs the real local OCR engine on generated images (seconds per case)")
    runtime = tempfile.mkdtemp(prefix="qatarone-test-runtime-")
    os.environ.setdefault("QATARONE_DB", os.path.join(runtime, "journeys.sqlite3"))
