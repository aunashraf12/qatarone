"""Load settings from a local ``.env`` file (KEY=VALUE lines) into the environment.

Real environment variables always win, so a Space secret or a shell variable is never overridden. The file
is gitignored and its values are never printed or logged. ``QATARONE_ENV_FILE`` points at another file, or
``off`` to skip loading (the test suite does this so a developer's token is never used by tests).
"""
from __future__ import annotations

import os
from pathlib import Path

_LOADED = False


def load(path: str | os.PathLike | None = None, force: bool = False) -> list[str]:
    """Returns the names (never the values) of the variables that were set from the file."""
    global _LOADED
    if _LOADED and not force:
        return []
    _LOADED = True
    choice = os.getenv("QATARONE_ENV_FILE", "")
    if choice.lower() == "off" and path is None:
        return []
    file = Path(path or choice or Path(__file__).resolve().parent / ".env")
    if not file.is_file():
        return []
    names = []
    for line in file.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip().removeprefix("export ").strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key.isidentifier() and value and key not in os.environ:
            os.environ[key] = value
            names.append(key)
    return names
