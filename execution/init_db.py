"""Create or migrate the journey database: ``python -m execution.init_db [path]``.

Uses ``QATARONE_DB`` (default ``data/runtime/qatarone.sqlite3``). Safe to run repeatedly.
"""
import sys

from .store import Repository

if __name__ == "__main__":
    repo = Repository(sys.argv[1] if len(sys.argv) > 1 else None)
    print(f"Journey database ready at {repo.path} (schema version {repo.migrate()}).")
