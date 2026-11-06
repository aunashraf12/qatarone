"""Environment-based settings (no extra dependency; read once at startup).

Variables:

* ``QATARONE_DEMO_MODE`` – ``true`` enforces clearly labeled *synthetic* fixture
  rules (development/demo). Default ``false`` = strict: only verified rules may
  block a user.
* ``QATARONE_CORS_ORIGINS`` – extra comma-separated allowed origins, added to
  the local Vite defaults. ``*`` is ignored on purpose.
* ``QATARONE_CATALOG_PATH`` – optional ``CatalogBundle`` JSON file from the
  dataset workstream. When unset, the official knowledge base is used in strict
  mode, and synthetic fixtures only in explicit demo mode.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Mapping, Optional

API_VERSION = "v1"
SERVICE_NAME = "qatarone-api"
DEFAULT_CORS_ORIGINS = ("http://localhost:5173", "http://127.0.0.1:5173")
_TRUE = {"1", "true", "yes", "on"}

logger = logging.getLogger("qatarone.api")


@dataclass(frozen=True)
class Settings:
    demo_mode: bool = False
    cors_origins: tuple[str, ...] = DEFAULT_CORS_ORIGINS
    catalog_path: Optional[str] = None

    @property
    def verification_mode(self) -> str:
        return "demo" if self.demo_mode else "strict"

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "Settings":
        env = os.environ if env is None else env
        extra = [o.strip().rstrip("/") for o in env.get("QATARONE_CORS_ORIGINS", "").split(",") if o.strip()]
        if "*" in extra:
            logger.warning("Ignoring wildcard CORS origin; list explicit origins in QATARONE_CORS_ORIGINS.")
        origins = tuple(dict.fromkeys([*DEFAULT_CORS_ORIGINS, *(o for o in extra if o != "*")]))
        return cls(
            demo_mode=env.get("QATARONE_DEMO_MODE", "").strip().lower() in _TRUE,
            cors_origins=origins,
            catalog_path=env.get("QATARONE_CATALOG_PATH") or None,
        )
