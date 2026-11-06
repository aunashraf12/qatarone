"""QatarOne journey API.

Run: ``uvicorn api_server.main:app --reload --port 8000``
Docs: http://127.0.0.1:8000/docs  ·  contract: /openapi.json
"""
from __future__ import annotations

from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from journey_engine import ServiceDataProvider

from .config import API_VERSION, Settings, logger
from .errors import register_error_handlers
from .routes import demo, health, journeys
from .services import JourneyService, build_provider

DESCRIPTION = """
Stateless REST API over the QatarOne multi-intent journey engine.

* All task states are computed by the engine; clients may only send goals, facts and
  self-reported completed tasks.
* **Local prototype:** no authentication, authorization or rate limiting. Do not expose publicly
  or send personal identifiers.
* Fixture rules are synthetic and illustrative, not official Qatar government guidance.
"""


def create_app(settings: Optional[Settings] = None, provider: Optional[ServiceDataProvider] = None) -> FastAPI:
    settings = settings or Settings.from_env()
    provider = provider or build_provider(settings)
    app = FastAPI(title="QatarOne API", version="1.0.0", description=DESCRIPTION)
    app.state.settings = settings
    app.state.journey_service = JourneyService(provider, settings)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
        allow_credentials=False,
    )
    register_error_handlers(app)
    prefix = f"/api/{API_VERSION}"
    for module in (health, journeys, demo):
        app.include_router(module.router, prefix=prefix)
    logger.info("QatarOne API started in %s verification mode", settings.verification_mode)
    return app


app = create_app()
