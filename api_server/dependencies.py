"""FastAPI dependency providers. Tests override via ``create_app(settings, provider)``."""
from __future__ import annotations

from fastapi import Request

from .config import Settings
from .services import JourneyService


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_journey_service(request: Request) -> JourneyService:
    return request.app.state.journey_service
