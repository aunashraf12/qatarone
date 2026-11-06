from fastapi import APIRouter, Depends

from ..config import API_VERSION, SERVICE_NAME, Settings
from ..dependencies import get_settings
from ..schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="Liveness check (no external calls)")
def health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    return HealthResponse(service=SERVICE_NAME, api_version=API_VERSION, verification_mode=settings.verification_mode)
