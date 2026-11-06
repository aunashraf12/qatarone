from fastapi import APIRouter, Depends

from ..config import Settings
from ..dependencies import get_journey_service, get_settings
from ..schemas import DemoScenariosResponse
from ..services import SCENARIO_DISCLAIMER, JourneyService

router = APIRouter(tags=["demo"])


@router.get("/demo/scenarios", response_model=DemoScenariosResponse,
            summary="Synthetic illustrative scenarios for loading a demo journey")
def demo_scenarios(service: JourneyService = Depends(get_journey_service),
                   settings: Settings = Depends(get_settings)) -> DemoScenariosResponse:
    return DemoScenariosResponse(disclaimer=SCENARIO_DISCLAIMER, verification_mode=settings.verification_mode,
                                 scenarios=service.scenarios())
