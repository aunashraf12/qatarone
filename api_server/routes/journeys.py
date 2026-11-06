from fastapi import APIRouter, Depends

from ..dependencies import get_journey_service
from ..errors import ErrorResponse
from ..schemas import (
    IntentsResponse, JourneyResponse, MessageJourneyResponse, MessageRequest, PlanRequest, TransitionRequest,
    TransitionResponse,
)
from ..services import JourneyService

router = APIRouter(tags=["journeys"])
ERRORS = {400: {"model": ErrorResponse}, 404: {"model": ErrorResponse}, 409: {"model": ErrorResponse},
          422: {"model": ErrorResponse}, 500: {"model": ErrorResponse}}


@router.get("/intents", response_model=IntentsResponse, summary="Goal ids supported by the current catalog")
def list_intents(service: JourneyService = Depends(get_journey_service)) -> IntentsResponse:
    return IntentsResponse(intents=service.known_intents())


@router.post("/journeys/plan", response_model=JourneyResponse, responses=ERRORS,
             summary="Create a journey graph from goals and known facts")
def plan_journey(request: PlanRequest, service: JourneyService = Depends(get_journey_service)) -> JourneyResponse:
    return service.plan(request)


@router.post("/journeys/from-message", response_model=MessageJourneyResponse, responses=ERRORS,
             summary="Create a journey from a free-text message (offline keyword extraction)")
def journey_from_message(request: MessageRequest,
                         service: JourneyService = Depends(get_journey_service)) -> MessageJourneyResponse:
    return service.from_message(request.message)


@router.post("/journeys/transition", response_model=TransitionResponse, responses=ERRORS,
             summary="Apply a user action to a journey state and return the recalculated graph")
def transition_journey(request: TransitionRequest,
                       service: JourneyService = Depends(get_journey_service)) -> TransitionResponse:
    return service.transition(request.state, request.action)
