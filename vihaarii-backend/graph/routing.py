import time

from services.agent_contracts import read_result
from services.retry_policy import MAX_ITINERARY_ATTEMPTS, should_retry
from .state import TravelState

MAX_SEARCH_ATTEMPTS = 2
MINIMUM_RETRY_SECONDS = 20.0


def get_requested_services(state : TravelState) -> set[str]:
    return set(
        state["travel_intent"].get("requested_services") or []
    )


def route_after_validation(state : TravelState) -> str:
    if state.get("clarification_required"):
        return "clarification"

    services = get_requested_services(state)

    if "flight" in services:
        return "resolve_location"

    if "hotel" in services:
        return "hotel_agent"

    if "itinerary" in services:
        return "itinerary_agent"

    return "final_agent"


def route_after_location(state : TravelState) -> list[str]:
    if state.get("clarification_required"):
        return ["clarification"]

    services = get_requested_services(state)

    flight = read_result(state, "flight")
    if flight and flight.status in {"SKIPPED", "FAILED"}:
        return ["hotel_agent"] if "hotel" in services else ["search_complete"]

    agents = []

    if "flight" in services:
        agents.append("flight_agent")

    if "hotel" in services:
        agents.append("hotel_agent")

    return agents


def route_search_recovery(state: TravelState) -> list[str]:
    """Retry only failed branches before creating the shared evidence snapshot."""
    requested = get_requested_services(state)
    remaining = state.get("request_deadline", 0) - time.monotonic()
    retries = []
    for service in ("flight", "hotel"):
        result = read_result(state, service)
        if service not in requested or result is None:
            continue
        # Keep usable partial data. Replaying the branch would overwrite it.
        if result.status == "FAILED" and should_retry(
            result=result,
            attempts=state.get(f"{service}_attempts", 0),
            max_attempts=MAX_SEARCH_ATTEMPTS,
            remaining_seconds=remaining,
            minimum_retry_budget=MINIMUM_RETRY_SECONDS,
        ):
            retries.append(f"{service}_agent")
    return retries or ["search_complete"]


def route_after_itinerary(state: TravelState) -> str:
    retry_at = state.get("itinerary_retry_at")
    itinerary = read_result(state, "itinerary")
    if retry_at is not None and itinerary is not None:
        deadline = min(state["itinerary_deadline"], state["request_deadline"])
        if should_retry(
            result=itinerary,
            attempts=state["itinerary_attempts"],
            max_attempts=MAX_ITINERARY_ATTEMPTS,
            remaining_seconds=deadline - max(time.monotonic(), retry_at),
            minimum_retry_budget=1.0,
        ):
            return "itinerary_agent"
    return "final_agent"


def route_after_search(state : TravelState) -> str:
    services = get_requested_services(state)

    if "itinerary" in services:
        return "itinerary_agent"

    return "final_agent"


    