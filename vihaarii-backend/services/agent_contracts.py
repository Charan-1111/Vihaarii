"""Read request-scoped results and expose validated agent payloads."""

from pydantic import ValidationError

from models.agent_result import AgentResult
from models.travels import PublishedItinerary
from models.agent_types import (
    ClarificationAgentResult, FinalAgentResult, FlightAgentResult,
    HotelAgentResult, IntentAgentResult, ItineraryAgentResult,
)
from services.agent_execution import build_task_id

# State keys use short service names. Task IDs use the registered graph node name.
CONTRACTS = {
    "intent": ("travel_intent", IntentAgentResult),
    "clarification": ("clarification", ClarificationAgentResult),
    "flight": ("flight_agent", FlightAgentResult),
    "hotel": ("hotel_agent", HotelAgentResult),
    "itinerary": ("itinerary_agent", ItineraryAgentResult),
    "final": ("final_agent", FinalAgentResult),
}


def empty_result(state, service, *, error=None, skip_reason=None, elapsed_ms=0):
    name, schema = CONTRACTS[service]
    return schema(
        agent_name=name,
        task_id=build_task_id(state.get("request_id", "-"), name),
        status="FAILED" if error else "SKIPPED",
        warnings=[skip_reason] if skip_reason else [],
        errors=[error] if error else [],
        execution_time_ms=elapsed_ms,
    )


def read_result(state: dict, service: str) -> AgentResult | None:
    """Reject malformed results and results from another task."""
    raw = state.get(f"{service}_agent_result")
    if raw is None:
        return None
    name, schema = CONTRACTS[service]
    try:
        result = schema.model_validate(raw)
    except ValidationError:
        return empty_result(state, service, error="INVALID_AGENT_RESULT")
    if result.agent_name != name or result.task_id != build_task_id(state.get("request_id", "-"), name):
        return empty_result(state, service, error="INVALID_TASK_ID")
    return result


def domain_data(state: dict, service: str) -> dict | None:
    result = read_result(state, service)
    if result is None or result.data is None:
        return None
    if result.status in {"SUCCESS", "PARTIAL_SUCCESS"}:
        return result.data.model_dump(mode="json")
    if service in {"flight", "hotel"} and result.data.status == "FAILED":
        return result.data.model_dump(mode="json")
    return None


def itinerary_sources(plan: PublishedItinerary | None) -> list[str]:
    """Only published visits, transfers and verified quotes are evidence."""
    if plan is None:
        return []
    sources = []
    for day in plan.days:
        for activity in day.activities:
            sources.extend(activity.source_ids)
            if activity.route_to_next:
                sources.append(activity.route_to_next.source_id)
    sources.extend(
        expense.source_id for expense in plan.budget_assessment.expenses
        if expense.verification_status == "VERIFIED"
    )
    return list(dict.fromkeys(sources))
