from functools import partial

from langgraph.graph import StateGraph, START, END
from .state import TravelState
from .agent_nodes import agent_node

from .routing import (
    route_after_location,
    route_search_recovery,
    route_after_itinerary,
    route_after_validation,
    route_after_search
)

from agents import (
    hotel_agent, 
    itinerary_agent, 
    final_agent,
    travel_intent_agent,
    clarification_agent,
    FlightAgent
    )

from gaurdrails import validate_travel_intent
from services import LocationResolver
from services.agent_contracts import CONTRACTS, empty_result, read_result
from services.evidence_builder import normalize_searches
from services.public_response import public_response


def validate_intent(state: TravelState) -> dict:
    result = read_result(state, "intent")
    if result and result.status == "FAILED":
        # Never execute a previous turn's trip when extraction failed.
        return {"clarification_required": True, "missing_fields": ["intent_unavailable"]}
    if result and result.data:
        intent = result.data.model_dump(mode="json")
        return {"travel_intent": intent, **validate_travel_intent({**state, "travel_intent": intent})}
    return validate_travel_intent(state)


def search_complete(state : TravelState) -> dict:
    return normalize_searches(state)


def validate_response(state: TravelState) -> dict:
    response = public_response(state, state["public_thread_id"])
    updates = {"public_response": response}
    # Mark bypassed branches only after routing has finished for this turn.
    for service in CONTRACTS:
        key = f"{service}_agent_result"
        if state.get(key) is None:
            reason = "CLARIFICATION_REQUIRED" if state["clarification_required"] else "NOT_REQUESTED"
            skipped = empty_result(state, service, skip_reason=reason)
            updates[key] = skipped.model_dump(mode="json")
    return updates


def build_travel_agent(
        airports,
        http_client,
        checkpointer= None
):
    graph = StateGraph(TravelState)

    location_resolver = LocationResolver(airports= airports, http_client= http_client)
    flight_agent = FlightAgent(http_client= http_client)

    # Intent and validation nodes
    graph.add_node("travel_intent", agent_node("intent", travel_intent_agent))
    graph.add_node("validate_intent", validate_intent)
    graph.add_node("clarification", agent_node("clarification", clarification_agent))
    graph.add_node("resolve_location", location_resolver.resolve)

    # Agent nodes
    graph.add_node("flight_agent", agent_node("flight", flight_agent.flight_agent))
    graph.add_node("hotel_agent", agent_node("hotel", hotel_agent))
    graph.add_node("itinerary_agent", agent_node("itinerary", partial(itinerary_agent, graph_recovery=True)))
    graph.add_node("final_agent", agent_node("final", final_agent))

    # Search synchronization node
    graph.add_node("search_complete", search_complete)

    # Entry point
    graph.add_edge(START, "travel_intent")
    graph.add_edge("travel_intent", "validate_intent")


    # Conditional routing after validation
    graph.add_conditional_edges(
        "validate_intent",
        route_after_validation,
        {
            "clarification" : "clarification",
            "resolve_location" : "resolve_location",
            "hotel_agent" : "hotel_agent",
            "itinerary_agent" : "itinerary_agent",
            "final_agent" : "final_agent"
        }
    )

    # Parallel search routing
    graph.add_conditional_edges(
        "resolve_location",
        route_after_location,
        {
            "clarification" : "clarification",
            "flight_agent" : "flight_agent",
            "search_complete": "search_complete",
            "hotel_agent" : "hotel_agent"
        }
    )

    # Both parallel branches finish their current attempt before routing again.
    graph.add_node("review_searches", lambda state: {})
    graph.add_edge("flight_agent", "review_searches")
    graph.add_edge("hotel_agent", "review_searches")
    graph.add_conditional_edges(
        "review_searches",
        route_search_recovery,
        ["flight_agent", "hotel_agent", "search_complete"],
    )

    # Determining whether the itinerary is required
    graph.add_conditional_edges(
        "search_complete",
        route_after_search,
        {
            "itinerary_agent" : "itinerary_agent",
            "final_agent" : "final_agent"
        }
    )

    graph.add_conditional_edges(
        "itinerary_agent",
        route_after_itinerary,
        ["itinerary_agent", "final_agent"],
    )

    graph.add_node("validate_response", validate_response)
    graph.add_edge("clarification", "validate_response")
    graph.add_edge("final_agent", "validate_response")
    graph.add_edge("validate_response", END)

    return graph.compile(checkpointer= checkpointer)
