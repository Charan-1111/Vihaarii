"""Keep unexpected node failures local to the affected task."""

import logging
import time
from inspect import iscoroutinefunction

from langgraph.errors import GraphBubbleUp

from graph.state import TravelState
from models.travels import ValidationIssue
from services.agent_contracts import empty_result
from services.agent_execution import elapsed_ms
from services.telemetry import record_search_attempt

logger = logging.getLogger(__name__)


def failed_update(state, service, started, exc):
    # Provider exceptions can include private input. Log only the exception class.
    logger.error("request=%s agent=%s exception=%s", state.get("request_id"), service, type(exc).__name__)
    result = empty_result(
        state, service, error="AGENT_EXECUTION_FAILED", elapsed_ms=elapsed_ms(started)
    )
    updates = {}
    if service in {"flight", "hotel"}:
        counter = f"{service}_attempts"
        updates[counter] = state.get(counter, 0) + 1
        record_search_attempt(state["request_id"], result, updates[counter])
    elif service == "itinerary":
        issue = ValidationIssue(
            field="itinerary", code="ITINERARY_GENERATION_FAILED",
            message="The itinerary could not be generated.", repairable=False,
        )
        updates.update(itinerary_retry_at=None,
                       itinerary_validation_errors=[issue.model_dump(mode="json")])

    updates[f"{service}_agent_result"] = result.model_dump(mode="json")
    return updates


def agent_node(service, execute):
    """Preserve LangGraph's sync/async scheduling, cancellation and interrupts."""
    async def run_async(state: TravelState):
        started = time.monotonic()
        try:
            return await execute(state)
        except GraphBubbleUp:
            raise
        except Exception as exc:
            return failed_update(state, service, started, exc)

    def run_sync(state: TravelState):
        started = time.monotonic()
        try:
            return execute(state)
        except GraphBubbleUp:
            raise
        except Exception as exc:
            return failed_update(state, service, started, exc)

    return run_async if iscoroutinefunction(execute) else run_sync
