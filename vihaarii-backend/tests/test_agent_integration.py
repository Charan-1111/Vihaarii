import unittest
from unittest.mock import patch

from langgraph.checkpoint.memory import InMemorySaver
from langsmith import tracing_context

from graph import TravelState, build_travel_agent
from logic import run_travel_agent
from models import TravelIntent
from models.agent_types import FlightAgentResult
from services.agent_contracts import CONTRACTS, read_result
from services.evidence_builder import current_evidence, normalize_searches
from tests.test_evidence import FLIGHTS, INTENT


class SearchContractTests(unittest.TestCase):
    def setUp(self):
        self.flight = FlightAgentResult(
            agent_name="flight_agent", task_id="turn.flight_agent",
            status="SUCCESS", data=FLIGHTS, execution_time_ms=42,
        ).model_dump(mode="json")
        self.state = {
            "request_id": "turn",
            "travel_intent": {"requested_services": ["flight"]},
            "destination_iata": "GOI",
            "flight_agent_result": self.flight,
            "flight_results": FLIGHTS,
        }

    def test_only_accepted_records_receive_ids(self):
        self.flight["data"]["results"][0]["arrival"]["iata"] = "DEL"
        update = normalize_searches(self.state)
        result = read_result({**self.state, **update}, "flight")
        self.assertEqual(result.status, "PARTIAL_SUCCESS")
        self.assertEqual(result.execution_time_ms, 42)
        self.assertEqual(len(result.data.results), 3)
        self.assertNotIn("flight_results", update)
        self.assertEqual(result.evidence_ids, [
            item["source_id"] for item in update["travel_evidence"]["flights"]
        ])

    def test_legacy_provider_field_alone_cannot_supply_evidence(self):
        self.state.pop("flight_agent_result")
        update = normalize_searches(self.state)
        self.assertEqual(update["flight_agent_result"]["errors"], ["MISSING_AGENT_RESULT"])
        self.assertEqual(update["travel_evidence"]["flights"], [])

    def test_rejection_never_revives_legacy_records(self):
        for change in (
            {"task_id": "old.flight_agent"},
            {"agent_name": "hotel_agent"},
            {"data": {"invalid": True}},
            {"data": dict(FLIGHTS, provider="unknown")},
        ):
            with self.subTest(change=change):
                state = dict(self.state, flight_agent_result={**self.flight, **change})
                update = normalize_searches(state)
                self.assertIsNone(update["flight_agent_result"]["data"])
                self.assertEqual(update["flight_agent_result"]["status"], "FAILED")
                self.assertEqual(update["flight_agent_result"]["evidence_ids"], [])

    def test_snapshot_cannot_reuse_unlinked_results(self):
        state = {**self.state, **normalize_searches(self.state)}
        state["flight_agent_result"]["evidence_ids"] = ["old:F1"]
        evidence = current_evidence(state)
        self.assertEqual(evidence.flight_status, "FAILED")
        self.assertEqual(evidence.flights, [])

    def test_all_flights_rejected(self):
        update = normalize_searches(dict(self.state, destination_iata="DEL"))
        result = update["flight_agent_result"]
        self.assertEqual(result["status"], "FAILED")
        self.assertFalse(result["data"]["results"])
        self.assertIn("EVIDENCE_REJECTED", result["errors"])


class AgentFailureTests(unittest.IsolatedAsyncioTestCase):
    async def run_turn(self):
        with tracing_context(enabled=False):
            graph = build_travel_agent([], None, InMemorySaver())
            reply = await run_travel_agent(graph, "plan")
            snapshot = await graph.aget_state({"configurable": {"thread_id": reply["thread_id"]}})
        state = snapshot.values
        removed = {
            "flight_results", "hotel_results", "itinerary", "validated_answer",
            "clarification_message", "final_draft", "response_validation_errors", "planning_status",
        }
        self.assertFalse(removed.intersection(TravelState.__annotations__))
        self.assertFalse(removed.intersection(state))
        for service in CONTRACTS:
            self.assertIsNotNone(read_result(state, service))
        self.assertNotIn("SECRET", str(state))
        return reply, state

    async def test_failed_intent_does_not_start_planning(self):
        with patch("agents.travel_intent.extract_travel_intent", side_effect=RuntimeError("SECRET")):
            reply, state = await self.run_turn()
        self.assertTrue(reply["clarification_required"])
        self.assertEqual(read_result(state, "intent").status, "FAILED")
        self.assertEqual(read_result(state, "clarification").status, "SUCCESS")
        for service in ("hotel", "flight", "itinerary", "final"):
            self.assertEqual(read_result(state, service).status, "SKIPPED")

    async def test_unexpected_hotel_exception_is_local(self):
        trip = TravelIntent(**dict(INTENT, requested_services=["hotel"], return_date="2099-02-03"))
        with patch("agents.travel_intent.extract_travel_intent", return_value=trip), \
                patch("agents.hotel.tavily_search", side_effect=RuntimeError("SECRET")):
            reply, state = await self.run_turn()
        self.assertEqual(reply["service_status"]["hotel"], "FAILED")
        self.assertEqual(read_result(state, "hotel").errors, ["AGENT_EXECUTION_FAILED"])
        self.assertEqual(read_result(state, "final").status, "SUCCESS")

    async def test_failed_renderer_returns_safe_response(self):
        trip = TravelIntent(**dict(INTENT, requested_services=["hotel"], return_date="2099-02-03"))
        with patch("agents.travel_intent.extract_travel_intent", return_value=trip), \
                patch("agents.hotel.tavily_search", side_effect=RuntimeError("SECRET")), \
                patch("agents.final_agent.render_response", side_effect=RuntimeError("SECRET")):
            reply, state = await self.run_turn()
        self.assertEqual(read_result(state, "final").status, "FAILED")
        self.assertIn("RESPONSE_FAILED", [warning["code"] for warning in reply["warnings"]])
