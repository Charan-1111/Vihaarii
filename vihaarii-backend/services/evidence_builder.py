import re

from pydantic import ValidationError

from models.evidence import FlightEvidence, HotelResearchEvidence, TravelEvidence
from models.flight import FlightCapabilities
from services.agent_contracts import empty_result, read_result
from services.offer_policy import current_offer, fingerprint
from services.telemetry import metric


def link_search_result(state, service, provider_data, records):
    """Bind the execution outcome to the exact records accepted for this snapshot."""
    agent = read_result(state, service)
    if agent is None:
        return empty_result(state, service, error="MISSING_AGENT_RESULT").model_dump(mode="json")
    if agent.status == "SKIPPED":
        return {**agent.model_dump(mode="json"), "evidence_ids": []}

    values = agent.model_dump(mode="json")
    values["data"] = provider_data
    values["evidence_ids"] = [record.source_id for record in records]
    if not provider_data or provider_data["status"] == "FAILED":
        values["status"] = "FAILED"
        if not agent.errors:
            values["errors"] = ["EVIDENCE_REJECTED"]
            values["retryable"] = False
    elif provider_data["status"] == "PARTIAL_SUCCESS" and agent.status == "SUCCESS":
        values["status"] = "PARTIAL_SUCCESS"
        values["warnings"].append("Some provider records failed evidence validation.")

    return type(agent).model_validate(values).model_dump(mode="json")


def normalize_searches(state: dict) -> dict:
    """Keep the public provider lists and turn-local source indices aligned."""
    intent = state["travel_intent"]
    evidence = TravelEvidence(
        request_id=state.get("request_id"), request_fingerprint=fingerprint(intent)
    )
    requested = intent.get("requested_services") or []
    normalized = {}
    for service, provider in (("flight", "aviationstack"), ("hotel", "tavily")):
        if service not in requested:
            continue
        agent = read_result(state, service)
        if agent and agent.status == "SKIPPED":
            if service == "flight":
                evidence.geocoding_failed = "LOCATION_RESOLUTION_FAILED" in agent.warnings
            setattr(evidence, f"{service}_status", "FAILED")
            continue
        if agent is None or agent.data is None:
            setattr(evidence, f"{service}_status", "FAILED")
            continue

        # The specialized contract already validated the provider payload.
        result = agent.data.model_copy(deep=True)
        if agent.status == "FAILED":
            result.status = "FAILED"
        if result.provider != provider:
            metric("provider_evidence_rejected_total", provider=provider, reason="source")
            setattr(evidence, f"{service}_status", "FAILED")
            continue

        for error in result.errors:
            if not re.fullmatch(r"[A-Z_]{1,48}", error.code):
                error.code = "PROVIDER_ERROR"
            error.message = "Some provider data could not be retrieved or validated."
            error.source = None
        if result.status in ("FAILED", "NO_RESULTS"):
            result.results = []
        elif not result.results:
            result.status = "NO_RESULTS"

        if service == "flight":
            result.capabilities = FlightCapabilities()
            valid = []
            for flight in result.results[:10]:
                if (
                    state.get("origin_iatas") and flight.departure.iata not in state["origin_iatas"]
                    or state.get("destination_iata") and flight.arrival.iata != state["destination_iata"]
                ):
                    continue
                try:
                    record = FlightEvidence(
                        source_id=f"{evidence.snapshot_id}:F{len(valid) + 1}",
                        flight_number=flight.flight_number.upper(),
                        origin_iata=flight.departure.iata,
                        destination_iata=flight.arrival.iata,
                        operational_status=flight.status,
                        scheduled_departure=flight.departure.scheduled_time,
                        scheduled_arrival=flight.arrival.scheduled_time,
                    )
                except ValidationError:
                    continue
                evidence.flights.append(record)
                valid.append(flight)
            if len(valid) < len(result.results[:10]):
                metric("provider_evidence_rejected_total", provider=provider, reason="invalid_flight")
                result.status = "PARTIAL_SUCCESS" if valid else "FAILED"
            result.results = valid
            evidence.flight_status = result.status
        else:
            result.results = result.results[:5]
            evidence.hotel_status = result.status
            evidence.hotel_research = [
                HotelResearchEvidence(source_id=f"{evidence.snapshot_id}:H{index}")
                for index, _ in enumerate(result.results, 1)
            ]
        normalized[service] = result.model_dump(mode="json")

    output = {}
    # Run even after schema/source rejection so no raw success survives.
    for service, records in (("flight", evidence.flights), ("hotel", evidence.hotel_research)):
        if service in requested:
            output[f"{service}_agent_result"] = link_search_result(
                state, service, normalized.get(service), records
            )

    output["travel_evidence"] = evidence.model_dump(mode="json")
    return output


def build_travel_evidence(state: dict) -> TravelEvidence:
    return TravelEvidence.model_validate(normalize_searches(state)["travel_evidence"])


def current_evidence(state: dict) -> TravelEvidence:
    snapshot = state.get("travel_evidence")
    if not snapshot:
        return TravelEvidence()
    evidence = TravelEvidence.model_validate(snapshot)
    intent = state["travel_intent"]
    if evidence.request_id != state.get("request_id") or (
        evidence.request_fingerprint and evidence.request_fingerprint != fingerprint(intent)
    ):
        return TravelEvidence()
    if state.get("request_id") and not evidence.request_fingerprint:
        return TravelEvidence()
    services = intent.get("requested_services") or []
    # A valid snapshot must still match the current task and its accepted records.
    for service, records in (("flight", evidence.flights), ("hotel", evidence.hotel_research)):
        status = getattr(evidence, f"{service}_status")
        if service not in services or status not in {"SUCCESS", "PARTIAL_SUCCESS"}:
            records.clear()
            continue

        result = read_result(state, service)
        if (
            result is None
            or result.status not in {"SUCCESS", "PARTIAL_SUCCESS"}
            or result.data.status != status
            or len(result.data.results) != len(records)
            or result.evidence_ids != [record.source_id for record in records]
        ):
            records.clear()
            setattr(evidence, f"{service}_status", "FAILED")

    evidence.selected_prices = tuple(
        price for price in evidence.selected_prices if current_offer(price, intent)
    )
    return evidence
