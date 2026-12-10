"""Finite-state machine (FSM) primitives and domain transition tables."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pvzsim.runtime.trace import TraceLogger


class IllegalTransitionError(ValueError):
    """Raised when an FSM receives an event not permitted in its current state."""


class FSM:
    """Explicit transition-table state machine with automatic trace logging."""

    def __init__(
        self,
        entity_id: str,
        initial_state: str,
        transitions: Mapping[tuple[str, str], str],
        trace_logger: TraceLogger | None = None,
        default_station: str = "",
    ) -> None:
        self.entity_id: str = entity_id
        self.state: str = initial_state
        self._transitions: Mapping[tuple[str, str], str] = transitions
        self.trace_logger: TraceLogger | None = trace_logger
        self.default_station: str = default_station

    @property
    def transitions(self) -> Mapping[tuple[str, str], str]:
        """Return the transition table bound to this FSM."""
        return self._transitions

    def can_trigger(self, event: str) -> bool:
        """Return True iff `event` is legal from the current state."""
        return (self.state, event) in self._transitions

    def trigger(
        self,
        event: str,
        t: float,
        station: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> str:
        """Execute a state transition and record it to the trace logger if present."""
        key = (self.state, event)
        if key not in self._transitions:
            raise IllegalTransitionError(
                f"Illegal FSM transition for {self.entity_id!r}: "
                f"state={self.state!r}, event={event!r}"
            )
        from_state = self.state
        to_state = self._transitions[key]
        self.state = to_state

        if self.trace_logger is not None:
            payload: dict[str, Any] = dict(meta) if meta is not None else {}
            payload["from"] = from_state
            payload["to"] = to_state
            payload["event"] = event
            target_station = self.default_station if station is None else station
            self.trace_logger.log(
                t=t,
                kind="fsm",
                ent=self.entity_id,
                station=target_station,
                data=payload,
            )

        return to_state


ORDER_INITIAL_STATE: str = "IN_TRANSIT"
ORDER_TRANSITIONS: Mapping[tuple[str, str], str] = MappingProxyType(
    {
        ("IN_TRANSIT", "arrive_at_dock"): "AT_DOCK",
        ("AT_DOCK", "start_receiving"): "RECEIVING",
        ("AT_DOCK", "reserve_for_handout"): "RESERVED_FOR_HANDOUT",
        ("RECEIVING", "scan_complete"): "ACCEPTED",
        ("ACCEPTED", "shelve"): "SHELVED",
        ("ACCEPTED", "reserve_for_handout"): "RESERVED_FOR_HANDOUT",
        ("ACCEPTED", "expire"): "EXPIRED",
        ("ACCEPTED", "overflow_return"): "RETURN_TO_WH",
        ("SHELVED", "reserve_for_handout"): "RESERVED_FOR_HANDOUT",
        ("SHELVED", "expire"): "EXPIRED",
        ("RESERVED_FOR_HANDOUT", "handover"): "HANDED_OVER",
        ("RESERVED_FOR_HANDOUT", "refuse"): "REFUSED",
        ("RESERVED_FOR_HANDOUT", "release_reservation"): "SHELVED",
        ("RESERVED_FOR_HANDOUT", "release_to_accepted"): "ACCEPTED",
        ("RESERVED_FOR_HANDOUT", "overflow_return"): "RETURN_TO_WH",
        ("REFUSED", "move_to_return"): "RETURN_TO_WH",
        ("EXPIRED", "move_to_return"): "RETURN_TO_WH",
        ("RETURN_TO_WH", "return_shipment"): "RETURNED_TO_WH",
    }
)

CUSTOMER_INITIAL_STATE: str = "ARRIVED"
CUSTOMER_TRANSITIONS: Mapping[tuple[str, str], str] = MappingProxyType(
    {
        ("ARRIVED", "balk"): "BALKED",
        ("ARRIVED", "enqueue_1"): "QUEUED_1",
        ("QUEUED_1", "renege"): "ABANDONED_QUEUE",
        ("QUEUED_1", "hard_close"): "LEFT_AT_CLOSE",
        ("QUEUED_1", "start_service_1"): "AT_COUNTER_1",
        ("AT_COUNTER_1", "start_fitting"): "FITTING",
        ("AT_COUNTER_1", "complete_handover"): "DONE",
        ("AT_COUNTER_1", "complete_return"): "DONE",
        ("AT_COUNTER_1", "leave_not_ready"): "LEFT_NOT_READY",
        ("AT_COUNTER_1", "wait_delivery"): "WAITING_DELIVERY",
        ("AT_COUNTER_1", "split_and_wait"): "WAITING_DELIVERY",
        ("AT_COUNTER_1", "split_and_leave"): "LEFT_NOT_READY",
        ("FITTING", "finish_fitting"): "QUEUED_2",
        ("FITTING", "hard_close"): "LEFT_AT_CLOSE",
        ("WAITING_DELIVERY", "delivery_ready"): "QUEUED_2",
        ("WAITING_DELIVERY", "renege_wait"): "ABANDONED_WAIT",
        ("WAITING_DELIVERY", "close"): "LEFT_AT_CLOSE",
        ("QUEUED_2", "renege"): "ABANDONED_QUEUE",
        ("QUEUED_2", "hard_close"): "LEFT_AT_CLOSE",
        ("QUEUED_2", "start_service_2"): "AT_COUNTER_2",
        ("AT_COUNTER_2", "complete_handover"): "DONE",
        ("AT_COUNTER_2", "complete_return"): "DONE",
        ("AT_COUNTER_2", "split_and_wait"): "WAITING_DELIVERY",
        ("AT_COUNTER_2", "split_and_leave"): "LEFT_NOT_READY",
        ("AT_COUNTER_2", "start_fitting"): "FITTING",
    }
)

EMPLOYEE_INITIAL_STATE: str = "OFF_SHIFT"
_EMPLOYEE_BUSY_STATES = (
    "SERVING_SESSION",
    "RECEIVING_SHIPMENT",
    "SHELVING",
    "PREPARING_RETURNS",
    "ADMIN",
)
_employee_transitions: dict[tuple[str, str], str] = {
    ("OFF_SHIFT", "start_shift"): "ON_SHIFT",
    ("ON_SHIFT", "ready"): "IDLE",
    ("ON_SHIFT", "start_serving"): "SERVING_SESSION",
    ("ON_SHIFT", "start_receiving"): "RECEIVING_SHIPMENT",
    ("ON_SHIFT", "start_shelving"): "SHELVING",
    ("ON_SHIFT", "start_returns"): "PREPARING_RETURNS",
    ("ON_SHIFT", "start_admin"): "ADMIN",
    ("ON_SHIFT", "start_break"): "ON_BREAK",
    ("ON_SHIFT", "end_shift"): "OFF_SHIFT",
    ("IDLE", "start_serving"): "SERVING_SESSION",
    ("IDLE", "start_receiving"): "RECEIVING_SHIPMENT",
    ("IDLE", "start_shelving"): "SHELVING",
    ("IDLE", "start_returns"): "PREPARING_RETURNS",
    ("IDLE", "start_admin"): "ADMIN",
    ("IDLE", "start_break"): "ON_BREAK",
    ("IDLE", "end_shift"): "OFF_SHIFT",
    ("ON_BREAK", "end_break"): "IDLE",
    ("ON_BREAK", "end_shift"): "OFF_SHIFT",
    ("SUSPENDED", "resume_serving"): "SERVING_SESSION",
    ("SUSPENDED", "resume_receiving"): "RECEIVING_SHIPMENT",
    ("SUSPENDED", "resume_shelving"): "SHELVING",
    ("SUSPENDED", "resume_returns"): "PREPARING_RETURNS",
    ("SUSPENDED", "resume_admin"): "ADMIN",
    ("SUSPENDED", "ready"): "IDLE",
    ("SUSPENDED", "end_shift"): "OFF_SHIFT",
}
for _busy in _EMPLOYEE_BUSY_STATES:
    _employee_transitions[(_busy, "finish_task")] = "IDLE"
    _employee_transitions[(_busy, "yield_safe_point")] = "IDLE"
    _employee_transitions[(_busy, "preempt")] = "SUSPENDED"
    _employee_transitions[(_busy, "start_break")] = "ON_BREAK"
    _employee_transitions[(_busy, "end_shift")] = "OFF_SHIFT"

EMPLOYEE_TRANSITIONS: Mapping[tuple[str, str], str] = MappingProxyType(_employee_transitions)

SHIPMENT_INITIAL_STATE: str = "SCHEDULED"
SHIPMENT_TRANSITIONS: Mapping[tuple[str, str], str] = MappingProxyType(
    {
        ("SCHEDULED", "depart"): "DEPARTED",
        ("SCHEDULED", "cancel"): "CANCELLED",
        ("DEPARTED", "delay"): "DELAYED",
        ("DEPARTED", "arrive"): "ARRIVED",
        ("DEPARTED", "cancel"): "CANCELLED",
        ("DELAYED", "arrive"): "ARRIVED",
        ("DELAYED", "cancel"): "CANCELLED",
        ("ARRIVED", "start_unloading"): "UNLOADING",
        ("UNLOADING", "finish_processing"): "PROCESSED",
    }
)
