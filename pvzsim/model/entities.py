"""Domain entities and task/step abstractions wrapped around explicit FSMs."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pvzsim.core.fsm import (
    CUSTOMER_INITIAL_STATE,
    CUSTOMER_TRANSITIONS,
    FSM,
    ORDER_INITIAL_STATE,
    ORDER_TRANSITIONS,
    SHIPMENT_INITIAL_STATE,
    SHIPMENT_TRANSITIONS,
)

if TYPE_CHECKING:
    import simpy

    from pvzsim.runtime.trace import TraceLogger

VALID_TASK_KINDS: frozenset[str] = frozenset(
    {
        "session_1",
        "session_2",
        "return_only",
        "receive",
        "shelve",
        "outbound",
        "admin",
    }
)

VALID_VISIT_TYPES: frozenset[str] = frozenset({"pickup", "return_only"})


def _prefixed_id(raw_id: str | int, prefix: str) -> str:
    text = str(raw_id)
    token = f"{prefix}:"
    return text if text.startswith(token) else f"{token}{text}"


@dataclass
class Step:
    """Single atomic operation step within a `Task`."""

    name: str
    duration: float
    safe_point_after: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.duration = float(self.duration)
        if not math.isfinite(self.duration) or self.duration < 0.0:
            raise ValueError(f"Step duration must be finite and >= 0, got {self.duration!r}")


@dataclass
class Task:
    """Unified multi-step work unit dispatched through `StaffPool`."""

    task_id: str
    kind: str
    base_prio: int
    steps: list[Step]
    priority_class: int | None = None
    i: int = 0
    t_enq: float = 0.0
    remaining: float | None = None
    cancelled: bool = False
    entity: Any = None
    on_step_complete: Callable[[Task, Step, float], None] | None = None
    on_done: Callable[[Task, float], None] | None = None
    on_start: Callable[[Task, float], None] | None = None
    should_skip_step: Callable[[Task, Step], bool] | None = None

    def __post_init__(self) -> None:
        if self.kind not in VALID_TASK_KINDS:
            raise ValueError(
                f"Invalid task kind {self.kind!r}; expected one of {sorted(VALID_TASK_KINDS)}"
            )
        if self.i < 0:
            raise ValueError(f"Task step index i must be >= 0, got {self.i}")
        if self.priority_class is not None and (
            isinstance(self.priority_class, bool) or not 0 <= int(self.priority_class) <= 5
        ):
            raise ValueError(
                f"Task priority_class must be an integer in [0, 5], got {self.priority_class!r}"
            )
        if self.remaining is not None and (
            not math.isfinite(self.remaining) or self.remaining < 0.0
        ):
            raise ValueError(f"Task remaining must be finite and >= 0, got {self.remaining!r}")

    @property
    def current_step(self) -> Step | None:
        """Return the current pending step, or None if all steps are complete."""
        if 0 <= self.i < len(self.steps):
            return self.steps[self.i]
        return None

    @property
    def is_finished(self) -> bool:
        """Return True when all steps of the task have completed."""
        return self.i >= len(self.steps)

    @property
    def total_duration(self) -> float:
        """Return nominal sum of step durations in seconds."""
        return sum(step.duration for step in self.steps)


@dataclass
class Customer:
    """Customer visit entity backed by `CUSTOMER_TRANSITIONS` FSM."""

    customer_id: int
    arrival_time: float = 0.0
    entity_id: str = ""
    visit_type: str = "pickup"
    order_ids: list[str] = field(default_factory=list)
    n_parcels: int = 1
    service_durations: dict[str, float] = field(default_factory=dict)
    patience_queue: float = math.inf
    patience_delivery: float = math.inf
    wants_fitting: bool = False
    will_refuse: bool = False
    will_retry: bool = False
    is_not_ready: bool = False
    t_enq_1: float | None = None
    t_start_1: float | None = None
    t_end_1: float | None = None
    t_enq_2: float | None = None
    t_start_2: float | None = None
    t_end_2: float | None = None
    t_wait_start: float | None = None
    t_wait_end: float | None = None
    t_exit: float | None = None
    trace_logger: TraceLogger | None = field(default=None, repr=False)
    fsm: FSM = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.visit_type not in VALID_VISIT_TYPES:
            raise ValueError(
                f"Invalid visit_type {self.visit_type!r}; expected one of {sorted(VALID_VISIT_TYPES)}"
            )
        if not self.entity_id:
            self.entity_id = f"C:{self.customer_id}"
        self.fsm = FSM(
            entity_id=self.entity_id,
            initial_state=CUSTOMER_INITIAL_STATE,
            transitions=CUSTOMER_TRANSITIONS,
            trace_logger=self.trace_logger,
            default_station="queue",
        )

    @property
    def state(self) -> str:
        """Return current FSM state of the customer."""
        return self.fsm.state

    def can_trigger(self, event: str) -> bool:
        """Return True iff `event` is legal in the customer's current state."""
        return self.fsm.can_trigger(event)

    def transition(
        self,
        event: str,
        t: float,
        station: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> str:
        """Execute a customer FSM transition and record it in the trace logger."""
        return self.fsm.trigger(event=event, t=t, station=station, meta=meta)


@dataclass
class Parcel:
    """Individual parcel within a multi-parcel `Order` (foundation for Stage 7/8)."""

    parcel_id: str
    order_id: str
    entity_id: str = ""
    created_at: float = 0.0
    arrived_at: float | None = None
    ready_at: float | None = None
    shelved_at: float | None = None
    ready_event: simpy.Event | None = None
    in_overflow: bool = False
    shipment_id: str | None = None
    scan_duration: float = 0.0
    shelve_duration: float = 0.0
    trace_logger: TraceLogger | None = field(default=None, repr=False)
    fsm: FSM = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.entity_id:
            self.entity_id = _prefixed_id(self.parcel_id, "P")
        self.fsm = FSM(
            entity_id=self.entity_id,
            initial_state=ORDER_INITIAL_STATE,
            transitions=ORDER_TRANSITIONS,
            trace_logger=self.trace_logger,
            default_station="dock",
        )

    @property
    def state(self) -> str:
        """Return current FSM state of the parcel."""
        return self.fsm.state

    @property
    def dock_to_ready(self) -> float | None:
        """Return elapsed time from dock arrival to `ready_event`, or None."""
        if self.arrived_at is None or self.ready_at is None:
            return None
        return float(self.ready_at) - float(self.arrived_at)

    @property
    def dock_to_stock(self) -> float | None:
        """Return elapsed time from dock arrival to `SHELVED`, or None."""
        if self.arrived_at is None or self.shelved_at is None:
            return None
        return float(self.shelved_at) - float(self.arrived_at)

    def can_trigger(self, event: str) -> bool:
        """Return True iff `event` is legal in the parcel's current state."""
        return self.fsm.can_trigger(event)

    def transition(
        self,
        event: str,
        t: float,
        station: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> str:
        """Execute a parcel FSM transition and record it in the trace logger."""
        return self.fsm.trigger(event=event, t=t, station=station, meta=meta)


@dataclass
class Order:
    """Order entity backed by `ORDER_TRANSITIONS` FSM."""

    order_id: str
    parcel_count: int = 1
    created_at: float = 0.0
    arrived_at: float | None = None
    ready_at: float | None = None
    shelved_at: float | None = None
    ready_event: simpy.Event | None = None
    in_overflow: bool = False
    entity_id: str = ""
    shipment_id: str | None = None
    customer_id: int | None = None
    order_index: int = 0
    parcels: list[Parcel] = field(default_factory=list)
    trace_logger: TraceLogger | None = field(default=None, repr=False)
    fsm: FSM = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.parcel_count < 1:
            raise ValueError(f"Order parcel_count must be >= 1, got {self.parcel_count}")
        self.order_id = str(self.order_id)
        if not self.entity_id:
            self.entity_id = _prefixed_id(self.order_id, "O")
        self.fsm = FSM(
            entity_id=self.entity_id,
            initial_state=ORDER_INITIAL_STATE,
            transitions=ORDER_TRANSITIONS,
            trace_logger=self.trace_logger,
            default_station="dock",
        )

    @property
    def state(self) -> str:
        """Return current FSM state of the order."""
        return self.fsm.state

    @property
    def dock_to_ready(self) -> float | None:
        """Return elapsed time from dock arrival to order `ready_event`, or None."""
        if self.arrived_at is None or self.ready_at is None:
            return None
        return float(self.ready_at) - float(self.arrived_at)

    @property
    def dock_to_stock(self) -> float | None:
        """Return elapsed time from dock arrival to all parcels `SHELVED`, or None."""
        if self.arrived_at is None or self.shelved_at is None:
            return None
        return float(self.shelved_at) - float(self.arrived_at)

    def can_trigger(self, event: str) -> bool:
        """Return True iff `event` is legal in the order's current state."""
        return self.fsm.can_trigger(event)

    def transition(
        self,
        event: str,
        t: float,
        station: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> str:
        """Execute an order FSM transition and record it in the trace logger."""
        return self.fsm.trigger(event=event, t=t, station=station, meta=meta)


@dataclass
class Shipment:
    """Delivery or outbound shipment entity backed by `SHIPMENT_TRANSITIONS` FSM."""

    shipment_id: str
    scheduled_arrival: float = 0.0
    actual_arrival: float | None = None
    order_ids: list[str] = field(default_factory=list)
    entity_id: str = ""
    flight_id: str = ""
    is_outbound: bool = False
    cutoff_time: float = 0.0
    departure_time: float = 0.0
    delay_sec: float = 0.0
    cancelled: bool = False
    unload_duration: float = 0.0
    outbound_prep_duration: float = 0.0
    day_index: int = 0
    shipment_index: int = 0
    trace_logger: TraceLogger | None = field(default=None, repr=False)
    fsm: FSM = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.shipment_id = str(self.shipment_id)
        if not self.entity_id:
            self.entity_id = _prefixed_id(self.shipment_id, "S")
        self.fsm = FSM(
            entity_id=self.entity_id,
            initial_state=SHIPMENT_INITIAL_STATE,
            transitions=SHIPMENT_TRANSITIONS,
            trace_logger=self.trace_logger,
            default_station="dock",
        )

    @property
    def state(self) -> str:
        """Return current FSM state of the shipment."""
        return self.fsm.state

    def can_trigger(self, event: str) -> bool:
        """Return True iff `event` is legal in the shipment's current state."""
        return self.fsm.can_trigger(event)

    def transition(
        self,
        event: str,
        t: float,
        station: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> str:
        """Execute a shipment FSM transition and record it in the trace logger."""
        return self.fsm.trigger(event=event, t=t, station=station, meta=meta)
