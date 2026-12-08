"""Positive and negative tests for all 4 FSMs and TraceLogger determinism."""

from __future__ import annotations

import json

import numpy as np
import pytest

from pvzsim.core.fsm import (
    CUSTOMER_INITIAL_STATE,
    CUSTOMER_TRANSITIONS,
    EMPLOYEE_INITIAL_STATE,
    EMPLOYEE_TRANSITIONS,
    FSM,
    IllegalTransitionError,
    ORDER_INITIAL_STATE,
    ORDER_TRANSITIONS,
    SHIPMENT_INITIAL_STATE,
    SHIPMENT_TRANSITIONS,
)
from pvzsim.runtime.trace import (
    AGGREGATE_KINDS,
    TraceEvent,
    TraceLogger,
    VALID_KINDS,
    VALID_LEVELS,
)


def _run_events(fsm: FSM, steps: list[tuple[str, float, str]]) -> None:
    for event, t, expected_state in steps:
        assert fsm.can_trigger(event)
        new_state = fsm.trigger(event, t=t)
        assert new_state == expected_state
        assert fsm.state == expected_state


def test_order_fsm_happy_and_alternate_paths() -> None:
    logger = TraceLogger(level="full")

    # Standard shelved handover
    o1 = FSM("O:1", ORDER_INITIAL_STATE, ORDER_TRANSITIONS, trace_logger=logger, default_station="dock")
    _run_events(
        o1,
        [
            ("arrive_at_dock", 10.0, "AT_DOCK"),
            ("start_receiving", 20.0, "RECEIVING"),
            ("scan_complete", 34.0, "ACCEPTED"),
            ("shelve", 52.0, "SHELVED"),
            ("reserve_for_handout", 100.0, "RESERVED_FOR_HANDOUT"),
            ("handover", 120.0, "HANDED_OVER"),
        ],
    )

    # notify_at == "scan" & refusal -> return to warehouse
    o2 = FSM("O:2", ORDER_INITIAL_STATE, ORDER_TRANSITIONS, trace_logger=logger)
    _run_events(
        o2,
        [
            ("arrive_at_dock", 10.0, "AT_DOCK"),
            ("start_receiving", 20.0, "RECEIVING"),
            ("scan_complete", 34.0, "ACCEPTED"),
            ("reserve_for_handout", 40.0, "RESERVED_FOR_HANDOUT"),
            ("refuse", 80.0, "REFUSED"),
            ("move_to_return", 90.0, "RETURN_TO_WH"),
            ("return_shipment", 500.0, "RETURNED_TO_WH"),
        ],
    )

    # hot_pick + release_reservation + expiry
    o3 = FSM("O:3", ORDER_INITIAL_STATE, ORDER_TRANSITIONS)
    _run_events(
        o3,
        [
            ("arrive_at_dock", 10.0, "AT_DOCK"),
            ("reserve_for_handout", 15.0, "RESERVED_FOR_HANDOUT"),
            ("release_reservation", 20.0, "SHELVED"),
            ("expire", 604800.0, "EXPIRED"),
            ("move_to_return", 604810.0, "RETURN_TO_WH"),
        ],
    )

    # PARTIAL overflow directly from ACCEPTED
    o4 = FSM("O:4", ORDER_INITIAL_STATE, ORDER_TRANSITIONS)
    _run_events(
        o4,
        [
            ("arrive_at_dock", 1.0, "AT_DOCK"),
            ("start_receiving", 2.0, "RECEIVING"),
            ("scan_complete", 3.0, "ACCEPTED"),
            ("overflow_return", 4.0, "RETURN_TO_WH"),
        ],
    )

    assert len(logger.events) == 13
    assert logger.events[0].kind == "fsm"
    assert logger.events[0].ent == "O:1"
    assert logger.events[0].data == {"from": "IN_TRANSIT", "to": "AT_DOCK", "event": "arrive_at_dock"}


def test_customer_fsm_paths() -> None:
    logger = TraceLogger(level="full")

    # Balk
    c_balk = FSM("C:1", CUSTOMER_INITIAL_STATE, CUSTOMER_TRANSITIONS, trace_logger=logger, default_station="queue")
    _run_events(c_balk, [("balk", 1.0, "BALKED")])

    # Queue renege
    c_ren = FSM("C:2", CUSTOMER_INITIAL_STATE, CUSTOMER_TRANSITIONS, trace_logger=logger)
    _run_events(c_ren, [("enqueue_1", 2.0, "QUEUED_1"), ("renege", 120.0, "ABANDONED_QUEUE")])

    # Fitting + Session 2 handover
    c_fit = FSM("C:3", CUSTOMER_INITIAL_STATE, CUSTOMER_TRANSITIONS, trace_logger=logger)
    _run_events(
        c_fit,
        [
            ("enqueue_1", 10.0, "QUEUED_1"),
            ("start_service_1", 20.0, "AT_COUNTER_1"),
            ("start_fitting", 65.0, "FITTING"),
            ("finish_fitting", 305.0, "QUEUED_2"),
            ("start_service_2", 315.0, "AT_COUNTER_2"),
            ("complete_handover", 335.0, "DONE"),
        ],
    )

    # Waiting delivery -> delivery_ready -> session 2 return
    c_wait = FSM("C:4", CUSTOMER_INITIAL_STATE, CUSTOMER_TRANSITIONS)
    _run_events(
        c_wait,
        [
            ("enqueue_1", 1.0, "QUEUED_1"),
            ("start_service_1", 2.0, "AT_COUNTER_1"),
            ("wait_delivery", 3.0, "WAITING_DELIVERY"),
            ("delivery_ready", 100.0, "QUEUED_2"),
            ("start_service_2", 105.0, "AT_COUNTER_2"),
            ("complete_return", 200.0, "DONE"),
        ],
    )

    # Other terminal branches
    c_wait_ren = FSM("C:5", CUSTOMER_INITIAL_STATE, CUSTOMER_TRANSITIONS)
    _run_events(
        c_wait_ren,
        [
            ("enqueue_1", 1.0, "QUEUED_1"),
            ("start_service_1", 2.0, "AT_COUNTER_1"),
            ("split_and_wait", 3.0, "WAITING_DELIVERY"),
            ("renege_wait", 50.0, "ABANDONED_WAIT"),
        ],
    )

    c_wait_close = FSM("C:6", CUSTOMER_INITIAL_STATE, CUSTOMER_TRANSITIONS)
    _run_events(
        c_wait_close,
        [
            ("enqueue_1", 1.0, "QUEUED_1"),
            ("start_service_1", 2.0, "AT_COUNTER_1"),
            ("wait_delivery", 3.0, "WAITING_DELIVERY"),
            ("close", 43200.0, "LEFT_AT_CLOSE"),
        ],
    )

    c_nr = FSM("C:7", CUSTOMER_INITIAL_STATE, CUSTOMER_TRANSITIONS)
    _run_events(
        c_nr,
        [
            ("enqueue_1", 1.0, "QUEUED_1"),
            ("start_service_1", 2.0, "AT_COUNTER_1"),
            ("leave_not_ready", 3.0, "LEFT_NOT_READY"),
        ],
    )


def test_employee_fsm_paths() -> None:
    emp = FSM("E:1", EMPLOYEE_INITIAL_STATE, EMPLOYEE_TRANSITIONS)
    _run_events(
        emp,
        [
            ("start_shift", 32400.0, "ON_SHIFT"),
            ("ready", 32400.0, "IDLE"),
            ("start_serving", 32500.0, "SERVING_SESSION"),
            ("finish_task", 32560.0, "IDLE"),
            ("start_receiving", 32600.0, "RECEIVING_SHIPMENT"),
            ("yield_safe_point", 32630.0, "IDLE"),
            ("start_shelving", 32700.0, "SHELVING"),
            ("preempt", 32710.0, "SUSPENDED"),
            ("resume_shelving", 32800.0, "SHELVING"),
            ("finish_task", 32850.0, "IDLE"),
            ("start_returns", 32900.0, "PREPARING_RETURNS"),
            ("finish_task", 33200.0, "IDLE"),
            ("start_admin", 33300.0, "ADMIN"),
            ("finish_task", 33400.0, "IDLE"),
            ("start_break", 46800.0, "ON_BREAK"),
            ("end_break", 48600.0, "IDLE"),
            ("end_shift", 75600.0, "OFF_SHIFT"),
        ],
    )


def test_shipment_fsm_paths() -> None:
    s1 = FSM("S:1", SHIPMENT_INITIAL_STATE, SHIPMENT_TRANSITIONS)
    _run_events(
        s1,
        [
            ("depart", 28800.0, "DEPARTED"),
            ("delay", 36000.0, "DELAYED"),
            ("arrive", 37200.0, "ARRIVED"),
            ("start_unloading", 37210.0, "UNLOADING"),
            ("finish_processing", 38500.0, "PROCESSED"),
        ],
    )

    s2 = FSM("S:2", SHIPMENT_INITIAL_STATE, SHIPMENT_TRANSITIONS)
    _run_events(s2, [("cancel", 28800.0, "CANCELLED")])


@pytest.mark.parametrize(
    ("initial", "table", "illegal_event"),
    [
        (ORDER_INITIAL_STATE, ORDER_TRANSITIONS, "shelve"),
        ("HANDED_OVER", ORDER_TRANSITIONS, "handover"),
        (CUSTOMER_INITIAL_STATE, CUSTOMER_TRANSITIONS, "complete_handover"),
        ("BALKED", CUSTOMER_TRANSITIONS, "enqueue_1"),
        (EMPLOYEE_INITIAL_STATE, EMPLOYEE_TRANSITIONS, "start_serving"),
        ("IDLE", EMPLOYEE_TRANSITIONS, "end_break"),
        (SHIPMENT_INITIAL_STATE, SHIPMENT_TRANSITIONS, "arrive"),
        ("PROCESSED", SHIPMENT_TRANSITIONS, "cancel"),
    ],
)
def test_illegal_transitions_raise_and_do_not_log(
    initial: str,
    table,
    illegal_event: str,
) -> None:
    logger = TraceLogger(level="full")
    fsm = FSM("X:1", initial, table, trace_logger=logger)
    assert not fsm.can_trigger(illegal_event)

    with pytest.raises(IllegalTransitionError):
        fsm.trigger(illegal_event, t=10.0)

    assert fsm.state == initial
    assert logger.events == []


def test_trace_logger_levels_and_validation() -> None:
    assert VALID_LEVELS == frozenset({"off", "aggregates", "full"})
    assert len(VALID_KINDS) == 10

    with pytest.raises(ValueError):
        TraceLogger(level="verbose")

    # "off" level validates kind and performs a fast no-op
    off_logger = TraceLogger(level="off")
    off_logger.log(1.0, "spawn", "C:1", "entry", {"x": 1})
    assert off_logger.events == []
    with pytest.raises(ValueError):
        off_logger.log(1.0, "unknown_kind", "C:1", "entry")

    # "aggregates" keeps only AGGREGATE_KINDS
    agg_logger = TraceLogger(level="aggregates")
    for idx, kind in enumerate(sorted(VALID_KINDS)):
        agg_logger.log(float(idx), kind, "E:1", "counter", {"idx": idx})
    recorded_kinds = {ev.kind for ev in agg_logger.events}
    assert recorded_kinds == AGGREGATE_KINDS

    # "full" stores all kinds, validates finite t, returns shallow copy, supports clear()
    full_logger = TraceLogger(level="full")
    with pytest.raises(ValueError):
        full_logger.log(float("nan"), "spawn", "C:1", "entry")
    full_logger.log(-0.0, "spawn", "C:1", "entry", {"val": np.float64(-0.0), "n": np.int64(2)})
    events_copy = full_logger.events
    assert len(events_copy) == 1
    assert isinstance(events_copy[0], TraceEvent)
    assert events_copy[0].t == 0.0
    assert events_copy[0].data == {"val": 0.0, "n": 2}
    events_copy.clear()
    assert len(full_logger.events) == 1

    full_logger.clear()
    assert full_logger.events == []


def test_trace_logger_digest_cross_process_and_sensitivity(
    run_python_with_hashseed,
) -> None:
    script = (
        "import json; "
        "from pvzsim.runtime.trace import TraceLogger; "
        "from pvzsim.core.fsm import FSM, ORDER_INITIAL_STATE, ORDER_TRANSITIONS, CUSTOMER_INITIAL_STATE, CUSTOMER_TRANSITIONS; "
        "tl = TraceLogger(level='full'); "
        "tl.log(0.0, 'spawn', 'O:1', 'dock', {'parcels': 2}); "
        "o = FSM('O:1', ORDER_INITIAL_STATE, ORDER_TRANSITIONS, trace_logger=tl, default_station='dock'); "
        "o.trigger('arrive_at_dock', 100.0); "
        "o.trigger('start_receiving', 110.0); "
        "o.trigger('scan_complete', 124.0); "
        "o.trigger('shelve', 142.0, station='shelves'); "
        "c = FSM('C:1', CUSTOMER_INITIAL_STATE, CUSTOMER_TRANSITIONS, trace_logger=tl, default_station='queue'); "
        "c.trigger('enqueue_1', 200.0); "
        "c.trigger('start_service_1', 215.0, station='counter', meta={'emp': 'E1'}); "
        "c.trigger('complete_handover', 250.0, station='counter'); "
        "tl.log(250.0, 'end', 'C:1', 'exit', {'ok': True}); "
        "print(json.dumps({'digest': tl.digest(), 'len': len(tl.events), 'hash': hash('O:1')}))"
    )

    p1 = json.loads(run_python_with_hashseed(script, "1"))
    p2 = json.loads(run_python_with_hashseed(script, "999999"))

    assert p1["hash"] != p2["hash"]
    assert p1["len"] == p2["len"] == 9
    assert len(p1["digest"]) == 64
    assert p1["digest"] == p2["digest"]

    # Digest changes when trace content changes
    tl_a = TraceLogger(level="full")
    tl_b = TraceLogger(level="full")
    tl_a.log(10.0, "spawn", "C:1", "entry", {"k": 1})
    tl_b.log(10.0, "spawn", "C:1", "entry", {"k": 2})
    assert tl_a.digest() != tl_b.digest()

    tl_c = TraceLogger(level="full")
    tl_c.log(10.5, "spawn", "C:1", "entry", {"k": 1})
    assert tl_a.digest() != tl_c.digest()
