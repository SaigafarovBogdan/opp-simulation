"""Stage 14 tests: hot_pick mechanics, staff breaks, and benchmarks.py fixes."""

from __future__ import annotations

import math

import numpy as np
import pytest
import simpy

from pvzsim.experiments.benchmarks import solve_kleinrock_aging, solve_mt_g_infinity
from pvzsim.model.config import (
    SECONDS_PER_DAY,
    SECONDS_PER_HOUR,
    DistConfig,
    EmployeeConfig,
    FlightSchedule,
    LogisticsConfig,
    ScenarioConfig,
    ShiftInterval,
)
from pvzsim.model.entities import Order
from pvzsim.model.storage import Storage
from pvzsim.runtime.engine import run
from pvzsim.runtime.trace import TraceEvent


def _make_base_mode_b(
    *,
    horizon_days: float = 1.0,
    open_sec: float = 9.0 * SECONDS_PER_HOUR,
    close_sec: float = 21.0 * SECONDS_PER_HOUR,
    employees: list[EmployeeConfig] | None = None,
    dispatch_policy: str = "non_preemptive_steps",
    flights: list[FlightSchedule] | None = None,
    hot_pick: bool = False,
    hot_pick_penalty_sec: float = 60.0,
    notify_at: str = "shelve",
    K_s: int = 50,
    overflow_policy: str = "BLOCK",
    p_fitting: float = 0.0,
    p_early_visit: float = 0.0,
    unload_mean: float = 10.0,
    scan_mean: float = 10.0,
    shelve_mean: float = 10.0,
    identify_mean: float = 10.0,
    search_mean: float = 20.0,
    handover_mean: float = 15.0,
    fitting_mean: float = 60.0,
    queue_patience_mean: float = 1e9,
) -> ScenarioConfig:
    cfg = ScenarioConfig.default_ozon()
    cfg.general.mode = "endogenous_B"
    cfg.general.horizon_days = horizon_days
    cfg.general.warmup_days = 0.0

    cfg.arrivals.breaks_sec = [0.0, SECONDS_PER_DAY]
    cfg.arrivals.rates_visit_per_sec = [1.0 / SECONDS_PER_HOUR]
    cfg.arrivals.rates_order_per_sec = [0.0]
    cfg.arrivals.weekday_mults = [1.0]
    cfg.arrivals.promo_mults = [1.0]
    cfg.arrivals.cox_cv = 0.0
    cfg.arrivals.return_only_share = 0.0
    cfg.arrivals.p_early_visit = p_early_visit
    cfg.arrivals.parcels_per_order_pmf = {1: 1.0}
    cfg.arrivals.visit_lag_days_pmf = {0: 1.0}

    cfg.operations.identify = DistConfig(family="det", mean=identify_mean, scv=0.0)
    cfg.operations.search = DistConfig(family="det", mean=search_mean, scv=0.0)
    cfg.operations.handover = DistConfig(family="det", mean=handover_mean, scv=0.0)
    cfg.operations.fitting = DistConfig(family="det", mean=fitting_mean, scv=0.0)
    cfg.operations.return_process = DistConfig(family="det", mean=20.0, scv=0.0)
    cfg.operations.unload = DistConfig(family="det", mean=unload_mean, scv=0.0)
    cfg.operations.scan = DistConfig(family="det", mean=scan_mean, scv=0.0)
    cfg.operations.shelve = DistConfig(family="det", mean=shelve_mean, scv=0.0)
    cfg.operations.outbound_prep = DistConfig(family="det", mean=10.0, scv=0.0)
    cfg.operations.admin = DistConfig(family="det", mean=10.0, scv=0.0)

    cfg.customer.K_q = 50
    cfg.customer.balk_gamma = 2.0
    cfg.customer.queue_patience = DistConfig(family="det", mean=queue_patience_mean, scv=0.0)
    cfg.customer.delivery_patience = DistConfig(family="det", mean=1e9, scv=0.0)
    cfg.customer.wait_policy = "informed"
    cfg.customer.eta_max_wait_sec = 0.0
    cfg.customer.p_fitting = p_fitting
    cfg.customer.p_refusal = 0.0
    cfg.customer.p_retry = 0.0

    if employees is None:
        employees = [
            EmployeeConfig(
                emp_id="E1",
                name="Op 1",
                shifts=[ShiftInterval(start_sec=open_sec, end_sec=close_sec)],
            )
        ]
    cfg.staff.employees = employees
    cfg.staff.dispatch_policy = dispatch_policy

    cfg.logistics.delay_dist = DistConfig(family="det", mean=0.0, scv=0.0)
    cfg.logistics.p_cancel = 0.0
    cfg.logistics.notify_at = notify_at
    cfg.logistics.hot_pick = hot_pick
    cfg.logistics.hot_pick_penalty_sec = hot_pick_penalty_sec
    cfg.logistics.K_s = K_s
    cfg.logistics.overflow_policy = overflow_policy
    cfg.logistics.initial_stock_mode = "empty"
    cfg.logistics.initial_stock_count = 0
    if flights is not None:
        cfg.logistics.flights = flights
    return cfg


# ---------------------------------------------------------------------------
# 1. hot_pick mechanics, race conditions, penalty scope, and release_reservation
# ---------------------------------------------------------------------------


def test_hot_pick_vs_disabled_and_penalty_only_for_at_dock() -> None:
    """hot_pick=True serves AT_DOCK parcels immediately with penalty; SHELVED/ACCEPTED have no penalty."""
    # Flight at 10:00 with long unload (1800s) so parcel stays AT_DOCK when early customer visits (~10:00-10:30).
    flights = [
        FlightSchedule(flight_id="F1", arrival_sec=10.0 * 3600, cutoff_sec=8.0 * 3600, is_outbound=False),
    ]
    cfg_off = _make_base_mode_b(
        flights=flights,
        hot_pick=False,
        hot_pick_penalty_sec=75.0,
        p_early_visit=1.0,
        unload_mean=1800.0,
        scan_mean=30.0,
        shelve_mean=30.0,
        identify_mean=10.0,
        search_mean=20.0,
        handover_mean=15.0,
    )
    cfg_on = _make_base_mode_b(
        flights=flights,
        hot_pick=True,
        hot_pick_penalty_sec=75.0,
        p_early_visit=1.0,
        unload_mean=1800.0,
        scan_mean=30.0,
        shelve_mean=30.0,
        identify_mean=10.0,
        search_mean=20.0,
        handover_mean=15.0,
    )

    # Order created at 07:00 -> F1 arrives 10:00 -> early visit in [10:00, 10:30]
    res_off = run(cfg_off, seed=11, rep=0, order_times=[7.0 * 3600])
    res_on = run(cfg_on, seed=11, rep=0, order_times=[7.0 * 3600])

    assert res_off.order_conservation_ok is True
    assert res_on.order_conservation_ok is True
    assert res_off.instant_fill_rate_visit == pytest.approx(0.0)
    assert res_off.not_ready_count == 1
    assert res_off.served_count == 0

    assert res_on.instant_fill_rate_visit == pytest.approx(1.0)
    assert res_on.instant_fill_rate_parcel == pytest.approx(1.0)
    assert res_on.not_ready_count == 0
    assert res_on.served_count == 1
    # Service duration = identify(10) + search(20) + hot_pick_penalty(75) + handover(15) = 120s
    assert res_on.service_total_mean == pytest.approx(120.0)

    # Now test SHELVED parcel with hot_pick=True: NO hot_pick_penalty_sec added!
    cfg_shelved = _make_base_mode_b(
        flights=flights,
        hot_pick=True,
        hot_pick_penalty_sec=75.0,
        p_early_visit=0.0,  # visits after shelving
        unload_mean=10.0,
        scan_mean=10.0,
        shelve_mean=10.0,
        identify_mean=10.0,
        search_mean=20.0,
        handover_mean=15.0,
    )
    res_shelved = run(cfg_shelved, seed=12, rep=0, order_times=[7.0 * 3600])
    assert res_shelved.served_count == 1
    assert res_shelved.service_total_mean == pytest.approx(45.0)  # 10 + 20 + 15

    # Test ACCEPTED parcel (notify_at="scan") with hot_pick=True: NO hot_pick_penalty_sec added!
    cfg_acc = _make_base_mode_b(
        flights=flights,
        hot_pick=True,
        hot_pick_penalty_sec=75.0,
        notify_at="scan",
        p_early_visit=0.0,
        unload_mean=10.0,
        scan_mean=10.0,
        shelve_mean=1800.0,  # stays ACCEPTED for a while, customer arrives while ACCEPTED
        identify_mean=10.0,
        search_mean=20.0,
        handover_mean=15.0,
    )
    # Force customer visit shortly after scan completes (10:00:20) while parcel is ACCEPTED
    cfg_acc.arrivals.breaks_sec = [10.02 * 3600, 10.05 * 3600]
    cfg_acc.arrivals.rates_visit_per_sec = [1.0 / 3600.0]
    res_acc = run(cfg_acc, seed=13, rep=0, order_times=[7.0 * 3600])
    assert res_acc.served_count == 1
    assert res_acc.service_total_mean == pytest.approx(45.0)


@pytest.mark.parametrize("dispatch_policy", ["non_preemptive_steps", "preemptive_resume"])
def test_hot_pick_race_with_receive_skips_scan_and_processes_shipment(dispatch_policy: str) -> None:
    """When a parcel is hot-picked before its SCAN step runs, SCAN duration is skipped and Shipment -> PROCESSED."""
    flights = [
        FlightSchedule(flight_id="F1", arrival_sec=10.0 * 3600, cutoff_sec=8.0 * 3600, is_outbound=False),
    ]
    cfg = _make_base_mode_b(
        flights=flights,
        hot_pick=True,
        hot_pick_penalty_sec=30.0,
        dispatch_policy=dispatch_policy,
        p_early_visit=1.0,
        unload_mean=20.0,
        scan_mean=100.0,
        shelve_mean=15.0,
        identify_mean=5.0,
        search_mean=10.0,
        handover_mean=10.0,
    )
    # Constrain early visit window to [10:00:05, 10:00:15] (while UNLOAD or first SCAN is active!)
    cfg.arrivals.breaks_sec = [10.0 * 3600 + 5.0, 10.0 * 3600 + 15.0]
    cfg.arrivals.rates_visit_per_sec = [1.0 / 3600.0]

    # Single parcel order: after UNLOAD (or during SCAN under PR), customer hot-picks it -> 0 SCAN time spent!
    res = run(cfg, seed=21, rep=0, trace_level="full", order_times=[7.0 * 3600])
    assert res.order_conservation_ok is True
    assert res.little_dock_diff_full < 1e-6
    assert res.little_shelf_diff_full < 1e-6
    assert res.served_count == 1
    assert res.order_state_counts.get("HANDED_OVER", 0) == 1
    # Receiving time must NOT include the 100s scan of the already hot-picked parcel
    recv_time = res.staff_time_by_state.get("RECEIVING_SHIPMENT", 0.0)
    assert recv_time < 50.0  # only UNLOAD (20s) + at most <= 15s partial scan under PR

    # Verify Shipment transitioned to PROCESSED in trace
    assert res.trace_events is not None
    assert any(
        ev.kind == "fsm" and ev.ent.startswith("S:F1:") and ev.data.get("to") == "PROCESSED"
        for ev in res.trace_events
    )


def test_hot_pick_race_with_two_parcels_only_scans_remaining_parcel() -> None:
    """With 2 orders on F1, hot-picking order 1 skips its SCAN(100s) and scans only order 2(100s)."""
    flights = [
        FlightSchedule(flight_id="F1", arrival_sec=10.0 * 3600, cutoff_sec=8.0 * 3600, is_outbound=False),
    ]
    cfg = _make_base_mode_b(
        flights=flights,
        hot_pick=True,
        hot_pick_penalty_sec=20.0,
        dispatch_policy="non_preemptive_steps",
        p_early_visit=0.0,
        unload_mean=30.0,
        scan_mean=100.0,
        shelve_mean=10.0,
        identify_mean=5.0,
        search_mean=10.0,
        handover_mean=10.0,
    )
    # Order 1 gets early visit during UNLOAD [10:00, 10:00:30]; order 2 visits later after shelve.
    # Use p_early_visit=1.0 with breaks=[10:00:05, 10:00:15] so both early visits happen during UNLOAD:
    # wait - let's test 2 orders where order 1 is hot-picked and order 2 is NOT early!
    # Even simpler: p_early_visit=0.5 with seed check, OR test via 10s scan + 1 early visit:
    # Let's check with p_early_visit=1.0 on 2 orders? If both are hot-picked, recv_time == 30s.
    # Let's verify exact deterministic 1-hot-picked + 1-scanned using seed where one is early and one isn't,
    # or explicit simulation check:
    cfg.arrivals.p_early_visit = 0.5
    cfg.arrivals.breaks_sec = [10.0 * 3600 + 5.0, 10.0 * 3600 + 15.0]
    cfg.arrivals.rates_visit_per_sec = [1.0 / 3600.0]

    # Pick a seed where order 0 is early (hot-picked before SCAN) and order 1 is not early (scanned + shelved)
    chosen_seed = None
    for s in range(50):
        r = run(cfg, seed=s, rep=0, order_times=[7.0 * 3600, 7.5 * 3600])
        if (
            r.served_count == 2
            and math.isclose(r.staff_time_by_state.get("RECEIVING_SHIPMENT", 0.0), 130.0, abs_tol=1e-6)
        ):
            chosen_seed = s
            res = r
            break
    assert chosen_seed is not None
    # Exactly 1 UNLOAD (30s) + 1 SCAN (100s) = 130s (instead of 230s!) and 1 SHELVE (10s)
    assert res.staff_time_by_state["RECEIVING_SHIPMENT"] == pytest.approx(130.0)
    assert res.staff_time_by_state["SHELVING"] == pytest.approx(10.0)


@pytest.mark.parametrize("overflow_policy", ["BLOCK", "PARTIAL", "OVERFLOW_ZONE"])
def test_storage_release_reservation_from_hot_pick_respects_ks(overflow_policy: str) -> None:
    """Releasing a hot_pick reservation when shelves are full never violates I_shelf <= K_s."""
    env = simpy.Environment()
    cfg = LogisticsConfig(
        K_s=1,
        K_ret=10,
        overflow_policy=overflow_policy,
        hot_pick=True,
        hot_pick_penalty_sec=30.0,
    )
    storage = Storage(env, cfg)

    o_fill = Order("O_FILL")
    storage.arrive_at_dock(o_fill, now=0.0)
    storage.start_receiving(o_fill, now=1.0)
    storage.complete_scan(o_fill, now=2.0)
    assert storage.try_shelve(o_fill, now=3.0) is True
    assert storage.shelf_count == 1

    o_hot = Order("O_HOT")
    storage.arrive_at_dock(o_hot, now=5.0)
    assert storage.reserve_for_handout(o_hot, now=6.0) is True
    assert o_hot.state == "RESERVED_FOR_HANDOUT"
    assert storage.dock_count == 0
    assert storage.reserved_count == 1

    assert storage.release_reservation(o_hot, now=10.0) is True
    assert storage.reserved_count == 0
    assert storage.shelf_count <= cfg.K_s

    if overflow_policy == "BLOCK":
        assert o_hot.state == "ACCEPTED"
        assert storage.dock_count == 1
        assert storage.shelf_count == 1
    elif overflow_policy == "PARTIAL":
        assert o_hot.state == "RETURN_TO_WH"
        assert storage.return_count == 1
        assert storage.partial_return_count == 1
        assert storage.shelf_count == 1
    else:  # OVERFLOW_ZONE
        assert o_hot.state == "SHELVED"
        assert o_hot.in_overflow is True
        assert storage.overflow_count == 1
        assert storage.shelf_count == 1

    assert storage.little_dock_diff_full(20.0) < 1e-9
    assert storage.little_shelf_diff_full(20.0) < 1e-9


@pytest.mark.parametrize("overflow_policy", ["BLOCK", "PARTIAL"])
def test_mode_b_hot_pick_fitting_renege_when_shelf_full_preserves_ks_and_invariants(
    overflow_policy: str,
) -> None:
    """End-to-end: hot_pick -> FITTING -> QUEUED_2 renege when K_s=1 is full preserves K_s and Little's Law."""
    flights = [
        FlightSchedule(flight_id="F1", arrival_sec=10.0 * 3600, cutoff_sec=8.0 * 3600, is_outbound=False),
    ]
    cfg = _make_base_mode_b(
        flights=flights,
        hot_pick=True,
        hot_pick_penalty_sec=20.0,
        K_s=1,
        overflow_policy=overflow_policy,
        p_fitting=1.0,
        fitting_mean=300.0,
        p_early_visit=1.0,
        unload_mean=600.0,  # keeps F1 order at dock during early visit
        identify_mean=10.0,
        search_mean=10.0,
        handover_mean=10.0,
        queue_patience_mean=30.0,  # reneges in QUEUED_2 while E1 is busy!
    )
    # Seed initial stock = 1 so K_s=1 is completely full at t=0; initial order visits late at 19:00
    cfg.logistics.initial_stock_mode = "fixed"
    cfg.logistics.initial_stock_count = 1
    cfg.arrivals.breaks_sec = [10.0 * 3600 + 10.0, 10.0 * 3600 + 20.0]
    cfg.arrivals.rates_visit_per_sec = [1.0 / 3600.0]
    # Add a 400s return_only visit at 10:05 so E1 is busy when hot_pick customer finishes FITTING at ~10:05:50 -> renege!
    res = run(
        cfg,
        seed=5,
        rep=0,
        trace_level="full",
        order_times=[7.0 * 3600],
        return_visit_times=[10.0 * 3600 + 120.0],
    )
    assert res.order_conservation_ok is True
    assert res.little_queue_diff_full < 1e-6
    assert res.little_dock_diff_full < 1e-6
    assert res.little_shelf_diff_full < 1e-6
    assert res.shelf_max <= 1.0


# ---------------------------------------------------------------------------
# 2. Scheduled staff breaks
# ---------------------------------------------------------------------------


_SHIFT_START = 9.0 * SECONDS_PER_HOUR
_BREAK_START = 13.0 * SECONDS_PER_HOUR
_BREAK_END = 14.0 * SECONDS_PER_HOUR
_SHIFT_END = 21.0 * SECONDS_PER_HOUR


def _employee_with_break(
    emp_id: str = "E1", *, shift_end: float = _SHIFT_END, break_end: float = _BREAK_END
) -> EmployeeConfig:
    return EmployeeConfig(
        emp_id=emp_id,
        shifts=[ShiftInterval(_SHIFT_START, shift_end, _BREAK_START, break_end)],
    )


def _make_mode_a_break_cfg(
    employees: list[EmployeeConfig], *, queue_patience_sec: float = 60.0
) -> ScenarioConfig:
    cfg = ScenarioConfig.default_ozon()
    cfg.general.mode = "exogenous_A"
    cfg.general.horizon_days = 1.0
    cfg.general.warmup_days = 0.0
    cfg.arrivals.return_only_share = 0.0
    cfg.arrivals.p_notready = 0.0
    cfg.customer.p_fitting = 0.0
    cfg.customer.p_refusal = 0.0
    cfg.customer.balk_gamma = 1e9
    cfg.customer.queue_patience = DistConfig(family="det", mean=queue_patience_sec, scv=0.0)
    cfg.operations.identify = DistConfig(family="det", mean=10.0, scv=0.0)
    cfg.operations.search = DistConfig(family="det", mean=10.0, scv=0.0)
    cfg.operations.handover = DistConfig(family="det", mean=10.0, scv=0.0)
    cfg.staff.employees = employees
    return cfg


def _visit_spawns(events: list[TraceEvent]) -> list[TraceEvent]:
    return [ev for ev in events if ev.kind == "spawn" and ev.station == "entrance"]


def _visit_outcomes(events: list[TraceEvent]) -> list[tuple[float, str]]:
    return [
        (ev.t, ev.data["outcome"])
        for ev in events
        if ev.kind == "end" and ev.ent.startswith("C:")
    ]


def _break_transitions(events: list[TraceEvent], emp_id: str = "E1") -> list[tuple[float, str]]:
    return [
        (ev.t, ev.data["to"])
        for ev in events
        if ev.kind == "fsm"
        and ev.ent == f"E:{emp_id}"
        and "ON_BREAK" in (ev.data.get("from"), ev.data.get("to"))
    ]


def test_common_break_drains_queue_then_takes_full_break() -> None:
    """Two admitted 30-second visits finish before the break starts at 13:00:50."""
    cfg = _make_mode_a_break_cfg([_employee_with_break()])
    first, second = _BREAK_START - 10.0, _BREAK_START - 5.0
    actual_start, actual_end = _BREAK_START + 50.0, _BREAK_END + 50.0
    res = run(
        cfg,
        trace_level="full",
        arrival_times=[
            first,
            second,
            _BREAK_START,
            _BREAK_START + 10.0,
            _BREAK_START + 600.0,
            _BREAK_END,
            actual_end - 1.0,
            actual_end,
        ],
    )

    assert res.trace_events is not None
    assert [ev.t for ev in _visit_spawns(res.trace_events)] == [first, second, actual_end]
    assert _visit_outcomes(res.trace_events) == [
        (_BREAK_START + 20.0, "DONE"), (actual_start, "DONE"), (actual_end + 30.0, "DONE"),
    ]
    assert _break_transitions(res.trace_events) == [(actual_start, "ON_BREAK"), (actual_end, "IDLE")]
    assert res.arrivals_total == res.served_count == 3
    assert res.balked_count == res.reneged_count == res.left_at_close_count == 0
    assert res.p_lost == pytest.approx(0.0)
    assert res.little_queue_diff_full < 1e-6
    assert res.wq1_mean == pytest.approx(25.0 / 3.0)
    assert res.staff_time_by_state["ON_BREAK"] == pytest.approx(SECONDS_PER_HOUR)
    assert res.staff_utilization == pytest.approx(90.0 / (_SHIFT_END - _SHIFT_START - SECONDS_PER_HOUR))


def test_common_break_drain_keeps_normal_queue_patience() -> None:
    cfg = _make_mode_a_break_cfg([_employee_with_break()], queue_patience_sec=15.0)
    res = run(
        cfg,
        trace_level="full",
        arrival_times=[_BREAK_START - 10.0, _BREAK_START - 5.0, _BREAK_START],
    )

    assert res.trace_events is not None
    assert _visit_outcomes(res.trace_events) == [
        (_BREAK_START + 10.0, "ABANDONED_QUEUE"), (_BREAK_START + 20.0, "DONE"),
    ]
    assert _break_transitions(res.trace_events) == [
        (_BREAK_START + 20.0, "ON_BREAK"), (_BREAK_END + 20.0, "IDLE"),
    ]
    assert res.arrivals_total == 2
    assert res.served_count == res.reneged_count == 1
    assert res.balked_count == res.left_at_close_count == 0
    assert res.little_queue_diff_full < 1e-6


def test_common_break_waits_for_fitting_and_second_counter_session() -> None:
    cfg = _make_mode_a_break_cfg([_employee_with_break()])
    cfg.staff.c_fitting = 1
    cfg.staff.lock_staff_on_fitting = False
    cfg.customer.p_fitting = 1.0
    cfg.operations.fitting = DistConfig(family="det", mean=60.0, scv=0.0)
    arrival = _BREAK_START - 30.0
    res = run(cfg, trace_level="full", arrival_times=[arrival, _BREAK_START, _BREAK_START + 30.0])

    assert res.trace_events is not None
    [visit] = _visit_spawns(res.trace_events)
    assert visit.t == arrival
    assert [
        (ev.t, ev.data["to"])
        for ev in res.trace_events
        if ev.kind == "fsm" and ev.ent == visit.ent and ev.data["to"] in {"FITTING", "AT_COUNTER_2"}
    ] == [(_BREAK_START - 10.0, "FITTING"), (_BREAK_START + 50.0, "AT_COUNTER_2")]
    assert _visit_outcomes(res.trace_events) == [(_BREAK_START + 60.0, "DONE")]
    assert _break_transitions(res.trace_events) == [
        (_BREAK_START + 60.0, "ON_BREAK"), (_BREAK_END + 60.0, "IDLE"),
    ]
    assert res.arrivals_total == res.served_count == 1
    assert res.left_at_close_count == res.balked_count == 0
    assert res.wq2_mean == pytest.approx(0.0)


def test_common_break_yields_receiving_at_safe_point_without_waiting_visits() -> None:
    """An unload in progress finishes at 13:00:10; scanning resumes after the full break."""
    actual_start, actual_end = _BREAK_START + 10.0, _BREAK_END + 10.0
    cfg = _make_base_mode_b(
        employees=[_employee_with_break()],
        flights=[FlightSchedule(flight_id="F1", arrival_sec=_BREAK_START - 10.0, cutoff_sec=8.0 * 3600)],
        unload_mean=20.0,
        scan_mean=15.0,
        shelve_mean=15.0,
    )
    res = run(
        cfg,
        seed=7,
        trace_level="full",
        order_times=[7.0 * 3600],
        return_visit_times=[_BREAK_START, _BREAK_START + 120.0, _BREAK_END, _BREAK_END + 300.0],
    )

    assert res.trace_events is not None
    assert _break_transitions(res.trace_events) == [(actual_start, "ON_BREAK"), (actual_end, "IDLE")]
    assert [
        ev.t for ev in res.trace_events if ev.kind == "staff_bind" and ev.data["kind"] == "receive"
    ] == [_BREAK_START - 10.0, actual_end]
    assert [ev.t for ev in _visit_spawns(res.trace_events) if ev.data["visit_type"] == "return_only"] == [
        _BREAK_END + 300.0,
    ]
    assert res.arrivals_total == res.served_count == 2
    assert res.balked_count == 0
    assert res.staff_time_by_state["ON_BREAK"] == pytest.approx(SECONDS_PER_HOUR)
    assert res.order_conservation_ok is True
    assert res.little_queue_diff_full < 1e-6
    assert res.little_dock_diff_full < 1e-6
    assert res.little_shelf_diff_full < 1e-6


def test_common_break_waits_for_delivery_and_lets_warehouse_make_it_ready() -> None:
    flight_arrival = _BREAK_START + 30.0
    cfg = _make_base_mode_b(
        employees=[_employee_with_break()],
        flights=[FlightSchedule(flight_id="F1", arrival_sec=flight_arrival, cutoff_sec=_BREAK_START - 90.0)],
        p_early_visit=1.0,
        unload_mean=20.0,
        scan_mean=15.0,
        shelve_mean=15.0,
        search_mean=0.0,
        handover_mean=0.0,
    )
    cfg.customer.wait_policy = "uninformed"
    # The first session ends before 13:00; only the delivery waiter remains until the flight arrives.
    visit_window = (_BREAK_START - 60.0, _BREAK_START - 40.0)
    cfg.arrivals.breaks_sec = list(visit_window)
    ready_at = flight_arrival + 50.0
    actual_end = ready_at + SECONDS_PER_HOUR
    res = run(
        cfg,
        trace_level="full",
        order_times=[_BREAK_START - 120.0],
        return_visit_times=[_BREAK_START, _BREAK_START + 15.0, _BREAK_END, actual_end],
    )

    assert res.trace_events is not None
    pickup, return_visit = _visit_spawns(res.trace_events)
    assert pickup.data["visit_type"] == "pickup"
    assert visit_window[0] <= pickup.t < visit_window[1]
    assert (return_visit.t, return_visit.data["visit_type"]) == (actual_end, "return_only")
    assert [
        (ev.t, ev.data["to"])
        for ev in res.trace_events
        if ev.kind == "fsm" and ev.ent == pickup.ent and ev.data["to"] in {"WAITING_DELIVERY", "AT_COUNTER_2"}
    ] == [(pickup.t + 10.0, "WAITING_DELIVERY"), (ready_at, "AT_COUNTER_2")]
    assert [
        (ev.t, ev.data["kind"])
        for ev in res.trace_events
        if ev.kind == "staff_bind" and ev.data["kind"] in {"receive", "shelve"}
    ] == [(flight_arrival, "receive"), (flight_arrival + 35.0, "shelve")]
    assert _visit_outcomes(res.trace_events) == [(ready_at, "DONE"), (actual_end + 30.0, "DONE")]
    assert _break_transitions(res.trace_events) == [(ready_at, "ON_BREAK"), (actual_end, "IDLE")]
    # The zero-duration follow-up must resolve before the break, even at the same timestamp.
    assert [
        ev.ent for ev in res.trace_events
        if ev.t == ready_at and (
            (ev.kind == "end" and ev.ent == pickup.ent)
            or (ev.kind == "fsm" and ev.ent == "E:E1" and ev.data.get("to") == "ON_BREAK")
        )
    ] == [pickup.ent, "E:E1"]
    assert [ev.t for ev in res.trace_events if ev.ent == "CLOCK" and ev.data.get("signal") == "CLOSE"] == [
        _SHIFT_END,
    ]
    assert res.arrivals_total == res.served_count == 2
    assert res.left_at_close_count == res.abandoned_wait_count == res.balked_count == 0
    assert res.w_deliv_mean == pytest.approx(ready_at - (pickup.t + 10.0))
    assert res.lq_integral == pytest.approx(0.0)
    assert res.staff_time_by_state["ON_BREAK"] == pytest.approx(SECONDS_PER_HOUR)
    assert res.order_conservation_ok
    assert res.order_conservation_expected == res.order_conservation_observed == 1
    assert res.order_state_counts["HANDED_OVER"] == 1
    assert res.little_queue_diff_full < 1e-6
    assert res.little_dock_diff_full < 1e-6
    assert res.little_shelf_diff_full < 1e-6


def test_common_break_drain_keeps_pickup_priority_over_earlier_return() -> None:
    cfg = _make_base_mode_b(
        employees=[_employee_with_break()],
        flights=[FlightSchedule(flight_id="F1", arrival_sec=12.0 * 3600, cutoff_sec=8.0 * 3600)],
        search_mean=10.0,
        handover_mean=10.0,
    )
    # A ready pickup joins behind the second return while the first return still occupies the counter.
    cfg.arrivals.breaks_sec = [_BREAK_START - 8.0, _BREAK_START - 5.0]
    cfg.customer.balk_gamma = 1e9
    res = run(
        cfg,
        trace_level="full",
        order_times=[7.0 * 3600],
        return_visit_times=[_BREAK_START - 20.0, _BREAK_START - 15.0],
    )

    assert res.trace_events is not None
    assert [ev.data["visit_type"] for ev in _visit_spawns(res.trace_events)] == ["return_only", "return_only", "pickup"]
    assert [
        (ev.t, ev.data["kind"]) for ev in res.trace_events if ev.kind == "staff_bind" and ev.station == "counter"
    ] == [
        (_BREAK_START - 20.0, "return_only"),
        (_BREAK_START + 10.0, "session_1"),
        (_BREAK_START + 40.0, "return_only"),
    ]
    assert _break_transitions(res.trace_events) == [
        (_BREAK_START + 70.0, "ON_BREAK"), (_BREAK_END + 70.0, "IDLE"),
    ]
    assert res.arrivals_total == res.served_count == 3


def test_personal_break_keeps_entrance_open_with_second_operator() -> None:
    cfg = _make_mode_a_break_cfg(
        [
            _employee_with_break(),
            EmployeeConfig(emp_id="E2", shifts=[ShiftInterval(_SHIFT_START, _SHIFT_END)]),
        ]
    )
    arrivals = [_BREAK_START, _BREAK_START + 300.0, _BREAK_START + 1800.0]
    res = run(cfg, trace_level="full", arrival_times=arrivals)

    assert res.trace_events is not None
    assert [ev.t for ev in _visit_spawns(res.trace_events)] == arrivals
    assert [(ev.t, ev.ent) for ev in res.trace_events if ev.kind == "staff_bind"] == [
        (t, "E:E2") for t in arrivals
    ]
    assert _break_transitions(res.trace_events) == [(_BREAK_START, "ON_BREAK"), (_BREAK_END, "IDLE")]
    assert res.arrivals_total == res.served_count == 3
    assert res.wq1_mean == pytest.approx(0.0)
    assert res.staff_time_by_state["ON_BREAK"] == pytest.approx(SECONDS_PER_HOUR)


def test_simultaneous_break_drains_visits_before_either_operator_takes_break() -> None:
    cfg = _make_mode_a_break_cfg([_employee_with_break(), _employee_with_break("E2")])
    before = [_BREAK_START - 20.0, _BREAK_START - 10.0, _BREAK_START - 5.0]
    actual_start, actual_end = _BREAK_START + 40.0, _BREAK_END + 40.0
    res = run(
        cfg,
        trace_level="full",
        arrival_times=[*before, _BREAK_START, _BREAK_START + 30.0, _BREAK_END, actual_end],
    )

    assert res.trace_events is not None
    assert [ev.t for ev in _visit_spawns(res.trace_events)] == [*before, actual_end]
    assert _visit_outcomes(res.trace_events) == [
        (_BREAK_START + 10.0, "DONE"), (_BREAK_START + 20.0, "DONE"),
        (actual_start, "DONE"), (actual_end + 30.0, "DONE"),
    ]
    for emp_id in ("E1", "E2"):
        assert _break_transitions(res.trace_events, emp_id) == [(actual_start, "ON_BREAK"), (actual_end, "IDLE")]
    assert res.arrivals_total == res.served_count == 4
    assert res.balked_count == res.reneged_count == res.left_at_close_count == 0
    assert res.staff_time_by_state["ON_BREAK"] == pytest.approx(2 * SECONDS_PER_HOUR)


def test_staggered_breaks_drain_at_overlap_and_reopen_with_first_returning_operator() -> None:
    overlap = _BREAK_START + 60.0
    break_start, reopen = overlap + 30.0, _BREAK_END + 30.0
    cfg = _make_mode_a_break_cfg(
        [
            _employee_with_break(),
            EmployeeConfig(emp_id="E2", shifts=[ShiftInterval(_SHIFT_START, _SHIFT_END, overlap, _BREAK_END + 60.0)]),
        ]
    )
    before = [overlap - 5.0, overlap - 1.0]
    res = run(cfg, trace_level="full", arrival_times=[*before, overlap, _BREAK_END, reopen])

    assert res.trace_events is not None
    assert [ev.t for ev in _visit_spawns(res.trace_events)] == [*before, reopen]
    assert _visit_outcomes(res.trace_events) == [
        (overlap + 25.0, "DONE"), (break_start, "DONE"), (reopen + 30.0, "DONE"),
    ]
    assert _break_transitions(res.trace_events, "E2") == [
        (break_start, "ON_BREAK"), (reopen + 60.0, "IDLE"),
    ]
    assert res.arrivals_total == res.served_count == 3
    assert res.staff_time_by_state["ON_BREAK"] == pytest.approx(2 * SECONDS_PER_HOUR)


def test_break_ending_at_shift_end_goes_off_shift_without_reopening() -> None:
    close_sec = 13.5 * SECONDS_PER_HOUR
    cfg = _make_mode_a_break_cfg([_employee_with_break(shift_end=close_sec, break_end=close_sec)])
    res = run(cfg, trace_level="full", arrival_times=[_BREAK_START, close_sec])

    assert res.trace_events is not None
    assert _break_transitions(res.trace_events) == [
        (_BREAK_START, "ON_BREAK"), (close_sec, "OFF_SHIFT"),
    ]
    assert _visit_spawns(res.trace_events) == []
    assert res.arrivals_total == res.balked_count == 0
    assert res.staff_time_by_state["ON_BREAK"] == pytest.approx(close_sec - _BREAK_START)
    assert res.overtime_sec == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 3. benchmarks.py fixes: solve_kleinrock_aging(alpha > 0) & solve_mt_g_infinity
# ---------------------------------------------------------------------------


def test_solve_kleinrock_aging_positive_alpha_and_mt_g_infinity() -> None:
    """Both benchmarks.py compatibility fixes work cleanly under NumPy 2.x."""
    lambdas = [0.008, 0.012]
    means = [25.0, 35.0]
    m2 = [900.0, 1800.0]

    bm_zero = solve_kleinrock_aging(lambdas, means, m2, alpha=0.0)
    bm_pos = solve_kleinrock_aging(lambdas, means, m2, alpha=0.005)
    assert bm_pos.model == "M/G/1-aging"
    assert len(bm_pos.queue_wait) == 2
    assert all(math.isfinite(w) and w > 0.0 for w in bm_pos.queue_wait)
    # Kleinrock work-conservation invariant: sum(rho_i * W_i) == sum(rho) * W_0 / (1 - sum(rho))
    rho = np.asarray(bm_pos.rho)
    rho_tot = float(np.sum(rho))
    w0 = float(np.dot(lambdas, m2) / 2.0)
    expected_work = rho_tot * w0 / (1.0 - rho_tot)
    assert float(np.dot(rho, bm_pos.queue_wait)) == pytest.approx(expected_work, rel=1e-9)
    assert float(np.dot(rho, bm_zero.queue_wait)) == pytest.approx(expected_work, rel=1e-9)

    grid = [0.0, 300.0, 600.0, 900.0, 1200.0]
    res_inf = solve_mt_g_infinity(
        breaks_sec=[0.0, 600.0, 1200.0],
        rates_per_sec=[0.01, 0.03],
        service=DistConfig(family="exp", mean=120.0, scv=1.0),
        grid_sec=grid,
    )
    assert res_inf["model"] == "M_t/G/infinity"
    assert len(res_inf["mean_occupied"]) == len(grid)
    expected_integral = float(np.trapezoid(np.asarray(res_inf["mean_occupied"]), np.asarray(grid)))
    assert res_inf["integral"] == pytest.approx(expected_integral)
    assert res_inf["integral"] > 0.0
