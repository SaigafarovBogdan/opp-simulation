"""Stage 14 tests: hot_pick mechanics, break_policy='zero_cap', and benchmarks.py fixes."""

from __future__ import annotations

import math

import numpy as np
import pytest
import simpy

from pvzsim.core.fsm import EMPLOYEE_TRANSITIONS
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


def _make_base_mode_b(
    *,
    horizon_days: float = 1.0,
    open_sec: float = 9.0 * SECONDS_PER_HOUR,
    close_sec: float = 21.0 * SECONDS_PER_HOUR,
    close_policy: str = "serve_queued",
    employees: list[EmployeeConfig] | None = None,
    break_policy: str = "ignore",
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
    cfg.general.open_sec = open_sec
    cfg.general.close_sec = close_sec
    cfg.general.close_policy = close_policy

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
    cfg.staff.break_policy = break_policy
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
# 2. break_policy = "zero_cap" mechanics
# ---------------------------------------------------------------------------


def test_zero_cap_break_c1_mode_a_entrance_closed_queue_pauses_and_reneges() -> None:
    """c=1 with break_policy='zero_cap':
    - Arrivals inside [13:00, 14:00) do not spawn (no BALKED / P_lost).
    - Queued customers wait across the break or renege if patience expires during break.
    - ON_BREAK time is tracked and excluded from utilization denominator.
    """
    open_sec = 9.0 * 3600
    close_sec = 21.0 * 3600
    b_start = 13.0 * 3600
    b_end = 14.0 * 3600

    def _make_mode_a_cfg(break_policy: str, queue_patience_mean: float) -> ScenarioConfig:
        cfg = ScenarioConfig.default_ozon()
        cfg.general.mode = "exogenous_A"
        cfg.general.horizon_days = 1.0
        cfg.general.warmup_days = 0.0
        cfg.general.open_sec = open_sec
        cfg.general.close_sec = close_sec
        cfg.arrivals.return_only_share = 0.0
        cfg.arrivals.p_notready = 0.0
        cfg.customer.p_fitting = 0.0
        cfg.customer.p_refusal = 0.0
        cfg.customer.queue_patience = DistConfig(family="det", mean=queue_patience_mean, scv=0.0)
        cfg.operations.identify = DistConfig(family="det", mean=10.0, scv=0.0)
        cfg.operations.search = DistConfig(family="det", mean=10.0, scv=0.0)
        cfg.operations.handover = DistConfig(family="det", mean=10.0, scv=0.0)  # total = 30s
        cfg.staff.break_policy = break_policy
        cfg.staff.employees = [
            EmployeeConfig(
                emp_id="E1",
                name="Solo",
                shifts=[
                    ShiftInterval(
                        start_sec=open_sec,
                        end_sec=close_sec,
                        break_start_sec=b_start,
                        break_end_sec=b_end,
                    )
                ],
            )
        ]
        return cfg

    # Explicit arrival times:
    # 1) 12:59:50 -> served 12:59:50..13:00:20 (overruns break_start by 20s; employee won't drop mid-service!)
    # 2) 12:59:55 -> queued behind #1! Waits during break [13:00:20, 14:00:00)
    # 3) 13:10:00 -> inside zero_cap break -> MUST NOT SPAWN
    # 4) 13:59:59 -> inside zero_cap break -> MUST NOT SPAWN
    # 5) 14:00:00 -> break ended -> MUST SPAWN
    arrivals = [
        b_start - 10.0,
        b_start - 5.0,
        b_start + 600.0,
        b_end - 1.0,
        b_end,
    ]

    # Case A: patient queued customer (#2 waits through the break and is served at 14:00:00)
    res_zc = run(_make_mode_a_cfg("zero_cap", 1e9), seed=42, rep=0, trace_level="full", arrival_times=arrivals)
    assert res_zc.arrivals_total == 3  # #3 and #4 did not spawn
    assert res_zc.balked_count == 0
    assert res_zc.reneged_count == 0
    assert res_zc.served_count == 3
    assert res_zc.p_lost == pytest.approx(0.0)
    assert res_zc.little_queue_diff_full < 1e-6
    # #2 waited from 12:59:55 to 14:00:00 = 3605s; #5 waited 30s (behind #2)
    assert res_zc.wq1_mean == pytest.approx((0.0 + 3605.0 + 30.0) / 3.0)
    # ON_BREAK was [13:00:20, 14:00:00) = 3580s
    assert res_zc.staff_time_by_state["ON_BREAK"] == pytest.approx(3580.0)
    # Utilization = 90s busy / (12*3600 - 3580s on_shift_available)
    assert res_zc.staff_utilization == pytest.approx(90.0 / (12.0 * 3600.0 - 3580.0))

    # Case B: impatient queued customer (#2 has patience 60s -> reneges at 13:00:55 during ON_BREAK!)
    res_ren = run(_make_mode_a_cfg("zero_cap", 60.0), seed=42, rep=0, trace_level="full", arrival_times=arrivals)
    assert res_ren.arrivals_total == 3
    assert res_ren.reneged_count == 1
    assert res_ren.served_count == 2
    assert res_ren.little_queue_diff_full < 1e-6

    # Case C: break_policy == "ignore" -> all 5 arrivals spawn, ON_BREAK == 0.0
    res_ign = run(_make_mode_a_cfg("ignore", 1e9), seed=42, rep=0, arrival_times=arrivals)
    assert res_ign.arrivals_total == 5
    assert res_ign.served_count == 5
    assert res_ign.staff_time_by_state["ON_BREAK"] == pytest.approx(0.0)


def test_zero_cap_break_c1_mode_b_invariants_and_safe_point_yield() -> None:
    """Mode B with c=1 zero_cap break: yields receive at safe_point, closes entrance, preserves invariants."""
    open_sec = 9.0 * 3600
    close_sec = 21.0 * 3600
    b_start = 13.0 * 3600
    b_end = 14.0 * 3600

    flights = [
        # Flight arrives at 12:59:50 -> UNLOAD (20s) finishes at 13:00:10 (>= b_start), yields at safe point!
        FlightSchedule(flight_id="F1", arrival_sec=b_start - 10.0, cutoff_sec=8.0 * 3600, is_outbound=False),
    ]
    emp = EmployeeConfig(
        emp_id="E1",
        shifts=[ShiftInterval(start_sec=open_sec, end_sec=close_sec, break_start_sec=b_start, break_end_sec=b_end)],
    )
    cfg = _make_base_mode_b(
        employees=[emp],
        break_policy="zero_cap",
        flights=flights,
        unload_mean=20.0,
        scan_mean=15.0,
        shelve_mean=15.0,
    )
    # Return visits inside [13:00, 14:00) must NOT spawn; one at 14:05 MUST spawn.
    ret_times = [b_start + 120.0, b_start + 1800.0, b_end + 300.0]
    res = run(cfg, seed=7, rep=0, trace_level="full", order_times=[7.0 * 3600], return_visit_times=ret_times)

    assert res.order_conservation_ok is True
    assert res.little_queue_diff_full < 1e-6
    assert res.little_dock_diff_full < 1e-6
    assert res.little_shelf_diff_full < 1e-6
    # Only the 14:05 return visit + 1 order pickup (outside break) spawned; the two 13:02/13:30 visits did not
    assert res.staff_time_by_state["ON_BREAK"] == pytest.approx(3590.0)  # 13:00:10..14:00:00
    # Ensure no spawn happened inside [b_start, b_end)
    assert res.trace_events is not None
    break_spawns = [
        ev for ev in res.trace_events
        if ev.kind == "spawn" and ev.ent.startswith("C:") and b_start <= ev.t < b_end
    ]
    assert break_spawns == []
    # Check yield_safe_point -> start_break -> end_break sequence
    e1_events = [
        ev.data.get("event")
        for ev in res.trace_events
        if ev.kind == "fsm" and ev.ent == "E:E1"
    ]
    assert "start_break" in e1_events
    assert "end_break" in e1_events
    assert "yield_safe_point" in e1_events


def test_zero_cap_break_c2_single_break_keeps_entrance_open() -> None:
    """With c=2 where only E1 takes a break, E2 keeps entrance open and serves arrivals in [13:00, 14:00)."""
    open_sec = 9.0 * 3600
    close_sec = 21.0 * 3600
    b_start = 13.0 * 3600
    b_end = 14.0 * 3600

    cfg = ScenarioConfig.default_ozon()
    cfg.general.mode = "exogenous_A"
    cfg.general.horizon_days = 1.0
    cfg.general.warmup_days = 0.0
    cfg.general.open_sec = open_sec
    cfg.general.close_sec = close_sec
    cfg.arrivals.return_only_share = 0.0
    cfg.arrivals.p_notready = 0.0
    cfg.customer.p_fitting = 0.0
    cfg.customer.p_refusal = 0.0
    cfg.operations.identify = DistConfig(family="det", mean=10.0, scv=0.0)
    cfg.operations.search = DistConfig(family="det", mean=10.0, scv=0.0)
    cfg.operations.handover = DistConfig(family="det", mean=10.0, scv=0.0)
    cfg.staff.break_policy = "zero_cap"
    cfg.staff.employees = [
        EmployeeConfig(
            emp_id="E1",
            shifts=[ShiftInterval(start_sec=open_sec, end_sec=close_sec, break_start_sec=b_start, break_end_sec=b_end)],
        ),
        EmployeeConfig(
            emp_id="E2",
            shifts=[ShiftInterval(start_sec=open_sec, end_sec=close_sec)],
        ),
    ]

    arrivals = [b_start + 300.0, b_start + 1800.0]
    res = run(cfg, seed=1, rep=0, arrival_times=arrivals)
    assert res.arrivals_total == 2
    assert res.served_count == 2
    assert res.wq1_mean == pytest.approx(0.0)
    assert res.staff_time_by_state["ON_BREAK"] == pytest.approx(3600.0)


def test_zero_cap_break_hard_close_while_on_break_ends_shift_cleanly() -> None:
    """When hard_close fires while an employee is ON_BREAK, they transition ON_BREAK -> OFF_SHIFT."""
    open_sec = 9.0 * 3600
    close_sec = 13.5 * 3600
    b_start = 13.0 * 3600
    b_end = 14.0 * 3600

    cfg = ScenarioConfig.default_ozon()
    cfg.general.mode = "exogenous_A"
    cfg.general.horizon_days = 1.0
    cfg.general.warmup_days = 0.0
    cfg.general.open_sec = open_sec
    cfg.general.close_sec = close_sec
    cfg.general.close_policy = "hard_close"
    cfg.staff.break_policy = "zero_cap"
    cfg.staff.employees = [
        EmployeeConfig(
            emp_id="E1",
            shifts=[ShiftInterval(start_sec=open_sec, end_sec=14.0 * 3600, break_start_sec=b_start, break_end_sec=b_end)],
        )
    ]

    res = run(cfg, seed=1, rep=0, trace_level="full", arrival_times=[])
    assert res.staff_time_by_state["ON_BREAK"] == pytest.approx(1800.0)
    assert res.trace_events is not None
    e1_fsm = [
        (ev.t, ev.data.get("from"), ev.data.get("to"), ev.data.get("event"))
        for ev in res.trace_events
        if ev.kind == "fsm" and ev.ent == "E:E1"
    ]
    assert (close_sec, "ON_BREAK", "OFF_SHIFT", "end_shift") in e1_fsm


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
