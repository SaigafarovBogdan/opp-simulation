"""Runtime regressions for opening hours derived from employee shifts."""

from __future__ import annotations

import pytest

from pvzsim.core.stats import RunResult
from pvzsim.model.config import (
    SECONDS_PER_DAY,
    DistConfig,
    EmployeeConfig,
    FlightSchedule,
    ScenarioConfig,
    ShiftInterval,
)
from pvzsim.runtime.engine import run
from pvzsim.runtime.trace import TraceEvent


def _det(mean: float) -> DistConfig:
    return DistConfig(family="det", mean=mean, scv=0.0)


def _shift_config(
    mode: str, employees: list[EmployeeConfig], *, horizon_days: float = 1.0
) -> ScenarioConfig:
    cfg = ScenarioConfig.default_ozon()
    cfg.general.mode = mode
    cfg.general.horizon_days = horizon_days
    cfg.general.warmup_days = 0.0
    cfg.staff.employees = employees
    cfg.arrivals.breaks_sec = [0.0, SECONDS_PER_DAY]
    cfg.arrivals.rates_visit_per_sec = [0.0]
    cfg.arrivals.rates_order_per_sec = [0.0]
    cfg.arrivals.weekday_mults = [1.0]
    cfg.arrivals.promo_mults = [1.0]
    cfg.arrivals.cox_cv = 0.0
    cfg.arrivals.parcels_per_order_pmf = {1: 1.0}
    cfg.arrivals.visit_lag_days_pmf = {0: 1.0}
    cfg.arrivals.return_only_share = 0.0
    cfg.arrivals.p_early_visit = 0.0
    cfg.arrivals.p_notready = 0.0
    cfg.customer.balk_gamma = 1e9
    cfg.customer.p_fitting = 0.0
    cfg.customer.p_refusal = 0.0
    cfg.customer.p_retry = 0.0
    cfg.customer.queue_patience = _det(1e9)
    cfg.customer.delivery_patience = _det(1e9)
    cfg.logistics.delay_dist = _det(0.0)
    cfg.logistics.p_cancel = 0.0
    cfg.logistics.initial_stock_mode = "empty"
    for name in cfg.operations._FIELD_NAMES:
        setattr(cfg.operations, name, _det(1.0))
    return cfg


def _trace(result: RunResult) -> list[TraceEvent]:
    assert result.trace_events is not None
    return result.trace_events


def _visits(result: RunResult) -> list[TraceEvent]:
    return [event for event in _trace(result) if event.kind == "spawn" and event.station == "entrance"]


def _clock(result: RunResult) -> list[tuple[float, str]]:
    return [(event.t, event.data["signal"]) for event in _trace(result) if event.ent == "CLOCK"]


def test_explicit_visits_use_half_open_union_of_staff_shifts() -> None:
    day = SECONDS_PER_DAY
    cfg = _shift_config(
        "exogenous_A",
        [
            EmployeeConfig(
                emp_id="A", shifts=[ShiftInterval(100, 200), ShiftInterval(400, 450)], weekdays=[0, 2]
            ),
            EmployeeConfig(emp_id="B", shifts=[ShiftInterval(150, 300)], weekdays=[0]),
            EmployeeConfig(emp_id="C", shifts=[ShiftInterval(300, 360)], weekdays=[0]),
        ],
        horizon_days=2 + 420 / day,
    )
    result = run(
        cfg,
        trace_level="full",
        arrival_times=[
            99, 100, 200, 300, 359, 360, 375, 400, 449, 450,
            day + 110, 2 * day + 100, 2 * day + 199, 2 * day + 200, 2 * day + 400,
        ],
    )

    assert [event.t for event in _visits(result)] == [
        100, 200, 300, 359, 400, 449, 2 * day + 100, 2 * day + 199, 2 * day + 400,
    ]
    assert _clock(result) == [
        (100, "OPEN"), (360, "CLOSE"), (400, "OPEN"), (450, "CLOSE"),
        (2 * day + 100, "OPEN"), (2 * day + 200, "CLOSE"), (2 * day + 400, "OPEN"),
    ]
    for t, _ in _clock(result):
        assert next(event for event in _trace(result) if event.t == t).ent == "CLOCK"
    assert all(set(event.data) == {"signal", "day"} for event in _trace(result) if event.ent == "CLOCK")


@pytest.mark.parametrize("deterministic", [False, True])
def test_generated_mode_a_visits_stay_in_split_weekday_shifts(deterministic: bool) -> None:
    cfg = _shift_config(
        "exogenous_A",
        [EmployeeConfig(shifts=[ShiftInterval(100, 200), ShiftInterval(400, 500)], weekdays=[0, 2])],
        horizon_days=3.0,
    )
    cfg.arrivals.rates_visit_per_sec = [0.1]
    result = run(cfg, trace_level="full", deterministic_rate_per_sec=1 / 40 if deterministic else None)

    seen = set()
    for event in _visits(result):
        day, tod = divmod(event.t, SECONDS_PER_DAY)
        assert day in {0, 2}
        assert 100 <= tod < 200 or 400 <= tod < 500
        seen.add((day, tod >= 400))
    assert seen == {(0, False), (0, True), (2, False), (2, True)}
    if deterministic:
        assert [event.t % SECONDS_PER_DAY for event in _visits(result)] == [100, 140, 180, 400, 440, 480] * 2


def test_full_day_shift_is_continuous_at_midnight() -> None:
    day = SECONDS_PER_DAY
    cfg = _shift_config(
        "exogenous_A", [EmployeeConfig(shifts=[ShiftInterval(0, day)])], horizon_days=2.0
    )
    result = run(cfg, trace_level="full", arrival_times=[0, day, 2 * day])

    assert _clock(result) == [(0, "OPEN")]
    assert [event.t for event in _visits(result)] == [0, day]
    assert result.served_count == 2
    assert result.overtime_sec == 0.0
    assert not any(
        event.t == day and event.data.get("event") in {"start_shift", "end_shift"}
        for event in _trace(result)
    )


@pytest.mark.parametrize("queued_customer", [False, True])
def test_counter_and_fitting_continue_when_first_session_ends_exactly_at_close(queued_customer: bool) -> None:
    cfg = _shift_config(
        "exogenous_A", [EmployeeConfig(shifts=[ShiftInterval(100, 200), ShiftInterval(350, 440)])]
    )
    cfg.staff.c_fitting = 1
    cfg.customer.p_fitting = 1.0
    cfg.operations.identify = cfg.operations.search = cfg.operations.handover = _det(5.0)
    cfg.operations.fitting = _det(60.0)
    arrivals = [190, 195, 350, 440] if queued_customer else [190, 350, 440]
    result = run(cfg, trace_level="full", arrival_times=arrivals)

    assert result.arrivals_total == result.served_count == len(arrivals) - 1
    assert result.left_at_close_count == 0
    assert [event.t for event in _trace(result) if event.data.get("outcome") == "DONE"] == (
        [265, 325, 425] if queued_customer else [265, 425]
    )
    assert result.overtime_sec == (125.0 if queued_customer else 65.0)
    assert result.little_queue_diff_full < 1e-6


@pytest.mark.parametrize("rostered_again", [False, True])
def test_overtime_dispatch_uses_current_closure_roster(rostered_again: bool) -> None:
    a = EmployeeConfig(emp_id="A", shifts=[ShiftInterval(100, 200)])
    later_shift = ShiftInterval(250, 300)
    if rostered_again:
        a.shifts.append(later_shift)
        employees = [a]
        arrivals = [190, 250]
        expected_binds = [(190, "E:A"), (410, "E:A")]
        expected_overtime = 50 + (630 - 300)
    else:
        employees = [a, EmployeeConfig(emp_id="B", shifts=[later_shift])]
        arrivals = [190, 250, 260]
        expected_binds = [(190, "E:A"), (250, "E:B"), (470, "E:B")]
        expected_overtime = 50 + (690 - 300)

    cfg = _shift_config("exogenous_A", employees)
    cfg.operations.identify = _det(220.0)
    cfg.operations.search = cfg.operations.handover = _det(0.0)
    result = run(cfg, trace_level="full", arrival_times=arrivals)

    assert [(event.t, event.ent) for event in _trace(result) if event.kind == "staff_bind"] == expected_binds
    assert not any(event.t >= 300 and event.data.get("event") == "start_shift" for event in _trace(result))
    assert result.served_count == len(arrivals)
    assert result.overtime_sec == expected_overtime


def test_mode_a_counts_requeued_work_through_shift_close() -> None:
    cfg = _shift_config(
        "exogenous_A", [EmployeeConfig(shifts=[ShiftInterval(100, 165), ShiftInterval(300, 340)])]
    )
    cfg.staff.dispatch_policy = "preemptive_resume"
    cfg.customer.p_fitting = 1.0
    cfg.operations.identify = cfg.operations.search = _det(10.0)
    cfg.operations.fitting = _det(30.0)
    cfg.operations.handover = _det(5.0)

    result = run(cfg, trace_level="full", arrival_times=[100, 145, 165])

    assert result.arrivals_total == result.served_count == 2
    assert result.overtime_sec == 40.0
    assert result.little_queue_diff_full < 1e-6
    assert any(
        event.t == 150 and event.data.get("task_id") == "T:2:1" and event.data.get("requeued")
        for event in _trace(result)
    )


@pytest.mark.parametrize("early", [False, True])
def test_mode_b_visits_defer_across_days_off(early: bool) -> None:
    day = SECONDS_PER_DAY
    cfg = _shift_config(
        "endogenous_B",
        [EmployeeConfig(shifts=[ShiftInterval(100, 200), ShiftInterval(1000, 1100)], weekdays=[0, 2])],
        horizon_days=3.0,
    )
    cfg.arrivals.rates_visit_per_sec = [0.2]
    cfg.arrivals.visit_lag_days_pmf = {1: 1.0}
    cfg.arrivals.p_early_visit = float(early)
    cfg.arrivals.return_only_share = 0.5
    cfg.logistics.flights = [FlightSchedule(flight_id="IN", cutoff_sec=50, arrival_sec=150)]
    cfg.logistics.initial_stock_mode = "fixed"
    cfg.logistics.initial_stock_count = 1
    cfg.logistics.T_store_sec = 0.0
    created_at = day + 30 if early else 30
    result = run(cfg, trace_level="full", order_times=[created_at])

    assert any(event.kind == "spawn" and event.ent == "O:1" and event.t == created_at for event in _trace(result))
    pickups = [event for event in _visits(result) if event.data["visit_type"] == "pickup"]
    assert {event.data["order_id"] for event in pickups} == {"1", "INIT:0"}
    assert all(event.t // day == 2 for event in pickups)
    if early:
        order_visit = next(event for event in pickups if event.data["order_id"] == "1")
        assert 100 <= order_visit.t % day < 200
    shifts_seen_by_returns = set()
    for event in _visits(result):
        day_idx, tod = divmod(event.t, day)
        assert day_idx in {0, 2}
        assert 100 <= tod < 200 or 1000 <= tod < 1100
        if event.data["visit_type"] == "return_only":
            shifts_seen_by_returns.add((day_idx, tod >= 1000))
    assert shifts_seen_by_returns == {(0, False), (0, True), (2, False), (2, True)}
    assert result.order_conservation_ok


def test_close_leaves_delivery_waiters_and_stages_freight_until_open() -> None:
    cfg = _shift_config(
        "endogenous_B", [EmployeeConfig(shifts=[ShiftInterval(100, 200), ShiftInterval(1000, 1100)])]
    )
    cfg.arrivals.breaks_sec = [0, 130, 140, SECONDS_PER_DAY]
    cfg.arrivals.rates_visit_per_sec = [0.0, 1.0, 0.0]
    cfg.arrivals.rates_order_per_sec = [0.0, 0.0, 0.0]
    cfg.arrivals.p_early_visit = 1.0
    cfg.customer.wait_policy = "uninformed"
    cfg.logistics.flights = [FlightSchedule(flight_id="IN", cutoff_sec=60, arrival_sec=200)]
    result = run(cfg, trace_level="full", order_times=[55], return_visit_times=[200, 1000])

    events = _trace(result)
    assert result.left_at_close_count == 1
    assert any(
        event.t == 200 and event.data.get("from") == "WAITING_DELIVERY"
        and event.data.get("to") == "LEFT_AT_CLOSE"
        for event in events
    )
    assert not any(event.t == 200 for event in _visits(result))
    assert any(event.t == 200 and event.ent == "O:1" and event.data.get("to") == "AT_DOCK" for event in events)
    assert [(event.t, event.data["kind"]) for event in events if event.kind == "staff_bind" and event.t >= 1000] == [
        (1000, "return_only"), (1002, "receive"), (1004, "shelve"),
    ]
    assert result.order_conservation_ok
    assert result.little_dock_diff_full < 1e-6
    assert result.little_shelf_diff_full < 1e-6


def test_close_wins_over_delivery_readiness_at_same_time() -> None:
    cfg = _shift_config("endogenous_B", [EmployeeConfig(shifts=[ShiftInterval(100, 200)])])
    cfg.arrivals.breaks_sec = [0, 130, 140, SECONDS_PER_DAY]
    cfg.arrivals.rates_visit_per_sec = [0.0, 1.0, 0.0]
    cfg.arrivals.rates_order_per_sec = [0.0, 0.0, 0.0]
    cfg.arrivals.p_early_visit = 1.0
    cfg.customer.wait_policy = "uninformed"
    cfg.logistics.flights = [FlightSchedule(flight_id="IN", cutoff_sec=60, arrival_sec=150)]
    cfg.operations.unload = cfg.operations.scan = _det(5.0)
    cfg.operations.shelve = _det(40.0)
    result = run(cfg, trace_level="full", order_times=[55])

    assert [(event.t, event.data.get("from")) for event in _trace(result) if event.data.get("to") == "LEFT_AT_CLOSE"] == [
        (200, "WAITING_DELIVERY"),
    ]
    assert result.left_at_close_count == 1
    assert result.order_state_counts["SHELVED"] == 1
    assert result.order_conservation_ok
