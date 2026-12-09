"""Integration and unit tests for Stage 8: full Mode B (`endogenous_B`), KPIs, and invariants."""

from __future__ import annotations

import pytest

from pvzsim.model.config import (
    SECONDS_PER_DAY,
    SECONDS_PER_HOUR,
    DistConfig,
    EmployeeConfig,
    FlightSchedule,
    ScenarioConfig,
    ShiftInterval,
)
from pvzsim.runtime.engine import run


def _make_deterministic_mode_b_config(
    *,
    horizon_days: float = 1.0,
    warmup_days: float = 0.0,
    round_the_clock: bool = False,
    close_policy: str = "serve_queued",
    open_sec: float = 9.0 * SECONDS_PER_HOUR,
    close_sec: float = 21.0 * SECONDS_PER_HOUR,
    n_staff: int = 2,
    flights: list[FlightSchedule] | None = None,
    notify_at: str = "shelve",
    partial_policy: str = "split_pickup",
    wait_policy: str = "informed",
    eta_max_wait_sec: float = 1800.0,
    p_early_visit: float = 0.0,
    p_fitting: float = 0.0,
    p_refusal: float = 0.0,
    p_retry: float = 0.0,
    return_only_share: float = 0.0,
    parcels_per_order: int = 1,
    unload_mean: float = 10.0,
    scan_mean: float = 10.0,
    shelve_mean: float = 10.0,
    identify_mean: float = 10.0,
    search_mean: float = 10.0,
    handover_mean: float = 10.0,
    fitting_mean: float = 60.0,
    return_mean: float = 20.0,
    queue_patience_mean: float = 1e9,
    delivery_patience_mean: float = 1e9,
) -> ScenarioConfig:
    cfg = ScenarioConfig.default_ozon()
    cfg.general.mode = "endogenous_B"
    cfg.general.horizon_days = horizon_days
    cfg.general.warmup_days = warmup_days
    cfg.general.round_the_clock = round_the_clock
    cfg.general.close_policy = close_policy
    cfg.general.open_sec = open_sec
    cfg.general.close_sec = close_sec

    cfg.arrivals.breaks_sec = [0.0, SECONDS_PER_DAY]
    cfg.arrivals.rates_visit_per_sec = [10.0 / SECONDS_PER_HOUR]
    cfg.arrivals.rates_order_per_sec = [0.0]
    cfg.arrivals.weekday_mults = [1.0]
    cfg.arrivals.promo_mults = [1.0]
    cfg.arrivals.cox_cv = 0.0
    cfg.arrivals.return_only_share = return_only_share
    cfg.arrivals.p_early_visit = p_early_visit
    cfg.arrivals.parcels_per_order_pmf = {parcels_per_order: 1.0}
    cfg.arrivals.visit_lag_days_pmf = {0: 1.0}

    cfg.operations.identify = DistConfig(family="det", mean=identify_mean, scv=0.0)
    cfg.operations.search = DistConfig(family="det", mean=search_mean, scv=0.0)
    cfg.operations.handover = DistConfig(family="det", mean=handover_mean, scv=0.0)
    cfg.operations.fitting = DistConfig(family="det", mean=fitting_mean, scv=0.0)
    cfg.operations.return_process = DistConfig(family="det", mean=return_mean, scv=0.0)
    cfg.operations.unload = DistConfig(family="det", mean=unload_mean, scv=0.0)
    cfg.operations.scan = DistConfig(family="det", mean=scan_mean, scv=0.0)
    cfg.operations.shelve = DistConfig(family="det", mean=shelve_mean, scv=0.0)
    cfg.operations.outbound_prep = DistConfig(family="det", mean=10.0, scv=0.0)
    cfg.operations.admin = DistConfig(family="det", mean=10.0, scv=0.0)

    cfg.customer.K_q = 50
    cfg.customer.balk_gamma = 2.0
    cfg.customer.queue_patience = DistConfig(family="det", mean=queue_patience_mean, scv=0.0)
    cfg.customer.delivery_patience = DistConfig(family="det", mean=delivery_patience_mean, scv=0.0)
    cfg.customer.wait_policy = wait_policy
    cfg.customer.eta_max_wait_sec = eta_max_wait_sec
    cfg.customer.partial_policy = partial_policy
    cfg.customer.p_fitting = p_fitting
    cfg.customer.p_refusal = p_refusal
    cfg.customer.p_retry = p_retry

    shifts = (
        [ShiftInterval(start_sec=0.0, end_sec=SECONDS_PER_DAY)]
        if round_the_clock
        else [ShiftInterval(start_sec=open_sec, end_sec=close_sec)]
    )
    cfg.staff.employees = [
        EmployeeConfig(emp_id=f"E{i+1}", name=f"Emp {i+1}", shifts=list(shifts))
        for i in range(n_staff)
    ]

    cfg.logistics.delay_dist = DistConfig(family="det", mean=0.0, scv=0.0)
    cfg.logistics.p_cancel = 0.0
    cfg.logistics.notify_at = notify_at
    cfg.logistics.initial_stock_mode = "empty"
    cfg.logistics.initial_stock_count = 0
    if flights is not None:
        cfg.logistics.flights = flights
    return cfg


# ---------------------------------------------------------------------------
# 1. Multi-day baseline Ozon scenario (7+2 days), invariants, and KPIs
# ---------------------------------------------------------------------------


def test_default_ozon_multiday_invariants_and_full_kpis() -> None:
    """9-day (7+2) default_ozon run satisfies conservation, Little's Law, fill rate, and full KPIs."""
    cfg = ScenarioConfig.default_ozon()
    cfg.general.mode = "endogenous_B"
    cfg.general.horizon_days = 9.0
    cfg.general.warmup_days = 2.0

    res = run(cfg, seed=42, rep=0, trace_level="aggregates")

    # Strict order conservation
    assert res.order_conservation_ok is True
    assert res.order_conservation_expected > 500
    assert res.order_conservation_observed == res.order_conservation_expected
    assert sum(res.order_state_counts.values()) == res.order_conservation_observed

    # Finite-horizon Little's Law < 1e-6 for queue, dock, and shelves (window & full)
    assert res.little_queue_diff < 1e-6
    assert res.little_queue_diff_full < 1e-6
    assert res.little_dock_diff < 1e-6
    assert res.little_dock_diff_full < 1e-6
    assert res.little_shelf_diff < 1e-6
    assert res.little_shelf_diff_full < 1e-6

    # Endogenous instant fill rates strictly in (0, 1) due to early visits / delays
    assert 0.0 < res.instant_fill_rate_visit < 1.0
    assert 0.0 < res.instant_fill_rate_parcel < 1.0
    assert res.primary_pickup_visits > 100
    assert res.not_ready_count > 0

    # Logistics, staff, storage, and economic KPIs
    assert res.arrivals_total > 500
    assert res.served_count > 400
    assert res.dock_to_ready_mean > 0.0
    assert res.dock_to_stock_mean >= res.dock_to_ready_mean
    assert res.throughput_per_hour > 0.0
    assert res.dock_backlog_mean >= 0.0
    assert res.dock_backlog_max >= res.dock_backlog_mean
    assert res.class_switches_count > 0
    assert len(res.rho_profile_sim) == len(cfg.arrivals.breaks_sec) - 1
    assert all(0.0 <= row["utilization"] <= 1.0 for row in res.rho_profile_sim)
    assert res.staff_max_continuous_busy_sec > 0.0
    assert 0.0 < res.staff_peak_rolling_15min_util <= 1.0
    assert res.shelf_mean > 0.0
    assert res.shelf_max >= res.shelf_mean
    assert 0.0 < res.shelf_fill_ratio <= 1.0
    assert res.stock_age_mean >= 0.0
    assert res.dwell_time_mean > 0.0
    assert res.turnover_rate > 0.0
    assert res.carry_over_count > 0
    assert res.economic_cost_C > 0.0
    assert res.compute_economic_cost() == pytest.approx(res.economic_cost_C)


def test_flight_shift_10am_to_18pm_sensitivity() -> None:
    """Shifting single daily flight from 10:00 to 18:00 degrades instant fill rate and SL(300)."""
    def _make_single_flight_cfg(arrival_hour: float, cutoff_hour: float) -> ScenarioConfig:
        cfg = ScenarioConfig.default_ozon()
        cfg.general.mode = "endogenous_B"
        cfg.general.horizon_days = 7.0
        cfg.general.warmup_days = 1.0
        cfg.arrivals.p_early_visit = 0.12
        cfg.arrivals.visit_lag_days_pmf = {0: 0.5, 1: 0.5}
        cfg.staff.employees = [
            EmployeeConfig(
                emp_id="E1",
                name="Operator 1",
                shifts=[ShiftInterval(start_sec=9.0 * 3600, end_sec=21.0 * 3600)],
            )
        ]
        cfg.logistics.flights = [
            FlightSchedule(
                flight_id="F_MAIN",
                arrival_sec=arrival_hour * SECONDS_PER_HOUR,
                cutoff_sec=cutoff_hour * SECONDS_PER_HOUR,
                is_outbound=False,
            )
        ]
        return cfg

    res_morning = run(_make_single_flight_cfg(10.0, 8.0), seed=77, rep=0)
    res_evening = run(_make_single_flight_cfg(18.0, 16.0), seed=77, rep=0)

    assert res_morning.order_conservation_ok is True
    assert res_evening.order_conservation_ok is True
    assert res_evening.instant_fill_rate_visit < res_morning.instant_fill_rate_visit
    assert res_evening.instant_fill_rate_parcel < res_morning.instant_fill_rate_parcel
    assert res_evening.sl(300.0) < res_morning.sl(300.0)


# ---------------------------------------------------------------------------
# 2. Close policies (serve_queued vs hard_close) with queues, fitting, waiting
# ---------------------------------------------------------------------------


def test_close_policy_serve_queued_vs_hard_close_mode_b() -> None:
    """serve_queued serves queued customers in overtime while clearing WAITING_DELIVERY;
    hard_close cancels queued + waiting customers without losing any orders.
    """
    # Order 1 arrives on F1 at 10:00 (ready at 10:30), Order 2 arrives on F2 at 20:55 (only 5 min before CLOSE=21:00)
    # Order 1 customer arrives late at 20:59 (queued at CLOSE=21:00 with 120s service).
    # Order 2 customer arrives early at 20:54, sees NOT_READY with ETA=20:56 < 21:00, enters WAITING_DELIVERY,
    # Wait: make F2 arrive at 21:10 (after CLOSE!) with delay 0, wait -> if ETA=20:59:30 < 21:00,
    # e.g. F2 scheduled at 20:58 (delay 300s -> actual 21:03 after CLOSE!), so customer enters WAITING_DELIVERY
    # at 20:54 and is still in WAITING_DELIVERY at 21:00 CLOSE!
    flights = [
        FlightSchedule(flight_id="F1", arrival_sec=10.0 * 3600, cutoff_sec=8.0 * 3600, is_outbound=False),
        FlightSchedule(flight_id="F2", arrival_sec=20.95 * 3600, cutoff_sec=18.0 * 3600, is_outbound=False),
    ]

    def _run_case(close_policy: str):
        cfg = _make_deterministic_mode_b_config(
            horizon_days=2.0,
            warmup_days=0.0,
            close_policy=close_policy,
            n_staff=1,
            flights=flights,
            p_early_visit=0.0,
            wait_policy="informed",
            eta_max_wait_sec=1800.0,
            identify_mean=40.0,
            search_mean=40.0,
            handover_mean=40.0,
            unload_mean=600.0,  # 10 min unload -> F2 at 20:57 can't finish before 21:00!
            scan_mean=30.0,
            shelve_mean=30.0,
        )
        # Order 1 at t=1000 (F1:D0), Order 2 at t=12*3600 (F2:D0 -> arrives 20:57, ETA=21:08? wait:
        # for uninformed, customer always enters WAITING_DELIVERY!)
        cfg.customer.wait_policy = "uninformed"
        cfg.customer.delivery_patience = DistConfig(family="det", mean=10000.0, scv=0.0)
        # Trigger customer for Order 1 at 20:59 and Order 2 early at 20:54 via p_early_visit=1.0
        # Actually use explicit order_times & return_visit_times? Even cleaner: let Order 1 & 2 come at 20:59 and 20:58,
        # or test queue + WAITING_DELIVERY cleanly via return_visit_times at 20:59:30 + early Order 2 at 20:57!
        cfg.arrivals.p_early_visit = 1.0
        return run(
            cfg,
            seed=10,
            rep=0,
            trace_level="full",
            order_times=[7.0 * 3600, 12.0 * 3600],
            return_visit_times=[20.99 * 3600],  # arrives at 20:59:24 -> queued at CLOSE=21:00!
        )

    res_sq = _run_case("serve_queued")
    res_hc = _run_case("hard_close")

    assert res_sq.order_conservation_ok is True
    assert res_hc.order_conservation_ok is True
    assert res_sq.little_queue_diff_full < 1e-6
    assert res_sq.little_dock_diff_full < 1e-6
    assert res_sq.little_shelf_diff_full < 1e-6
    assert res_hc.little_queue_diff_full < 1e-6

    # Under serve_queued: overtime >= 0, queued customer is served, waiting_delivery leaves at CLOSE
    assert res_sq.overtime_sec > 0.0
    assert res_sq.served_count > res_hc.served_count
    assert res_sq.left_at_close_count >= 1  # WAITING_DELIVERY cleared at CLOSE

    # Under hard_close: overtime == 0, both queued and waiting_delivery exit LEFT_AT_CLOSE
    assert res_hc.overtime_sec == pytest.approx(0.0)
    assert res_hc.left_at_close_count >= res_sq.left_at_close_count
    assert res_hc.trace_events is not None
    assert any(
        ev.kind == "fsm" and ev.data.get("to") == "LEFT_AT_CLOSE"
        for ev in res_hc.trace_events
    )


def test_fitting_across_close_serve_queued_vs_hard_close() -> None:
    """Customer in FITTING at CLOSE finishes QUEUED_2 under serve_queued, or releases reservation under hard_close."""
    flights = [
        FlightSchedule(flight_id="F1", arrival_sec=10.0 * 3600, cutoff_sec=8.0 * 3600, is_outbound=False),
    ]

    def _run_fitting(close_policy: str):
        cfg = _make_deterministic_mode_b_config(
            horizon_days=1.0,
            close_policy=close_policy,
            open_sec=9.0 * 3600,
            close_sec=12.0 * 3600,  # close shortly after customer enters fitting
            n_staff=1,
            flights=flights,
            p_fitting=1.0,
            fitting_mean=300.0,
            identify_mean=10.0,
            search_mean=10.0,
            handover_mean=20.0,
        )
        # Put order in at 7:00 -> ready ~10:00:30 -> customer visits in [10:00:30, 12:00).
        # Force visit right before 12:00 by setting breaks=[11:58, 12:00].
        cfg.arrivals.breaks_sec = [11.97 * 3600, 12.0 * 3600]
        cfg.arrivals.rates_visit_per_sec = [1.0 / 3600.0]
        return run(cfg, seed=5, rep=0, trace_level="full", order_times=[7.0 * 3600])

    r_sq = _run_fitting("serve_queued")
    r_hc = _run_fitting("hard_close")

    assert r_sq.order_conservation_ok is True
    assert r_hc.order_conservation_ok is True
    assert r_sq.served_count == 1
    assert r_sq.overtime_sec > 0.0
    assert r_sq.order_state_counts.get("HANDED_OVER", 0) == 1

    assert r_hc.served_count == 0
    assert r_hc.left_at_close_count == 1
    assert r_hc.overtime_sec == pytest.approx(0.0)
    # Released reservation returns parcel cleanly to SHELVED
    assert r_hc.order_state_counts.get("RESERVED_FOR_HANDOUT", 0) == 0
    assert r_hc.order_state_counts.get("SHELVED", 0) == 1


# ---------------------------------------------------------------------------
# 3. PARTIAL_READY policies (split_pickup, wait_all, leave_all) & wait_policy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("wants_fitting", [False, True])
def test_partial_ready_split_pickup_with_and_without_fitting(wants_fitting: bool) -> None:
    """PARTIAL_READY with split_pickup issues ready parcel (with optional fitting) and waits/leaves for rest."""
    # Order has 2 parcels arriving on F1 at t=100.
    # Unload=0, scan=10 each -> parcel 1 accepted at 110, parcel 2 accepted at 120.
    # Shelve=100 each -> parcel 1 shelved at 220, parcel 2 shelved at 320!
    # Customer arrives around [225, 250] (early visit on 2nd staff) -> sees 1 SHELVED, 1 ACCEPTED -> PARTIAL_READY!
    flights = [
        FlightSchedule(flight_id="F1", arrival_sec=100.0, cutoff_sec=50.0, is_outbound=False),
    ]
    cfg = _make_deterministic_mode_b_config(
        horizon_days=1.0,
        round_the_clock=True,
        n_staff=2,
        flights=flights,
        notify_at="shelve",
        partial_policy="split_pickup",
        wait_policy="informed",
        eta_max_wait_sec=1000.0,
        p_early_visit=1.0,
        p_fitting=1.0 if wants_fitting else 0.0,
        parcels_per_order=2,
        unload_mean=0.0,
        scan_mean=10.0,
        shelve_mean=100.0,
        identify_mean=5.0,
        search_mean=5.0,
        handover_mean=5.0,
        fitting_mean=20.0,
    )
    # Force early visit window inside [225, 250] by setting breaks around [0, 225, 250, 86400]
    cfg.arrivals.breaks_sec = [0.0, 225.0, 250.0, SECONDS_PER_DAY]
    cfg.arrivals.rates_visit_per_sec = [0.0, 1.0, 0.0]
    cfg.arrivals.rates_order_per_sec = [0.0, 0.0, 0.0]

    res = run(cfg, seed=12, rep=0, trace_level="full", order_times=[10.0])

    assert res.order_conservation_ok is True
    assert res.served_count == 1
    assert res.not_ready_count == 1
    assert res.instant_fill_rate_visit == pytest.approx(0.0)
    assert res.instant_fill_rate_parcel == pytest.approx(0.5)  # 1 of 2 parcels issued immediately!
    assert res.order_state_counts.get("HANDED_OVER", 0) == 2
    assert res.trace_events is not None
    assert any(
        ev.kind == "fsm" and ev.data.get("event") == "split_and_wait"
        for ev in res.trace_events
    )


def test_partial_ready_split_pickup_fitting_split_and_leave() -> None:
    """PARTIAL_READY split_pickup + fitting + short eta_max_wait executes AT_COUNTER_2 -> split_and_leave."""
    flights = [
        FlightSchedule(flight_id="F1", arrival_sec=100.0, cutoff_sec=50.0, is_outbound=False),
    ]
    cfg = _make_deterministic_mode_b_config(
        horizon_days=1.0,
        round_the_clock=True,
        n_staff=2,
        flights=flights,
        notify_at="shelve",
        partial_policy="split_pickup",
        wait_policy="informed",
        eta_max_wait_sec=10.0,  # remaining parcel takes ~80s > 10s -> leaves after fitting ready parcel
        p_early_visit=1.0,
        p_fitting=1.0,
        p_retry=0.0,
        parcels_per_order=2,
        unload_mean=0.0,
        scan_mean=10.0,
        shelve_mean=100.0,
        identify_mean=5.0,
        search_mean=5.0,
        handover_mean=5.0,
        fitting_mean=15.0,
    )
    cfg.arrivals.breaks_sec = [0.0, 225.0, 250.0, SECONDS_PER_DAY]
    cfg.arrivals.rates_visit_per_sec = [0.0, 1.0, 0.0]
    cfg.arrivals.rates_order_per_sec = [0.0, 0.0, 0.0]

    res = run(cfg, seed=12, rep=0, trace_level="full", order_times=[10.0])

    assert res.order_conservation_ok is True
    assert res.left_not_ready_count == 1
    assert res.instant_fill_rate_parcel == pytest.approx(0.5)
    assert res.order_state_counts == {"HANDED_OVER": 1, "SHELVED": 1}
    assert res.trace_events is not None
    assert any(
        ev.kind == "fsm"
        and ev.data.get("from") == "AT_COUNTER_2"
        and ev.data.get("event") == "split_and_leave"
        for ev in res.trace_events
    )


def test_partial_ready_wait_all_and_leave_all() -> None:
    """Test PARTIAL_READY wait_all (waits for both parcels) and leave_all (leaves without partial pickup)."""
    flights = [
        FlightSchedule(flight_id="F1", arrival_sec=100.0, cutoff_sec=50.0, is_outbound=False),
    ]

    def _run_partial(policy: str):
        cfg = _make_deterministic_mode_b_config(
            horizon_days=1.0,
            round_the_clock=True,
            n_staff=2,
            flights=flights,
            notify_at="shelve",
            partial_policy=policy,
            wait_policy="informed",
            eta_max_wait_sec=1000.0,
            p_early_visit=1.0,
            p_retry=0.0,
            parcels_per_order=2,
            unload_mean=0.0,
            scan_mean=10.0,
            shelve_mean=100.0,
            identify_mean=5.0,
            search_mean=5.0,
            handover_mean=5.0,
        )
        cfg.arrivals.breaks_sec = [0.0, 225.0, 250.0, SECONDS_PER_DAY]
        cfg.arrivals.rates_visit_per_sec = [0.0, 1.0, 0.0]
        cfg.arrivals.rates_order_per_sec = [0.0, 0.0, 0.0]
        return run(cfg, seed=12, rep=0, trace_level="full", order_times=[10.0])

    r_wait = _run_partial("wait_all")
    r_leave = _run_partial("leave_all")

    assert r_wait.order_conservation_ok is True
    assert r_wait.not_ready_count == 1
    assert r_wait.served_count == 1
    assert r_wait.instant_fill_rate_visit == pytest.approx(0.0)
    assert r_wait.instant_fill_rate_parcel == pytest.approx(0.0)
    assert r_wait.w_deliv_mean > 0.0
    assert r_wait.order_state_counts.get("HANDED_OVER", 0) == 2

    assert r_leave.order_conservation_ok is True
    assert r_leave.not_ready_count == 1
    assert r_leave.left_not_ready_count == 1
    assert r_leave.served_count == 0
    assert r_leave.instant_fill_rate_parcel == pytest.approx(0.0)
    assert r_leave.order_state_counts.get("SHELVED", 0) == 2


def test_wait_policy_informed_vs_uninformed() -> None:
    """Informed leaves when ETA > eta_max_wait (and retries if will_retry); uninformed uses patience."""
    flights = [
        FlightSchedule(flight_id="F1", arrival_sec=1000.0, cutoff_sec=50.0, is_outbound=False),
    ]

    # Case 1: informed, arrives at ~100s (ETA ~ 1030s -> wait ~930s > eta_max_wait=120s), will_retry=True
    cfg_inf = _make_deterministic_mode_b_config(
        horizon_days=1.0,
        round_the_clock=True,
        n_staff=1,
        flights=flights,
        wait_policy="informed",
        eta_max_wait_sec=120.0,
        p_early_visit=1.0,
        p_retry=1.0,
    )
    cfg_inf.arrivals.breaks_sec = [0.0, 100.0, 150.0, SECONDS_PER_DAY]
    cfg_inf.arrivals.rates_visit_per_sec = [0.0, 1.0, 0.0]
    cfg_inf.arrivals.rates_order_per_sec = [0.0, 0.0, 0.0]
    r_inf = run(cfg_inf, seed=3, rep=0, trace_level="full", order_times=[10.0])

    assert r_inf.order_conservation_ok is True
    assert r_inf.not_ready_count == 1
    assert r_inf.left_not_ready_count == 1
    assert r_inf.served_count == 1  # retry succeeded after ready_event!
    assert r_inf.p_lost == pytest.approx(0.0)  # will_retry=True is not lost
    assert r_inf.order_state_counts.get("HANDED_OVER", 0) == 1

    # Case 2: uninformed with short patience (20s) -> ABANDONED_WAIT
    cfg_uninf_short = _make_deterministic_mode_b_config(
        horizon_days=1.0,
        round_the_clock=True,
        n_staff=1,
        flights=flights,
        wait_policy="uninformed",
        delivery_patience_mean=20.0,
        p_early_visit=1.0,
        p_retry=0.0,
    )
    cfg_uninf_short.arrivals.breaks_sec = [0.0, 100.0, 150.0, SECONDS_PER_DAY]
    cfg_uninf_short.arrivals.rates_visit_per_sec = [0.0, 1.0, 0.0]
    cfg_uninf_short.arrivals.rates_order_per_sec = [0.0, 0.0, 0.0]
    r_short = run(cfg_uninf_short, seed=3, rep=0, order_times=[10.0])

    assert r_short.order_conservation_ok is True
    assert r_short.abandoned_wait_count == 1
    assert r_short.served_count == 0
    assert r_short.order_state_counts.get("SHELVED", 0) == 1

    # Case 3: uninformed with long patience (5000s) -> waits for delivery and gets served
    cfg_uninf_long = _make_deterministic_mode_b_config(
        horizon_days=1.0,
        round_the_clock=True,
        n_staff=1,
        flights=flights,
        wait_policy="uninformed",
        delivery_patience_mean=5000.0,
        p_early_visit=1.0,
    )
    cfg_uninf_long.arrivals.breaks_sec = [0.0, 100.0, 150.0, SECONDS_PER_DAY]
    cfg_uninf_long.arrivals.rates_visit_per_sec = [0.0, 1.0, 0.0]
    cfg_uninf_long.arrivals.rates_order_per_sec = [0.0, 0.0, 0.0]
    r_long = run(cfg_uninf_long, seed=3, rep=0, order_times=[10.0])

    assert r_long.order_conservation_ok is True
    assert r_long.abandoned_wait_count == 0
    assert r_long.served_count == 1
    assert r_long.w_deliv_mean > 500.0
    assert r_long.order_state_counts.get("HANDED_OVER", 0) == 1


# ---------------------------------------------------------------------------
# 4. Return-only visits & determinism
# ---------------------------------------------------------------------------


def test_return_only_visits_do_not_create_orders() -> None:
    """Return-only visits (class 2) process cleanly without mutating Storage order count."""
    cfg = _make_deterministic_mode_b_config(
        horizon_days=1.0,
        round_the_clock=False,
        return_only_share=1.0,
        n_staff=1,
    )
    res = run(
        cfg,
        seed=9,
        rep=0,
        order_times=[],
        return_visit_times=[10.0 * 3600, 11.0 * 3600, 12.0 * 3600],
    )
    assert res.arrivals_total == 3
    assert res.served_count == 3
    assert res.order_conservation_expected == 0
    assert res.order_conservation_observed == 0
    assert res.order_conservation_ok is True


def test_mode_b_determinism_and_cross_process_digest(run_python_with_hashseed) -> None:
    """Two full-trace Mode B runs yield identical trace_digest across runs and PYTHONHASHSEED."""
    cfg = ScenarioConfig.default_ozon()
    cfg.general.mode = "endogenous_B"
    cfg.general.horizon_days = 3.0
    cfg.general.warmup_days = 1.0

    r1 = run(cfg, seed=2025, rep=1, trace_level="full")
    r2 = run(cfg, seed=2025, rep=1, trace_level="full")

    assert r1.events_count > 100
    assert r1.trace_digest == r2.trace_digest
    assert r1.arrivals_total == r2.arrivals_total
    assert r1.served_count == r2.served_count
    assert r1.instant_fill_rate_visit == r2.instant_fill_rate_visit
    assert r1.economic_cost_C == r2.economic_cost_C

    script = (
        "from pvzsim.model.config import ScenarioConfig; "
        "from pvzsim.runtime.engine import run; "
        "cfg = ScenarioConfig.default_ozon(); "
        "cfg.general.horizon_days = 2.0; "
        "cfg.general.warmup_days = 0.0; "
        "res = run(cfg, seed=42, rep=0, trace_level='full'); "
        "print(res.trace_digest)"
    )
    d1 = run_python_with_hashseed(script, "1")
    d2 = run_python_with_hashseed(script, "987654321")
    assert d1 == d2
    assert len(d1) == 64
