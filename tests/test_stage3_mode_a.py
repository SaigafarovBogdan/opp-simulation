"""Verification tests for Stage 3: Mode A simulation, engine.run, boundaries, Little's Law, CRN, and close policies."""

from __future__ import annotations

import math

import pytest

from pvzsim.model.config import (
    SECONDS_PER_DAY,
    SECONDS_PER_HOUR,
    DistConfig,
    EmployeeConfig,
    ScenarioConfig,
    ShiftInterval,
)
from pvzsim.runtime.engine import run


def _make_base_mode_a_config(
    *,
    horizon_days: float = 1.0,
    warmup_days: float = 0.0,
    round_the_clock: bool = True,
    n_staff: int = 1,
    rate_per_sec: float = 0.01,
    service_mean_sec: float = 20.0,
    service_scv: float = 1.0,
    k_q: int = 50,
    balk_gamma: float = 1e9,
    patience_mean_sec: float = 1e9,
    patience_det: bool = True,
) -> ScenarioConfig:
    cfg = ScenarioConfig.default_ozon()
    cfg.general.mode = "exogenous_A"
    cfg.general.horizon_days = horizon_days
    cfg.general.warmup_days = warmup_days
    cfg.general.round_the_clock = round_the_clock
    cfg.general.close_policy = "serve_queued"

    if round_the_clock:
        cfg.arrivals.breaks_sec = [0.0, SECONDS_PER_DAY]
        cfg.arrivals.rates_visit_per_sec = [rate_per_sec]
        shifts = [ShiftInterval(start_sec=0.0, end_sec=SECONDS_PER_DAY)]
    else:
        cfg.arrivals.breaks_sec = [cfg.general.open_sec, cfg.general.close_sec]
        cfg.arrivals.rates_visit_per_sec = [rate_per_sec]
        shifts = [ShiftInterval(start_sec=cfg.general.open_sec, end_sec=cfg.general.close_sec)]

    cfg.arrivals.weekday_mults = [1.0]
    cfg.arrivals.promo_mults = [1.0]
    cfg.arrivals.cox_cv = 0.0
    cfg.arrivals.return_only_share = 0.0
    cfg.arrivals.p_notready = 0.0
    cfg.arrivals.parcels_per_order_pmf = {1: 1.0}

    fam = "det" if service_scv == 0.0 else "exp"
    cfg.operations.identify = DistConfig(family=fam, mean=service_mean_sec, scv=service_scv)
    cfg.operations.search = DistConfig(family="det", mean=0.0, scv=0.0)
    cfg.operations.handover = DistConfig(family="det", mean=0.0, scv=0.0)
    cfg.operations.fitting = DistConfig(family="det", mean=0.0, scv=0.0)
    cfg.operations.return_process = DistConfig(family="det", mean=0.0, scv=0.0)

    cfg.customer.K_q = k_q
    cfg.customer.balk_gamma = balk_gamma
    cfg.customer.p_fitting = 0.0
    cfg.customer.p_refusal = 0.0
    cfg.customer.p_retry = 0.0
    cfg.customer.queue_patience = (
        DistConfig(family="det", mean=patience_mean_sec, scv=0.0)
        if patience_det
        else DistConfig(family="exp", mean=patience_mean_sec, scv=1.0)
    )

    cfg.staff.employees = [
        EmployeeConfig(emp_id=f"E{i+1}", name=f"Emp {i+1}", shifts=list(shifts))
        for i in range(n_staff)
    ]
    return cfg


def test_boundary_zero_arrivals() -> None:
    """lambda = 0 -> zero queue, 0% utilization, 100% IDLE during shifts."""
    cfg = _make_base_mode_a_config(
        horizon_days=2.0,
        round_the_clock=False,
        n_staff=2,
        rate_per_sec=0.0,
    )
    res = run(cfg, seed=42, rep=0)

    assert res.arrivals_total == 0
    assert res.served_count == 0
    assert res.balked_count == 0
    assert res.reneged_count == 0
    assert res.lq_mean == pytest.approx(0.0)
    assert res.lq_max == pytest.approx(0.0)
    assert res.lq_integral == pytest.approx(0.0)
    assert res.little_queue_diff == pytest.approx(0.0)
    assert res.staff_utilization == pytest.approx(0.0)

    expected_shift_time = 2 * 2 * (cfg.general.close_sec - cfg.general.open_sec)
    assert res.staff_time_by_state["IDLE"] == pytest.approx(expected_shift_time)
    assert res.staff_time_by_state["SERVING_SESSION"] == pytest.approx(0.0)


def test_boundary_many_servers_zero_wait() -> None:
    """Large c = 20 with moderate rate -> W_q = 0, L_q = 0, SL = 1.0."""
    cfg = _make_base_mode_a_config(
        horizon_days=1.0,
        round_the_clock=True,
        n_staff=20,
        rate_per_sec=5.0 / 3600.0,
        service_mean_sec=30.0,
        service_scv=1.0,
    )
    res = run(cfg, seed=123, rep=0)

    assert res.arrivals_total > 50
    assert res.balked_count == 0
    assert res.reneged_count == 0
    assert res.wq1_mean == pytest.approx(0.0, abs=1e-12)
    assert res.lq_mean == pytest.approx(0.0, abs=1e-12)
    assert res.lq_max == pytest.approx(0.0)
    assert res.sl(1.0) == pytest.approx(1.0)
    assert res.sl_served(1.0) == pytest.approx(1.0)


def test_boundary_zero_queue_capacity_all_balk() -> None:
    """K_q = 0 -> 100% of arrivals immediately BALKED (even with free servers)."""
    cfg = _make_base_mode_a_config(
        horizon_days=1.0,
        round_the_clock=True,
        n_staff=2,
        rate_per_sec=0.02,
        k_q=0,
    )
    res = run(cfg, seed=7, rep=0, trace_level="full")

    assert res.arrivals_total > 100
    assert res.balked_count == res.arrivals_total
    assert res.served_count == 0
    assert res.p_balk == pytest.approx(1.0)
    assert res.p_lost == pytest.approx(1.0)
    assert res.sl(300.0) == pytest.approx(0.0)
    assert res.sl_served(300.0) == pytest.approx(0.0)
    assert res.lq_integral == pytest.approx(0.0)
    assert res.staff_utilization == pytest.approx(0.0)


def test_deterministic_dd1_exact_metrics() -> None:
    """Deterministic D/D/1 matches exact analytical W_q, S, U, and L_q integral."""
    # Case 1: Underloaded D/D/1 (A=10s, S=4s, 5 arrivals at t=0,10,20,30,40 on T=50s)
    cfg_under = _make_base_mode_a_config(
        horizon_days=50.0 / SECONDS_PER_DAY,
        round_the_clock=True,
        n_staff=1,
        service_mean_sec=4.0,
        service_scv=0.0,
    )
    res_under = run(cfg_under, arrival_times=[0.0, 10.0, 20.0, 30.0, 40.0])
    assert res_under.arrivals_total == 5
    assert res_under.served_count == 5
    assert res_under.wq1_mean == pytest.approx(0.0)
    assert res_under.service_total_mean == pytest.approx(4.0)
    assert res_under.t_sys_mean == pytest.approx(4.0)
    assert res_under.staff_utilization == pytest.approx(20.0 / 50.0)
    assert res_under.lq_mean == pytest.approx(0.0)

    # Case 2: Transient overloaded D/D/1 (A=4s, S=5s, arrivals t=0,4,8,12,16 on T=30s)
    # Waits: C0=0, C1=1, C2=2, C3=3, C4=4 -> mean W_q = 2.0s; busy = 25s -> U = 25/30
    cfg_over = _make_base_mode_a_config(
        horizon_days=30.0 / SECONDS_PER_DAY,
        round_the_clock=True,
        n_staff=1,
        service_mean_sec=5.0,
        service_scv=0.0,
    )
    res_over = run(cfg_over, arrival_times=[0.0, 4.0, 8.0, 12.0, 16.0])
    assert res_over.arrivals_total == 5
    assert res_over.served_count == 5
    assert res_over.wq1_mean == pytest.approx(2.0)
    assert res_over.service_total_mean == pytest.approx(5.0)
    assert res_over.t_sys_mean == pytest.approx(7.0)
    assert res_over.staff_utilization == pytest.approx(25.0 / 30.0)
    assert res_over.lq_integral == pytest.approx(10.0)
    assert res_over.sum_wait_in_window == pytest.approx(10.0)
    assert res_over.little_queue_diff == pytest.approx(0.0, abs=1e-12)


def test_renege_cancels_task_and_prevents_service() -> None:
    """Customer reneging from TaskQueue must cancel Task and never bind a StaffAgent."""
    cfg = _make_base_mode_a_config(
        horizon_days=100.0 / SECONDS_PER_DAY,
        round_the_clock=True,
        n_staff=1,
        service_mean_sec=30.0,
        service_scv=0.0,
        patience_mean_sec=5.0,
        patience_det=True,
    )
    # C:1 arrives at t=0 (served 0..30). C:2 arrives at t=2 (patience=5 -> reneges at t=7).
    # C:3 arrives at t=28 (patience=5 -> starts service at t=30 after waiting 2s <= 5s!).
    res = run(cfg, seed=42, rep=0, trace_level="full", arrival_times=[0.0, 2.0, 28.0])

    assert res.arrivals_total == 3
    assert res.reneged_count == 1
    assert res.served_count == 2
    assert res.p_renege == pytest.approx(1.0 / 3.0)
    assert res.p_lost == pytest.approx(1.0 / 3.0)

    # C:2 must NEVER appear in staff_bind events; must transition to ABANDONED_QUEUE at t=7
    assert res.trace_events is not None
    c2_binds = [
        ev
        for ev in res.trace_events
        if ev.kind == "staff_bind" and ev.data.get("target") == "C:2"
    ]
    assert c2_binds == []

    c2_renege = [
        ev
        for ev in res.trace_events
        if ev.kind == "fsm" and ev.ent == "C:2" and ev.data.get("to") == "ABANDONED_QUEUE"
    ]
    assert len(c2_renege) == 1
    assert c2_renege[0].t == pytest.approx(7.0)

    # Little's Law: C:2 waited 5s in queue, C:3 waited 2s -> integral = 7.0s
    assert res.lq_integral == pytest.approx(7.0)
    assert res.little_queue_diff == pytest.approx(0.0, abs=1e-12)


def test_little_law_finite_horizon_with_nonempty_boundary_queue() -> None:
    """Exact Little's Law holds on [0, T] and [warmup, T] even when queue is non-empty at T_end."""
    # Overloaded system: arrivals every 2s, service 10s -> queue grows continuously and is non-empty at T=50
    cfg = _make_base_mode_a_config(
        horizon_days=50.0 / SECONDS_PER_DAY,
        warmup_days=15.0 / SECONDS_PER_DAY,
        round_the_clock=True,
        n_staff=1,
        service_mean_sec=10.0,
        service_scv=0.0,
        k_q=100,
    )
    arrivals = [float(2 * k) for k in range(25)]  # t = 0, 2, ..., 48
    res = run(cfg, seed=1, rep=0, arrival_times=arrivals)

    # At T=50, 5 customers were served (0..10, 10..20, 20..30, 30..40, 40..50), ~20 still queued!
    assert res.lq_max >= 15.0
    assert res.lq_integral > 0.0
    assert res.sum_wait_in_window > 0.0
    assert res.little_queue_diff < 1e-9
    assert res.little_queue_diff_full < 1e-9

    # Also test stochastic NHPP with heavy load leaving queue non-empty at T_end
    cfg_stoch = _make_base_mode_a_config(
        horizon_days=0.25,
        warmup_days=0.0,
        round_the_clock=True,
        n_staff=1,
        rate_per_sec=0.05,
        service_mean_sec=30.0,
        service_scv=1.0,
        k_q=200,
        patience_mean_sec=120.0,
        patience_det=False,
    )
    res_stoch = run(cfg_stoch, seed=99, rep=3)
    assert res_stoch.lq_integral > 0.0
    assert res_stoch.little_queue_diff < 1e-9


def test_determinism_identical_digest_and_cross_process(run_python_with_hashseed) -> None:
    """Two runs with same (config, seed, rep) yield identical trace_digest across PYTHONHASHSEED."""
    cfg = _make_base_mode_a_config(
        horizon_days=1.0,
        round_the_clock=False,
        n_staff=2,
        rate_per_sec=20.0 / SECONDS_PER_HOUR,
        service_mean_sec=45.0,
        service_scv=1.0,
        k_q=10,
        balk_gamma=2.0,
        patience_mean_sec=300.0,
        patience_det=False,
    )
    cfg.arrivals.p_notready = 0.1
    cfg.arrivals.return_only_share = 0.05

    res1 = run(cfg, seed=42, rep=0, trace_level="full")
    res2 = run(cfg, seed=42, rep=0, trace_level="full")

    assert res1.events_count > 50
    assert res1.trace_digest == res2.trace_digest
    assert res1.arrivals_total == res2.arrivals_total
    assert res1.served_count == res2.served_count
    assert res1.wq1_mean == res2.wq1_mean

    script = (
        "from pvzsim.model.config import ScenarioConfig, DistConfig, EmployeeConfig, ShiftInterval, SECONDS_PER_DAY, SECONDS_PER_HOUR; "
        "from pvzsim.runtime.engine import run; "
        "cfg = ScenarioConfig.default_ozon(); "
        "cfg.general.mode = 'exogenous_A'; "
        "cfg.general.horizon_days = 1.0; "
        "cfg.general.warmup_days = 0.0; "
        "res = run(cfg, seed=42, rep=0, trace_level='full'); "
        "print(res.trace_digest)"
    )
    d1 = run_python_with_hashseed(script, "1")
    d2 = run_python_with_hashseed(script, "987654321")
    assert d1 == d2
    assert len(d1) == 64


def test_close_policy_serve_queued_vs_hard_close() -> None:
    """serve_queued finishes queued customers in overtime; hard_close cancels queued at CLOSE."""
    # Day 0: open 09:00 (32400), close 21:00 (75600).
    # Arrivals at 20:58:00 (75480), 20:59:00 (75540), 20:59:30 (75570) with 120s service each.
    # C1: 75480..75600 (ends right at 75600 or 75600+epsilon; let's start at 75500 -> 75500..75620).
    # C2 arrives 75540, C3 arrives 75570 -> both queued at CLOSE (75600)!
    arrivals = [75500.0, 75540.0, 75570.0]

    cfg_sq = _make_base_mode_a_config(
        horizon_days=1.0,
        round_the_clock=False,
        n_staff=1,
        service_mean_sec=120.0,
        service_scv=0.0,
    )
    cfg_sq.general.close_policy = "serve_queued"
    res_sq = run(cfg_sq, seed=42, rep=0, arrival_times=arrivals)

    # C1 finishes 75620, C2 finishes 75740, C3 finishes 75860 -> overtime = 75860 - 75600 = 260s
    assert res_sq.arrivals_total == 3
    assert res_sq.served_count == 3
    assert res_sq.left_at_close_count == 0
    assert res_sq.overtime_sec == pytest.approx(260.0)
    assert res_sq.little_queue_diff == pytest.approx(0.0, abs=1e-12)

    cfg_hc = _make_base_mode_a_config(
        horizon_days=1.0,
        round_the_clock=False,
        n_staff=1,
        service_mean_sec=120.0,
        service_scv=0.0,
    )
    cfg_hc.general.close_policy = "hard_close"
    res_hc = run(cfg_hc, seed=42, rep=0, trace_level="full", arrival_times=arrivals)

    # C1 finishes current service (75620), C2 and C3 cancelled at CLOSE (75600) as LEFT_AT_CLOSE
    assert res_hc.arrivals_total == 3
    assert res_hc.served_count == 1
    assert res_hc.left_at_close_count == 2
    assert res_hc.overtime_sec == pytest.approx(0.0)
    assert res_hc.little_queue_diff == pytest.approx(0.0, abs=1e-12)

    assert res_hc.trace_events is not None
    left_events = [
        ev
        for ev in res_hc.trace_events
        if ev.kind == "fsm" and ev.data.get("to") == "LEFT_AT_CLOSE"
    ]
    assert len(left_events) == 2
    assert all(ev.t == pytest.approx(cfg_hc.general.close_sec) for ev in left_events)


def test_mode_a_not_ready_and_validation_errors() -> None:
    """Mode A tracks exogenous p_notready encounters; invalid configs raise cleanly."""
    cfg = _make_base_mode_a_config(
        horizon_days=1.0,
        round_the_clock=False,
        n_staff=2,
        rate_per_sec=0.01,
        service_mean_sec=20.0,
        service_scv=0.5,
    )
    cfg.arrivals.p_notready = 1.0
    res = run(cfg, seed=10, rep=0)
    assert res.arrivals_total > 100
    assert res.not_ready_count == res.arrivals_total
    assert res.left_not_ready_count == res.arrivals_total
    assert res.served_count == 0

    # endogenous_B runs in Stage 8; invalid mode raises ValueError
    cfg_bad = ScenarioConfig.default_ozon()
    cfg_bad.general.mode = "unknown_mode"
    with pytest.raises(ValueError):
        run(cfg_bad)

    # Invalid trace_level
    with pytest.raises(ValueError):
        run(cfg, trace_level="invalid")


def test_serve_queued_allows_post_close_renege_and_crn_invariance() -> None:
    """Reneging continues after CLOSE under serve_queued; CRN keeps attributes identical across c."""
    # Post-CLOSE renege test: C1 arrives at 75500 (service 120s -> ends 75620).
    # C2 arrives at 75590 with patience=20s -> must renege at 75610 (> CLOSE=75600).
    cfg = _make_base_mode_a_config(
        horizon_days=1.0,
        round_the_clock=False,
        n_staff=1,
        service_mean_sec=120.0,
        service_scv=0.0,
        patience_mean_sec=20.0,
        patience_det=True,
    )
    cfg.general.close_policy = "serve_queued"
    res = run(cfg, seed=42, rep=0, trace_level="full", arrival_times=[75500.0, 75590.0])
    assert res.arrivals_total == 2
    assert res.served_count == 1
    assert res.reneged_count == 1
    assert res.left_at_close_count == 0
    assert res.trace_events is not None
    renege_evs = [
        ev for ev in res.trace_events if ev.kind == "fsm" and ev.data.get("to") == "ABANDONED_QUEUE"
    ]
    assert len(renege_evs) == 1
    assert renege_evs[0].t == pytest.approx(75610.0)

    # CRN check: changing c=1 -> c=2 with same (seed, rep) keeps identical arrival count & service_total
    cfg_c1 = _make_base_mode_a_config(
        horizon_days=1.0,
        round_the_clock=False,
        n_staff=1,
        rate_per_sec=15.0 / SECONDS_PER_HOUR,
        service_mean_sec=40.0,
        service_scv=1.0,
        k_q=100,
    )
    cfg_c2 = _make_base_mode_a_config(
        horizon_days=1.0,
        round_the_clock=False,
        n_staff=2,
        rate_per_sec=15.0 / SECONDS_PER_HOUR,
        service_mean_sec=40.0,
        service_scv=1.0,
        k_q=100,
    )
    r1 = run(cfg_c1, seed=77, rep=2)
    r2 = run(cfg_c2, seed=77, rep=2)
    assert r1.arrivals_total == r2.arrivals_total
    assert r1.served_count == r2.served_count == r1.arrivals_total
    # With c=2, faster customers on the second server can finish earlier (overtaking),
    # so the multiset and total sum of service durations are strictly identical under CRN.
    assert sum(r1.service_total_list) == pytest.approx(sum(r2.service_total_list))
    assert sorted(r1.service_total_list) == pytest.approx(sorted(r2.service_total_list))
    assert r2.wq1_mean <= r1.wq1_mean

