"""Unit and integration tests for Stage 9: multi-process runner, CRN, sequential stopping, and cancellation."""

from __future__ import annotations

import threading
from dataclasses import replace

import numpy as np
import pytest

from pvzsim.core.stats import RunResult, SequentialStopStatus
from pvzsim.experiments.runner import (
    PairedCRNResult,
    RunCancelledError,
    ScenarioResult,
    _run_replication_task,
    run_paired_crn,
    run_replications,
    run_until_converged,
)
from pvzsim.model.config import (
    SECONDS_PER_DAY,
    SECONDS_PER_HOUR,
    DistConfig,
    EmployeeConfig,
    FlightSchedule,
    ScenarioConfig,
    ShiftInterval,
)


def _make_fast_mode_a_config(*, horizon_days: float = 1.0, rate_per_hour: float = 12.0) -> ScenarioConfig:
    cfg = ScenarioConfig.default_ozon()
    cfg.name = "fast_mode_a"
    cfg.general.mode = "exogenous_A"
    cfg.general.horizon_days = horizon_days
    cfg.general.warmup_days = 0.0
    cfg.general.round_the_clock = False
    cfg.general.open_sec = 9.0 * SECONDS_PER_HOUR
    cfg.general.close_sec = 21.0 * SECONDS_PER_HOUR

    cfg.arrivals.breaks_sec = [cfg.general.open_sec, cfg.general.close_sec]
    cfg.arrivals.rates_visit_per_sec = [rate_per_hour / SECONDS_PER_HOUR]
    cfg.arrivals.weekday_mults = [1.0]
    cfg.arrivals.promo_mults = [1.0]
    cfg.arrivals.cox_cv = 0.0
    cfg.arrivals.return_only_share = 0.0
    cfg.arrivals.p_notready = 0.0

    cfg.operations.identify = DistConfig(family="exp", mean=30.0, scv=1.0)
    cfg.operations.search = DistConfig(family="exp", mean=40.0, scv=1.0)
    cfg.operations.handover = DistConfig(family="exp", mean=20.0, scv=1.0)
    cfg.customer.p_fitting = 0.0
    cfg.customer.p_refusal = 0.0
    cfg.staff.employees = [
        EmployeeConfig(
            emp_id="E1",
            name="Emp 1",
            shifts=[ShiftInterval(start_sec=cfg.general.open_sec, end_sec=cfg.general.close_sec)],
        )
    ]
    return cfg


def _make_fast_mode_b_config(
    *,
    horizon_days: float = 2.0,
    warmup_days: float = 0.0,
    n_staff: int = 2,
    flight_hour: float = 10.0,
    cox_cv: float = 0.2,
) -> ScenarioConfig:
    cfg = ScenarioConfig.default_ozon()
    cfg.name = f"fast_mode_b_s{n_staff}_f{int(flight_hour)}"
    cfg.general.mode = "endogenous_B"
    cfg.general.horizon_days = horizon_days
    cfg.general.warmup_days = warmup_days
    cfg.arrivals.cox_cv = cox_cv
    cfg.staff.employees = [
        EmployeeConfig(
            emp_id=f"E{i+1}",
            name=f"Emp {i+1}",
            shifts=[
                ShiftInterval(
                    start_sec=cfg.general.open_sec,
                    end_sec=cfg.general.close_sec,
                )
            ],
        )
        for i in range(n_staff)
    ]
    cfg.logistics.flights = [
        FlightSchedule(
            flight_id="F1",
            cutoff_sec=max(0.0, (flight_hour - 2.0) * SECONDS_PER_HOUR),
            arrival_sec=flight_hour * SECONDS_PER_HOUR,
        )
    ]
    return cfg


# ---------------------------------------------------------------------------
# 1. Windows spawn ProcessPoolExecutor bit-exact determinism & ordering
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["exogenous_A", "endogenous_B"])
def test_parallel_process_pool_matches_sequential_bitwise(mode: str) -> None:
    """Parallel ProcessPoolExecutor (n_workers=2) matches sequential (n_workers=1) bit-for-bit."""
    if mode == "exogenous_A":
        cfg = _make_fast_mode_a_config(horizon_days=1.0)
    else:
        cfg = _make_fast_mode_b_config(horizon_days=2.0)

    # Run with trace_level="full" to compare trace_digest bit-for-bit across Windows spawn processes
    seq_res = run_replications(
        cfg,
        seed=123,
        n_reps=4,
        n_workers=1,
        trace_level="full",
    )
    par_res = run_replications(
        cfg,
        seed=123,
        n_reps=4,
        n_workers=2,
        trace_level="full",
    )

    assert isinstance(seq_res, ScenarioResult)
    assert isinstance(par_res, ScenarioResult)
    assert seq_res.cancelled is False
    assert par_res.cancelled is False
    assert seq_res.reps == [0, 1, 2, 3]
    assert par_res.reps == [0, 1, 2, 3]

    for r_seq, r_par in zip(seq_res.results, par_res.results, strict=True):
        assert r_par.rep == r_seq.rep
        assert r_par.seed == r_seq.seed
        assert r_par.trace_digest != ""
        assert r_par.trace_digest == r_seq.trace_digest
        assert r_par.events_count == r_seq.events_count
        assert r_par.arrivals_total == r_seq.arrivals_total
        assert r_par.served_count == r_seq.served_count
        assert r_par.wq1_mean == r_seq.wq1_mean
        assert r_par.sl() == r_seq.sl()
        assert r_par.p_lost == r_seq.p_lost
        assert r_par.instant_fill_rate_visit == r_seq.instant_fill_rate_visit
        assert r_par.economic_cost_C == r_seq.economic_cost_C
        assert r_par.order_state_counts == r_seq.order_state_counts


def test_unsorted_reps_returned_in_ascending_order_with_default_trace_off() -> None:
    """Explicit out-of-order reps are sorted ascending and default trace_level is 'off'."""
    cfg = _make_fast_mode_a_config(horizon_days=1.0)
    res = run_replications(
        cfg,
        seed=7,
        reps=[5, 1, 3, 0, 2],
        n_workers=2,
    )
    assert res.reps == [0, 1, 2, 3, 5]
    assert [r.rep for r in res.results] == [0, 1, 2, 3, 5]
    for r in res.results:
        assert r.trace_events is None
        assert r.events_count == 0

    vec = res.metric_values("wq1_mean")
    assert len(vec) == 5
    assert vec == [r.wq1_mean for r in res.results]
    assert res.metric_values("sl", sl_tau=60.0) == [r.sl(60.0) for r in res.results]


def test_top_level_worker_direct_call() -> None:
    """_run_replication_task executes cleanly as a top-level picklable function."""
    cfg = _make_fast_mode_a_config(horizon_days=1.0)
    out = _run_replication_task((cfg, 42, 2, "off", 300.0))
    assert isinstance(out, RunResult)
    assert out.seed == 42
    assert out.rep == 2


# ---------------------------------------------------------------------------
# 2. Paired CRN variance reduction test
# ---------------------------------------------------------------------------


def test_paired_crn_reduces_difference_variance() -> None:
    """CRN (identical seed, rep) gives significantly lower Var(Delta_r) than independent seeds."""
    cfg_morning = _make_fast_mode_b_config(horizon_days=3.0, n_staff=1, flight_hour=10.0, cox_cv=0.3)
    cfg_evening = _make_fast_mode_b_config(horizon_days=3.0, n_staff=1, flight_hour=18.0, cox_cv=0.3)

    n_reps = 14
    metrics = ("sl", "wq1_mean", "instant_fill_rate_visit", "economic_cost_C")

    paired = run_paired_crn(
        cfg_morning,
        cfg_evening,
        seed=42,
        n_reps=n_reps,
        metrics=metrics,
        n_workers=2,
    )

    assert isinstance(paired, PairedCRNResult)
    assert paired.cancelled is False
    assert paired.reps == list(range(n_reps))
    assert set(paired.comparisons.keys()) == set(metrics)

    # Compare CRN difference variance against independent seeds for Scenario B
    indep_b = run_replications(
        cfg_evening,
        seed=9999,
        n_reps=n_reps,
        n_workers=2,
    )

    crn_deltas_fill = np.array(paired.result_a.metric_values("instant_fill_rate_visit")) - np.array(
        paired.result_b.metric_values("instant_fill_rate_visit")
    )
    indep_deltas_fill = np.array(paired.result_a.metric_values("instant_fill_rate_visit")) - np.array(
        indep_b.metric_values("instant_fill_rate_visit")
    )

    var_crn = float(np.var(crn_deltas_fill, ddof=1))
    var_indep = float(np.var(indep_deltas_fill, ddof=1))
    assert var_crn < var_indep * 0.7

    # Also verify PairedComparisonResult consistency
    comp = paired.comparisons["instant_fill_rate_visit"]
    assert comp.n == n_reps
    assert comp.mean_diff == pytest.approx(comp.mean_a - comp.mean_b, abs=1e-12)
    assert comp.mean_diff > 0.0  # Morning flight has higher instant fill rate than 18:00 flight


# ---------------------------------------------------------------------------
# 3. Sequential stopping (`run_until_converged`)
# ---------------------------------------------------------------------------


def test_run_until_converged_stops_within_bounds_and_batches() -> None:
    """run_until_converged respects n_min, n_max, batch_size and populates SequentialStopStatus."""
    cfg = _make_fast_mode_a_config(horizon_days=1.0, rate_per_hour=10.0)

    # Case A: loose tolerance -> converges immediately at n_min
    res_fast = run_until_converged(
        cfg,
        seed=10,
        target_metrics=("sl", "wq1_mean"),
        n_min=6,
        n_max=20,
        batch_size=4,
        rel_tol=0.50,
        abs_tols=0.25,
        n_workers=1,
    )
    assert res_fast.stopping is not None
    assert isinstance(res_fast.stopping, SequentialStopStatus)
    assert res_fast.stopping.converged is True
    assert len(res_fast.results) == 6
    assert res_fast.reps == list(range(6))

    # Case B: ultra-tight tolerance -> runs in batches until n_max
    batch_counts: list[int] = []

    def _cb(done: int, total: int, _res: RunResult) -> None:
        batch_counts.append(done)
        assert total == 12

    res_cap = run_until_converged(
        cfg,
        seed=10,
        target_metrics=("wq1_mean", "sl"),
        n_min=4,
        n_max=12,
        batch_size=4,
        rel_tol=1e-6,
        abs_tols=1e-6,
        n_workers=2,
        progress_callback=_cb,
    )
    assert res_cap.stopping is not None
    assert res_cap.stopping.n == 12
    assert len(res_cap.results) == 12
    assert res_cap.reps == list(range(12))
    assert batch_counts == list(range(1, 13))


# ---------------------------------------------------------------------------
# 4. Progress callback and cancellation (`cancel_event`)
# ---------------------------------------------------------------------------


def test_progress_callback_and_sequential_cancellation() -> None:
    """progress_callback tracks progress and cancel_event stops cleanly."""
    cfg = _make_fast_mode_a_config(horizon_days=1.0)
    seen: list[tuple[int, int, int]] = []
    cancel_ev = threading.Event()

    def on_progress(completed: int, total: int, result: RunResult) -> None:
        seen.append((completed, total, result.rep))
        if completed >= 3:
            cancel_ev.set()

    res = run_replications(
        cfg,
        seed=42,
        n_reps=10,
        n_workers=1,
        progress_callback=on_progress,
        cancel_event=cancel_ev,
        raise_on_cancel=False,
    )
    assert res.cancelled is True
    assert len(res.results) == 3
    assert res.reps == [0, 1, 2]
    assert seen == [(1, 10, 0), (2, 10, 1), (3, 10, 2)]

    # With raise_on_cancel=True -> RunCancelledError
    cancel_ev2 = threading.Event()

    def on_progress_raise(completed: int, total: int, result: RunResult) -> None:
        if completed >= 2:
            cancel_ev2.set()

    with pytest.raises(RunCancelledError):
        run_replications(
            cfg,
            seed=42,
            n_reps=8,
            n_workers=1,
            progress_callback=on_progress_raise,
            cancel_event=cancel_ev2,
            raise_on_cancel=True,
        )


def test_parallel_cancellation_returns_partial_or_raises() -> None:
    """ProcessPoolExecutor cancels remaining futures immediately when cancel_event is set."""
    cfg = _make_fast_mode_b_config(horizon_days=2.0)
    cancel_ev = threading.Event()
    completed_events: list[int] = []

    def on_progress(completed: int, total: int, _res: RunResult) -> None:
        completed_events.append(completed)
        if completed >= 2:
            cancel_ev.set()

    res = run_replications(
        cfg,
        seed=55,
        n_reps=12,
        n_workers=2,
        progress_callback=on_progress,
        cancel_event=cancel_ev,
        raise_on_cancel=False,
    )
    assert res.cancelled is True
    assert 2 <= len(res.results) < 12
    assert res.reps == sorted(res.reps)
    assert [r.rep for r in res.results] == res.reps

    # Pre-set cancel_event with raise_on_cancel=True on run_until_converged and run_paired_crn
    preset_cancel = threading.Event()
    preset_cancel.set()
    with pytest.raises(RunCancelledError):
        run_until_converged(
            cfg,
            n_min=4,
            n_max=8,
            n_workers=2,
            cancel_event=preset_cancel,
            raise_on_cancel=True,
        )

    paired_cancelled = run_paired_crn(
        cfg,
        replace(cfg, name="b"),
        n_reps=4,
        n_workers=2,
        cancel_event=preset_cancel,
    )
    assert paired_cancelled.cancelled is True
    assert paired_cancelled.reps == []
    assert paired_cancelled.comparisons == {}


# ---------------------------------------------------------------------------
# 5. Argument validation
# ---------------------------------------------------------------------------


def test_runner_argument_validation() -> None:
    """Invalid runner parameters raise clear ValueError / TypeError."""
    cfg = _make_fast_mode_a_config()
    with pytest.raises(ValueError):
        run_replications(cfg, n_workers=0)
    with pytest.raises(ValueError):
        run_replications(cfg, n_reps=0)
    with pytest.raises(ValueError):
        run_replications(cfg, reps=[1, 1])
    with pytest.raises(ValueError):
        run_replications(cfg, trace_level="invalid")
    with pytest.raises(ValueError):
        run_replications(cfg, alpha=1.2)
    with pytest.raises(ValueError):
        run_until_converged(cfg, n_min=10, n_max=5)
    with pytest.raises(ValueError):
        run_until_converged(cfg, target_metrics=())
    with pytest.raises(ValueError):
        run_paired_crn(cfg, cfg, metrics=())
