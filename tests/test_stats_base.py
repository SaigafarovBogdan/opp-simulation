"""Unit tests for TimeWeightedAccumulator, StatsCollector, and RunResult."""

from __future__ import annotations

import pytest

from pvzsim.core.stats import RunResult, StatsCollector, TimeWeightedAccumulator
from pvzsim.runtime.trace import TraceLogger


def test_time_weighted_accumulator_basic_and_nonmutating_queries() -> None:
    acc = TimeWeightedAccumulator(t_start=0.0, initial_value=0.0)
    acc.add_delta(10.0, 2.0)  # [0, 10): 0 -> 0; from 10: 2
    acc.add_delta(25.0, 1.0)  # [10, 25): 2 -> 30; from 25: 3
    acc.update(35.0, 1.0)  # [25, 35): 3 -> 30; from 35: 1

    # Pure read-only integral/mean queries before and after another update
    assert acc.integral(40.0) == pytest.approx(65.0)
    assert acc.mean(40.0) == pytest.approx(65.0 / 40.0)
    assert acc.max_value == pytest.approx(3.0)

    acc.update(45.0, 0.0)  # [35, 45): 1 -> 10; total = 70
    assert acc.integral(50.0) == pytest.approx(70.0)
    assert acc.mean(50.0) == pytest.approx(70.0 / 50.0)


def test_time_weighted_accumulator_warmup_clipping_and_reset() -> None:
    # Pre-warmup spike of 10 should NOT leak into [100, 200] max or integral
    acc = TimeWeightedAccumulator(t_start=0.0, initial_value=0.0, warmup_end=100.0)
    acc.update(20.0, 10.0)
    acc.update(50.0, 3.0)  # active across warmup boundary t=100
    acc.update(140.0, 1.0)  # [100, 140) at value 3 -> 120
    assert acc.integral(200.0) == pytest.approx(3.0 * 40.0 + 1.0 * 60.0)
    assert acc.mean(200.0) == pytest.approx(180.0 / 100.0)
    assert acc.max_value == pytest.approx(3.0)

    # Explicit reset shifts window cleanly while preserving current value (1.0)
    acc.reset(160.0)
    acc.update(180.0, 4.0)
    assert acc.integral(200.0) == pytest.approx(1.0 * 20.0 + 4.0 * 20.0)
    assert acc.mean(200.0) == pytest.approx(100.0 / 40.0)
    assert acc.max_value == pytest.approx(4.0)


def test_time_weighted_accumulator_zero_duration_spike_ignored_in_max() -> None:
    acc = TimeWeightedAccumulator(t_start=0.0, initial_value=0.0)
    acc.update(10.0, 1.0)
    acc.update(10.0, 0.0)
    acc.update(20.0, 0.0)
    assert acc.integral(20.0) == pytest.approx(0.0)
    assert acc.max_value == pytest.approx(0.0)


def test_time_weighted_accumulator_errors() -> None:
    acc = TimeWeightedAccumulator(t_start=0.0)
    acc.update(10.0, 2.0)
    with pytest.raises(ValueError):
        acc.update(5.0, 1.0)
    with pytest.raises(ValueError):
        acc.integral(8.0)


def test_stats_collector_little_law_with_nonempty_boundaries_and_warmup() -> None:
    stats = StatsCollector(t_start=0.0, warmup_end=50.0)

    # Chronological event order:
    # t=30: C:1 arrives & enqueues T:1
    stats.record_arrival(30.0, "C:1")
    stats.record_queue_enq(30.0, "T:1")

    # t=60: C:2 arrives & enqueues T:2
    stats.record_arrival(60.0, "C:2")
    stats.record_queue_enq(60.0, "T:2")

    # t=70: T:1 dequeues and starts service; T:1 finishes at t=80
    stats.record_queue_deq(70.0, "T:1")
    wq1_1 = stats.record_start_service_1(70.0, "C:1", 30.0)
    stats.record_served(80.0, "C:1", t_arr=30.0, wq1=wq1_1, service_total=10.0)

    # t=85: C:3 arrives & stays in queue at T_end=100
    stats.record_arrival(85.0, "C:3")
    stats.record_queue_enq(85.0, "T:3")

    # t=90: T:2 dequeues and starts service; finishes at t=98
    stats.record_queue_deq(90.0, "T:2")
    wq1_2 = stats.record_start_service_1(90.0, "C:2", 60.0)
    stats.record_served(98.0, "C:2", t_arr=60.0, wq1=wq1_2, service_total=8.0)

    # t=95: C:4 arrives and balks immediately
    stats.record_arrival(95.0, "C:4")
    stats.record_balk(95.0, "C:4")

    # Staff states: E1 starts OFF_SHIFT, goes IDLE at 0, SERVING [70, 80) and [90, 100)
    stats.record_staff_state(0.0, "E1", "IDLE", initial=True)
    stats.record_staff_state(70.0, "E1", "SERVING_SESSION")
    stats.record_staff_state(80.0, "E1", "IDLE")
    stats.record_staff_state(90.0, "E1", "SERVING_SESSION")

    trace = TraceLogger(level="full")
    trace.log(60.0, "spawn", "C:2", "entrance", {"t": 60.0})

    res: RunResult = stats.finalize(t_end=100.0, seed=7, rep=1, trace_logger=trace, sl_threshold_sec=35.0)

    # C:1 was pre-warmup, so window arrivals are C:2, C:3, C:4 (3 total)
    assert res.arrivals_total == 3
    assert res.served_count == 1  # C:2 only
    assert res.balked_count == 1  # C:4
    assert res.p_balk == pytest.approx(1.0 / 3.0)
    assert res.sl(35.0) == pytest.approx(1.0 / 3.0)  # C:2 had wq1=30 <= 35; C:3 not served; C:4 balked
    assert res.sl_served(35.0) == pytest.approx(1.0)
    assert res.sl_served(20.0) == pytest.approx(0.0)

    # Little's Law on [50, 100]:
    # T1 in [50, 70) -> 20s; T2 in [60, 90) -> 30s; T3 in [85, 100) -> 15s; total = 65s
    assert res.lq_integral == pytest.approx(65.0)
    assert res.sum_wait_in_window == pytest.approx(65.0)
    assert res.little_queue_diff == pytest.approx(0.0, abs=1e-12)
    assert res.little_queue_diff_full == pytest.approx(0.0, abs=1e-12)
    assert res.lq_mean == pytest.approx(65.0 / 50.0)
    assert res.lq_max == pytest.approx(2.0)

    # Staff utilization in [50, 100] (50s window): busy [70,80) + [90,100) = 20s -> 0.4
    assert res.staff_time_by_state["SERVING_SESSION"] == pytest.approx(20.0)
    assert res.staff_time_by_state["IDLE"] == pytest.approx(30.0)
    assert res.staff_utilization == pytest.approx(0.4)

    assert res.seed == 7
    assert res.rep == 1
    assert res.events_count == 1
    assert res.trace_events is not None and len(res.trace_events) == 1
    assert len(res.trace_digest) == 64
