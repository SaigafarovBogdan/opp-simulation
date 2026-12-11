"""Check that dashboard numbers and chart domains match the simulation window."""

from __future__ import annotations

import pytest

from pvzsim.core.stats import AVAILABLE_SHIFT_STATES, RunResult
from pvzsim.gui.pipeline_view import ReplayReducer
from pvzsim.gui.result_data import build_dashboard
from pvzsim.gui.run_workflow import RunOptions, RunSession, execute_run
from pvzsim.model.config import SECONDS_PER_DAY, ScenarioConfig
from pvzsim.model.validator import validate_config
from pvzsim.runtime.trace import TraceEvent


def _session(result: RunResult, mode: str = "endogenous_B") -> RunSession:
    config = ScenarioConfig.default_ozon()
    config.general.mode = mode
    return RunSession(config, RunOptions(), result, None)


@pytest.mark.parametrize("mode", ["exogenous_A", "endogenous_B"])
def test_dashboard_matches_real_runs_after_warmup(mode: str) -> None:
    cfg = ScenarioConfig.default_ozon()
    cfg.general.mode = mode
    cfg.general.horizon_days = 2.0
    cfg.general.warmup_days = 1.5
    session = execute_run(cfg, RunOptions(seed=13, sl_threshold_sec=150, diagnostics=True))
    result = session.result
    assert result.arrivals_total > 0
    data = build_dashboard(session)
    assert data.start_sec == 1.5 * SECONDS_PER_DAY and data.end_sec == 2 * SECONDS_PER_DAY
    assert "прогрев 1,5 сут · seed 13" in data.metadata
    assert "≤ 2,5 мин" in data.tiles[0].detail
    assert float(data.tiles[0].value.removesuffix(" %").replace(",", ".")) == pytest.approx(100 * result.sl(), abs=0.05)
    assert data.outcomes[0].value == result.served_count and data.outcomes[1].value == result.lost_count
    assert sum(item.value for item in data.outcomes) == result.arrivals_total
    assert sum(item.value for item in data.staff) == pytest.approx(
        sum(seconds for name, seconds in result.staff_time_by_state.items() if name in AVAILABLE_SHIFT_STATES)
    )
    assert data.waits[0].samples == len(result.wq1_list)
    start_frame = ReplayReducer.seek(result.trace_events, data.start_sec)
    end_frame = ReplayReducer.seek(result.trace_events, data.end_sec)
    assert data.series[0].points[0] == (data.start_sec, start_frame.queue_len)
    assert data.series[0].points[-1] == (data.end_sec, end_frame.queue_len)
    assert data.diagnostics and any(row.label == "Закон Литтла · очередь" for row in data.diagnostics)
    if mode == "endogenous_B":
        assert data.tiles[1].detail.startswith(f"{result.instant_ready_visits} из {result.primary_pickup_visits}")
        assert float(data.tiles[3].value.removesuffix(" %").replace(",", ".")) == pytest.approx(
            100 * result.shelf_fill_ratio, abs=0.05
        )
        assert data.series[1].points[0] == (data.start_sec, start_frame.shelf_count)
        assert data.series[1].points[-1] == (data.end_sec, end_frame.shelf_count)
    else:
        assert data.tiles[1].value == str(result.served_count)
        assert len(data.series) == 1
        assert not any(row.label == "Оценка запаса" for row in data.diagnostics)


def test_missing_observations_are_not_displayed_as_success_or_zero() -> None:
    result = RunResult(t_end=100, warmup_end=100)
    assert result.sl() == 1.0
    data = build_dashboard(_session(result))
    assert all(tile.value == "—" for tile in data.tiles)
    assert not data.outcomes and not data.staff
    assert all(row.mean == row.p95 == "—" and row.samples == 0 for row in data.waits)
    assert all(not curve.points for curve in data.series)
    assert data.diagnostics is None


def test_valid_zero_is_distinct_from_missing_denominator() -> None:
    data = build_dashboard(_session(RunResult(t_end=100, arrivals_total=5)))
    assert data.tiles[0].value == "0 %"
    assert data.tiles[1].value == "—"
    assert data.tiles[2].detail == "0 из 5 визитов"
    assert data.tiles[3].value == "0 %"


def test_wait_quantile_and_loss_reasons_do_not_count_retries_as_losses() -> None:
    result = RunResult(t_end=1000, arrivals_total=14, served_count=2, lost_count=3,
                       balked_count=1, reneged_count=1, left_not_ready_count=9,
                       wq1_list=[0, 100, 200], wq1_served_list=[100, 200])
    data = build_dashboard(_session(result))
    first = data.waits[0]
    assert (first.mean, first.p95, first.samples) == ("1 мин 40 с", "3 мин 10 с", 3)
    assert data.outcomes[1].value == 3 and "доставка 1" in data.outcomes[1].detail
    assert data.outcomes[2].value == 9


def test_trace_steps_use_same_time_order_and_preserve_peak_when_compacted() -> None:
    trace = [TraceEvent(1, "queue_enq", "C:1", "queue", {"queue_len": 7})]
    for t in range(20, 2000):
        n = 25 if t == 1011 else t % 2
        trace.append(TraceEvent(t, "queue_enq", "C:1", "queue", {"queue_len": n}))
    trace.append(TraceEvent(1999, "queue_deq", "C:1", "queue", {"queue_len": 2}))
    result = RunResult(t_end=2000, warmup_end=2, trace_events=trace)
    points = build_dashboard(_session(result)).series[0].points
    assert points[0] == (2, 7) and points[-1] == (2000, 2)
    peak = points.index((1011, 25))
    assert points[peak + 1] == (1012, 0)
    assert len(points) <= 966


def test_aggregate_trace_does_not_invent_queue_observations() -> None:
    result = RunResult(t_end=100, trace_events=[TraceEvent(0, "stock", "STORAGE", "shelves", {"stock_count": 5})])
    queue, stock = build_dashboard(_session(result)).series
    assert queue.points == ()
    assert stock.points == ((0, 5), (100, 5))


def test_full_trace_distinguishes_empty_stock_and_reports_shared_capacity() -> None:
    result = RunResult(t_end=100, trace_events=[TraceEvent(10, "fsm", "E:1", "counter", {"to": "IDLE"})])
    session = _session(result)
    session.config.logistics.return_uses_shelf = True
    data = build_dashboard(session)
    assert all(curve.points == ((0, 0), (100, 0)) for curve in data.series)
    assert "без возвратов" in data.tiles[3].detail and "без возвратов" in data.series[1].detail


def test_no_window_does_not_present_little_law_as_an_observed_pass() -> None:
    session = _session(RunResult(t_end=100, warmup_end=100))
    session = RunSession(session.config, RunOptions(diagnostics=True), session.result, validate_config(session.config))
    data = build_dashboard(session)
    assert data.diagnostics is not None
    row = next(item for item in data.diagnostics if item.label.startswith("Закон Литтла"))
    assert row.detail == "Нет окна наблюдения." and row.accent == "muted"
