"""Playback, trace data, and compact Canvas layout of the shared workspace timeline."""

from __future__ import annotations

from collections.abc import Iterator
import tkinter as tk

import pytest

from pvzsim.core.stats import RunResult
from pvzsim.gui import timeline
from pvzsim.gui.pipeline_view import ReplayReducer, ReplayState
from pvzsim.gui.theme import COLORS, install_theme
from pvzsim.gui.timeline import TimelinePanel
from pvzsim.model.config import SECONDS_PER_DAY as DAY, SECONDS_PER_HOUR as HOUR
from pvzsim.model.config import EmployeeConfig, ScenarioConfig, ShiftInterval
from pvzsim.runtime.engine import run
from pvzsim.runtime.trace import TraceEvent


@pytest.fixture
def root() -> Iterator[tk.Tk]:
    try:
        window = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk display unavailable")
    window.withdraw()
    install_theme(window)
    try:
        yield window
    finally:
        window.destroy()


def _ev(t: float, event_kind: str, entity: str, **data) -> TraceEvent:
    return TraceEvent(t, event_kind, entity, "", data)


def _fsm(t: float, entity: str, previous: str, following: str) -> TraceEvent:
    return _ev(t, "fsm", entity, **{"from": previous, "to": following})


def _select_day(root: tk.Tk, panel: TimelinePanel, number: int) -> None:
    panel.day_combo.current(number - 1)
    panel.day_combo.event_generate("<<ComboboxSelected>>")
    root.update_idletasks()


def _texts(canvas: tk.Canvas, tag: str) -> list[str]:
    return [canvas.itemcget(item, "text") for item in canvas.find_withtag(tag)]


def test_steps_undo_one_event_and_seek_applies_all_ties(root: tk.Tk) -> None:
    start_stock = _ev(0, "stock", "STORAGE", action="initial_stock", count=8)
    start_customer = _ev(0, "spawn", "C:1")
    enqueue = _ev(10, "queue_enq", "C:1", queue_len=1)
    dequeue = _ev(10, "queue_deq", "C:1", queue_len=0)
    close = _ev(20, "signal", "CLOCK", signal="CLOSE")
    final_stock = _ev(20, "stock", "STORAGE", dock_count=3)
    events = [start_stock, start_customer, enqueue, dequeue, close, final_stock]
    frames: list[tuple[ReplayState, float]] = []
    panel = TimelinePanel(root, on_frame=lambda state, t: frames.append((state, t)))
    # An out-of-order entry is sorted, but ties preserve emission order.
    result = RunResult(t_end=20, trace_events=[*events[:2], close, enqueue, dequeue, final_stock,
                                               _ev(21, "stock", "STORAGE", dock_count=99)])
    panel.load_run_result(result, ScenarioConfig.default_ozon())
    assert panel.current_t == 0
    assert frames[-1] == (ReplayReducer.seek(events, 0), 0)
    assert panel.step_back() is start_customer
    assert panel.current_t == 0 and panel.state.arrivals_total == 0
    assert panel.step_back() is start_stock
    assert panel.state.shelf_count == 0
    assert panel.step_back() is None
    assert panel.step() is start_stock
    assert panel.step() is start_customer

    assert panel.step() is enqueue
    assert panel.current_t == 10 and panel.state.queue_len == 1
    assert panel.step() is dequeue
    assert panel.current_t == 10 and panel.state.queue_len == 0
    assert panel.step_back() is dequeue
    assert panel.current_t == 10 and panel.state.queue_items == ["C:1"]
    assert panel.seek_to(10) == ReplayReducer.seek(events, 10)

    assert panel.step() is close
    assert panel.current_t == 20 and panel.state.dock_count == 0
    assert panel.step() is final_stock
    assert panel.step() is None
    assert panel.state.dock_count == 3
    assert panel.step_back() is final_stock
    assert panel.current_t == 20 and panel.state.dock_count == 0
    assert panel.seek_to(500) == ReplayReducer.seek(events, 20)
    assert panel.current_t == 20
    assert panel.seek_to(-1) == ReplayReducer.seek(events, 0)
    assert panel.current_t == 0

    gap = panel.seek_to(15)
    assert frames[-1] == (gap, 15)
    assert gap.t == 10
    gap.queue_items.append("external")
    panel.state.queue_items.append("external")
    assert panel.state.queue_items == []
    assert frames[0][0].shelf_count == 8 and frames[0][0].t == 0
    panel.reset_button.invoke()
    assert panel.current_t == 0 and panel.state == ReplayReducer.seek(events, 0)


def test_backward_fold_uses_bounded_checkpoints(root: tk.Tk, monkeypatch: pytest.MonkeyPatch) -> None:
    events = [_ev(i // 3 + 1, "spawn", f"C:{i}") for i in range(1800)]
    clones = folds = 0
    clone = ReplayState.clone
    fold = timeline._apply_event_inplace

    def count_clone(state: ReplayState) -> ReplayState:
        nonlocal clones
        clones += 1
        return clone(state)

    def count_fold(state: ReplayState, event: TraceEvent) -> None:
        nonlocal folds
        folds += 1
        fold(state, event)

    monkeypatch.setattr(ReplayState, "clone", count_clone)
    monkeypatch.setattr(timeline, "_apply_event_inplace", count_fold)
    panel = TimelinePanel(root, on_frame=lambda _state, _t: None)
    panel.load_run_result(RunResult(t_end=700, trace_events=events), ScenarioConfig.default_ozon())
    assert folds == len(events)
    assert clones < 35
    assert panel.seek_to(700).arrivals_total == 1800
    folds = clones = 0
    assert panel.seek_to(510).arrivals_total == 1530
    assert folds < 256 and clones <= 2
    assert panel.step_back() is events[1529]
    assert panel.current_t == 510 and panel.state.arrivals_total == 1529
    assert panel.step() is events[1529]
    assert panel.state.arrivals_total == 1530


def test_playback_speed_pause_restart_and_destroy(root: tk.Tk, monkeypatch: pytest.MonkeyPatch) -> None:
    frames: list[tuple[int, float]] = []
    panel = TimelinePanel(root, on_frame=lambda state, t: frames.append((state.arrivals_total, t)))
    events = [_ev(t, "spawn", f"C:{i}") for i, t in enumerate((0, 4, 4, 20, 20))]
    panel.load_run_result(RunResult(t_end=20, trace_events=events), ScenarioConfig.default_ozon())
    assert tuple(panel.speed_combo.cget("values")) == ("×1", "×10", "×60", "×300", "×1000", "×10000")
    now = 100.0
    monkeypatch.setattr(timeline, "monotonic", lambda: now)

    def tick(elapsed: float) -> None:
        nonlocal now
        now += elapsed
        # Deliver a single Tk timer without depending on wall-clock timing in the test.
        panel.after_cancel(panel._after_id)
        panel._tick()

    panel.speed_combo.set("×60")
    panel.play_button.invoke()
    timer = panel._after_id
    assert panel.is_playing and timer is not None
    panel.play()
    assert panel._after_id == timer
    tick(0.125)
    assert frames[-1] == (3, 7.5) and panel.is_playing
    timer = panel._after_id
    panel.play_button.invoke()
    assert not panel.is_playing and timer not in root.tk.call("after", "info")

    panel.speed_combo.set("×300")
    panel.play()
    tick(0.125)
    assert frames[-1] == (5, 20) and not panel.is_playing and panel._after_id is None
    panel.play()
    assert frames[-1] == (1, 0) and panel.is_playing
    assert panel.step() is events[1]
    assert not panel.is_playing and frames[-1] == (2, 4)

    panel.play()
    timer = panel._after_id
    panel.destroy()
    assert timer not in root.tk.call("after", "info")
    assert not panel.is_playing


def test_days_include_closed_dates_nights_and_partial_horizon(root: tk.Tk) -> None:
    config = ScenarioConfig.default_ozon()
    config.staff.employees = [
        EmployeeConfig(shifts=[ShiftInterval(9 * HOUR, 11 * HOUR), ShiftInterval(13 * HOUR, 17 * HOUR)],
                       weekdays=[1, 3]),
        EmployeeConfig(emp_id="E2", shifts=[ShiftInterval(10 * HOUR, 14 * HOUR)], weekdays=[3]),
    ]
    end = 3 * DAY + 12.5 * HOUR
    night = _ev(2 * DAY + 23.75 * HOUR, "stock", "STORAGE", dock_count=2)
    at_end = _ev(end, "stock", "STORAGE", dock_count=3)
    events = [_ev(DAY + 9 * HOUR, "signal", "CLOCK", signal="OPEN"), night,
              _fsm(2 * DAY + 23.9 * HOUR, "E:extra", "OFF_SHIFT", "SHELVING"), at_end]
    panel = TimelinePanel(root, on_frame=lambda _state, _t: None)
    panel.pack(fill="both", expand=True)
    panel.load_run_result(RunResult(t_end=end, warmup_end=2 * DAY, trace_events=events), config)
    root.update_idletasks()
    assert tuple(panel.day_combo.cget("values")) == ("День 1", "День 2", "День 3", "День 4")
    assert panel.current_t == 0
    axis, staff = panel.axis_canvas, panel.staff_canvas
    assert not staff.find_withtag("timeline-plan")

    config.staff.employees[0].shifts.clear()
    _select_day(root, panel, 2)
    assert panel.current_t == DAY
    morning, afternoon = staff.find_withtag("timeline-plan")
    assert staff.coords(morning)[2] < staff.coords(afternoon)[0]
    assert _texts(axis, "timeline-open-label") == ["OPEN 09:00"]

    _select_day(root, panel, 3)
    assert panel.current_t == 2 * DAY and not staff.find_withtag("timeline-plan")
    assert panel.step() is night
    assert panel._clock_var.get() == "23:45:00" and panel.state.dock_count == 2

    _select_day(root, panel, 4)
    assert panel.current_t == 3 * DAY
    assert "12:30" in _texts(axis, "timeline-tick")
    assert not axis.find_withtag("timeline-close")
    morning, limited = staff.find_withtag("timeline-plan")
    assert staff.coords(morning)[2] < staff.coords(limited)[2] == panel._right
    (carried_work,) = staff.find_withtag("timeline-work")
    assert staff.itemcget(carried_work, "fill") == COLORS["teal"]
    assert staff.coords(carried_work)[::2] == [panel._left, panel._right]
    assert panel.step() is at_end
    assert panel.current_t == end and panel.state.dock_count == 3
    assert panel.step() is None


def test_canvas_work_queue_actual_markers_and_drawing_cache(root: tk.Tk) -> None:
    config = ScenarioConfig.default_ozon()
    events = [
        _fsm(8 * HOUR, "S:F1:D0", "SCHEDULED", "DEPARTED"),
        _ev(9 * HOUR, "signal", "CLOCK", signal="OPEN"),
        _fsm(9 * HOUR, "E:E1", "OFF_SHIFT", "IDLE"),
        _fsm(9.5 * HOUR, "S:F1:D0", "DELAYED", "ARRIVED"),
        _ev(10 * HOUR, "queue_enq", "C:1", queue_len=1),
        _ev(10 * HOUR, "queue_enq", "C:2", queue_len=2),
        _fsm(10 * HOUR, "E:E1", "IDLE", "SERVING_SESSION"),
        _ev(10 * HOUR, "staff_bind", "E:E1", kind="session_1"),
        _ev(11 * HOUR, "staff_unbind", "E:E1", kind="session_1"),
        _ev(11 * HOUR, "queue_deq", "C:1", queue_len=1),
        _ev(12 * HOUR, "staff_bind", "E:E1", kind="session_2"),
        _fsm(13 * HOUR, "E:E1", "SERVING_SESSION", "ON_BREAK"),
        _fsm(14 * HOUR, "E:E1", "ON_BREAK", "RECEIVING_SHIPMENT"),
        _fsm(17 * HOUR, "S:F2:D0", "SCHEDULED", "CANCELLED"),
        _ev(20 * HOUR, "queue_deq", "C:2", queue_len=0),
        _ev(21 * HOUR, "signal", "CLOCK", signal="CLOSE"),
        _fsm(22 * HOUR, "E:E1", "RECEIVING_SHIPMENT", "OFF_SHIFT"),
        _fsm(DAY + HOUR, "S:OUT:D0", "DELAYED", "ARRIVED"),
    ]
    panel = TimelinePanel(root, on_frame=lambda _state, _t: None)
    panel.load_run_result(RunResult(t_end=DAY, trace_events=events), config)
    axis, staff, queue = panel.axis_canvas, panel.staff_canvas, panel.queue_canvas

    def x(hour: float) -> float:
        return panel._left + hour / 24 * (panel._right - panel._left)

    (flight,) = axis.find_withtag("timeline-flight")
    assert axis.coords(flight)[0] == pytest.approx(x(9.5))
    assert _texts(axis, "timeline-flight-label") == ["F1 09:30"]
    assert _texts(axis, "timeline-close-label") == ["CLOSE 21:00"]
    work = {staff.itemcget(item, "fill"): staff.coords(item)[::2] for item in staff.find_withtag("timeline-work")}
    assert work[COLORS["blue"]] == pytest.approx((x(10), x(11)))
    assert work[COLORS["violet"]] == pytest.approx((x(12), x(13)))
    assert work[COLORS["amber"]] == pytest.approx((x(13), x(14)))
    assert work[COLORS["teal"]] == pytest.approx((x(14), x(22)))
    (curve,) = queue.find_withtag("timeline-queue")
    coords = queue.coords(curve)
    assert coords[2:6:2] == pytest.approx((x(10), x(10)))
    assert coords[5] < coords[3]
    assert coords[-2] == panel._right and coords[-1] == coords[1]
    assert _texts(queue, "timeline-queue-scale") == ["0–2"]

    items = [canvas.find_all() for canvas in (axis, staff, queue)]
    panel.seek_to(23.5 * HOUR)
    panel.seek_to(10 * HOUR)
    assert panel.state.queue_len == 2
    for canvas, before in zip((axis, staff, queue), items, strict=True):
        assert canvas.find_all() == before
        (cursor,) = canvas.find_withtag("timeline-cursor")
        assert canvas.coords(cursor)[0] == pytest.approx(x(10))


@pytest.mark.parametrize("size", ["620x188", "930x229"])
def test_layout_scrub_and_scroll_at_workspace_sizes(root: tk.Tk, size: str) -> None:
    root.geometry(size)
    config = ScenarioConfig.default_ozon()
    config.staff.employees = [EmployeeConfig(emp_id=f"E{i}") for i in range(1, 14)]
    start_at = DAY
    end = 3 * DAY
    events = [_ev(0, "signal", "CLOCK", signal="OPEN"), _ev(start_at, "spawn", "C:1"),
              _ev(end, "spawn", "C:2")]
    panel = TimelinePanel(root, on_frame=lambda _state, _t: None)
    panel.pack(fill="both", expand=True)
    panel.load_run_result(RunResult(t_end=end, trace_events=events), config)
    root.update_idletasks()
    root.deiconify()
    root.update()
    assert (root.winfo_width(), root.winfo_height()) == tuple(map(int, size.split("x")))

    for widget in (panel.reset_button, panel.back_button, panel.play_button, panel.step_button,
                   panel.day_combo, panel.speed_combo, panel._time_label):
        assert widget.winfo_ismapped() and widget.winfo_width() >= widget.winfo_reqwidth()
    axis, staff, queue = panel.axis_canvas, panel.staff_canvas, panel.queue_canvas
    assert axis.winfo_width() == staff.winfo_width() == queue.winfo_width()
    tick_boxes = sorted(axis.bbox(item) for item in axis.find_withtag("timeline-tick"))
    assert len(tick_boxes) > 4
    assert all(0 <= x1 < x2 <= axis.winfo_width() and 0 <= y1 < y2 <= axis.winfo_height()
               for x1, y1, x2, y2 in tick_boxes)
    assert all(first[2] < second[0] for first, second in zip(tick_boxes, tick_boxes[1:]))
    assert staff.winfo_height() >= 2 * panel._lane_h
    assert panel._scrollbar.winfo_ismapped()
    assert staff.yview()[0] == 0 and staff.yview()[1] < 1
    staff.event_generate("<MouseWheel>", x=panel._left, y=5, delta=-120)
    assert staff.yview()[0] > 0
    assert tuple(panel.day_combo.cget("values")) == ("День 1", "День 2", "День 3")

    panel.play()
    axis.event_generate("<Button-1>", x=panel._left + 10, y=10)
    assert not panel.is_playing and 0 < panel.current_t < DAY
    axis.event_generate("<B1-Motion>", x=panel._right + 4, y=10)
    axis.event_generate("<ButtonRelease-1>", x=panel._right + 4, y=10)
    assert panel.current_t == start_at and panel.state.arrivals_total == 1
    assert panel.day_combo.get() == "День 1" and panel._clock_var.get() == "24:00:00"
    axis.event_generate("<B1-Motion>", x=panel._left, y=10)
    assert panel.current_t == start_at
    panel.seek_to(start_at)
    assert panel.day_combo.get() == "День 2"
    panel.seek_to(end)
    assert panel.day_combo.get() == "День 3" and panel.state.arrivals_total == 2


def test_no_trace_aggregate_only_and_zero_horizon(root: tk.Tk) -> None:
    config = ScenarioConfig.default_ozon()
    panel = TimelinePanel(root, on_frame=lambda _state, _t: None)
    assert _texts(panel.staff_canvas, "timeline-empty") == ["Запустите прогон для просмотра трассы"]
    assert panel.play_button.instate(("disabled",))

    panel.load_run_result(RunResult(t_end=DAY), config)
    assert _texts(panel.staff_canvas, "timeline-empty") == ["Нет событий в трассе"]
    (cursor,) = panel.axis_canvas.find_withtag("timeline-cursor")
    assert panel.axis_canvas.itemcget(cursor, "state") == "hidden"
    assert panel.step() is None and panel.step_back() is None

    panel.load_run_result(RunResult(t_end=0.375, trace_events=[_ev(0, "stock", "STORAGE", stock_count=5)]), config)
    assert _texts(panel.queue_canvas, "timeline-no-queue") == ["Нет данных об очереди"]
    assert "00:00:00.375" in _texts(panel.axis_canvas, "timeline-tick")
    assert not panel.axis_canvas.find_withtag("timeline-flight")

    edge = _ev(0, "spawn", "C:1")
    panel.load_run_result(RunResult(t_end=0, trace_events=[edge, _ev(1, "spawn", "C:2")]), config)
    assert panel.state.arrivals_total == 1
    panel.play()
    assert not panel.is_playing
    assert panel.step_back() is edge and panel.step() is edge
    assert panel.current_t == 0 and panel.step() is None


@pytest.mark.parametrize("mode", ["exogenous_A", "endogenous_B"])
def test_real_full_traces_match_the_reducer(root: tk.Tk, mode: str) -> None:
    config = ScenarioConfig.default_ozon()
    config.general.mode = mode
    config.general.horizon_days = 1.15
    config.general.warmup_days = 0.0
    result = run(config, trace_level="full")
    assert result.trace_events
    panel = TimelinePanel(root, on_frame=lambda _state, _t: None)
    panel.load_run_result(result, config)
    on_first_day = len(panel.axis_canvas.find_withtag("timeline-flight"))
    assert bool(on_first_day) == (mode == "endogenous_B")
    for t in (result.t_end, 13 * HOUR, 7 * HOUR, result.t_end):
        assert panel.seek_to(t) == ReplayReducer.seek(result.trace_events, t)
    assert panel.state.served_count == result.served_count
