"""Stage 12 tests: pure Replay state-reducer, PipelineView Canvas token pool, and ReplayPanel."""

from __future__ import annotations

from types import SimpleNamespace
import tkinter as tk

import pytest
import simpy

from pvzsim.core.stats import RunResult
from pvzsim.gui.pipeline_view import (
    PipelineView,
    ReplayReducer,
    ReplayState,
    apply_event,
)
from pvzsim.gui.replay_panel import ReplayPanel
from pvzsim.model.config import (
    SECONDS_PER_DAY,
    SECONDS_PER_HOUR,
    EmployeeConfig,
    ScenarioConfig,
    ShiftInterval,
)
from pvzsim.model.simulation import ModeASimulation, ModeBSimulation
from pvzsim.runtime.engine import run
from pvzsim.runtime.trace import TraceEvent, TraceLogger


def _make_1day_config(mode: str = "endogenous_B") -> ScenarioConfig:
    cfg = ScenarioConfig.default_ozon()
    cfg.general.mode = mode
    cfg.general.horizon_days = 1.0
    cfg.general.warmup_days = 0.0
    return cfg


def test_reducer_matches_mode_b_run_result_exact() -> None:
    cfg = _make_1day_config("endogenous_B")
    res = run(cfg, seed=42, rep=0, trace_level="full")
    assert res.trace_events is not None

    state = ReplayReducer.seek(res.trace_events, res.t_end)
    assert state.served_count == res.served_count
    assert state.balked_count == res.balked_count
    assert state.reneged_count == res.reneged_count
    assert state.abandoned_wait_count == res.abandoned_wait_count
    assert state.left_not_ready_count == res.left_not_ready_count
    assert state.left_at_close_count == res.left_at_close_count
    assert state.shelf_count == res.order_state_counts.get("SHELVED", 0)
    assert state.queue_len == 0

    # Cross-check against live ModeBSimulation pool.queue_len() and storage.shelf_count
    env = simpy.Environment()
    logger = TraceLogger(level="full")
    sim = ModeBSimulation(env, cfg, seed=42, rep=0, trace_logger=logger)
    env.run(until=86400.0)
    res2 = sim.finalize()
    state2 = ReplayReducer.seek(logger.events, res2.t_end)
    assert state2.queue_len == sim.pool.queue_len()
    assert state2.shelf_count == sim.storage.shelf_count
    assert state2 == state


def test_reducer_matches_mode_a_run_result_exact() -> None:
    cfg = _make_1day_config("exogenous_A")
    res = run(cfg, seed=42, rep=0, trace_level="full")
    assert res.trace_events is not None

    env = simpy.Environment()
    logger = TraceLogger(level="full")
    sim = ModeASimulation(env, cfg, seed=42, rep=0, trace_logger=logger)
    env.run(until=86400.0)
    res2 = sim.finalize()

    state = ReplayReducer.seek(res.trace_events, res.t_end)
    assert state.served_count == res.served_count == res2.served_count
    assert state.balked_count == res.balked_count == res2.balked_count
    assert state.reneged_count == res.reneged_count == res2.reneged_count
    assert state.abandoned_wait_count == res.abandoned_wait_count == res2.abandoned_wait_count
    assert state.left_not_ready_count == res.left_not_ready_count == res2.left_not_ready_count
    assert state.left_at_close_count == res.left_at_close_count == res2.left_at_close_count
    assert state.shelf_count == 0
    assert state.queue_len == sim.pool.queue_len()


def test_reducer_matches_stress_mode_b_with_balking_and_delivery_wait() -> None:
    cfg = _make_1day_config("endogenous_B")
    cfg.customer.K_q = 2
    cfg.customer.balk_gamma = 1.0
    cfg.customer.wait_policy = "uninformed"
    cfg.arrivals.p_early_visit = 0.5
    cfg.staff.dispatch_policy = "preemptive_resume"
    cfg.logistics.K_s = 120
    cfg.logistics.overflow_policy = "OVERFLOW_ZONE"

    env = simpy.Environment()
    logger = TraceLogger(level="full")
    sim = ModeBSimulation(env, cfg, seed=7, rep=0, trace_logger=logger)
    env.run(until=86400.0)
    res = sim.finalize()

    assert res.balked_count > 0
    assert res.abandoned_wait_count > 0
    state = ReplayReducer.seek(logger.events, res.t_end)
    assert state.queue_len == sim.pool.queue_len()
    assert state.shelf_count == sim.storage.shelf_count
    assert state.overflow_count == sim.storage.overflow_count
    assert state.dock_count == sim.storage.dock_count
    assert state.return_count == sim.storage.return_count
    assert state.served_count == res.served_count
    assert state.balked_count == res.balked_count
    assert state.reneged_count == res.reneged_count
    assert state.abandoned_wait_count == res.abandoned_wait_count
    assert state.left_not_ready_count == res.left_not_ready_count
    assert state.left_at_close_count == res.left_at_close_count


def test_reducer_backward_seek_equals_direct_forward_fold_and_is_pure() -> None:
    cfg = _make_1day_config("endogenous_B")
    res = run(cfg, seed=42, rep=0, trace_level="full")
    events = res.trace_events
    assert events is not None and len(events) > 20

    t1 = 46800.0  # 13:00
    t2 = 68400.0  # 19:00

    # Pure forward fold up to t1
    direct_t1 = ReplayReducer.initial_state()
    for ev in events:
        if ev.t > t1:
            break
        prev_snapshot = direct_t1.clone()
        next_state = apply_event(direct_t1, ev)
        # Verify apply_event did not mutate direct_t1
        assert direct_t1 == prev_snapshot
        direct_t1 = next_state

    # Seek forward to t2, then rewind back to t1 < t2
    state_t2 = ReplayReducer.seek(events, t2)
    assert state_t2.t > t1
    rewound_t1 = ReplayReducer.seek(events, t1)

    assert rewound_t1 == direct_t1
    assert rewound_t1.staff_timeline == direct_t1.staff_timeline
    assert rewound_t1.staff_bindings == direct_t1.staff_bindings


def test_reducer_initial_stock_argument_and_trace_event() -> None:
    ev = TraceEvent(
        t=10.0,
        kind="spawn",
        ent="C:1",
        station="entrance",
        data={"visit_type": "pickup"},
    )
    s = ReplayReducer.seek([ev], target_t=10.0, initial_stock=35)
    assert s.shelf_count == 35
    assert s.arrivals_total == 1


def test_pipeline_view_blocks_click_and_reusable_token_pool() -> None:
    cfg = _make_1day_config("endogenous_B")
    clicked: list[tuple[str, str | None]] = []

    root = tk.Tk()
    try:
        root.withdraw()
        view = PipelineView(
            root,
            config=cfg,
            on_block_click=lambda sec, sub: clicked.append((sec, sub)),
            max_tokens_per_block=6,
        )
        view.pack(fill="both", expand=True)
        root.update()

        # Verify all 9 blocks are present and clicking triggers callback
        for key in (
            "entrance",
            "queue",
            "counter",
            "fitting",
            "waiting_room",
            "dock",
            "shelves",
            "returns",
            "staff",
        ):
            bbox = view.get_block_bbox(key)
            assert bbox is not None and bbox[2] > bbox[0] and bbox[3] > bbox[1]

        q_bbox = view.get_block_bbox("queue")
        assert q_bbox is not None
        qx = int((q_bbox[0] + q_bbox[2]) / 2)
        qy = int((q_bbox[1] + q_bbox[3]) / 2)
        view._on_canvas_click(SimpleNamespace(x=qx, y=qy))  # type: ignore[arg-type]
        root.update()
        assert ("customer", None) in clicked

        view.click_block("dock")
        assert ("logistics", "flights") in clicked

        # Check reusable token pool: Canvas item IDs stay constant across renders
        initial_items = view.canvas.find_all()
        rebuilds_before = view.pool_rebuilds

        busy_state = ReplayState(
            t=43200.0,
            is_open=True,
            queue_items=[f"C:{i}" for i in range(1, 12)],
            queue_len=11,
            counter_items=["C:12"],
            fitting_items=["C:13", "C:14"],
            waiting_delivery_items=["C:15"],
            dock_count=9,
            shelf_count=120,
            overflow_count=3,
            return_count=2,
            staff_states={"E:E1": "SERVING_SESSION", "E:E2": "IDLE"},
            staff_bindings={"E:E1": {"station": "counter", "task_id": "T:12:1", "target": "C:12"}},
            entity_classes={"C:1": 0, "C:2": 1, "C:3": 2, "C:12": 1},
            served_count=24,
            balked_count=1,
        )
        view.render_state(busy_state, cfg)
        root.update()

        assert view.canvas.find_all() == initial_items
        assert view.pool_rebuilds == rebuilds_before

        # Overflow "+N" badge visible for queue (11 > 6 => "+5") and shelves (120 > 6 => "+114")
        q_badge = view._overflow_badges["queue"]
        assert view.canvas.itemcget(q_badge, "state") == "normal"
        assert view.canvas.itemcget(q_badge, "text") == "+5"

        s_badge = view._overflow_badges["shelves"]
        assert view.canvas.itemcget(s_badge, "state") == "normal"
        assert view.canvas.itemcget(s_badge, "text") == "+114"

        # Staff E1 dashed binding line is visible, E2 is hidden
        assert view.canvas.itemcget(view._staff_slots[0]["line_id"], "state") == "normal"
        assert view.canvas.itemcget(view._staff_slots[1]["line_id"], "state") == "hidden"

        # Render empty state again -> pool IDs still unchanged, badges & lines hidden
        view.render_state(ReplayState(t=50000.0, is_open=False), cfg)
        root.update()
        assert view.canvas.find_all() == initial_items
        assert view.pool_rebuilds == rebuilds_before
        assert view.canvas.itemcget(q_badge, "state") == "hidden"
        assert view.canvas.itemcget(view._staff_slots[0]["line_id"], "state") == "hidden"
    finally:
        root.destroy()


def test_replay_panel_smoke_run_load_step_seek_and_gantt() -> None:
    cfg = _make_1day_config("endogenous_B")
    res = run(cfg, seed=42, rep=0, trace_level="full")

    root = tk.Tk()
    try:
        root.withdraw()
        panel = ReplayPanel(root, config_getter=lambda: cfg)
        panel.pack(fill="both", expand=True)
        root.update()

        panel.load_run_result(res, cfg)
        root.update()
        assert panel.events == res.trace_events
        assert panel.current_t == 9 * SECONDS_PER_HOUR
        assert panel.state == ReplayReducer.seek(panel.events, panel.current_t)

        # Step once
        ev = panel.step()
        root.update()
        assert ev is not None and ev.t > 9 * SECONDS_PER_HOUR

        # Seek to mid-day and then to the end of playback
        mid_state = panel.seek_to(45000.0)
        root.update()
        assert mid_state.is_open is True
        assert len(panel.gantt_canvas.find_all()) > 0

        end_state = panel.seek_to(res.t_end)
        root.update()
        assert panel.current_t == float(panel.time_scale.cget("to")) < res.t_end
        assert end_state == ReplayReducer.seek(panel.events, panel.current_t)

        # Rewind back via seek_to
        rewound = panel.seek_to(45000.0)
        root.update()
        assert rewound == mid_state

        # Play / Pause toggle + demo run button
        panel.play()
        assert panel.is_playing is True
        panel.pause()
        assert panel.is_playing is False

        demo_res = panel.run_demo()
        root.update()
        assert demo_res.events_count > 0
        assert panel.run_result is demo_res
        assert demo_res.t_end == SECONDS_PER_DAY
        assert panel.current_t == 9 * SECONDS_PER_HOUR
        assert panel.state == ReplayReducer.seek(panel.events, panel.current_t)
    finally:
        root.destroy()


def _gantt_boundaries(panel: ReplayPanel) -> list[str]:
    canvas = panel.gantt_canvas
    return [canvas.itemcget(item, "text") for item in canvas.find_withtag("gantt-boundary")]


def _playback_bounds(panel: ReplayPanel) -> tuple[float, float]:
    return float(panel.time_scale.cget("from")), float(panel.time_scale.cget("to"))


def test_replay_shares_gantt_bounds_and_folds_preopening_events() -> None:
    hour = SECONDS_PER_HOUR
    opening, closing = 9 * hour, 21 * hour
    cfg = _make_1day_config()
    events = [
        TraceEvent(0, "stock", "STORAGE", "shelves", {"action": "initial_stock", "count": 8}),
        TraceEvent(8 * hour, "stock", "STORAGE", "dock", {"dock_count": 3}),
        TraceEvent(opening, "signal", "CLOCK", "entrance", {"signal": "OPEN"}),
        TraceEvent(opening, "stock", "STORAGE", "shelves", {"reserved_count": 1}),
        TraceEvent(12 * hour, "stock", "STORAGE", "shelves", {"stock_count": 4}),
        TraceEvent(closing, "signal", "CLOCK", "entrance", {"signal": "CLOSE"}),
        TraceEvent(closing, "stock", "STORAGE", "dock", {"dock_count": 4}),
        TraceEvent(22 * hour, "stock", "STORAGE", "dock", {"dock_count": 5}),
    ]
    root = tk.Tk()
    try:
        root.withdraw()
        panel = ReplayPanel(root, config=cfg)
        result = RunResult(t_end=SECONDS_PER_DAY, trace_events=events)
        panel.load_run_result(result, cfg)
        canvas = panel.gantt_canvas
        assert _gantt_boundaries(panel) == ["09:00", "21:00"]
        assert _playback_bounds(panel) == (opening, closing)
        assert panel.events == events
        assert panel.run_result is result and result.t_end == SECONDS_PER_DAY

        start_state = panel.state
        assert panel.current_t == panel.time_scale.get() == opening
        assert start_state.is_open
        assert (start_state.shelf_count, start_state.dock_count, start_state.reserved_count) == (8, 3, 1)
        assert panel._events_progress_var.get() == "События: 0 / 3"
        assert panel.seek_to(8 * hour) == start_state

        panel.time_scale.set(12 * hour)
        assert panel.current_t == 12 * hour
        assert panel.state.shelf_count == 4
        assert panel._events_progress_var.get() == "События: 1 / 3"

        panel.time_scale.set(22 * hour)
        assert panel.current_t == panel.time_scale.get() == closing
        end_state = panel.state
        assert not end_state.is_open
        assert end_state.dock_count == 4
        assert panel._events_progress_var.get() == "События: 3 / 3"
        assert panel.seek_to(2 * SECONDS_PER_DAY) == end_state

        for boundary_idx, t in enumerate((opening, closing)):
            panel.seek_to(t)
            (cursor,) = canvas.find_withtag("gantt-cursor")
            boundary = canvas.find_withtag("gantt-boundary")[boundary_idx]
            assert canvas.coords(cursor)[0] == pytest.approx(canvas.coords(boundary)[0])

        cfg.staff.employees[0].shifts.clear()
        edited = _make_1day_config()
        edited.staff.employees = [EmployeeConfig(shifts=[ShiftInterval(10 * hour, 11 * hour)])]
        panel.set_config(edited)
        panel.reset_button.invoke()
        assert panel.current_t == opening
        assert panel.state == start_state
        assert _playback_bounds(panel) == (opening, closing)
        assert _gantt_boundaries(panel) == ["09:00", "21:00"]
        assert len(panel.pipeline_view.config.staff.employees[0].shifts) == 1

        panel.load_run_result(RunResult(t_end=SECONDS_PER_DAY))
        assert _gantt_boundaries(panel) == ["10:00", "11:00"]
        assert _playback_bounds(panel) == (10 * hour, 11 * hour)
        assert panel.current_t == 10 * hour
    finally:
        root.destroy()


def test_replay_step_and_ticks_stop_at_end_and_play_restarts(monkeypatch: pytest.MonkeyPatch) -> None:
    hour = SECONDS_PER_HOUR
    opening, closing = 9 * hour, 21 * hour
    events = [
        TraceEvent(opening, "signal", "CLOCK", "entrance", {"signal": "OPEN"}),
        TraceEvent(closing, "signal", "CLOCK", "entrance", {"signal": "CLOSE"}),
        TraceEvent(closing, "stock", "STORAGE", "dock", {"dock_count": 1}),
        TraceEvent(22 * hour, "stock", "STORAGE", "dock", {"dock_count": 2}),
    ]
    root = tk.Tk()
    try:
        root.withdraw()
        panel = ReplayPanel(root, config=_make_1day_config())
        panel.load_run_result(RunResult(t_end=SECONDS_PER_DAY, trace_events=events))
        start_state = panel.state
        assert panel.step() == events[1]
        assert panel.current_t == closing
        assert panel.step() == events[2]
        assert panel.step() is None
        end_state = panel.state
        assert end_state.dock_count == 1

        monkeypatch.setattr(panel, "_schedule_next_tick", lambda: None)
        panel.play_button.invoke()
        assert panel.is_playing
        assert panel.current_t == opening
        assert panel.state == start_state

        panel.seek_to(closing - 1)
        panel._on_tick()
        assert not panel.is_playing
        assert panel.current_t == closing
        assert panel.state == end_state
    finally:
        root.destroy()


def test_replay_gantt_preserves_split_shifts_and_closed_weekdays() -> None:
    hour, day = SECONDS_PER_HOUR, SECONDS_PER_DAY
    cfg = _make_1day_config()
    cfg.staff.employees = [
        EmployeeConfig(shifts=[ShiftInterval(9 * hour, 11 * hour), ShiftInterval(13 * hour, 17 * hour)], weekdays=[1, 3]),
        EmployeeConfig(emp_id="E2", shifts=[ShiftInterval(10 * hour, 14 * hour)], weekdays=[3]),
    ]
    horizon = 3 * day + 12.5 * hour

    root = tk.Tk()
    try:
        root.withdraw()
        panel = ReplayPanel(root, config=cfg)
        panel.load_run_result(RunResult(t_end=horizon))
        canvas = panel.gantt_canvas
        assert _gantt_boundaries(panel) == ["Д2 09:00", "Д4 12:30"]
        first_open = day + 9 * hour
        assert _playback_bounds(panel) == (first_open, horizon)
        assert panel.current_t == first_open

        lanes = canvas.find_withtag("gantt-lane")
        planned = canvas.find_withtag("gantt-planned")
        assert len(lanes) == 2
        assert len(planned) == 4
        assert canvas.itemcget(lanes[0], "fill") != canvas.itemcget(planned[0], "fill")
        left, _, right, _ = canvas.coords(lanes[0])
        for item, (start, end) in zip(planned, (
            (first_open, day + 11 * hour),
            (day + 13 * hour, day + 17 * hour),
            (3 * day + 9 * hour, 3 * day + 11 * hour),
            (3 * day + 10 * hour, horizon),
        ), strict=True):
            x1, _, x2, _ = canvas.coords(item)
            assert (x1, x2) == pytest.approx(tuple(
                left + (t - first_open) / (horizon - first_open) * (right - left)
                for t in (start, end)
            ))

        panel.seek_to(day + 12 * hour)
        assert panel.current_t == day + 12 * hour
        (cursor,) = canvas.find_withtag("gantt-cursor")
        morning, afternoon, *_ = canvas.find_withtag("gantt-planned")
        assert canvas.coords(morning)[2] < canvas.coords(cursor)[0] < canvas.coords(afternoon)[0]

        panel.seek_to(2 * day + 12 * hour)
        assert panel.current_t == 2 * day + 12 * hour
    finally:
        root.destroy()


def test_replay_gantt_distinguishes_worked_overtime_from_trailing_idle() -> None:
    hour = SECONDS_PER_HOUR
    events = [
        TraceEvent(9 * hour, "fsm", "E:E1", "counter", {"from": "OFF_SHIFT", "to": "IDLE"}),
        TraceEvent(20.5 * hour, "fsm", "E:E1", "counter", {"from": "IDLE", "to": "SERVING_SESSION"}),
        TraceEvent(21.25 * hour, "fsm", "E:E1", "counter", {"from": "SERVING_SESSION", "to": "IDLE"}),
        TraceEvent(22 * hour, "fsm", "E:E1", "counter", {"from": "IDLE", "to": "OFF_SHIFT"}),
    ]
    root = tk.Tk()
    try:
        root.withdraw()
        panel = ReplayPanel(root, config=_make_1day_config())
        panel.load_run_result(RunResult(t_end=SECONDS_PER_DAY, trace_events=events))
        assert _gantt_boundaries(panel) == ["09:00", "21:15"]
        assert _playback_bounds(panel) == (9 * hour, 21.25 * hour)
        assert panel.seek_to(22 * hour).staff_states["E:E1"] == "IDLE"
        assert panel.current_t == 21.25 * hour
        assert panel.step() is None
        canvas = panel.gantt_canvas
        (close,) = canvas.find_withtag("gantt-close")
        (cursor,) = canvas.find_withtag("gantt-cursor")
        serving = canvas.find_withtag("gantt-observed")[-1]
        x1, _, x2, _ = canvas.coords(serving)
        assert x1 < canvas.coords(close)[0] < x2 == pytest.approx(canvas.coords(cursor)[0])
        horizon = 21.125 * hour
        panel.load_run_result(RunResult(t_end=horizon, trace_events=events))
        assert _gantt_boundaries(panel) == ["09:00", "21:07:30"]
        assert _playback_bounds(panel) == (9 * hour, horizon)
        assert panel.seek_to(22 * hour).staff_states["E:E1"] == "SERVING_SESSION"
        assert panel.current_t == horizon
        assert panel.step() is None
    finally:
        root.destroy()


def test_replay_gantt_handles_no_shift_and_very_short_horizons() -> None:
    hour = SECONDS_PER_HOUR
    cfg = _make_1day_config()
    cfg.staff.employees[0].weekdays = [1]
    cfg.staff.employees[1].shifts.clear()
    root = tk.Tk()
    try:
        root.withdraw()
        panel = ReplayPanel(root, config=cfg)
        stock = TraceEvent(22 * hour, "stock", "STORAGE", "dock", {"dock_count": 5})
        panel.load_run_result(RunResult(t_end=SECONDS_PER_DAY, trace_events=[stock]))
        assert _playback_bounds(panel) == (0.0, SECONDS_PER_DAY)
        assert panel.current_t == 0.0
        assert panel.step() == stock
        assert panel.seek_to(2 * SECONDS_PER_DAY).dock_count == 5
        assert panel.current_t == SECONDS_PER_DAY
        canvas = panel.gantt_canvas
        assert canvas.find_withtag("gantt-empty")
        assert not canvas.find_withtag("gantt-cursor")
        assert not _gantt_boundaries(panel)

        default_cfg = _make_1day_config()
        initial = TraceEvent(0, "stock", "STORAGE", "dock", {"dock_count": 1})
        panel.load_run_result(RunResult(t_end=0.0, trace_events=[initial, stock]), default_cfg)
        assert canvas.find_withtag("gantt-empty")
        assert _playback_bounds(panel) == (0.0, 0.0)
        assert panel.seek_to(SECONDS_PER_DAY).dock_count == 1
        assert panel.current_t == panel.time_scale.get() == 0.0
        assert panel.step() is None
        panel.play()
        assert not panel.is_playing

        horizon = 9 * hour + 0.375
        panel.load_run_result(RunResult(t_end=horizon), default_cfg)
        assert _gantt_boundaries(panel) == ["09:00", "09:00:00.375"]
        assert _playback_bounds(panel) == (9 * hour, horizon)
    finally:
        root.destroy()


@pytest.mark.parametrize("size", ["1256x718", "956x558"])
def test_replay_controls_and_canvas_labels_fit_at_application_sizes(size: str) -> None:
    root = tk.Tk()
    try:
        # Finish geometry negotiation before Windows maps the test window.
        root.withdraw()
        root.geometry(size)
        panel = ReplayPanel(root, config=_make_1day_config())
        panel.pack(fill="both", expand=True)
        horizon = 43 * SECONDS_PER_DAY
        stock = TraceEvent(0, "stock", "STORAGE", "shelves", {"stock_count": 1000, "overflow_count": 1000})
        panel.load_run_result(RunResult(t_end=horizon, trace_events=[stock]))
        panel.seek_to(horizon - 1)
        root.update_idletasks()
        root.deiconify()
        root.update()
        assert root.winfo_viewable()
        assert f"{root.winfo_width()}x{root.winfo_height()}" == size

        for widget in (
            panel.run_demo_button, panel.horizon_combo, panel.reset_button, panel.play_button,
            panel.step_button, panel.speed_combo, panel.time_scale, panel._time_label,
        ):
            assert widget.winfo_ismapped()
            assert widget.winfo_width() >= widget.winfo_reqwidth()
            assert widget.winfo_height() >= widget.winfo_reqheight()
        assert panel.time_scale.winfo_rootx() + panel.time_scale.winfo_width() <= panel._time_label.winfo_rootx()
        assert panel.speed_combo.winfo_rooty() + panel.speed_combo.winfo_height() <= panel.time_scale.winfo_rooty()

        gantt = panel.gantt_canvas
        ticks = sorted(gantt.bbox(item) for item in gantt.find_withtag("gantt-tick"))
        assert len(ticks) > 2
        for index, (x1, y1, x2, y2) in enumerate(ticks):
            assert 0 <= x1 < x2 <= gantt.winfo_width()
            assert 0 <= y1 < y2 <= gantt.winfo_height()
            if index:
                assert ticks[index - 1][2] <= x1

        view = panel.pipeline_view
        canvas = view.canvas
        for key, (left, top, right, bottom) in view._block_bboxes.items():
            labels = sorted(
                (canvas.bbox(item) for item in canvas.find_withtag(f"block:{key}")
                 if canvas.type(item) == "text" and canvas.itemcget(item, "state") != "hidden"
                 and canvas.itemcget(item, "text")),
                key=lambda bbox: bbox[1],
            )
            for x1, y1, x2, y2 in labels:
                assert left <= x1 < x2 <= right
                assert top <= y1 < y2 <= bottom
            assert all(first[3] <= second[1] for first, second in zip(labels, labels[1:]))
    finally:
        root.destroy()
