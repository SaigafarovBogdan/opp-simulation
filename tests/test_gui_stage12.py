"""Stage 12 tests: pure Replay state-reducer, PipelineView Canvas token pool, and ReplayPanel."""

from __future__ import annotations

from types import SimpleNamespace
import tkinter as tk

import pytest
import simpy

from pvzsim.gui.pipeline_view import (
    PipelineView,
    ReplayReducer,
    ReplayState,
    apply_event,
)
from pvzsim.gui.replay_panel import ReplayPanel
from pvzsim.model.config import ScenarioConfig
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


def test_reducer_matches_stress_mode_b_with_balk_wait_and_hard_close() -> None:
    cfg = _make_1day_config("endogenous_B")
    cfg.general.close_policy = "hard_close"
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
        assert len(panel.events) == len(res.trace_events or ())
        assert panel.current_t == 0.0

        # Step once
        ev = panel.step()
        root.update()
        assert ev is not None

        # Seek to mid-day and then end of day
        mid_state = panel.seek_to(45000.0)
        root.update()
        assert mid_state.is_open is True
        assert len(panel.gantt_canvas.find_all()) > 0

        end_state = panel.seek_to(res.t_end)
        root.update()
        assert end_state.served_count == res.served_count
        assert end_state.shelf_count == res.order_state_counts.get("SHELVED", 0)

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
    finally:
        root.destroy()
