"""Canvas content and geometry tests for the shared pipeline view."""

from __future__ import annotations

from itertools import combinations
from types import SimpleNamespace
import tkinter as tk

import pytest

from pvzsim.gui.pipeline_view import PipelineView, ReplayReducer, ReplayState
from pvzsim.gui.theme import COLORS, install_theme
from pvzsim.model.config import DistConfig, ScenarioConfig
from pvzsim.runtime.trace import TraceEvent


@pytest.fixture
def root():
    window = tk.Tk()
    window.withdraw()
    install_theme(window)
    try:
        yield window
    finally:
        window.destroy()


def _visible(canvas: tk.Canvas, tag: str = "all") -> list[int]:
    return [item for item in canvas.find_withtag(tag) if canvas.itemcget(item, "state") == "normal"]


def _text(canvas: tk.Canvas, tag: str = "all") -> list[str]:
    return [canvas.itemcget(item, "text") for item in _visible(canvas, tag) if canvas.type(item) == "text"]


def _sample_frame() -> ReplayState:
    # A mixed task queue can exceed the K_q balking threshold without losing tasks.
    events = [
        *(TraceEvent(1, "queue_enq", f"C:{i}", "queue", {"task_id": f"T:{i}:1"}) for i in range(1, 5)),
        TraceEvent(1, "queue_enq", "FITLOCK:5", "queue", {"task_id": "FITLOCK:5"}),
        TraceEvent(1, "queue_enq", "S:F1:D0", "queue", {"task_id": "L:RECV:1"}),
        TraceEvent(1, "queue_enq", "S:F1:D0", "queue", {"task_id": "L:SHLV:2"}),
        TraceEvent(1, "queue_enq", "O:11", "queue", {"task_id": "L:EXP:3"}),
        TraceEvent(2, "signal", "CLOCK", "entrance", {"signal": "OPEN"}),
        TraceEvent(2, "fsm", "E:E1", "dock", {"to": "RECEIVING_SHIPMENT"}),
        TraceEvent(2, "staff_bind", "E:E1", "dock", {
            "kind": "receive", "task_id": "L:RECV:4", "target": "S:F2:D0", "step": "UNLOAD",
        }),
        TraceEvent(2, "fsm", "E:E2", "counter", {"to": "IDLE"}),
        TraceEvent(2, "fsm", "C:6", "counter", {"to": "AT_COUNTER_1"}),
        TraceEvent(2, "fsm", "C:7", "fitting", {"to": "FITTING"}),
        TraceEvent(2, "fsm", "C:8", "waiting_room", {"to": "WAITING_DELIVERY"}),
        TraceEvent(2, "stock", "STORAGE", "shelves", {
            "stock_count": 511, "overflow_count": 20, "reserved_count": 4, "return_count": 3, "dock_count": 10,
        }),
    ]
    return ReplayReducer.seek(events, 2)


def test_preview_frame_navigation_and_mode_share_items(root: tk.Tk) -> None:
    cfg = ScenarioConfig.default_ozon()
    cfg.operations.identify = DistConfig(family="det", mean=40, shift=8)
    cfg.customer.K_q = 3
    clicked: list[tuple[str, str | None]] = []
    view = PipelineView(root, cfg, on_block_click=lambda sec, sub: clicked.append((sec, sub)))
    canvas = view.canvas
    items = canvas.find_all()
    phase_labels = {"Параметры", "Кадр · счёт от начала"}
    assert not canvas.find_withtag("phase")
    assert phase_labels.isdisjoint(_text(canvas))
    assert "Код ≈48 с" in _text(canvas, "block:counter")
    assert "Порог отказа" in _text(canvas, "block:queue")
    assert "09:00–21:00" in _text(canvas, "staff-card")
    assert not _visible(canvas, "staff-binding")
    assert not _visible(canvas, "tokens:queue")

    center = view.get_block_bbox("counter")
    assert center is not None
    x1, y1, x2, y2 = center
    click = SimpleNamespace(x=(x1 + x2) / 2, y=(y1 + y2) / 2)
    (outline,) = (item for item in _visible(canvas, "block:counter") if canvas.type(item) == "polygon")
    outline_coords = canvas.coords(outline)
    view._on_canvas_motion(click)
    assert canvas.itemcget(outline, "outline") == COLORS["blue"]
    assert canvas.coords(outline) == outline_coords
    view._on_canvas_click(click)
    assert clicked == [("operations", "identify")]

    view.render_state(_sample_frame(), cfg)
    view._on_canvas_click(click)
    view.click_block("queue")
    assert clicked == [("operations", "identify")]
    assert canvas.itemcget(outline, "outline") == COLORS["border"]
    assert phase_labels.isdisjoint(_text(canvas))
    assert "Открыто" in _text(canvas, "block:entrance")
    assert "L_q = 8 · всего" in _text(canvas, "block:queue")

    cfg.customer.K_q = 9
    view.set_config(cfg)
    assert "K_q = 9 · порог" in _text(canvas, "block:queue")
    assert "L_q = 8 · всего" in _text(canvas, "block:queue")

    cfg.general.mode = "exogenous_A"
    view.set_preview(cfg)
    assert not _visible(canvas, "staff-binding")
    assert not _visible(canvas, "tokens:queue")
    assert "K_q = 9" in _text(canvas, "block:queue")
    assert "L_q = 8 · всего" not in _text(canvas)
    for key in ("waiting_room", "flights", "dock", "shelves", "returns"):
        assert view.get_block_bbox(key) is None
        assert not _visible(canvas, f"block:{key}")
        view.click_block(key)
    for key in ("waiting_room", "wait-return", "flights", "store", "returns", "stock-match"):
        assert not _visible(canvas, f"flow:{key}")
    view._on_canvas_click(click)
    assert clicked == [("operations", "identify"), ("operations", "identify")]

    cfg.general.mode = "endogenous_B"
    view.set_config(cfg)
    view._on_canvas_configure(SimpleNamespace(width=610, height=235))
    assert view.get_block_bbox("shelves") is not None
    assert canvas.find_all() == items
    assert view.pool_rebuilds == 1


@pytest.mark.parametrize("mode", ["exogenous_A", "endogenous_B"])
def test_card_outlines_keep_straight_pixel_aligned_edges(root: tk.Tk, mode: str) -> None:
    cfg = ScenarioConfig.default_ozon()
    cfg.general.mode = mode
    view = PipelineView(root, cfg)
    canvas = view.canvas
    items = canvas.find_all()
    frame = _sample_frame()

    def assert_card_edges() -> None:
        assert any(canvas.type(item) == "polygon" for item in _visible(canvas, "staff-card"))
        for item in _visible(canvas):
            if canvas.type(item) != "polygon":
                continue
            assert canvas.itemcget(item, "smooth") == "raw"
            coords = canvas.coords(item)
            points = list(zip(coords[::2], coords[1::2]))
            assert len(points) == 25 and points[0] == points[-1]
            # Four single straight segments alternate with four cubic corners.
            for i, axis in enumerate((1, 0, 1, 0)):
                start, control1, control2, end = points[6 * i:6 * i + 4]
                assert start == control1 and control2 == end
                assert start[axis] == end[axis] == int(start[axis])

    for width, height in ((240, 235), (610, 235), (928, 497), (929, 665)):
        view._on_canvas_configure(SimpleNamespace(width=width, height=height))
        view.set_preview(cfg)
        assert_card_edges()
        view.render_state(frame)
        assert_card_edges()
        assert canvas.find_all() == items


def test_task_tokens_and_staff_come_from_frame(root: tk.Tk) -> None:
    cfg = ScenarioConfig.default_ozon()
    cfg.customer.K_q = 3
    view = PipelineView(root, cfg, max_tokens_per_block=2)
    canvas = view.canvas
    frame = _sample_frame()
    view.render_state(frame)
    assert "L_q = 8 · всего" in _text(canvas, "block:queue")
    assert "K_q = 3 · порог" in _text(canvas, "block:queue")
    assert _text(canvas, "queue:queue") == ["Клиент. 5"]
    assert _text(canvas, "queue:queue_logistics") == ["Логист. 3"]
    assert [canvas.type(it) for it in _visible(canvas, "tokens:queue")] == ["oval", "oval", "text"]
    assert [canvas.type(it) for it in _visible(canvas, "tokens:queue_logistics")] == ["rectangle", "rectangle", "text"]
    assert _text(canvas, "tokens:queue") == ["+3"]
    assert _text(canvas, "tokens:queue_logistics") == ["+1"]

    staff = _text(canvas, "staff-card")
    assert {"E1", "E2", "Приёмка", "Простой"} <= set(staff)
    assert any("L:RECV:4" in text for text in staff)
    assert not any("UNLOAD" in text for text in staff)
    (line,) = _visible(canvas, "staff-binding")
    assert canvas.itemcget(line, "dash")
    bbox = view.get_block_bbox("dock")
    assert bbox is not None
    tip_x, tip_y = canvas.coords(line)[-2:]
    assert bbox[0] < tip_x < bbox[2] and tip_y == pytest.approx(bbox[1])

    view.render_state(ReplayState())
    assert not _visible(canvas, "staff-binding")
    assert _text(canvas, "staff-card").count("Вне смены") == 2


def test_token_grids_wrap_inside_cards_and_count_only_hidden_tokens(root: tk.Tk) -> None:
    view = PipelineView(root, width=610, height=355)
    canvas = view.canvas
    items = canvas.find_all()
    counts = {"queue": 64, "queue_logistics": 64, "dock": 80, "shelves": 511, "returns": 80}
    frame = ReplayState(
        queue_items=[*(f"C:{i}" for i in range(counts["queue"])),
                     *(f"S:{i}" for i in range(counts["queue_logistics"]))],
        queue_len=counts["queue"] + counts["queue_logistics"],
        dock_count=counts["dock"], shelf_count=counts["shelves"], return_count=counts["returns"],
    )

    def measure() -> dict[str, tuple[int, int]]:
        grids = {}
        for key, count in counts.items():
            tag = f"tokens:{key}"
            grid_items = _visible(canvas, tag)
            shapes = [item for item in grid_items if canvas.type(item) != "text"]
            assert shapes
            assert _text(canvas, tag) == ([f"+{count - len(shapes)}"] if count > len(shapes) else [])
            owner = "queue" if key == "queue_logistics" else key
            box = view.get_block_bbox(owner)
            assert box is not None
            left, top, right, bottom = box
            labels = _visible(canvas, f"block:{owner}")
            if owner == "queue":
                labels += _visible(canvas, "queue:queue") + _visible(canvas, "queue:queue_logistics")
            for item in grid_items:
                x1, y1, x2, y2 = canvas.bbox(item)
                assert left <= x1 < x2 <= right and top <= y1 < y2 <= bottom
                for label in labels:
                    if canvas.type(label) == "text":
                        a1, b1, a2, b2 = canvas.bbox(label)
                        assert x2 <= a1 or a2 <= x1 or y2 <= b1 or b2 <= y1
            grids[key] = len(shapes), len({canvas.coords(item)[1] for item in shapes})
        assert canvas.find_all() == items
        return grids

    view.render_state(frame)
    assert "L_q = 128 · всего" in _text(canvas, "block:queue")
    assert "511/550 шт." in _text(canvas, "block:shelves")
    assert "80/80 шт." in _text(canvas, "block:returns")
    narrow = measure()
    assert narrow["queue"][0] + narrow["queue_logistics"][0] > 16
    for key in ("dock", "shelves", "returns"):
        assert narrow[key][0] > 8 and narrow[key][1] > 1

    view._on_canvas_configure(SimpleNamespace(width=930, height=497))
    wide = measure()
    assert all(wide[key][0] > narrow[key][0] and wide[key][1] > 1 for key in counts)

    view._on_canvas_configure(SimpleNamespace(width=930, height=665))
    taller = measure()
    assert taller["shelves"][0] > wide["shelves"][0]
    assert taller["returns"][0] == counts["returns"]

    view._on_canvas_configure(SimpleNamespace(width=610, height=355))
    assert measure() == narrow
    view.set_preview(view.config)
    assert all(not _visible(canvas, f"tokens:{key}") for key in counts)


def test_token_grids_keep_all_units_that_fit_and_clear_in_mode_a(root: tk.Tk) -> None:
    cfg = ScenarioConfig.default_ozon()
    view = PipelineView(root, cfg, width=608, height=296)
    canvas = view.canvas
    clients = [f"C:{i}" for i in range(18)]
    frame = ReplayState(queue_items=[*clients, "S:1"], queue_len=19, shelf_count=18, return_count=18)
    view.render_state(frame)
    for key in ("queue", "shelves", "returns"):
        assert len(_visible(canvas, f"tokens:{key}")) == 18
        assert not _text(canvas, f"tokens:{key}")
    assert [canvas.type(item) for item in _visible(canvas, "tokens:queue_logistics")] == ["rectangle"]

    cfg.general.mode = "exogenous_A"
    view.render_state(ReplayState(queue_items=clients, queue_len=len(clients)), cfg)
    assert len(_visible(canvas, "tokens:queue")) == 18
    assert not _text(canvas, "tokens:queue")
    for key in ("queue_logistics", "dock", "shelves", "returns"):
        assert not _visible(canvas, f"tokens:{key}")


@pytest.mark.parametrize("width,height", [(610, 235), (610, 260), (610, 300), (620, 330), (930, 445), (940, 720)])
def test_pipeline_lanes_and_labels_fit(root: tk.Tk, width: int, height: int) -> None:
    view = PipelineView(root, width=width, height=height)
    canvas = view.canvas
    client, staff, warehouse = (view.get_block_bbox(key) for key in ("waiting_room", "staff", "dock"))
    assert client and staff and warehouse
    assert client[3] < staff[1] < staff[3] < warehouse[1]
    assert _visible(canvas, "flow:fit-return") and _visible(canvas, "flow:wait-return")
    assert _text(canvas, "legend")

    def assert_labels_fit() -> None:
        labels = [(item, canvas.bbox(item)) for item in _visible(canvas) if canvas.type(item) == "text"]
        for item, (x1, y1, x2, y2) in labels:
            assert 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height, canvas.itemcget(item, "text")
        for (first, (x1, y1, x2, y2)), (second, (a1, b1, a2, b2)) in combinations(labels, 2):
            assert x2 <= a1 or a2 <= x1 or y2 <= b1 or b2 <= y1, (
                canvas.itemcget(first, "text"), canvas.itemcget(second, "text"),
            )

    assert_labels_fit()
    view.render_state(_sample_frame())
    assert_labels_fit()
    assert "L_q = 8 · всего" in _text(canvas, "block:queue")
    assert "K_q = 12 · порог" in _text(canvas, "block:queue")
    assert "В зоне: 1" in _text(canvas, "block:fitting")
    assert "Ждут: 1" in _text(canvas, "block:waiting_room")
    assert "10 шт." in _text(canvas, "block:dock")
    assert "511/550 шт." in _text(canvas, "block:shelves")
    assert "3/80 шт." in _text(canvas, "block:returns")
    if height >= 330:
        assert "Переполн.: 20" in _text(canvas, "block:shelves")
