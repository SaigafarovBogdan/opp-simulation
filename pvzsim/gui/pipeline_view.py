"""Read-only interactive PVZ pipeline Canvas view and pure Replay state-reducer."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import tkinter as tk
from tkinter import ttk
from typing import Any

from pvzsim.gui._pipeline_renderer import Box, NODES, PipelineRenderer
from pvzsim.gui.theme import COLORS
from pvzsim.model.config import ScenarioConfig
from pvzsim.runtime.trace import TraceEvent

# ---------------------------------------------------------------------------
# Pure state-reducer for trace replay
# ---------------------------------------------------------------------------

BUSY_STATES: frozenset[str] = frozenset(
    {
        "SERVING_SESSION",
        "RECEIVING_SHIPMENT",
        "SHELVING",
        "PREPARING_RETURNS",
        "ADMIN",
    }
)


@dataclass
class ReplayState:
    """Deterministic snapshot of PVZ state reconstructed purely from TraceEvents."""

    t: float = 0.0
    queue_items: list[str] = field(default_factory=list)
    queue_len: int = 0
    counter_items: list[str] = field(default_factory=list)
    fitting_items: list[str] = field(default_factory=list)
    waiting_delivery_items: list[str] = field(default_factory=list)
    dock_count: int = 0
    shelf_count: int = 0
    overflow_count: int = 0
    return_count: int = 0
    reserved_count: int = 0
    staff_states: dict[str, str] = field(default_factory=dict)
    staff_bindings: dict[str, dict[str, Any]] = field(default_factory=dict)
    staff_timeline: dict[str, list[tuple[float, float, str]]] = field(default_factory=dict)
    served_count: int = 0
    balked_count: int = 0
    reneged_count: int = 0
    abandoned_wait_count: int = 0
    left_not_ready_count: int = 0
    left_at_close_count: int = 0
    is_open: bool = False

    # Auxiliary deterministic metadata for UI coloring and exact queue/Gantt tracking
    arrivals_total: int = 0
    entity_classes: dict[str, int] = field(default_factory=dict)
    _queue_task_ids: list[str] = field(default_factory=list, repr=False)
    _staff_last_t: dict[str, float] = field(default_factory=dict, repr=False)

    def clone(self) -> ReplayState:
        """Return an independent deep copy of this ReplayState."""
        return ReplayState(
            t=float(self.t),
            queue_items=list(self.queue_items),
            queue_len=int(self.queue_len),
            counter_items=list(self.counter_items),
            fitting_items=list(self.fitting_items),
            waiting_delivery_items=list(self.waiting_delivery_items),
            dock_count=int(self.dock_count),
            shelf_count=int(self.shelf_count),
            overflow_count=int(self.overflow_count),
            return_count=int(self.return_count),
            reserved_count=int(self.reserved_count),
            staff_states=dict(self.staff_states),
            staff_bindings={k: dict(v) for k, v in self.staff_bindings.items()},
            staff_timeline={k: list(v) for k, v in self.staff_timeline.items()},
            served_count=int(self.served_count),
            balked_count=int(self.balked_count),
            reneged_count=int(self.reneged_count),
            abandoned_wait_count=int(self.abandoned_wait_count),
            left_not_ready_count=int(self.left_not_ready_count),
            left_at_close_count=int(self.left_at_close_count),
            is_open=bool(self.is_open),
            arrivals_total=int(self.arrivals_total),
            entity_classes=dict(self.entity_classes),
            _queue_task_ids=list(self._queue_task_ids),
            _staff_last_t=dict(self._staff_last_t),
        )


def _remove_if_present(items: list[str], ent: str) -> None:
    while ent in items:
        items.remove(ent)


def _apply_event_inplace(state: ReplayState, event: TraceEvent) -> None:
    """Mutate ``state`` in-place according to a single ``TraceEvent``."""
    ev_t = float(event.t)
    state.t = ev_t
    kind = event.kind
    ent = event.ent
    data = event.data

    if kind == "signal":
        if ent == "CLOCK":
            sig = data.get("signal")
            if sig == "OPEN":
                state.is_open = True
            elif sig == "CLOSE":
                state.is_open = False
        return

    if kind == "spawn":
        if ent.startswith("C:"):
            state.arrivals_total += 1
        return

    if kind == "queue_enq":
        task_id = str(data.get("task_id", ent))
        prio_cls = data.get("priority_class")
        if prio_cls is None:
            prio_cls = data.get("prio")
        if prio_cls is not None:
            state.entity_classes[ent] = int(prio_cls)

        if task_id not in state._queue_task_ids:
            state._queue_task_ids.append(task_id)
            state.queue_items.append(ent)
        if "queue_len" in data:
            state.queue_len = int(data["queue_len"])
        else:
            state.queue_len = len(state.queue_items)
        return

    if kind == "queue_deq":
        task_id = str(data.get("task_id", ent))
        if task_id in state._queue_task_ids:
            idx = state._queue_task_ids.index(task_id)
            state._queue_task_ids.pop(idx)
            if idx < len(state.queue_items):
                state.queue_items.pop(idx)
        elif ent in state.queue_items:
            idx = state.queue_items.index(ent)
            state.queue_items.pop(idx)
            if idx < len(state._queue_task_ids):
                state._queue_task_ids.pop(idx)

        if "queue_len" in data:
            state.queue_len = int(data["queue_len"])
        else:
            state.queue_len = len(state.queue_items)
        return

    if kind == "queue_reorder":
        order = data.get("task_ids")
        if isinstance(order, list) and len(order) == len(state._queue_task_ids):
            mapping = dict(zip(state._queue_task_ids, state.queue_items))
            if all(tid in mapping for tid in order):
                state._queue_task_ids = [str(tid) for tid in order]
                state.queue_items = [mapping[str(tid)] for tid in order]
        return

    if kind == "staff_bind":
        binding = dict(data)
        binding.setdefault("station", event.station)
        binding.setdefault("t", ev_t)
        state.staff_bindings[ent] = binding
        return

    if kind == "staff_unbind":
        state.staff_bindings.pop(ent, None)
        return

    if kind == "fsm":
        if ent.startswith("E:"):
            from_st = str(data.get("from", state.staff_states.get(ent, "OFF_SHIFT")))
            to_st = str(data["to"])
            prev_t = state._staff_last_t.get(ent, 0.0)
            prev_st = state.staff_states.get(ent, from_st)
            if ev_t > prev_t:
                state.staff_timeline.setdefault(ent, []).append((prev_t, ev_t, prev_st))
            state.staff_states[ent] = to_st
            state._staff_last_t[ent] = ev_t
            if to_st in ("OFF_SHIFT", "ON_BREAK", "IDLE", "SUSPENDED"):
                state.staff_bindings.pop(ent, None)
            return

        if ent.startswith("C:"):
            to_st = str(data.get("to", ""))
            _remove_if_present(state.counter_items, ent)
            _remove_if_present(state.fitting_items, ent)
            _remove_if_present(state.waiting_delivery_items, ent)
            if to_st in ("AT_COUNTER_1", "AT_COUNTER_2"):
                state.counter_items.append(ent)
            elif to_st == "FITTING":
                state.fitting_items.append(ent)
            elif to_st == "WAITING_DELIVERY":
                state.waiting_delivery_items.append(ent)
        return

    if kind == "stock":
        if "stock_count" in data:
            state.shelf_count = int(data["stock_count"])
        if "dock_count" in data:
            state.dock_count = int(data["dock_count"])
        if "overflow_count" in data:
            state.overflow_count = int(data["overflow_count"])
        if "return_count" in data:
            state.return_count = int(data["return_count"])
        if "reserved_count" in data:
            state.reserved_count = int(data["reserved_count"])
        return

    if kind == "end":
        if ent.startswith("C:"):
            _remove_if_present(state.counter_items, ent)
            _remove_if_present(state.fitting_items, ent)
            _remove_if_present(state.waiting_delivery_items, ent)
            outcome = str(data.get("outcome", ""))
            if outcome == "DONE":
                state.served_count += 1
            elif outcome == "BALKED":
                state.balked_count += 1
            elif outcome == "ABANDONED_QUEUE":
                state.reneged_count += 1
            elif outcome == "ABANDONED_WAIT":
                state.abandoned_wait_count += 1
            elif outcome == "LEFT_NOT_READY":
                state.left_not_ready_count += 1
            elif outcome == "LEFT_AT_CLOSE":
                state.left_at_close_count += 1


def apply_event(state: ReplayState, event: TraceEvent) -> ReplayState:
    """Pure reducer transition: return a new ``ReplayState`` after applying ``event``."""
    nxt = state.clone()
    _apply_event_inplace(nxt, event)
    return nxt


def extract_initial_stock(events: Sequence[TraceEvent]) -> int:
    """Return `initial_stock` count from a t=0 `stock` event with `action=='initial_stock'` if present."""
    for ev in events:
        if ev.t > 0.0:
            break
        if ev.kind == "stock" and ev.data.get("action") == "initial_stock":
            if "stock_count" in ev.data:
                return int(ev.data["stock_count"])
            if "count" in ev.data:
                return int(ev.data["count"])
    return 0


class ReplayReducer:
    """Stateless/pure trace reducer supporting forward stepping and reset-based backward seek."""

    @staticmethod
    def initial_state(initial_stock: int = 0) -> ReplayState:
        """Create a fresh ``ReplayState`` at ``t=0`` with optional ``initial_stock``."""
        return ReplayState(shelf_count=max(0, int(initial_stock)))

    @staticmethod
    def apply(state: ReplayState, event: TraceEvent) -> ReplayState:
        """Apply a single ``TraceEvent`` purely without mutating ``state``."""
        return apply_event(state, event)

    @staticmethod
    def seek(
        events: Sequence[TraceEvent],
        target_t: float,
        initial_stock: int = 0,
    ) -> ReplayState:
        """Reconstruct state at ``target_t`` by resetting to ``t=0`` and replaying ``ev.t <= target_t``."""
        t_lim = float(target_t)
        resolved_init = int(initial_stock)
        if resolved_init == 0:
            resolved_init = extract_initial_stock(events)
        state = ReplayState(shelf_count=max(0, resolved_init))
        for ev in events:
            if float(ev.t) > t_lim:
                break
            _apply_event_inplace(state, ev)
        return state


# ---------------------------------------------------------------------------
# Shared settings and replay view
# ---------------------------------------------------------------------------


class PipelineView(ttk.Frame):
    """Interactive scenario preview and read-only replay on a shared Canvas."""

    def __init__(
        self,
        master: tk.Misc,
        config: ScenarioConfig | None = None,
        *,
        on_block_click: Callable[[str, str | None], None] | None = None,
        compact: bool = False,
        width: int = 760,
        height: int = 340,
        max_tokens_per_block: int | None = None,
    ) -> None:
        super().__init__(master)
        self._config = config if config is not None else ScenarioConfig.default_ozon()
        self._on_block_click = on_block_click
        self._last_state: ReplayState | None = None
        self._canvas_size = max(240, int(width)), max(160, int(height))
        self._hovered: str | None = None

        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(
            self, width=self._canvas_size[0], height=self._canvas_size[1],
            background=COLORS["page"], highlightthickness=0, borderwidth=0,
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.canvas.bind("<Button-1>", self._on_canvas_click)
        self.canvas.bind("<Motion>", self._on_canvas_motion)
        self.canvas.bind("<Leave>", lambda _event: self._set_hover(None))

        limit = None if max_tokens_per_block is None else max(1, int(max_tokens_per_block))
        self._renderer = PipelineRenderer(self.canvas, limit, compact, BUSY_STATES)
        self._block_bboxes = self._renderer.block_bboxes
        self._overflow_badges = self._renderer.overflow_badges
        self._staff_slots = self._renderer.staff_slots
        self._renderer.layout(*self._canvas_size)
        self.set_preview(self._config)

    @property
    def config(self) -> ScenarioConfig:
        return self._config

    @property
    def pool_rebuilds(self) -> int:
        """The full scene is allocated once, at construction."""
        return 1

    def set_config(self, config: ScenarioConfig) -> None:
        """Update parameters without discarding a loaded replay frame."""
        self._config = config
        if self._last_state is None:
            self._renderer.prepare_preview(config)
        self._redraw()

    def set_preview(self, config: ScenarioConfig) -> None:
        """Clear the replay frame and restore parameter cards and navigation."""
        self._last_state = None
        self.set_config(config)

    def get_block_bbox(self, block_key: str) -> Box | None:
        """Return the current Canvas bounding box for a visible node."""
        return self._block_bboxes.get(block_key)

    def click_block(self, block_key: str) -> None:
        """Open settings for a visible node in preview mode only."""
        if self._last_state is None and self._on_block_click is not None and block_key in self._block_bboxes:
            node = NODES[block_key]
            self._on_block_click(node.section, node.sub_key)

    def render_state(self, state: ReplayState, config: ScenarioConfig | None = None) -> None:
        """Show one trace snapshot without allocating new Canvas items."""
        if config is not None:
            self._config = config
        self._last_state = state
        self._set_hover(None)
        self._redraw()

    def _redraw(self) -> None:
        self._renderer.render(self._config, self._last_state)
        if self._hovered not in self._block_bboxes:
            self._set_hover(None)

    def _on_canvas_configure(self, event: tk.Event[Any]) -> None:
        size = max(130, event.width), max(1, event.height)
        if size != self._canvas_size:
            self._canvas_size = size
            self._renderer.layout(*size)
            self._redraw()

    def _block_at(self, x: float, y: float) -> str | None:
        return next((key for key, (x1, y1, x2, y2) in self._block_bboxes.items()
                     if x1 <= x <= x2 and y1 <= y <= y2), None)

    def _on_canvas_click(self, event: tk.Event[Any]) -> None:
        key = self._block_at(event.x, event.y)
        if key is not None:
            self.click_block(key)

    def _on_canvas_motion(self, event: tk.Event[Any]) -> None:
        if self._last_state is None and self._on_block_click is not None:
            self._set_hover(self._block_at(event.x, event.y))

    def _set_hover(self, key: str | None) -> None:
        if key != self._hovered:
            self._hovered = key
            self._renderer.focus(key)
            self.canvas.configure(cursor="hand2" if key is not None else "")


__all__ = [
    "BUSY_STATES",
    "PipelineView",
    "ReplayReducer",
    "ReplayState",
    "apply_event",
    "extract_initial_stock",
]
