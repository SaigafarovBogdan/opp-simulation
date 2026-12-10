"""Read-only interactive PVZ pipeline Canvas view and pure Replay state-reducer."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import tkinter as tk
from tkinter import font, ttk
from typing import Any

from pvzsim.model.config import SECONDS_PER_HOUR, ScenarioConfig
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
# Pipeline block definitions & color palettes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _BlockSpec:
    key: str
    title: str
    section: str
    sub_key: str | None
    nx1: float
    ny1: float
    nx2: float
    ny2: float
    fill: str
    outline: str
    has_tokens: bool = False
    token_kind: str = "customer"  # "customer" | "parcel"


_BLOCK_SPECS: tuple[_BlockSpec, ...] = (
    _BlockSpec(
        key="entrance",
        title="Вход / Балкинг",
        section="arrivals",
        sub_key=None,
        nx1=0.02,
        ny1=0.06,
        nx2=0.19,
        ny2=0.40,
        fill="#f1f5f9",
        outline="#475569",
        has_tokens=False,
    ),
    _BlockSpec(
        key="queue",
        title="Очередь",
        section="customer",
        sub_key=None,
        nx1=0.22,
        ny1=0.06,
        nx2=0.42,
        ny2=0.40,
        fill="#e0f2fe",
        outline="#0284c7",
        has_tokens=True,
        token_kind="customer",
    ),
    _BlockSpec(
        key="counter",
        title="Стойка выдачи",
        section="operations",
        sub_key="identify",
        nx1=0.45,
        ny1=0.06,
        nx2=0.66,
        ny2=0.40,
        fill="#ecfeff",
        outline="#0891b2",
        has_tokens=True,
        token_kind="customer",
    ),
    _BlockSpec(
        key="fitting",
        title="Примерка",
        section="staff",
        sub_key="shifts",
        nx1=0.70,
        ny1=0.06,
        nx2=0.98,
        ny2=0.40,
        fill="#f0fdf4",
        outline="#16a34a",
        has_tokens=True,
        token_kind="customer",
    ),
    _BlockSpec(
        key="waiting_room",
        title="Зал ожидания доставки",
        section="customer",
        sub_key="delivery_patience",
        nx1=0.02,
        ny1=0.56,
        nx2=0.24,
        ny2=0.93,
        fill="#fae8ff",
        outline="#a21caf",
        has_tokens=True,
        token_kind="customer",
    ),
    _BlockSpec(
        key="dock",
        title="Рейсы / Док",
        section="logistics",
        sub_key="flights",
        nx1=0.26,
        ny1=0.56,
        nx2=0.43,
        ny2=0.93,
        fill="#fefce8",
        outline="#ca8a04",
        has_tokens=True,
        token_kind="parcel",
    ),
    _BlockSpec(
        key="shelves",
        title="Склад K_s",
        section="logistics",
        sub_key=None,
        nx1=0.45,
        ny1=0.56,
        nx2=0.66,
        ny2=0.93,
        fill="#fff7ed",
        outline="#ea580c",
        has_tokens=True,
        token_kind="parcel",
    ),
    _BlockSpec(
        key="returns",
        title="Возвраты K_ret",
        section="logistics",
        sub_key=None,
        nx1=0.68,
        ny1=0.56,
        nx2=0.82,
        ny2=0.93,
        fill="#fff1f2",
        outline="#e11d48",
        has_tokens=True,
        token_kind="parcel",
    ),
    _BlockSpec(
        key="staff",
        title="Сотрудники",
        section="staff",
        sub_key="shifts",
        nx1=0.84,
        ny1=0.48,
        nx2=0.98,
        ny2=0.93,
        fill="#f5f3ff",
        outline="#7c3aed",
        has_tokens=False,
    ),
)

_BLOCK_MAP: dict[str, _BlockSpec] = {b.key: b for b in _BLOCK_SPECS}
_COMPACT_TITLES = {"entrance": "Вход", "waiting_room": "Зал ожидания"}

_CLASS_COLORS: dict[int, str] = {
    0: "#7c3aed",  # session_2 (post-fitting / waiting delivery)
    1: "#2563eb",  # session_1 (pickup)
    2: "#db2777",  # return_only
    3: "#d97706",  # receive
    4: "#ea580c",  # shelve
    5: "#9333ea",  # outbound returns
}

_STAFF_STATUS_COLORS: dict[str, str] = {
    "OFF_SHIFT": "#94a3b8",
    "ON_SHIFT": "#86efac",
    "IDLE": "#22c55e",
    "SERVING_SESSION": "#2563eb",
    "RECEIVING_SHIPMENT": "#d97706",
    "SHELVING": "#ea580c",
    "PREPARING_RETURNS": "#9333ea",
    "ADMIN": "#0891b2",
    "ON_BREAK": "#38bdf8",
    "SUSPENDED": "#ef4444",
}

_STAFF_SHORT_LABEL: dict[str, str] = {
    "OFF_SHIFT": "OFF",
    "ON_SHIFT": "ON",
    "IDLE": "IDLE",
    "SERVING_SESSION": "BUSY",
    "RECEIVING_SHIPMENT": "RECV",
    "SHELVING": "SHLV",
    "PREPARING_RETURNS": "RET",
    "ADMIN": "ADM",
    "ON_BREAK": "BRK",
    "SUSPENDED": "SUSP",
}


class PipelineView(ttk.Frame):
    """Auto-laid-out read-only PVZ pipeline schematic on `tk.Canvas` with reusable token pool."""

    def __init__(
        self,
        master: tk.Misc,
        config: ScenarioConfig | None = None,
        *,
        on_block_click: Callable[[str, str | None], None] | None = None,
        compact: bool = False,
        width: int = 760,
        height: int = 340,
        max_tokens_per_block: int = 8,
    ) -> None:
        super().__init__(master)
        self._config: ScenarioConfig = config if config is not None else ScenarioConfig.default_ozon()
        self._on_block_click: Callable[[str, str | None], None] | None = on_block_click
        self._compact: bool = bool(compact)
        self._max_tokens: int = max(1, int(max_tokens_per_block))
        self._last_state: ReplayState | None = None
        self._canvas_w: int = max(240, int(width))
        self._canvas_h: int = max(160, int(height))

        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        self.canvas = tk.Canvas(
            self,
            width=self._canvas_w,
            height=self._canvas_h,
            bg="#f8fafc",
            highlightthickness=1,
            highlightbackground="#cbd5e1",
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.canvas.bind("<Button-1>", self._on_canvas_click)

        # Reusable Canvas item pools (allocated once per layout build, updated via coords/itemconfigure)
        self._block_rects: dict[str, int] = {}
        self._block_bboxes: dict[str, tuple[float, float, float, float]] = {}
        self._block_subtitles: dict[str, int] = {}
        self._block_counters: dict[str, int] = {}
        self._token_pool: dict[str, list[int]] = {}
        self._overflow_badges: dict[str, int] = {}

        # Staff lamps + dashed binding lines
        self._staff_slots: list[dict[str, int]] = []
        self._staff_emp_ids: list[str] = []
        self._layout_signature: tuple[Any, ...] | None = None
        self._pool_rebuilds: int = 0

        self._rebuild_scene()

    @property
    def config(self) -> ScenarioConfig:
        return self._config

    @property
    def pool_rebuilds(self) -> int:
        """Number of full Canvas scene/pool rebuilds performed."""
        return self._pool_rebuilds

    def set_config(self, config: ScenarioConfig) -> None:
        """Update `ScenarioConfig` and redraw static schematic if needed."""
        self._config = config
        self._rebuild_scene()
        if self._last_state is not None:
            self.render_state(self._last_state, config)

    def get_block_bbox(self, block_key: str) -> tuple[float, float, float, float] | None:
        """Return current Canvas bounding box `(x1, y1, x2, y2)` for ``block_key``."""
        return self._block_bboxes.get(block_key)

    def click_block(self, block_key: str) -> None:
        """Programmatically invoke click handler for ``block_key``."""
        spec = _BLOCK_MAP.get(block_key)
        if spec is not None and self._on_block_click is not None:
            self._on_block_click(spec.section, spec.sub_key)

    def _on_canvas_configure(self, event: tk.Event[Any]) -> None:
        w = max(240, int(event.width))
        h = max(160, int(event.height))
        if abs(w - self._canvas_w) >= 4 or abs(h - self._canvas_h) >= 4:
            self._canvas_w = w
            self._canvas_h = h
            self._rebuild_scene()
            if self._last_state is not None:
                self.render_state(self._last_state, self._config)

    def _compute_layout_signature(self, cfg: ScenarioConfig) -> tuple[Any, ...]:
        return (
            self._canvas_w,
            self._canvas_h,
            cfg.general.mode,
            cfg.staff.c_fitting,
            tuple(e.emp_id for e in cfg.staff.employees),
        )

    def _scale_box(self, spec: _BlockSpec) -> tuple[float, float, float, float]:
        w = float(self._canvas_w)
        h = float(self._canvas_h)
        return (spec.nx1 * w, spec.ny1 * h, spec.nx2 * w, spec.ny2 * h)

    def _station_center(self, station_key: str) -> tuple[float, float]:
        bbox = self._block_bboxes.get(station_key)
        if bbox is None:
            bbox = self._block_bboxes.get("counter", (0.0, 0.0, 10.0, 10.0))
        x1, y1, x2, y2 = bbox
        return ((x1 + x2) * 0.5, (y1 + y2) * 0.5)

    def _static_subtitle(self, spec: _BlockSpec, cfg: ScenarioConfig) -> str:
        is_mode_b = cfg.general.mode == "endogenous_B"
        if spec.key == "entrance":
            peak_h = max(cfg.arrivals.rates_visit_per_sec, default=0.0) * SECONDS_PER_HOUR
            return f"λ_max≈{peak_h:.1f}/ч"
        if spec.key == "queue":
            pol = {
                "non_preemptive_steps": "NP",
                "aging": "aging",
                "preemptive_resume": "PR",
            }.get(cfg.staff.dispatch_policy, cfg.staff.dispatch_policy)
            return f"K_q={cfg.customer.K_q} | {pol}"
        if spec.key == "counter":
            return "Сессия 1 / 2"
        if spec.key == "fitting":
            return f"кабин: {cfg.staff.c_fitting} | p={cfg.customer.p_fitting:.2f}"
        if spec.key == "waiting_room":
            if not is_mode_b:
                return "неактивен (Режим A)"
            return f"{cfg.customer.wait_policy}"
        if spec.key == "dock":
            if not is_mode_b:
                return "неактивен (Режим A)"
            n_in = sum(1 for fl in cfg.logistics.flights if not fl.is_outbound)
            return f"рейсов: {n_in}/сут"
        if spec.key == "shelves":
            if not is_mode_b:
                return "неактивен (Режим A)"
            return f"K_s={cfg.logistics.K_s} | {cfg.logistics.notify_at}"
        if spec.key == "returns":
            if not is_mode_b:
                return "неактивен (Режим A)"
            cap = "общ.K_s" if cfg.logistics.return_uses_shelf else f"K_ret={cfg.logistics.K_ret}"
            return cap
        if spec.key == "staff":
            return f"сотр.: {len(cfg.staff.employees)}"
        return ""

    def _rebuild_scene(self) -> None:
        c = self.canvas
        c.delete("all")
        self._block_rects.clear()
        self._block_bboxes.clear()
        self._block_subtitles.clear()
        self._block_counters.clear()
        self._token_pool.clear()
        self._overflow_badges.clear()
        self._staff_slots.clear()

        cfg = self._config
        self._layout_signature = self._compute_layout_signature(cfg)
        self._pool_rebuilds += 1

        self._scene_compact = self._compact or self._canvas_w < 460 or self._canvas_h < 280
        is_compact = self._scene_compact
        title_font = ("TkDefaultFont", 8 if is_compact else 9, "bold")
        sub_font = ("TkDefaultFont", 7 if is_compact else 8)
        badge_font = ("TkDefaultFont", 7 if is_compact else 8, "bold")
        self._staff_label_font = font.Font(root=self, font=sub_font)
        is_mode_b = cfg.general.mode == "endogenous_B"

        # Compute bounding boxes first
        for spec in _BLOCK_SPECS:
            self._block_bboxes[spec.key] = self._scale_box(spec)

        # Draw directed flow arrows between stations
        def _arrow(src: str, dst: str, *, dash: tuple[int, int] | None = None, color: str = "#64748b") -> None:
            sx1, sy1, sx2, sy2 = self._block_bboxes[src]
            dx1, dy1, dx2, dy2 = self._block_bboxes[dst]
            # Horizontal edge-to-edge when side-by-side, else vertical center-to-center
            if abs((sy1 + sy2) - (dy1 + dy2)) < 0.15 * self._canvas_h:
                y_mid = (max(sy1, dy1) + min(sy2, dy2)) * 0.5
                x_start = sx2 if sx2 <= dx1 else sx1
                x_end = dx1 if sx2 <= dx1 else dx2
                c.create_line(x_start, y_mid, x_end, y_mid, arrow=tk.LAST, fill=color, width=1.5, dash=dash)
            else:
                x_mid = (max(sx1, dx1) + min(sx2, dx2)) * 0.5
                if x_mid <= 0:
                    x_mid = (sx1 + sx2) * 0.5
                y_start = sy2 if sy2 <= dy1 else sy1
                y_end = dy1 if sy2 <= dy1 else dy2
                c.create_line(
                    (sx1 + sx2) * 0.5,
                    y_start,
                    (dx1 + dx2) * 0.5,
                    y_end,
                    arrow=tk.LAST,
                    fill=color,
                    width=1.5,
                    dash=dash,
                )

        _arrow("entrance", "queue")
        _arrow("queue", "counter")
        _arrow("counter", "fitting")
        _arrow("dock", "shelves")
        _arrow("shelves", "counter", dash=(4, 2))
        _arrow("shelves", "returns", dash=(3, 2))
        _arrow("counter", "waiting_room", dash=(4, 2))

        # Draw blocks and allocate static labels + dynamic counters
        for spec in _BLOCK_SPECS:
            x1, y1, x2, y2 = self._block_bboxes[spec.key]
            tag = f"block:{spec.key}"

            inactive = (
                (not is_mode_b and spec.key in ("waiting_room", "dock", "shelves", "returns"))
                or (spec.key == "fitting" and cfg.staff.c_fitting <= 0)
            )
            fill_col = "#f1f5f9" if inactive else spec.fill
            out_col = "#94a3b8" if inactive else spec.outline
            dash_opt: tuple[int, int] | None = (4, 3) if inactive else None

            rect_id = c.create_rectangle(
                x1,
                y1,
                x2,
                y2,
                fill=fill_col,
                outline=out_col,
                width=1.6,
                dash=dash_opt,
                tags=(tag,),
            )
            self._block_rects[spec.key] = rect_id

            cx = (x1 + x2) * 0.5
            text_width = max(1, int(x2 - x1 - 8))

            title_id = c.create_text(
                cx,
                y1 + 4,
                text=_COMPACT_TITLES.get(spec.key, spec.title) if is_compact else spec.title,
                font=title_font,
                fill="#0f172a" if not inactive else "#64748b",
                anchor="n", justify="center", width=text_width,
                tags=(tag,),
            )
            sub_id = c.create_text(
                cx,
                c.bbox(title_id)[3] + 1,
                text=self._static_subtitle(spec, cfg),
                font=sub_font,
                fill="#475569",
                anchor="n", justify="center", width=text_width,
                tags=(tag,),
            )
            self._block_subtitles[spec.key] = sub_id

            cnt_id = c.create_text(
                cx,
                y2 - 4,
                text=f"занято: 0/{len(cfg.staff.employees)}" if spec.key == "staff" else "",
                font=badge_font,
                fill="#0f172a",
                anchor="s", justify="center", width=text_width,
                tags=(tag,),
            )
            self._block_counters[spec.key] = cnt_id

            if spec.has_tokens:
                pool_ids: list[int] = []
                for _ in range(self._max_tokens):
                    if spec.token_kind == "customer":
                        tok_id = c.create_oval(
                            0, 0, 8, 8, fill="#2563eb", outline="#ffffff", width=1.0, state="hidden", tags=(tag,)
                        )
                    else:
                        tok_id = c.create_rectangle(
                            0, 0, 8, 8, fill="#ea580c", outline="#ffffff", width=1.0, state="hidden", tags=(tag,)
                        )
                    pool_ids.append(tok_id)
                self._token_pool[spec.key] = pool_ids
                badge_id = c.create_text(
                    x2 - 5,
                    y2 - 4,
                    text="",
                    font=badge_font,
                    fill="#b91c1c",
                    anchor="e",
                    state="hidden",
                    tags=(tag,),
                )
                self._overflow_badges[spec.key] = badge_id

        # Pre-allocate staff status lamps, labels, and dashed binding lines inside/from "staff" block
        sx1, _, sx2, _ = self._block_bboxes["staff"]
        self._staff_emp_ids = [f"E:{e.emp_id}" if not str(e.emp_id).startswith("E:") else str(e.emp_id) for e in cfg.staff.employees]
        top_y = c.bbox(self._block_subtitles["staff"])[3] + 3
        avail_h = max(0.0, c.bbox(self._block_counters["staff"])[1] - 3 - top_y)
        step_y = avail_h / max(1, len(self._staff_emp_ids))
        lamp_r = min(5.0 if is_compact else 6.5, max(0.0, (step_y - 1) / 2))
        lx = sx1 + lamp_r + 7
        self._staff_label_width = sx2 - 4 - (lx + lamp_r + 4)
        label_state = "normal" if step_y >= self._staff_label_font.metrics("linespace") + 2 else "hidden"

        for idx, emp_key in enumerate(self._staff_emp_ids):
            ly = top_y + (idx + 0.5) * step_y
            line_id = c.create_line(
                lx,
                ly,
                lx,
                ly,
                dash=(4, 3),
                width=1.6,
                fill="#7c3aed",
                arrow=tk.LAST,
                state="hidden",
            )
            lamp_id = c.create_oval(
                lx - lamp_r,
                ly - lamp_r,
                lx + lamp_r,
                ly + lamp_r,
                fill=_STAFF_STATUS_COLORS["OFF_SHIFT"],
                outline="#1e293b",
                width=1.0,
                state="normal" if lamp_r >= 1.0 else "hidden",
                tags=("block:staff",),
            )
            short_name = emp_key.split(":", 1)[-1]
            lbl_id = c.create_text(
                lx + lamp_r + 4,
                ly,
                anchor="w",
                text=self._fit_staff_label(short_name, "OFF"),
                font=self._staff_label_font,
                fill="#1e293b",
                state=label_state,
                tags=("block:staff",),
            )
            self._staff_slots.append(
                {
                    "emp_key": emp_key,
                    "lx": lx,
                    "ly": ly,
                    "lamp_id": lamp_id,
                    "label_id": lbl_id,
                    "line_id": line_id,
                }
            )

    def _fit_staff_label(self, employee: str, status: str) -> str:
        full_label = f"{employee}: {status}"
        for label in (full_label, employee):
            if self._staff_label_font.measure(label) <= self._staff_label_width:
                return label
        return ""

    def _handle_block_click(self, section: str, sub_key: str | None) -> None:
        if self._on_block_click is not None:
            self._on_block_click(section, sub_key)

    def _on_canvas_click(self, event: tk.Event[Any]) -> None:
        x = float(event.x)
        y = float(event.y)
        for spec in _BLOCK_SPECS:
            bbox = self._block_bboxes.get(spec.key)
            if bbox is not None:
                x1, y1, x2, y2 = bbox
                if x1 <= x <= x2 and y1 <= y <= y2:
                    self._handle_block_click(spec.section, spec.sub_key)
                    return

    def _layout_tokens_in_block(
        self,
        block_key: str,
        count: int,
        colors: Sequence[str],
        *,
        is_parcel: bool,
    ) -> None:
        pool = self._token_pool.get(block_key)
        badge_id = self._overflow_badges.get(block_key)
        bbox = self._block_bboxes.get(block_key)
        if pool is None or bbox is None:
            return

        c = self.canvas
        x1, _, x2, _ = bbox
        left, right = x1 + 5, x2 - 5
        top = c.bbox(self._block_subtitles[block_key])[3] + 3
        bottom = c.bbox(self._block_counters[block_key])[1] - 3
        usable_h = max(0.0, bottom - top)
        if badge_id is not None:
            extra = max(0, int(count) - len(pool))
            if extra > 0 and usable_h > 0:
                c.coords(badge_id, right, (top + bottom) / 2)
                c.itemconfigure(badge_id, text=f"+{extra}", state="normal")
                bx1, by1, _bx2, by2 = c.bbox(badge_id)
                if by1 >= top and by2 <= bottom and bx1 >= left:
                    right = bx1 - 3
                else:
                    c.itemconfigure(badge_id, state="hidden")
            else:
                c.itemconfigure(badge_id, state="hidden")

        usable_w = max(0.0, right - left)
        n_show = min(max(0, int(count)), len(pool))
        cols = min(4, max(1, int(usable_w // 14)))
        rows = max(1, (len(pool) + cols - 1) // cols)
        is_compact = self._scene_compact
        r = 4.0 if is_compact else 5.0
        if is_parcel:
            r = 3.5 if is_compact else 4.5
        dx = usable_w / cols
        dy = min(14.0, usable_h / rows)
        r = min(r, (dx - 2) / 2, (dy - 2) / 2)

        for idx, item_id in enumerate(pool):
            if idx < n_show and r >= 1.0:
                row = idx // cols
                col = idx % cols
                cx = left + (col + 0.5) * dx
                cy = top + (row + 0.5) * dy
                col_hex = colors[idx] if idx < len(colors) else ("#ea580c" if is_parcel else "#2563eb")
                c.coords(item_id, cx - r, cy - r, cx + r, cy + r)
                c.itemconfigure(item_id, fill=col_hex, state="normal")
            else:
                c.itemconfigure(item_id, state="hidden")

    def render_state(self, state: ReplayState, config: ScenarioConfig | None = None) -> None:
        """Render ``state`` onto the Canvas using only ``coords`` and ``itemconfigure`` on pooled items."""
        cfg = config if config is not None else self._config
        sig = self._compute_layout_signature(cfg)
        if sig != self._layout_signature:
            self._config = cfg
            self._rebuild_scene()
        else:
            self._config = cfg

        self._last_state = state
        c = self.canvas
        is_mode_b = cfg.general.mode == "endogenous_B"

        # 1. Entrance block
        open_txt = "OPEN" if state.is_open else "CLOSED"
        c.itemconfigure(
            self._block_counters["entrance"],
            text=f"{open_txt} | отказ:{state.balked_count}",
            fill="#15803d" if state.is_open else "#991b1b",
        )

        # 2. Queue block (customer/task tokens colored by priority class)
        q_colors = [_CLASS_COLORS.get(state.entity_classes.get(ent, 1), "#2563eb") for ent in state.queue_items]
        q_display_n = max(state.queue_len, len(state.queue_items))
        c.itemconfigure(
            self._block_counters["queue"],
            text=f"L_q={state.queue_len}/{cfg.customer.K_q}",
        )
        self._layout_tokens_in_block("queue", q_display_n, q_colors, is_parcel=False)

        # 3. Counter block
        cnt_colors = [_CLASS_COLORS.get(state.entity_classes.get(ent, 1), "#0891b2") for ent in state.counter_items]
        c.itemconfigure(
            self._block_counters["counter"],
            text=f"актив:{len(state.counter_items)} | выд:{state.served_count}",
        )
        self._layout_tokens_in_block("counter", len(state.counter_items), cnt_colors, is_parcel=False)

        # 4. Fitting rooms
        fit_colors = ["#16a34a"] * len(state.fitting_items)
        c.itemconfigure(
            self._block_counters["fitting"],
            text=f"{len(state.fitting_items)}/{cfg.staff.c_fitting}",
        )
        self._layout_tokens_in_block("fitting", len(state.fitting_items), fit_colors, is_parcel=False)

        # 5. Waiting delivery room
        wait_colors = ["#a21caf"] * len(state.waiting_delivery_items)
        if is_mode_b:
            c.itemconfigure(
                self._block_counters["waiting_room"],
                text=f"ждут:{len(state.waiting_delivery_items)} | ушл:{state.abandoned_wait_count}",
            )
        else:
            c.itemconfigure(self._block_counters["waiting_room"], text="—")
        self._layout_tokens_in_block("waiting_room", len(state.waiting_delivery_items), wait_colors, is_parcel=False)

        # 6. Dock
        dock_n = state.dock_count if is_mode_b else 0
        c.itemconfigure(
            self._block_counters["dock"],
            text=f"док: {state.dock_count}" if is_mode_b else "—",
        )
        self._layout_tokens_in_block("dock", dock_n, ["#ca8a04"] * min(dock_n, self._max_tokens), is_parcel=True)

        # 7. Shelves (I(t) / K_s + overflow)
        shelf_n = state.shelf_count if is_mode_b else 0
        if is_mode_b:
            ovf_sfx = f" (+{state.overflow_count} рез.)" if state.overflow_count > 0 else ""
            c.itemconfigure(
                self._block_counters["shelves"],
                text=f"I(t)={state.shelf_count}/{cfg.logistics.K_s}{ovf_sfx}",
            )
        else:
            c.itemconfigure(self._block_counters["shelves"], text="—")
        self._layout_tokens_in_block("shelves", shelf_n, ["#ea580c"] * min(shelf_n, self._max_tokens), is_parcel=True)

        # 8. Returns
        ret_n = state.return_count if is_mode_b else 0
        c.itemconfigure(
            self._block_counters["returns"],
            text=f"возвр: {state.return_count}" if is_mode_b else "—",
        )
        self._layout_tokens_in_block("returns", ret_n, ["#e11d48"] * min(ret_n, self._max_tokens), is_parcel=True)

        # 9. Staff status lamps & dashed binding lines
        busy_cnt = 0
        for slot in self._staff_slots:
            emp_key = str(slot["emp_key"])
            raw_id = emp_key.split(":", 1)[-1]
            st = state.staff_states.get(emp_key, state.staff_states.get(raw_id, "OFF_SHIFT"))
            if st in BUSY_STATES:
                busy_cnt += 1
            color = _STAFF_STATUS_COLORS.get(st, "#64748b")
            short_st = _STAFF_SHORT_LABEL.get(st, st[:4])
            c.itemconfigure(slot["lamp_id"], fill=color)
            c.itemconfigure(slot["label_id"], text=self._fit_staff_label(raw_id, short_st))

            binding = state.staff_bindings.get(emp_key) or state.staff_bindings.get(raw_id)
            if binding and st in BUSY_STATES and c.itemcget(slot["lamp_id"], "state") != "hidden":
                target_station = str(binding.get("station", "counter"))
                if target_station not in self._block_bboxes:
                    target_station = "counter"
                tx, ty = self._station_center(target_station)
                c.coords(slot["line_id"], slot["lx"], slot["ly"], tx, ty)
                c.itemconfigure(slot["line_id"], fill=color, state="normal")
            else:
                c.itemconfigure(slot["line_id"], state="hidden")

        c.itemconfigure(
            self._block_counters["staff"],
            text=f"занято: {busy_cnt}/{len(self._staff_slots)}",
        )


__all__ = [
    "BUSY_STATES",
    "PipelineView",
    "ReplayReducer",
    "ReplayState",
    "apply_event",
    "extract_initial_stock",
]
