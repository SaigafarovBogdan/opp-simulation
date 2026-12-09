"""Interactive Replay tab panel with pure state-reducer playback, dashboard, and staff Gantt."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import tkinter as tk
from tkinter import ttk
from typing import Any

from pvzsim.core.stats import RunResult
from pvzsim.gui.pipeline_view import (
    BUSY_STATES,
    PipelineView,
    ReplayReducer,
    ReplayState,
    _apply_event_inplace,
    apply_event,
    extract_initial_stock,
)
from pvzsim.model.config import SECONDS_PER_DAY, SECONDS_PER_HOUR, ScenarioConfig
from pvzsim.runtime.engine import run as run_simulation
from pvzsim.runtime.trace import TraceEvent

_SPEED_FACTORS: dict[str, float] = {
    "x1": 1.0,
    "x10": 10.0,
    "x100": 100.0,
    "x1000": 1000.0,
    "x10000": 10000.0,
}

_GANTT_STATE_COLORS: dict[str, str] = {
    "OFF_SHIFT": "#e2e8f0",
    "ON_SHIFT": "#bbf7d0",
    "IDLE": "#4ade80",
    "SERVING_SESSION": "#2563eb",
    "RECEIVING_SHIPMENT": "#d97706",
    "SHELVING": "#ea580c",
    "PREPARING_RETURNS": "#9333ea",
    "ADMIN": "#0891b2",
    "ON_BREAK": "#7dd3fc",
    "SUSPENDED": "#ef4444",
}

_ON_SHIFT_NON_BUSY_STATES: frozenset[str] = frozenset({"ON_SHIFT", "IDLE", "SUSPENDED"})


def _format_sim_time(t_sec: float) -> str:
    sec = max(0.0, float(t_sec))
    day = int(sec // SECONDS_PER_DAY) + 1
    tod = sec % SECONDS_PER_DAY
    hh = int(tod // SECONDS_PER_HOUR)
    mm = int((tod % SECONDS_PER_HOUR) // 60.0)
    ss = int(tod % 60.0)
    return f"День {day}, {hh:02d}:{mm:02d}:{ss:02d} ({sec:.0f} с)"


def _compute_staff_utilization(state: ReplayState, display_t: float) -> tuple[float, int, int]:
    """Compute cumulative utilization `U_e` up to `display_t` and instantaneous `(busy, on_shift)`."""
    busy_sec = 0.0
    on_shift_sec = 0.0
    busy_now = 0
    on_shift_now = 0

    all_emps = set(state.staff_timeline.keys()) | set(state.staff_states.keys())
    for emp_id in all_emps:
        for t0, t1, st in state.staff_timeline.get(emp_id, ()):
            hi = min(float(t1), display_t)
            lo = float(t0)
            if hi <= lo:
                continue
            dt = hi - lo
            if st in BUSY_STATES:
                busy_sec += dt
                on_shift_sec += dt
            elif st in _ON_SHIFT_NON_BUSY_STATES:
                on_shift_sec += dt

        cur_st = state.staff_states.get(emp_id)
        if cur_st is not None:
            if cur_st in BUSY_STATES:
                busy_now += 1
                on_shift_now += 1
            elif cur_st in _ON_SHIFT_NON_BUSY_STATES:
                on_shift_now += 1

            last_t = float(state._staff_last_t.get(emp_id, 0.0))
            if display_t > last_t:
                dt = display_t - last_t
                if cur_st in BUSY_STATES:
                    busy_sec += dt
                    on_shift_sec += dt
                elif cur_st in _ON_SHIFT_NON_BUSY_STATES:
                    on_shift_sec += dt

    util = (busy_sec / on_shift_sec) if on_shift_sec > 0.0 else 0.0
    return util, busy_now, on_shift_now


class ReplayPanel(ttk.Frame):
    """Tab 2 Replay player: full trace simulation, time controls, PipelineView, KPI dashboard, and Gantt."""

    def __init__(
        self,
        master: tk.Misc,
        config_getter: Callable[[], ScenarioConfig] | None = None,
        *,
        config: ScenarioConfig | None = None,
    ) -> None:
        super().__init__(master, padding=6)
        self._config_getter: Callable[[], ScenarioConfig] | None = config_getter
        if config is not None:
            self._config: ScenarioConfig = config
        elif config_getter is not None:
            self._config = config_getter()
        else:
            self._config = ScenarioConfig.default_ozon()

        self._run_result: RunResult | None = None
        self._events: list[TraceEvent] = []
        self._event_idx: int = 0
        self._initial_stock: int = 0
        self._state: ReplayState = ReplayState()
        self._t_min: float = 0.0
        self._t_max: float = SECONDS_PER_DAY
        self._current_t: float = 0.0
        self._is_playing: bool = False
        self._after_id: str | None = None
        self._updating_scale: bool = False
        self._tick_ms: int = 50
        self._demo_seed: int = 42

        self._horizon_var = tk.StringVar(value="1 день")
        self._speed_var = tk.StringVar(value="x1000")
        self._scale_var = tk.DoubleVar(value=0.0)
        self._time_label_var = tk.StringVar(value="День 1, 00:00:00 (0 с)")
        self._events_progress_var = tk.StringVar(value="События: 0 / 0")

        # Live dashboard variables
        self._open_status_var = tk.StringVar(value="Статус ПВЗ: CLOSED")
        self._lq_var = tk.StringVar(value="L_q: 0")
        self._stock_var = tk.StringVar(value=f"I(t) / K_s: 0 / {self._config.logistics.K_s}")
        self._zones_var = tk.StringVar(value="Док: 0 | Резерв: 0 | Возвраты: 0")
        self._util_var = tk.StringVar(value="U_e: 0.0% (0/0)")
        self._outcomes_var = tk.StringVar(value="DONE: 0 | BALKED: 0 | ABANDONED: 0")
        self._outcomes_detail_var = tk.StringVar(
            value="Renege: 0 | WaitAb: 0 | NotReady: 0 | Close: 0"
        )

        self.columnconfigure(0, weight=3)
        self.columnconfigure(1, weight=2)
        self.rowconfigure(1, weight=3)
        self.rowconfigure(2, weight=2)

        self._build_controls()
        self._build_main_area()
        self._build_gantt_area()

        self.bind("<Destroy>", self._on_destroy)
        self._refresh_ui()

    @property
    def state(self) -> ReplayState:
        """Current `ReplayState` snapshot."""
        return self._state.clone()

    @property
    def run_result(self) -> RunResult | None:
        return self._run_result

    @property
    def events(self) -> list[TraceEvent]:
        return list(self._events)

    @property
    def is_playing(self) -> bool:
        return self._is_playing

    @property
    def current_t(self) -> float:
        return self._current_t

    def _resolve_config(self) -> ScenarioConfig:
        if self._config_getter is not None:
            return self._config_getter()
        return self._config

    def set_config(self, config: ScenarioConfig) -> None:
        """Update displayed configuration (e.g., when edited in Tab 1)."""
        self._config = config
        self.pipeline_view.set_config(config)
        self._refresh_ui()

    def _build_controls(self) -> None:
        bar = ttk.Frame(self, padding=(2, 2, 2, 6))
        bar.grid(row=0, column=0, columnspan=2, sticky="ew")

        self.run_demo_button = ttk.Button(
            bar,
            text="Запустить демо-день / неделю",
            command=self.run_demo,
        )
        self.run_demo_button.pack(side="left", padx=(0, 6))

        self.horizon_combo = ttk.Combobox(
            bar,
            textvariable=self._horizon_var,
            values=("1 день", "Полный горизонт"),
            state="readonly",
            width=15,
        )
        self.horizon_combo.pack(side="left", padx=(0, 12))

        self.reset_button = ttk.Button(bar, text="⏮ В начало", width=10, command=self.reset)
        self.reset_button.pack(side="left", padx=(0, 4))

        self.play_button = ttk.Button(bar, text="▶ Play", width=9, command=self.toggle_play)
        self.play_button.pack(side="left", padx=(0, 4))

        self.step_button = ttk.Button(bar, text="⏭ Step", width=8, command=self.step)
        self.step_button.pack(side="left", padx=(0, 10))

        ttk.Label(bar, text="Скорость:").pack(side="left", padx=(0, 4))
        self.speed_combo = ttk.Combobox(
            bar,
            textvariable=self._speed_var,
            values=tuple(_SPEED_FACTORS.keys()),
            state="readonly",
            width=7,
        )
        self.speed_combo.pack(side="left", padx=(0, 12))

        self.time_scale = ttk.Scale(
            bar,
            from_=0.0,
            to=SECONDS_PER_DAY,
            orient="horizontal",
            variable=self._scale_var,
            command=self._on_scale_move,
        )
        self.time_scale.pack(side="left", fill="x", expand=True, padx=(0, 10))

        ttk.Label(
            bar,
            textvariable=self._time_label_var,
            font=("TkDefaultFont", 9, "bold"),
            width=26,
            anchor="e",
        ).pack(side="right")

    def _build_main_area(self) -> None:
        schema_frame = ttk.LabelFrame(self, text="Интерактивная схема ПВЗ (Replay)", padding=4)
        schema_frame.grid(row=1, column=0, sticky="nsew", padx=(0, 6), pady=(0, 6))
        schema_frame.columnconfigure(0, weight=1)
        schema_frame.rowconfigure(0, weight=1)

        self.pipeline_view = PipelineView(
            schema_frame,
            config=self._config,
            width=720,
            height=330,
        )
        self.pipeline_view.grid(row=0, column=0, sticky="nsew")

        dash = ttk.LabelFrame(self, text="Живой дашборд", padding=8)
        dash.grid(row=1, column=1, sticky="nsew", pady=(0, 6))
        dash.columnconfigure(0, weight=1)

        ttk.Label(
            dash,
            textvariable=self._open_status_var,
            font=("TkDefaultFont", 10, "bold"),
        ).grid(row=0, column=0, sticky="w", pady=(0, 6))

        ttk.Label(dash, textvariable=self._events_progress_var, foreground="#475569").grid(
            row=1, column=0, sticky="w", pady=(0, 8)
        )

        ttk.Separator(dash, orient="horizontal").grid(row=2, column=0, sticky="ew", pady=(0, 8))

        ttk.Label(
            dash,
            textvariable=self._lq_var,
            font=("TkDefaultFont", 10, "bold"),
            foreground="#0369a1",
        ).grid(row=3, column=0, sticky="w", pady=2)

        ttk.Label(
            dash,
            textvariable=self._stock_var,
            font=("TkDefaultFont", 10, "bold"),
            foreground="#c2410c",
        ).grid(row=4, column=0, sticky="w", pady=2)

        ttk.Label(dash, textvariable=self._zones_var, foreground="#334155").grid(
            row=5, column=0, sticky="w", pady=2
        )

        ttk.Label(
            dash,
            textvariable=self._util_var,
            font=("TkDefaultFont", 10, "bold"),
            foreground="#6d28d9",
        ).grid(row=6, column=0, sticky="w", pady=(6, 4))

        ttk.Separator(dash, orient="horizontal").grid(row=7, column=0, sticky="ew", pady=6)

        ttk.Label(
            dash,
            textvariable=self._outcomes_var,
            font=("TkDefaultFont", 9, "bold"),
            foreground="#0f172a",
        ).grid(row=8, column=0, sticky="w", pady=2)

        ttk.Label(dash, textvariable=self._outcomes_detail_var, foreground="#475569").grid(
            row=9, column=0, sticky="w", pady=2
        )

    def _build_gantt_area(self) -> None:
        gantt_frame = ttk.LabelFrame(
            self,
            text="Диаграмма Ганта сотрудников (переключения состояний FSM)",
            padding=4,
        )
        gantt_frame.grid(row=2, column=0, columnspan=2, sticky="nsew")
        gantt_frame.columnconfigure(0, weight=1)
        gantt_frame.rowconfigure(1, weight=1)

        legend = ttk.Frame(gantt_frame)
        legend.grid(row=0, column=0, sticky="ew", pady=(0, 3))
        for st_key, label_txt in (
            ("SERVING_SESSION", "Клиенты"),
            ("RECEIVING_SHIPMENT", "Приёмка"),
            ("SHELVING", "Раскладка"),
            ("PREPARING_RETURNS", "Возвраты"),
            ("IDLE", "IDLE"),
            ("SUSPENDED", "SUSPENDED"),
            ("OFF_SHIFT", "OFF_SHIFT"),
        ):
            swatch = tk.Label(
                legend,
                text="  ",
                bg=_GANTT_STATE_COLORS[st_key],
                relief="solid",
                borderwidth=1,
            )
            swatch.pack(side="left", padx=(4, 2))
            ttk.Label(legend, text=label_txt).pack(side="left", padx=(0, 8))

        self.gantt_canvas = tk.Canvas(
            gantt_frame,
            height=150,
            bg="#ffffff",
            highlightthickness=1,
            highlightbackground="#cbd5e1",
        )
        self.gantt_canvas.grid(row=1, column=0, sticky="nsew")
        self.gantt_canvas.bind("<Configure>", lambda _e: self._render_gantt())

    def run_demo(self) -> RunResult:
        """Run a full-trace simulation (`trace_level='full'`) and load it into the player."""
        self.pause()
        base_cfg = self._resolve_config()
        sim_cfg = ScenarioConfig.from_dict(base_cfg.to_dict(external_units=False))
        if self._horizon_var.get() == "1 день":
            sim_cfg.general.horizon_days = 1.0
            sim_cfg.general.warmup_days = 0.0

        result = run_simulation(sim_cfg, seed=self._demo_seed, rep=0, trace_level="full")
        self.load_run_result(result, sim_cfg)
        return result

    def load_run_result(
        self,
        result: RunResult,
        config: ScenarioConfig | None = None,
    ) -> None:
        """Load an existing `RunResult` with full trace events into the Replay player."""
        self.pause()
        if config is not None:
            self._config = config
            self.pipeline_view.set_config(config)

        self._run_result = result
        self._events = list(result.trace_events or ())
        self._initial_stock = extract_initial_stock(self._events)

        max_ev_t = max((float(ev.t) for ev in self._events), default=0.0)
        t_end = float(result.t_end) if result.t_end > 0.0 else max_ev_t
        if t_end <= 0.0:
            t_end = SECONDS_PER_DAY
        self._t_min = 0.0
        self._t_max = t_end

        self.time_scale.configure(from_=self._t_min, to=self._t_max)
        self.seek_to(0.0)

    def reset(self) -> None:
        """Pause and jump back to `t=0`."""
        self.pause()
        self.seek_to(0.0)

    def seek_to(self, target_t: float) -> ReplayState:
        """Seek replay state to ``target_t`` (replaying from `t=0` when moving backwards)."""
        clamped = min(self._t_max, max(self._t_min, float(target_t)))
        if clamped < self._current_t or self._event_idx > len(self._events):
            self._state = ReplayReducer.seek(
                self._events, clamped, initial_stock=self._initial_stock
            )
            idx = 0
            n = len(self._events)
            while idx < n and float(self._events[idx].t) <= clamped:
                idx += 1
            self._event_idx = idx
        else:
            if self._event_idx == 0 and self._state.shelf_count == 0 and self._initial_stock > 0:
                self._state.shelf_count = self._initial_stock
            n = len(self._events)
            while self._event_idx < n and float(self._events[self._event_idx].t) <= clamped:
                _apply_event_inplace(self._state, self._events[self._event_idx])
                self._event_idx += 1

        self._current_t = clamped
        self._refresh_ui()
        return self._state.clone()

    def step(self) -> TraceEvent | None:
        """Advance playback by exactly one trace event."""
        self.pause()
        if self._event_idx >= len(self._events):
            return None
        ev = self._events[self._event_idx]
        if self._event_idx == 0 and self._state.shelf_count == 0 and self._initial_stock > 0:
            self._state.shelf_count = self._initial_stock
        _apply_event_inplace(self._state, ev)
        self._event_idx += 1
        self._current_t = min(self._t_max, max(self._current_t, float(ev.t)))
        self._refresh_ui()
        return ev

    def toggle_play(self) -> None:
        """Toggle between playing and paused states."""
        if self._is_playing:
            self.pause()
        else:
            self.play()

    def play(self) -> None:
        """Start asynchronous Tkinter `after` playback loop."""
        if self._is_playing:
            return
        if not self._events:
            return
        if self._current_t >= self._t_max:
            self.seek_to(0.0)
        self._is_playing = True
        self.play_button.configure(text="⏸ Pause")
        self._schedule_next_tick()

    def pause(self) -> None:
        """Pause playback and cancel any pending `after` callback."""
        self._is_playing = False
        if self._after_id is not None:
            try:
                self.after_cancel(self._after_id)
            except tk.TclError:
                pass
            self._after_id = None
        if hasattr(self, "play_button"):
            try:
                self.play_button.configure(text="▶ Play")
            except tk.TclError:
                pass

    def _schedule_next_tick(self) -> None:
        if not self._is_playing:
            return
        self._after_id = self.after(self._tick_ms, self._on_tick)

    def _on_tick(self) -> None:
        self._after_id = None
        if not self._is_playing:
            return
        speed = _SPEED_FACTORS.get(self._speed_var.get(), 1000.0)
        dt_sim = (float(self._tick_ms) / 1000.0) * speed
        next_t = min(self._t_max, self._current_t + dt_sim)
        self.seek_to(next_t)
        if next_t >= self._t_max:
            self.pause()
            return
        self._schedule_next_tick()

    def _on_scale_move(self, raw_value: str) -> None:
        if self._updating_scale:
            return
        try:
            target = float(raw_value)
        except ValueError:
            return
        self.seek_to(target)

    def _refresh_ui(self) -> None:
        self._updating_scale = True
        try:
            self._scale_var.set(self._current_t)
        finally:
            self._updating_scale = False

        self._time_label_var.set(_format_sim_time(self._current_t))
        self._events_progress_var.set(f"События: {self._event_idx} / {len(self._events)}")

        st = self._state
        cfg = self._config
        self._open_status_var.set(
            f"Статус ПВЗ: {'ОТКРЫТ (OPEN)' if st.is_open else 'ЗАКРЫТ (CLOSED)'}"
        )
        self._lq_var.set(f"L_q: {st.queue_len} / K_q={cfg.customer.K_q}")
        ovf_str = f" (+{st.overflow_count} рез.)" if st.overflow_count > 0 else ""
        self._stock_var.set(f"I(t) / K_s: {st.shelf_count} / {cfg.logistics.K_s}{ovf_str}")
        self._zones_var.set(
            f"Док: {st.dock_count} | Резерв: {st.reserved_count} | Возвраты: {st.return_count}"
        )

        util, busy_now, on_now = _compute_staff_utilization(st, self._current_t)
        self._util_var.set(f"U_e: {100.0 * util:.1f}% (занято {busy_now}/{on_now})")

        abandoned_total = st.reneged_count + st.abandoned_wait_count
        self._outcomes_var.set(
            f"DONE: {st.served_count} | BALKED: {st.balked_count} | ABANDONED: {abandoned_total}"
        )
        self._outcomes_detail_var.set(
            f"Renege: {st.reneged_count} | WaitAb: {st.abandoned_wait_count} | "
            f"NotReady: {st.left_not_ready_count} | Close: {st.left_at_close_count}"
        )

        self.pipeline_view.render_state(st, cfg)
        self._render_gantt()

    def _render_gantt(self) -> None:
        c = self.gantt_canvas
        c.delete("all")

        w = max(260, c.winfo_width() if c.winfo_width() > 1 else 720)
        h = max(90, c.winfo_height() if c.winfo_height() > 1 else 150)

        left_pad = 58.0
        right_pad = 14.0
        top_pad = 12.0
        bot_pad = 22.0
        plot_w = max(40.0, float(w) - left_pad - right_pad)
        plot_h = max(30.0, float(h) - top_pad - bot_pad)

        t_span = max(SECONDS_PER_DAY, self._t_max)

        def _tx(t_val: float) -> float:
            frac = min(1.0, max(0.0, float(t_val) / t_span))
            return left_pad + frac * plot_w

        # Collect ordered employee IDs
        emp_ids: list[str] = []
        seen: set[str] = set()
        for emp in self._config.staff.employees:
            key = f"E:{emp.emp_id}" if not str(emp.emp_id).startswith("E:") else str(emp.emp_id)
            if key not in seen:
                seen.add(key)
                emp_ids.append(key)
        for key in sorted(set(self._state.staff_timeline.keys()) | set(self._state.staff_states.keys())):
            if key not in seen:
                seen.add(key)
                emp_ids.append(key)
        if not emp_ids:
            emp_ids = ["E:E1"]

        # Time axis ticks & gridlines
        n_days = max(1, int(round(t_span / SECONDS_PER_DAY)))
        if n_days == 1:
            tick_times = [h_idx * SECONDS_PER_HOUR for h_idx in range(0, 25, 3)]
            tick_labels = [f"{h_idx:02d}:00" for h_idx in range(0, 25, 3)]
        else:
            tick_times = [d_idx * SECONDS_PER_DAY for d_idx in range(n_days + 1)]
            tick_labels = [f"Д{d_idx}" for d_idx in range(n_days + 1)]

        for t_tick, lbl in zip(tick_times, tick_labels):
            if t_tick > t_span + 1e-6:
                continue
            x = _tx(t_tick)
            c.create_line(x, top_pad, x, top_pad + plot_h, fill="#e2e8f0", width=1.0)
            c.create_text(x, top_pad + plot_h + 10, text=lbl, font=("TkDefaultFont", 8), fill="#475569")

        lane_h = plot_h / max(1, len(emp_ids))
        bar_pad = min(4.0, lane_h * 0.18)

        for idx, emp_key in enumerate(emp_ids):
            y1 = top_pad + idx * lane_h + bar_pad
            y2 = top_pad + (idx + 1) * lane_h - bar_pad
            ymid = (y1 + y2) * 0.5
            short_name = emp_key.split(":", 1)[-1]
            c.create_text(
                left_pad - 6,
                ymid,
                anchor="e",
                text=short_name,
                font=("TkDefaultFont", 8, "bold"),
                fill="#0f172a",
            )
            c.create_rectangle(
                left_pad,
                y1,
                left_pad + plot_w,
                y2,
                fill="#f8fafc",
                outline="#e2e8f0",
                width=1.0,
            )

            segments: list[tuple[float, float, str]] = list(self._state.staff_timeline.get(emp_key, ()))
            cur_st = self._state.staff_states.get(emp_key)
            if cur_st is not None:
                last_t = float(self._state._staff_last_t.get(emp_key, 0.0))
                if self._current_t > last_t:
                    segments.append((last_t, self._current_t, cur_st))

            for t0, t1, st_name in segments:
                lo = max(0.0, min(self._current_t, float(t0)))
                hi = max(lo, min(self._current_t, float(t1)))
                if hi <= lo:
                    continue
                bx1 = _tx(lo)
                bx2 = _tx(hi)
                if bx2 - bx1 < 1.0:
                    bx2 = bx1 + 1.0
                col = _GANTT_STATE_COLORS.get(st_name, "#64748b")
                c.create_rectangle(bx1, y1, bx2, y2, fill=col, outline="")

        # Playback cursor line
        cx = _tx(self._current_t)
        c.create_line(cx, top_pad - 3, cx, top_pad + plot_h + 2, fill="#dc2626", width=1.8)

    def _on_destroy(self, event: tk.Event[Any]) -> None:
        if event.widget is self:
            self.pause()


__all__ = [
    "ReplayPanel",
    "ReplayReducer",
    "ReplayState",
    "apply_event",
    "extract_initial_stock",
]
