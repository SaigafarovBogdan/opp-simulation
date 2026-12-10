"""Interactive Replay tab panel with pure state-reducer playback, dashboard, and staff Gantt."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Sequence
from copy import deepcopy
import math
import tkinter as tk
from tkinter import font, ttk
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
from pvzsim.model.schedule import employee_shifts_on_day, iter_open_windows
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
_GANTT_TICK_STEPS = (
    0.01, 0.1, 1, 5, 15, 30, 60, 300, 900, 1800,
    SECONDS_PER_HOUR, 2 * SECONDS_PER_HOUR, 3 * SECONDS_PER_HOUR,
    6 * SECONDS_PER_HOUR, 12 * SECONDS_PER_HOUR,
    SECONDS_PER_DAY, 2 * SECONDS_PER_DAY, 3 * SECONDS_PER_DAY, 7 * SECONDS_PER_DAY,
)


def _format_sim_time(t_sec: float) -> str:
    sec = max(0.0, float(t_sec))
    day = int(sec // SECONDS_PER_DAY) + 1
    tod = sec % SECONDS_PER_DAY
    hh = int(tod // SECONDS_PER_HOUR)
    mm = int((tod % SECONDS_PER_HOUR) // 60.0)
    ss = int(tod % 60.0)
    return f"День {day}, {hh:02d}:{mm:02d}:{ss:02d} ({sec:.0f} с)"


def _format_gantt_time(t_sec: float, show_day: bool) -> str:
    day, tod = divmod(round(t_sec, 3), SECONDS_PER_DAY)
    hour, remaining = divmod(tod, SECONDS_PER_HOUR)
    minute, second = divmod(remaining, 60)
    clock = f"{int(hour):02d}:{int(minute):02d}"
    if second:
        clock += f":{second:06.3f}".rstrip("0").rstrip(".")
    return f"Д{int(day) + 1} {clock}" if show_day else clock


def _last_staff_work_end(events: Sequence[TraceEvent], horizon: float) -> float:
    """Find the latest positive-duration work; idle/warehouse events do not extend the plot."""
    last_work_end = 0.0
    states: dict[str, tuple[float, str]] = {}
    for event in events:
        t = float(event.t)
        if t > horizon:
            break
        if event.kind != "fsm" or not event.ent.startswith("E:"):
            continue
        since, state = states.get(event.ent, (0.0, str(event.data.get("from", "OFF_SHIFT"))))
        if state in BUSY_STATES and t > since:
            last_work_end = t
        states[event.ent] = (t, str(event.data["to"]))

    if any(state in BUSY_STATES and since < horizon for since, state in states.values()):
        return horizon
    return last_work_end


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
        self._run_config: ScenarioConfig | None = None
        self._events: list[TraceEvent] = []
        self._event_idx: int = 0
        self._start_event_idx: int = 0
        self._end_event_idx: int = 0
        self._start_state: ReplayState = ReplayState()
        self._state: ReplayState = ReplayState()
        self._t_min: float = 0.0
        self._t_max: float = SECONDS_PER_DAY
        self._current_t: float = 0.0
        self._is_playing: bool = False
        self._after_id: str | None = None
        self._updating_scale: bool = False
        self._tick_ms: int = 50
        self._demo_seed: int = 42
        self._gantt_domain: tuple[float, float] | None = None
        self._gantt_close: float = 0.0
        self._gantt_shifts: dict[str, list[tuple[float, float]]] = {}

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

        self.columnconfigure(0, weight=1)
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
        """Update the scenario for the next run without changing the loaded run."""
        self._config = config
        if self._run_config is None:
            self.pipeline_view.set_config(config)
            self._refresh_ui()

    def _build_controls(self) -> None:
        bar = ttk.Frame(self, padding=(2, 2, 2, 6))
        bar.grid(row=0, column=0, columnspan=2, sticky="ew")
        bar.columnconfigure(0, weight=1)
        buttons = ttk.Frame(bar)
        buttons.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 4))

        self.run_demo_button = ttk.Button(
            buttons,
            text="Запустить демо-день / неделю",
            command=self.run_demo,
        )
        self.run_demo_button.pack(side="left", padx=(0, 6))

        self.horizon_combo = ttk.Combobox(
            buttons,
            textvariable=self._horizon_var,
            values=("1 день", "Полный горизонт"),
            state="readonly",
            width=15,
        )
        self.horizon_combo.pack(side="left", padx=(0, 12))

        self.reset_button = ttk.Button(buttons, text="⏮ В начало", width=10, command=self.reset)
        self.reset_button.pack(side="left", padx=(0, 4))

        self.play_button = ttk.Button(buttons, text="▶ Play", width=9, command=self.toggle_play)
        self.play_button.pack(side="left", padx=(0, 4))

        self.step_button = ttk.Button(buttons, text="⏭ Step", width=8, command=self.step)
        self.step_button.pack(side="left", padx=(0, 10))

        ttk.Label(buttons, text="Скорость:").pack(side="left", padx=(0, 4))
        self.speed_combo = ttk.Combobox(
            buttons,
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
        self.time_scale.grid(row=1, column=0, sticky="ew", padx=(0, 10))

        self._time_label = ttk.Label(
            bar,
            textvariable=self._time_label_var,
            font=("TkDefaultFont", 9, "bold"),
            width=-26,
            anchor="e",
        )
        self._time_label.grid(row=1, column=1, sticky="e")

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

        dash = ttk.LabelFrame(self, text="Живой дашборд", padding=6)
        dash.grid(row=1, column=1, sticky="nsew", pady=(0, 6))
        dash.columnconfigure(0, weight=1)

        ttk.Label(
            dash,
            textvariable=self._open_status_var,
            font=("TkDefaultFont", 10, "bold"),
        ).grid(row=0, column=0, sticky="w", pady=(0, 4))

        ttk.Label(dash, textvariable=self._events_progress_var, foreground="#475569").grid(
            row=1, column=0, sticky="w", pady=(0, 4)
        )

        ttk.Separator(dash, orient="horizontal").grid(row=2, column=0, sticky="ew", pady=(0, 4))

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
        ).grid(row=6, column=0, sticky="w", pady=(4, 2))

        ttk.Separator(dash, orient="horizontal").grid(row=7, column=0, sticky="ew", pady=4)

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
        entries = (
            ("ON_SHIFT", "По графику"),
            ("OFF_SHIFT", "Вне смены"),
            ("SERVING_SESSION", "Клиенты"),
            ("RECEIVING_SHIPMENT", "Приёмка"),
            ("SHELVING", "Раскладка"),
            ("PREPARING_RETURNS", "Возвраты"),
            ("IDLE", "Ожидание"),
            ("ON_BREAK", "Перерыв"),
            ("SUSPENDED", "Пауза задачи"),
            ("ADMIN", "Админ."),
        )
        for index, (st_key, label_txt) in enumerate(entries):
            row, col = divmod(index, 5)
            entry = ttk.Frame(legend)
            entry.grid(row=row, column=col, sticky="w")
            swatch = tk.Label(
                entry,
                text="  ",
                bg=_GANTT_STATE_COLORS[st_key],
                relief="solid",
                borderwidth=1,
            )
            swatch.pack(side="left", padx=(4, 2))
            ttk.Label(entry, text=label_txt).pack(side="left", padx=(0, 8))

        self.gantt_canvas = tk.Canvas(
            gantt_frame,
            height=150,
            bg="#ffffff",
            highlightthickness=1,
            highlightbackground="#cbd5e1",
        )
        self.gantt_canvas.grid(row=1, column=0, sticky="nsew")
        self._gantt_tick_font = font.Font(root=self, font=("TkDefaultFont", 8))
        self._gantt_staff_font = font.Font(root=self, font=("TkDefaultFont", 8, "bold"))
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
        self._run_config = deepcopy(config if config is not None else self._resolve_config())
        self.pipeline_view.set_config(self._run_config)

        self._run_result = result
        self._events = list(result.trace_events or ())
        horizon = max(0.0, float(result.t_end))
        self._load_gantt_schedule(self._run_config, horizon)
        self._t_min, self._t_max = self._gantt_domain or (0.0, horizon)

        # Events through the opening boundary define the starting snapshot, not playback progress.
        self._start_event_idx = bisect_right(self._events, self._t_min, key=lambda ev: ev.t)
        self._end_event_idx = bisect_right(self._events, self._t_max, key=lambda ev: ev.t)
        self._start_state = ReplayReducer.seek(self._events, self._t_min)
        self._state = self._start_state.clone()
        self._event_idx = self._start_event_idx
        self._current_t = self._t_min

        self.time_scale.configure(from_=self._t_min, to=self._t_max)
        self._refresh_ui()

    def _load_gantt_schedule(self, config: ScenarioConfig, horizon: float) -> None:
        self._gantt_domain = None
        self._gantt_close = 0.0
        self._gantt_shifts.clear()
        open_windows = list(iter_open_windows(config.staff, horizon))
        if not open_windows:
            return

        first_open = open_windows[0][0]
        self._gantt_close = open_windows[-1][1]
        last_work_end = _last_staff_work_end(self._events, horizon)
        self._gantt_domain = (first_open, max(self._gantt_close, last_work_end))

        first_day = int(first_open // SECONDS_PER_DAY)
        day_limit = math.ceil(self._gantt_close / SECONDS_PER_DAY)
        for employee in config.staff.employees:
            emp_id = str(employee.emp_id)
            emp_key = emp_id if emp_id.startswith("E:") else f"E:{emp_id}"
            shifts = self._gantt_shifts.setdefault(emp_key, [])
            for day in range(first_day, day_limit):
                base = day * SECONDS_PER_DAY
                for shift in employee_shifts_on_day(employee, day):
                    start = base + float(shift.start_sec)
                    end = min(horizon, base + float(shift.end_sec))
                    if end > start:
                        shifts.append((start, end))

    def reset(self) -> None:
        """Pause and jump back to the start of playback."""
        self.pause()
        self.seek_to(self._t_min)

    def seek_to(self, target_t: float) -> ReplayState:
        """Seek within playback bounds, restoring the starting snapshot when moving backwards."""
        clamped = min(self._t_max, max(self._t_min, float(target_t)))
        if clamped < self._current_t:
            self._state = self._start_state.clone()
            self._event_idx = self._start_event_idx

        while self._event_idx < self._end_event_idx and self._events[self._event_idx].t <= clamped:
            _apply_event_inplace(self._state, self._events[self._event_idx])
            self._event_idx += 1

        self._current_t = clamped
        self._refresh_ui()
        return self._state.clone()

    def step(self) -> TraceEvent | None:
        """Advance by one trace event if one remains within playback bounds."""
        self.pause()
        if self._event_idx >= self._end_event_idx:
            return None
        ev = self._events[self._event_idx]
        _apply_event_inplace(self._state, ev)
        self._event_idx += 1
        self._current_t = float(ev.t)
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
        if not self._events or self._t_min == self._t_max:
            return
        if self._current_t >= self._t_max:
            self.seek_to(self._t_min)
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
        played = self._event_idx - self._start_event_idx
        total = self._end_event_idx - self._start_event_idx
        self._events_progress_var.set(f"События: {played} / {total}")

        st = self._state
        cfg = self._run_config or self._config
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

        w = c.winfo_width() if c.winfo_width() > 1 else c.winfo_reqwidth()
        h = c.winfo_height() if c.winfo_height() > 1 else c.winfo_reqheight()
        if self._gantt_domain is None:
            message = (
                "Запустите прогон для просмотра смен"
                if self._run_result is None
                else "На горизонте прогона нет смен"
            )
            c.create_text(w / 2, h / 2, text=message, fill="#475569", tags=("gantt-empty",))
            return

        t_start, t_end = self._gantt_domain
        span = t_end - t_start
        show_day = t_end >= SECONDS_PER_DAY

        # Collect ordered employee IDs
        trace_ids = set(self._state.staff_timeline) | set(self._state.staff_states)
        emp_ids = [*self._gantt_shifts, *sorted(trace_ids.difference(self._gantt_shifts))]
        names = [key.removeprefix("E:") for key in emp_ids]

        tick_font = self._gantt_tick_font
        left = max(48, max(self._gantt_staff_font.measure(name) for name in names) + 14)
        right = w - 12
        top = tick_font.metrics("linespace") + 8
        bottom = h - tick_font.metrics("linespace") - 9
        plot_w = right - left
        plot_h = bottom - top
        if plot_h < 12 or plot_w < 80:
            c.create_text(w / 2, h / 2, text="Увеличьте окно для графика", fill="#475569")
            return

        def _tx(t_val: float) -> float:
            return left + (t_val - t_start) / span * plot_w

        # Time axis ticks & gridlines
        def _draw_tick(x: float, label: str, anchor: str, *, boundary: bool = False) -> None:
            c.create_line(x, top, x, bottom + 4, fill="#e2e8f0", width=1)
            tags = ("gantt-tick", "gantt-boundary") if boundary else ("gantt-tick",)
            c.create_text(x, bottom + 5, text=label, font=tick_font, fill="#475569", anchor=anchor, tags=tags)

        start_label = _format_gantt_time(t_start, show_day)
        end_label = _format_gantt_time(t_end, show_day)
        _draw_tick(left, start_label, "nw", boundary=True)
        _draw_tick(right, end_label, "ne", boundary=True)
        left_limit = left + tick_font.measure(start_label) + 10
        right_limit = right - tick_font.measure(end_label) - 10
        sample = "Д99 00:00" if show_day else "00:00"
        target_step = span / max(2, plot_w // (tick_font.measure(sample) + 26))
        step = next((value for value in _GANTT_TICK_STEPS if value >= target_step), None)
        if step is None:
            week = 7 * SECONDS_PER_DAY
            step = math.ceil(target_step / week) * week
        tick_t = (math.floor(t_start / step) + 1) * step
        while tick_t < t_end:
            x = _tx(tick_t)
            label = _format_gantt_time(tick_t, show_day)
            half_width = tick_font.measure(label) / 2
            if x - half_width >= left_limit and x + half_width <= right_limit:
                _draw_tick(x, label, "n")
                left_limit = x + half_width + 10
            tick_t += step

        lane_h = plot_h / len(emp_ids)
        bar_pad = min(4.0, lane_h * 0.18)
        shown_t = min(self._current_t, t_end)

        for idx, (emp_key, name) in enumerate(zip(emp_ids, names)):
            y1 = top + idx * lane_h + bar_pad
            y2 = top + (idx + 1) * lane_h - bar_pad
            # Leave a strip of planned schedule above the observed state colors.
            state_y = y1 + min(5.0, (y2 - y1) * 0.25)
            c.create_text(
                left - 6,
                (y1 + y2) / 2,
                anchor="e",
                text=name,
                font=self._gantt_staff_font,
                fill="#0f172a",
            )
            c.create_rectangle(
                left, y1, right, y2, fill=_GANTT_STATE_COLORS["OFF_SHIFT"], outline="",
                tags=("gantt-lane",),
            )
            for start, end in self._gantt_shifts.get(emp_key, ()):
                c.create_rectangle(
                    _tx(start), y1, _tx(end), y2, fill=_GANTT_STATE_COLORS["ON_SHIFT"], outline="",
                    tags=("gantt-planned",),
                )

            segments: list[tuple[float, float, str]] = list(self._state.staff_timeline.get(emp_key, ()))
            cur_st = self._state.staff_states.get(emp_key)
            if cur_st is not None:
                last_t = float(self._state._staff_last_t.get(emp_key, 0.0))
                if shown_t > last_t:
                    segments.append((last_t, shown_t, cur_st))

            for t0, t1, st_name in segments:
                lo = max(t_start, t0)
                hi = min(shown_t, t1)
                if hi > lo:
                    c.create_rectangle(
                        _tx(lo), state_y, _tx(hi), y2,
                        fill=_GANTT_STATE_COLORS.get(st_name, "#64748b"), outline="",
                        tags=("gantt-observed",),
                    )

        notes = []
        if t_end > self._gantt_close:
            x = _tx(self._gantt_close)
            c.create_line(x, top, x, bottom, dash=(4, 3), fill="#92400e", tags=("gantt-close",))
            notes.append(f"Конец смен: {_format_gantt_time(self._gantt_close, show_day)} (пунктир)")

        # Playback cursor line
        if t_start <= self._current_t <= t_end:
            cx = _tx(self._current_t)
            c.create_line(cx, top - 3, cx, bottom + 2, fill="#dc2626", width=1.8, tags=("gantt-cursor",))
        elif self._current_t < t_start:
            notes.append("До первой смены")
        else:
            notes.append("После графика")
        if notes:
            c.create_text(
                w / 2, 4, text=" · ".join(notes), font=tick_font,
                fill="#475569", anchor="n", tags=("gantt-note",),
            )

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
