"""Compact, day-scoped view of a run's trace with event-by-event playback."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterator
from copy import deepcopy
import math
from operator import attrgetter, itemgetter
from time import monotonic
import tkinter as tk
from tkinter import font, ttk

from pvzsim.core.stats import RunResult
from pvzsim.gui.pipeline_view import BUSY_STATES, ReplayState, _apply_event_inplace
from pvzsim.gui.theme import COLORS, typeface
from pvzsim.model.config import SECONDS_PER_DAY, SECONDS_PER_HOUR, ScenarioConfig
from pvzsim.model.schedule import employee_shifts_on_day
from pvzsim.runtime.trace import AGGREGATE_KINDS, TraceEvent


_SPEEDS = {f"×{speed}": speed for speed in (1, 10, 60, 300, 1000, 10000)}
_TICK_MS = 40
_ON_TIME = attrgetter("t")
_AT = itemgetter(0)
_TICK_STEPS = (
    0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800,
    *(hours * SECONDS_PER_HOUR for hours in (1, 2, 3, 4, 6, 8, 12, 24)),
)

_PLAN = "#93C5FD"
_IDLE = "#CBD5E1"
_TASK_COLORS = {
    "session_1": COLORS["blue"],
    "session_2": COLORS["violet"],
    "return_only": COLORS["orange"],
    "receive": COLORS["teal"],
    "shelve": COLORS["teal"],
    "outbound": COLORS["orange"],
    "admin": COLORS["faint"],
}
_STATE_COLORS = {
    "OFF_SHIFT": COLORS["border"],
    "ON_SHIFT": _IDLE,
    "IDLE": _IDLE,
    "SERVING_SESSION": COLORS["blue"],
    "RECEIVING_SHIPMENT": COLORS["teal"],
    "SHELVING": COLORS["teal"],
    "PREPARING_RETURNS": COLORS["orange"],
    "ADMIN": COLORS["faint"],
    "ON_BREAK": COLORS["amber"],
    "SUSPENDED": COLORS["amber"],
}
_LEGEND = (
    ("Клиенты", COLORS["blue"]), ("Сессия 2", COLORS["violet"]), ("Возвраты", COLORS["orange"]),
    ("Логистика", COLORS["teal"]), ("Простой", _IDLE), ("Вне смены", COLORS["border"]),
    ("Пауза", COLORS["amber"]), ("Другое", COLORS["faint"]), ("План", _PLAN),
)


def _clock(seconds: float, *, detailed: bool = False) -> str:
    # A day's right edge may be midnight, displayed as 24:00 on that day's axis.
    whole, millis = divmod(round(seconds * 1000), 1000)
    hours, remainder = divmod(whole, 3600)
    minutes, secs = divmod(remainder, 60)
    text = f"{hours:02d}:{minutes:02d}"
    if detailed or secs or millis:
        text += f":{secs:02d}"
    return text + (f".{millis:03d}".rstrip("0") if millis else "")


def _fold(state: ReplayState, event: TraceEvent) -> None:
    _apply_event_inplace(state, event)
    # Older traces may encode the initial stock with only `count`.
    if event.t == 0 and event.kind == "stock" and event.data.get("action") == "initial_stock":
        if "stock_count" not in event.data and "count" in event.data:
            state.shelf_count = max(0, int(event.data["count"]))


def _staff_color(state: ReplayState, event: TraceEvent) -> str | None:
    status = state.staff_states.get(event.ent)
    fallback = _STATE_COLORS.get(status or "")
    if event.kind == "staff_unbind":
        # The explicit unbind ends the task even if the trace omits the next FSM transition.
        return None if status in BUSY_STATES else fallback
    if event.kind == "fsm" and status not in BUSY_STATES:
        return fallback
    binding = state.staff_bindings.get(event.ent, {})
    kind = binding.get("kind", event.data.get("kind"))
    return _TASK_COLORS.get(kind, fallback or COLORS["faint"])


class RunTrace:
    """Trace index, bounded replay checkpoints, and cursor-independent plot data."""

    def __init__(self, result: RunResult, config: ScenarioConfig) -> None:
        self.end = max(0.0, float(result.t_end))
        self.start = max(0.0, min(self.end, float(result.t_start)))
        self.first_day = int(self.start // SECONDS_PER_DAY)
        self.last_day = max(self.first_day, math.ceil(self.end / SECONDS_PER_DAY) - 1)
        # Sort stably: emission order is significant within a timestamp.
        self.events = sorted((ev for ev in result.trace_events or () if 0 <= ev.t <= self.end), key=_ON_TIME)
        self.before_start = bisect_left(self.events, self.start, key=_ON_TIME)
        self.has_events = self.before_start < len(self.events)
        self.stride = max(256, math.ceil(len(self.events) / 32))
        state = ReplayState()
        self.checkpoints = [ReplayState()]
        self.queue: list[tuple[float, int]] = [(0.0, 0)]
        self.has_queue = False
        self.clock: list[tuple[float, str]] = []
        self.flights: list[tuple[float, str]] = []
        self.plans = {
            emp.emp_id if emp.emp_id.startswith("E:") else f"E:{emp.emp_id}": emp
            for emp in deepcopy(config.staff.employees)
        }
        self.staff: dict[str, list[tuple[float, float, str]]] = {key: [] for key in self.plans}
        activity: dict[str, tuple[float, str | None]] = {}

        for index, event in enumerate(self.events, 1):
            _fold(state, event)
            if index % self.stride == 0:
                self.checkpoints.append(state.clone())
            t, kind, entity = event.t, event.kind, event.ent

            # Only a detailed trace can distinguish an empty queue from omitted queue events.
            if kind not in AGGREGATE_KINDS:
                self.has_queue = True
            if kind in ("queue_enq", "queue_deq"):
                last_t, last_q = self.queue[-1]
                # The plot shows the final level at each time; event steps keep intermediate levels.
                if t == last_t:
                    self.queue[-1] = (t, state.queue_len)
                elif state.queue_len != last_q:
                    self.queue.append((t, state.queue_len))
            elif kind == "signal" and entity == "CLOCK":
                signal = event.data.get("signal")
                if signal in ("OPEN", "CLOSE"):
                    self.clock.append((t, signal))
            elif kind == "fsm" and entity.startswith("S:") and event.data.get("to") == "ARRIVED":
                label = entity.removeprefix("S:")
                identifier, separator, day = label.rpartition(":D")
                self.flights.append((t, identifier if separator and day.isdecimal() else label))
            elif entity.startswith("E:") and kind in ("fsm", "staff_bind", "staff_unbind"):
                spans = self.staff.setdefault(entity, [])
                initial = _STATE_COLORS.get(event.data.get("from")) if kind == "fsm" else None
                since, prev = activity.get(entity, (0.0, initial))
                color = _staff_color(state, event)
                if entity not in activity or color != prev:
                    if prev is not None and since < t:
                        spans.append((since, t, prev))
                    activity[entity] = (t, color)

        for entity, (since, color) in activity.items():
            if color is not None and since < self.end:
                self.staff[entity].append((since, self.end, color))
        self.show_flights = config.general.mode == "endogenous_B" or bool(self.flights)

    def bounds(self, day: int) -> tuple[float, float]:
        midnight = day * SECONDS_PER_DAY
        return max(self.start, midnight), min(self.end, midnight + SECONDS_PER_DAY)


class TimelinePanel(ttk.Frame):
    """Playback controls and trace lanes for an independently rendered pipeline graph.

    The callback receives an independent ReplayState and the display time. The
    state's own ``t`` remains the timestamp of the last applied event.
    """

    def __init__(self, master: tk.Misc, *, on_frame: Callable[[ReplayState, float], None]) -> None:
        super().__init__(master, style="Surface.TFrame", padding=(8, 5))
        self._on_frame = on_frame
        self._trace: RunTrace | None = None
        self._state = ReplayState()
        self._prefix = 0
        self._current_t = 0.0
        self._day = 0
        self._is_playing = False
        self._after_id: str | None = None
        self._last_tick = 0.0
        self._drag_day: int | None = None
        self._paint_key: tuple[int, int, int] | None = None

        self._day_var = tk.StringVar(self, value="День —")
        self._speed_var = tk.StringVar(self, value="×300")
        self._clock_var = tk.StringVar(self, value="—")
        self._font = font.Font(root=self, font=typeface(self, 8))
        self._mono = font.Font(root=self, font=typeface(self, 8, mono=True))
        self._line_h = max(self._font.metrics("linespace"), self._mono.metrics("linespace")) + 2
        self._lane_h = max(19, self._line_h + 4)
        self._left = max(self._font.measure("Очередь Lq") + 16, 86)
        self._right = self._left + 1
        self._build_widgets()
        self._refresh_controls()
        self._redraw()

    @property
    def state(self) -> ReplayState:
        """Return an independent copy of the current event prefix's state."""
        return self._state.clone()

    @property
    def current_t(self) -> float:
        return self._current_t

    @property
    def is_playing(self) -> bool:
        return self._is_playing

    @property
    def cursor_label(self) -> str:
        return f"{self._day_var.get()} · {self._clock_var.get()}"

    def load_run_result(self, result: RunResult, config: ScenarioConfig) -> None:
        """Load a run without executing the model or deriving events from its config."""
        self.load_trace(RunTrace(result, config))

    def load_trace(self, trace: RunTrace) -> None:
        """Attach an index already built outside the Tk event loop."""
        self.pause()
        self._trace = trace
        self._state = trace.checkpoints[0].clone()
        self._prefix = 0
        self._drag_day = None
        self._paint_key = None
        self.day_combo.configure(values=[f"День {day + 1}" for day in range(trace.first_day, trace.last_day + 1)],
                                 width=max(7, len(f"День {trace.last_day + 1}")))
        self.axis_canvas.configure(height=self._line_h * (3 if trace.show_flights else 2) + 3)
        self.staff_canvas.yview_moveto(0)
        self.reset()

    def seek_to(self, t: float) -> ReplayState:
        """Clamp the time and apply all events through it, including ties."""
        return self._seek(t)

    def _seek(self, t: float, *, day: int | None = None) -> ReplayState:
        trace = self._trace
        if trace is None:
            return self.state
        clamped = min(trace.end, max(trace.start, float(t)))
        return self._position(bisect_right(trace.events, clamped, key=_ON_TIME), clamped, day=day)

    def step(self) -> TraceEvent | None:
        """Apply the next event, even when it shares the cursor's timestamp."""
        self.pause()
        trace = self._trace
        if trace is None or self._prefix == len(trace.events):
            return None
        event = trace.events[self._prefix]
        self._position(self._prefix + 1, event.t)
        return event

    def step_back(self) -> TraceEvent | None:
        """Undo one event and display the timestamp of the remaining prefix."""
        self.pause()
        trace = self._trace
        if trace is None or self._prefix <= trace.before_start:
            return None
        prefix = self._prefix - 1
        event = trace.events[prefix]
        previous_t = trace.events[prefix - 1].t if prefix else trace.start
        self._position(prefix, max(trace.start, previous_t))
        return event

    def reset(self) -> None:
        """Pause and seek to the start; events exactly at the start can still be undone."""
        self.pause()
        if self._trace is not None:
            self._seek(self._trace.start)

    def play(self) -> None:
        trace = self._trace
        if self._is_playing or trace is None or not trace.has_events or trace.end <= trace.start:
            return
        if self._current_t == trace.end and self._prefix == len(trace.events):
            self.reset()
        self._is_playing = True
        self._last_tick = monotonic()
        self.play_button.configure(text="Пауза")
        self._schedule_tick()

    def pause(self) -> None:
        if self._is_playing:
            self._cancel_playback()
            self.play_button.configure(text="Пуск")

    def _cancel_playback(self) -> None:
        self._is_playing = False
        if self._after_id is not None:
            self.after_cancel(self._after_id)
            self._after_id = None

    def _schedule_tick(self) -> None:
        if self._is_playing and self._after_id is None:
            self._after_id = self.after(_TICK_MS, self._tick)

    def _tick(self) -> None:
        self._after_id = None
        if not self._is_playing or self._trace is None:
            return
        now = monotonic()
        speed = _SPEEDS.get(self._speed_var.get(), 300)
        next_t = min(self._trace.end, self._current_t + (now - self._last_tick) * speed)
        self._last_tick = now
        if next_t == self._trace.end:
            self.pause()
        self._seek(next_t)
        self._schedule_tick()

    def _position(self, prefix: int, t: float, *, day: int | None = None) -> ReplayState:
        trace = self._trace
        assert trace is not None
        checkpoint = prefix // trace.stride
        index = checkpoint * trace.stride
        if prefix < self._prefix or index > self._prefix:
            self._state = trace.checkpoints[checkpoint].clone()
            self._prefix = index
        for i in range(self._prefix, prefix):
            _fold(self._state, trace.events[i])
        self._prefix = prefix
        self._current_t = t
        self._day = min(trace.last_day, int(t // SECONDS_PER_DAY)) if day is None else day
        self._refresh_controls()
        self._redraw()
        snapshot = self.state
        self._on_frame(snapshot, t)
        return snapshot

    def _build_widgets(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)
        bar = ttk.Frame(self, style="Surface.TFrame")
        bar.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 4))

        self.reset_button = ttk.Button(bar, text="В начало", width=-1, command=self.reset, style="Compact.TButton")
        self.back_button = ttk.Button(bar, text="Назад", width=-1, command=self.step_back, style="Compact.TButton")
        self.play_button = ttk.Button(bar, text="Пуск", width=6, style="Compact.TButton",
                                      command=lambda: self.pause() if self._is_playing else self.play())
        self.step_button = ttk.Button(bar, text="Вперёд", width=-1, command=self.step, style="Compact.TButton")
        for button in (self.reset_button, self.back_button, self.play_button, self.step_button):
            button.pack(side="left", padx=(0, 4))
        self.day_combo = ttk.Combobox(bar, textvariable=self._day_var, width=7, state="readonly", font=self._font)
        self.day_combo.pack(side="left", padx=(4, 8))
        self.day_combo.bind("<<ComboboxSelected>>", self._select_day)
        self.speed_combo = ttk.Combobox(bar, textvariable=self._speed_var, values=tuple(_SPEEDS), width=6,
                                       state="readonly", font=self._mono)
        self.speed_combo.pack(side="left")
        self._time_label = ttk.Label(bar, textvariable=self._clock_var, width=12, anchor="e", font="TkFixedFont",
                                     style="Mono.TLabel")
        self._time_label.pack(side="right")

        canvas_options = dict(width=550, background=COLORS["surface"], highlightthickness=0, cursor="crosshair")
        self.axis_canvas = tk.Canvas(self, height=3 * self._line_h + 3, **canvas_options)
        self.staff_canvas = tk.Canvas(self, height=2 * self._lane_h, yscrollincrement=self._lane_h, **canvas_options)
        self.queue_canvas = tk.Canvas(self, height=2 * self._line_h + 3, **canvas_options)
        self._canvases = (self.axis_canvas, self.staff_canvas, self.queue_canvas)
        self._cursors = []
        for row, canvas in enumerate(self._canvases, 1):
            canvas.grid(row=row, column=0, sticky="nsew")
            canvas.bind("<Button-1>", self._start_scrub)
            canvas.bind("<B1-Motion>", self._scrub)
            canvas.bind("<ButtonRelease-1>", self._end_scrub)
            self._cursors.append(canvas.create_line(0, 0, 0, 0, width=1.5, fill=COLORS["red"],
                                                    state="hidden", tags=("timeline-cursor",)))
        self.axis_canvas.bind("<Configure>", self._redraw)
        self.staff_canvas.bind("<Configure>", self._redraw)
        self._scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.staff_canvas.yview)
        self._scrollbar.grid(row=2, column=1, sticky="ns", padx=(3, 0))
        self.columnconfigure(1, minsize=self._scrollbar.winfo_reqwidth() + 3)
        self.staff_canvas.configure(yscrollcommand=self._scrollbar.set)
        self.staff_canvas.bind("<MouseWheel>", self._scroll_staff)
        self.staff_canvas.bind("<Button-4>", self._scroll_staff)
        self.staff_canvas.bind("<Button-5>", self._scroll_staff)

        legend = ttk.Frame(self, style="Surface.TFrame")
        legend.grid(row=4, column=0, columnspan=2, sticky="w", pady=(4, 0))
        for label, color in _LEGEND:
            chip = tk.Canvas(legend, width=8, height=8, background=COLORS["surface"], highlightthickness=0)
            chip.pack(side="left", padx=(0, 2))
            chip.create_rectangle(0, 1, 8, 7, fill=color, outline="")
            ttk.Label(legend, text=label, font=self._font, foreground=COLORS["muted"]).pack(side="left", padx=(0, 4))
        self.bind("<Destroy>", self._on_destroy)

    def _refresh_controls(self) -> None:
        trace = self._trace
        usable = trace is not None and trace.has_events
        for button, enabled in (
            (self.reset_button, usable), (self.back_button, usable and self._prefix > trace.before_start),
            (self.step_button, usable and self._prefix < len(trace.events)),
            (self.play_button, usable and trace.start < trace.end),
        ):
            button.state(("!disabled" if enabled else "disabled",))
        self.day_combo.state(("!disabled" if usable else "disabled",))
        self.speed_combo.state(("!disabled" if usable else "disabled",))
        if trace is None:
            return
        day = f"День {self._day + 1}"
        if self._day_var.get() != day:
            self._day_var.set(day)
        self._clock_var.set(_clock(self._current_t - self._day * SECONDS_PER_DAY, detailed=True) if usable else "—")

    def _select_day(self, _event: tk.Event) -> None:
        trace = self._trace
        if trace is None or self.day_combo.current() < 0:
            return
        self.pause()
        day = trace.first_day + self.day_combo.current()
        self._seek(trace.bounds(day)[0], day=day)

    def _start_scrub(self, event: tk.Event) -> None:
        if self._trace is None or not self._trace.has_events or not self._left <= event.x <= self._right:
            return
        self.pause()
        self._drag_day = self._day
        self._scrub(event)

    def _scrub(self, event: tk.Event) -> None:
        if self._drag_day is None or self._trace is None:
            return
        lo, hi = self._trace.bounds(self._drag_day)
        ratio = min(1.0, max(0.0, (event.x - self._left) / (self._right - self._left)))
        self._seek(lo + ratio * (hi - lo), day=self._drag_day)

    def _end_scrub(self, _event: tk.Event) -> None:
        self._drag_day = None

    def _scroll_staff(self, event: tk.Event) -> str:
        steps = abs(event.delta) // 120 or 1
        self.staff_canvas.yview_scroll(-steps if event.num == 4 or event.delta > 0 else steps, "units")
        return "break"

    def _on_destroy(self, event: tk.Event) -> None:
        if event.widget is self:
            self._cancel_playback()

    def _x(self, t: float, lo: float, hi: float) -> float:
        return self._left + (t - lo) / (hi - lo) * (self._right - self._left) if hi > lo else self._left

    def _redraw(self, _event: tk.Event | None = None) -> None:
        width = self.axis_canvas.winfo_width()
        if width <= 1:
            width = self.axis_canvas.winfo_reqwidth()
        visible_h = self.staff_canvas.winfo_height()
        if visible_h <= 1:
            visible_h = self.staff_canvas.winfo_reqheight()
        key = (width, visible_h, self._day)
        if key != self._paint_key:
            self._paint_key = key
            self._paint(width, visible_h)
        self._move_cursor()

    def _paint(self, width: int, visible_h: int) -> None:
        axis, staff, queue = self._canvases
        for canvas in self._canvases:
            canvas.delete("timeline-static")
        trace = self._trace
        self._right = max(self._left + 1, width - 9)
        usable = trace is not None and trace.has_events
        self._staff_height = max(visible_h, len(trace.staff) * self._lane_h if usable else 0)
        staff.configure(scrollregion=(0, 0, width, self._staff_height))
        if self._staff_height > visible_h:
            self._scrollbar.grid()
        else:
            self._scrollbar.grid_remove()
        if not usable:
            message = "Запустите прогон для просмотра трассы" if trace is None else "Нет событий в трассе"
            self._text(staff, width / 2, visible_h / 2, message, anchor="center", tag="timeline-empty")
            return
        if self._right - self._left < 60:
            self._text(staff, width / 2, visible_h / 2, "Увеличьте ширину окна", anchor="center", tag="timeline-empty")
            return

        assert trace is not None
        lo, hi = trace.bounds(self._day)
        midnight = self._day * SECONDS_PER_DAY
        ruler_y = (2 if trace.show_flights else 1) * self._line_h
        axis_bottom = axis.winfo_reqheight()
        for x, label, anchor in self._ticks(lo, hi, midnight):
            for canvas, y1, y2 in ((axis, axis_bottom - 3, axis_bottom), (staff, 0, self._staff_height),
                                   (queue, 0, queue.winfo_reqheight())):
                canvas.create_line(x, y1, x, y2, fill=COLORS["border"], tags=("timeline-static",))
            self._text(axis, x, ruler_y + 1, label, anchor=anchor, mono=True, tag="timeline-tick")
        self._text(axis, 2, ruler_y + 1, "Время", tag="timeline-axis-label")
        self._paint_markers(trace.clock, lo, hi, midnight, 0)
        if trace.show_flights:
            self._paint_markers(trace.flights, lo, hi, midnight, self._line_h, flights=True)
        self._paint_staff(trace, lo, hi, midnight)
        self._paint_queue(trace, lo, hi)
        for canvas, cursor in zip(self._canvases, self._cursors, strict=True):
            canvas.tag_raise(cursor)

    def _text(self, canvas: tk.Canvas, x: float, y: float, text: str, *, anchor: str = "nw",
              mono: bool = False, color: str = COLORS["muted"], tag: str) -> None:
        canvas.create_text(x, y, text=text, anchor=anchor, fill=color, font=self._mono if mono else self._font,
                           tags=("timeline-static", tag))

    def _ticks(self, lo: float, hi: float, midnight: float) -> Iterator[tuple[float, str, str]]:
        left_label = _clock(lo - midnight)
        yield self._left, left_label, "nw"
        if hi <= lo:
            return
        right_label = _clock(hi - midnight)
        yield self._right, right_label, "ne"
        gap = 8
        left_limit = self._left + self._mono.measure(left_label) + gap
        right_limit = self._right - self._mono.measure(right_label) - gap
        target_count = max(1, (self._right - self._left) // (self._mono.measure("00:00") + 16))
        step = next(size for size in _TICK_STEPS if size >= (hi - lo) / target_count)
        index = math.floor((lo - midnight) / step) + 1
        while (t := midnight + index * step) < hi:
            x, label = self._x(t, lo, hi), _clock(index * step, detailed=step < 60)
            half = self._mono.measure(label) / 2
            if x - half >= left_limit and x + half <= right_limit:
                yield x, label, "n"
                left_limit = x + half + gap
            index += 1

    def _paint_markers(self, marks: list[tuple[float, str]], lo: float, hi: float, midnight: float,
                       y: int, *, flights: bool = False) -> None:
        self._text(self.axis_canvas, 2, y + 1, "Рейсы" if flights else "ПВЗ", tag="timeline-axis-label")
        start, end = bisect_left(marks, lo, key=_AT), bisect_right(marks, hi, key=_AT)
        if start == end:
            self._text(self.axis_canvas, self._left, y + 1, "—", tag="timeline-no-markers")
        occupied = self._left
        for i in range(start, end):
            t, name = marks[i]
            x = self._x(t, lo, hi)
            if flights:
                tag, color = "timeline-flight", COLORS["teal"]
            else:
                tag = f"timeline-{name.lower()}"
                color = COLORS["green" if name == "OPEN" else "red"]
            self.axis_canvas.create_line(x, y + 2, x, y + self._line_h, fill=color, width=2,
                                         tags=("timeline-static", tag))
            next_x = self._x(marks[i + 1][0], lo, hi) - 4 if i + 1 < end else self._right
            label_time = math.floor((t - midnight) / 60) * 60 if flights else t - midnight
            for text in (f"{name} {_clock(label_time)}", name):
                size = self._font.measure(text)
                label_x = max(x + 4, occupied)
                if label_x + size > next_x:
                    label_x = x - 4 - size
                if label_x >= occupied:
                    self._text(self.axis_canvas, label_x, y + 1, text, color=color, tag=f"{tag}-label")
                    occupied = label_x + size + 5
                    break
            occupied = max(occupied, x + 4)

    def _paint_staff(self, trace: RunTrace, lo: float, hi: float, midnight: float) -> None:
        canvas = self.staff_canvas
        if not trace.staff:
            self._text(canvas, self._left, self._line_h, "Нет дорожек сотрудников", tag="timeline-no-staff")
        for row, (entity, spans) in enumerate(trace.staff.items()):
            y = row * self._lane_h
            name = f"Сотр. {entity.removeprefix('E:')}"
            if self._font.measure(name) > self._left - 8:
                name = name[:32]
                while self._font.measure(name + "…") > self._left - 8:
                    name = name[:-1]
                name += "…"
            self._text(canvas, 2, y + self._lane_h / 2, name, anchor="w", tag="timeline-staff-label")
            canvas.create_line(0, y + self._lane_h, self._right, y + self._lane_h,
                               fill=COLORS["border"], tags=("timeline-static", "timeline-lane"))
            employee = trace.plans.get(entity)
            if employee is not None:
                for shift in employee_shifts_on_day(employee, self._day):
                    start = max(lo, midnight + float(shift.start_sec))
                    end = min(hi, midnight + float(shift.end_sec))
                    if start < end:
                        canvas.create_rectangle(self._x(start, lo, hi), y + 2, self._x(end, lo, hi), y + 5,
                                                fill=_PLAN, outline="", tags=("timeline-static", "timeline-plan"))
            start = bisect_right(spans, lo, key=itemgetter(1))
            for i in range(start, len(spans)):
                a, b, color = spans[i]
                if a >= hi:
                    break
                canvas.create_rectangle(self._x(max(lo, a), lo, hi), y + 6,
                                        self._x(min(hi, b), lo, hi), y + self._lane_h - 3,
                                        fill=color, outline="", tags=("timeline-static", "timeline-work"))

    def _paint_queue(self, trace: RunTrace, lo: float, hi: float) -> None:
        canvas = self.queue_canvas
        self._text(canvas, 2, 1, "Очередь Lq", tag="timeline-queue-label")
        if not trace.has_queue:
            self._text(canvas, self._left, 1, "Нет данных об очереди", tag="timeline-no-queue")
            return
        start = bisect_right(trace.queue, lo, key=_AT) - 1
        end = bisect_right(trace.queue, hi, key=_AT)
        points = trace.queue[start:end]
        peak = max(q for _, q in points)
        bottom = canvas.winfo_reqheight() - 4
        self._text(canvas, 2, self._line_h, f"0–{peak}" if peak else "0", mono=True, tag="timeline-queue-scale")

        def level(q: int) -> float:
            return bottom - q / max(1, peak) * (bottom - 4)

        y = level(points[0][1])
        coords = [self._left, y]
        for t, q in points[1:]:
            x = self._x(t, lo, hi)
            next_y = level(q)
            if y != next_y:
                coords.extend((x, y, x, next_y))
                y = next_y
        coords.extend((self._x(hi, lo, hi), y))
        canvas.create_line(*coords, fill=COLORS["blue"], width=1, tags=("timeline-static", "timeline-queue"))

    def _move_cursor(self) -> None:
        trace = self._trace
        if trace is None or not trace.has_events or self._right - self._left < 60:
            for canvas, cursor in zip(self._canvases, self._cursors, strict=True):
                canvas.itemconfigure(cursor, state="hidden")
            return
        x = self._x(self._current_t, *trace.bounds(self._day))
        heights = self.axis_canvas.winfo_reqheight(), self._staff_height, self.queue_canvas.winfo_reqheight()
        for canvas, cursor, height in zip(self._canvases, self._cursors, heights, strict=True):
            canvas.coords(cursor, x, 0, x, height)
            canvas.itemconfigure(cursor, state="normal")
