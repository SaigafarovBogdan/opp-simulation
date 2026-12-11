"""Task queue, employee SimPy agent process, and staff pool dispatcher (FIFO base)."""

from __future__ import annotations

import math
from bisect import bisect_right
from collections import defaultdict
from collections.abc import Callable, Generator
from dataclasses import dataclass, field
from typing import Any

import simpy

from pvzsim.core.fsm import EMPLOYEE_INITIAL_STATE, EMPLOYEE_TRANSITIONS, FSM
from pvzsim.model.config import SECONDS_PER_DAY, EmployeeConfig, StaffConfig
from pvzsim.model.entities import Task
from pvzsim.model.schedule import employee_shifts_on_day
from pvzsim.runtime.trace import TraceLogger

EMPLOYEE_BUSY_STATES: tuple[str, ...] = (
    "SERVING_SESSION",
    "RECEIVING_SHIPMENT",
    "SHELVING",
    "PREPARING_RETURNS",
    "ADMIN",
)

ALL_EMPLOYEE_STATES: tuple[str, ...] = (
    "OFF_SHIFT",
    "ON_SHIFT",
    "IDLE",
    *EMPLOYEE_BUSY_STATES,
    "ON_BREAK",
    "SUSPENDED",
)

# Maps Task.kind -> (start_fsm_event, resume_fsm_event, default_station)
_TASK_KIND_FSM_MAP: dict[str, tuple[str, str, str]] = {
    "session_1": ("start_serving", "resume_serving", "counter"),
    "session_2": ("start_serving", "resume_serving", "counter"),
    "return_only": ("start_serving", "resume_serving", "counter"),
    "receive": ("start_receiving", "resume_receiving", "dock"),
    "shelve": ("start_shelving", "resume_shelving", "shelves"),
    "outbound": ("start_returns", "resume_returns", "dock"),
    "admin": ("start_admin", "resume_admin", "counter"),
}


def _task_ent_id(task: Task) -> str:
    """Resolve trace entity identifier for a Task."""
    if task.entity is not None and hasattr(task.entity, "entity_id"):
        return str(task.entity.entity_id)
    return task.task_id


def _employee_ent_id(emp_id: str) -> str:
    """Normalize employee trace identifier with E: prefix."""
    text = str(emp_id)
    return text if text.startswith("E:") else f"E:{text}"


class TaskQueue:
    """Single shared task queue for `StaffPool` (FIFO ordering on Stage 3)."""

    def __init__(
        self,
        env: simpy.Environment,
        trace_logger: TraceLogger | None = None,
        on_queue_change: Callable[[float, int], None] | None = None,
        on_task_wait: Callable[[Task, float], None] | None = None,
        on_task_enq: Callable[[Task, float], None] | None = None,
        dispatch_policy: str = "non_preemptive_steps",
        aging_alpha: float = 0.0,
    ) -> None:
        self.env: simpy.Environment = env
        self.trace_logger: TraceLogger | None = trace_logger
        self.on_queue_change: Callable[[float, int], None] | None = on_queue_change
        self.on_task_wait: Callable[[Task, float], None] | None = on_task_wait
        self.on_task_enq: Callable[[Task, float], None] | None = on_task_enq
        if dispatch_policy not in {"non_preemptive_steps", "aging", "preemptive_resume"}:
            raise ValueError(f"Invalid dispatch_policy {dispatch_policy!r}")
        if not math.isfinite(float(aging_alpha)) or float(aging_alpha) < 0.0:
            raise ValueError(f"aging_alpha must be finite and >= 0, got {aging_alpha!r}")
        self.dispatch_policy = dispatch_policy
        self.aging_alpha = float(aging_alpha)

        self._items: list[Task] = []
        self._seq_counter: int = 0
        self._seq_by_id: dict[int, int] = {}
        self._sojourn_start: dict[int, float] = {}
        self._signal: simpy.Event = env.event()

    def _next_seq(self) -> int:
        seq = self._seq_counter
        self._seq_counter += 1
        return seq

    def _notify_signal(self) -> None:
        if not self._signal.triggered:
            self._signal.succeed()
        self._signal = self.env.event()

    def _notify_queue_change(self, now: float) -> None:
        if self.on_queue_change is not None:
            self.on_queue_change(float(now), self.length)

    @property
    def length(self) -> int:
        """Number of active (non-cancelled) tasks currently waiting in the queue."""
        return sum(1 for item in self._items if not item.cancelled)

    def wait_signal(self) -> simpy.Event:
        """Return a SimPy event that triggers when a task is enqueued or requeued."""
        return self._signal

    def active_tasks(self) -> list[Task]:
        """Return a shallow list of active (non-cancelled) queued tasks."""
        return [item for item in self._items if not item.cancelled]

    def active_wait_sum(self, now: float) -> float:
        """Return total elapsed queue wait time up to `now` for tasks still queued."""
        now_f = float(now)
        total = 0.0
        for item in self._items:
            if not item.cancelled:
                start_t = self._sojourn_start.get(id(item), item.t_enq)
                total += max(0.0, now_f - start_t)
        return total

    def enqueue(self, task: Task, now: float) -> None:
        """Enqueue a new task at time `now` (FIFO order by `(t_enq, seq)`)."""
        if task.cancelled:
            return
        now_f = float(now)
        task.t_enq = now_f
        key = id(task)
        self._sojourn_start[key] = now_f
        self._seq_by_id[key] = self._next_seq()
        self._items.append(task)
        q_len = self.length

        if self.trace_logger is not None:
            self.trace_logger.log(
                t=now_f,
                kind="queue_enq",
                ent=_task_ent_id(task),
                station="queue",
                data={
                    "task_id": task.task_id,
                    "kind": task.kind,
                    "prio": int(task.base_prio),
                    "priority_class": task.priority_class,
                    "queue_len": q_len,
                    "pos": max(0, q_len - 1),
                },
            )

        self._notify_queue_change(now_f)
        if self.on_task_enq is not None:
            self.on_task_enq(task, now_f)
        self._notify_signal()

    def requeue(self, task: Task, now: float) -> None:
        """Return an unfinished task to the queue preserving `t_enq` and step index `i`."""
        if task.cancelled:
            return
        now_f = float(now)
        key = id(task)
        self._sojourn_start[key] = now_f
        if key not in self._seq_by_id:
            self._seq_by_id[key] = self._next_seq()
        added = all(item is not task for item in self._items)
        if added:
            self._items.append(task)
        q_len = self.length

        if self.trace_logger is not None:
            self.trace_logger.log(
                t=now_f,
                kind="queue_enq",
                ent=_task_ent_id(task),
                station="queue",
                data={
                    "task_id": task.task_id,
                    "kind": task.kind,
                    "prio": int(task.base_prio),
                    "priority_class": task.priority_class,
                    "queue_len": q_len,
                    "pos": max(0, q_len - 1),
                    "requeued": True,
                },
            )

        self._notify_queue_change(now_f)
        if added and self.on_task_enq is not None:
            self.on_task_enq(task, now_f)
        self._notify_signal()

    def cancel(self, task: Task, now: float, reason: str = "cancelled") -> bool:
        """Mark `task.cancelled = True` and remove it from active queue if present.

        Returns True iff the task was found in the active queue and cancelled.
        """
        if task.cancelled:
            return False
        now_f = float(now)
        for idx, item in enumerate(self._items):
            if item is task:
                del self._items[idx]
                task.cancelled = True
                key = id(task)
                start_t = self._sojourn_start.pop(key, task.t_enq)
                self._seq_by_id.pop(key, None)
                wait_sec = max(0.0, now_f - start_t)

                if self.trace_logger is not None:
                    self.trace_logger.log(
                        t=now_f,
                        kind="queue_deq",
                        ent=_task_ent_id(task),
                        station="queue",
                        data={
                            "task_id": task.task_id,
                            "kind": task.kind,
                            "reason": reason,
                            "queue_len": self.length,
                        },
                    )

                self._notify_queue_change(now_f)
                if self.on_task_wait is not None:
                    self.on_task_wait(task, wait_sec)
                return True
        return False

    def _purge_externally_cancelled(self, now: float) -> None:
        if not any(item.cancelled for item in self._items):
            return
        now_f = float(now)
        kept: list[Task] = []
        removed: list[Task] = []
        for item in self._items:
            if item.cancelled:
                removed.append(item)
            else:
                kept.append(item)
        self._items = kept
        for item in removed:
            key = id(item)
            start_t = self._sojourn_start.pop(key, item.t_enq)
            self._seq_by_id.pop(key, None)
            wait_sec = max(0.0, now_f - start_t)
            if self.trace_logger is not None:
                self.trace_logger.log(
                    t=now_f,
                    kind="queue_deq",
                    ent=_task_ent_id(item),
                    station="queue",
                    data={
                        "task_id": item.task_id,
                        "kind": item.kind,
                        "reason": "cancelled",
                        "queue_len": len(self._items),
                    },
                )
            if self.on_task_wait is not None:
                self.on_task_wait(item, wait_sec)
        if removed:
            self._notify_queue_change(now_f)

    def _base_priority(self, task: Task) -> int:
        return int(task.base_prio if task.priority_class is None else task.base_prio)

    def effective_priority(self, task: Task, now: float | None = None) -> float:
        now_f = float(self.env.now if now is None else now)
        base = float(self._base_priority(task))
        if self.dispatch_policy == "aging":
            return base - self.aging_alpha * max(0.0, now_f - float(task.t_enq))
        return base

    def dispatch_key(self, task: Task, now: float | None = None) -> tuple[float, float, int]:
        return (
            self.effective_priority(task, now),
            float(task.t_enq),
            self._seq_by_id.get(id(task), 0),
        )

    def _trace_prio(self, task: Task, now: float) -> dict[str, Any]:
        data: dict[str, Any] = {
            "task_id": task.task_id,
            "kind": task.kind,
            "prio": int(task.base_prio),
        }
        if task.priority_class is not None:
            data["priority_class"] = int(task.priority_class)
        data["effective_prio"] = self.effective_priority(task, now)
        return data

    def _remove_and_wait(self, best_idx: int, now_f: float, reason: str) -> Task:
        task = self._items.pop(best_idx)
        key = id(task)
        start_t = self._sojourn_start.pop(key, task.t_enq)
        self._seq_by_id.pop(key, None)
        wait_sec = max(0.0, now_f - start_t)
        if self.trace_logger is not None:
            data = self._trace_prio(task, now_f)
            data.update({"reason": reason, "queue_len": self.length})
            self.trace_logger.log(t=now_f, kind="queue_deq", ent=_task_ent_id(task), station="queue", data=data)
        self._notify_queue_change(now_f)
        if self.on_task_wait is not None:
            self.on_task_wait(task, wait_sec)
        return task

    def pop_next(self, now: float) -> Task | None:
        """Pop the active task using the configured stable dispatch key."""
        now_f = float(now)
        self._purge_externally_cancelled(now_f)
        if not self._items:
            return None
        best_idx = min(
            range(len(self._items)),
            key=lambda idx: self.dispatch_key(self._items[idx], now_f),
        )
        return self._remove_and_wait(best_idx, now_f, "dispatched")

    def has_higher_prio(self, task: Task, now: float | None = None) -> bool:
        """Return whether an active queued task strictly precedes ``task``."""
        now_f = float(self.env.now if now is None else now)
        candidate_key = self.dispatch_key(task, now_f)
        return any(
            item is not task
            and not item.cancelled
            and self.dispatch_key(item, now_f) < candidate_key
            for item in self._items
        )

    def active_tasks(self) -> list[Task]:
        """Return active queued tasks (including their stable dispatch order)."""
        return [item for item in self._items if not item.cancelled]


@dataclass
class _BreakWindow:
    start: float
    end: float
    remaining: float = field(init=False)

    def __post_init__(self) -> None:
        self.remaining = self.end - self.start


@dataclass
class _ShiftWindow:
    start: float
    end: float
    breaks: list[_BreakWindow] = field(default_factory=list)


class _OpeningDispatch(simpy.Event):
    """Dispatch after all same-time openings, visits, and logistics events are processed."""

    def __init__(self, env: simpy.Environment) -> None:
        super().__init__(env)
        self._ok = True
        self._value = None
        env.schedule(self, priority=simpy.events.NORMAL + 1)


class StaffAgent:
    """SimPy process modeling a single employee following shifts and executing `Task`s."""

    def __init__(
        self,
        env: simpy.Environment,
        emp_cfg: EmployeeConfig,
        pool: StaffPool,
        trace_logger: TraceLogger | None = None,
        horizon_sec: float = 0.0,
    ) -> None:
        self.env: simpy.Environment = env
        self.emp_cfg: EmployeeConfig = emp_cfg
        self.pool: StaffPool = pool
        self.trace_logger: TraceLogger | None = trace_logger
        self.horizon_sec: float = float(horizon_sec)

        self.entity_id: str = _employee_ent_id(emp_cfg.emp_id)
        self.fsm: FSM = FSM(
            entity_id=self.entity_id,
            initial_state=EMPLOYEE_INITIAL_STATE,
            transitions=EMPLOYEE_TRANSITIONS,
            trace_logger=trace_logger,
            default_station="counter",
        )
        self.time_by_state: dict[str, float] = {state: 0.0 for state in ALL_EMPLOYEE_STATES}
        self._last_state_change: float = float(env.now)

        self.current_task: Task | None = None
        self._active_step_process: simpy.Process | None = None
        self._preempt_requested: bool = False
        self._on_shift: bool = False
        self._break_until = -math.inf
        self._schedule_windows = self._build_shift_windows()
        self._shift_starts = [window.start for window in self._schedule_windows]
        if self.pool._on_staff_state is not None:
            self.pool._on_staff_state(float(env.now), emp_cfg.emp_id, EMPLOYEE_INITIAL_STATE)
        self.process: simpy.Process = env.process(self._run())

    @property
    def state(self) -> str:
        """Return current employee FSM state."""
        return self.fsm.state

    @property
    def is_on_shift(self) -> bool:
        """Return True when the employee is currently on shift (not `OFF_SHIFT`)."""
        return self._on_shift and self.fsm.state != "OFF_SHIFT"

    @property
    def is_on_break(self) -> bool:
        """Return True when the employee is currently in `ON_BREAK`."""
        return self.fsm.state == "ON_BREAK"

    @property
    def is_available(self) -> bool:
        """Return True when the employee is on shift and available (not `ON_BREAK`)."""
        return self.is_on_shift and self.fsm.state != "ON_BREAK"

    def is_scheduled_active(self, now: float) -> bool:
        """Return True if `now` falls inside a scheduled shift interval for this agent."""
        return self._scheduled_window_at(now) is not None

    def _scheduled_window_at(self, now: float) -> _ShiftWindow | None:
        idx = bisect_right(self._shift_starts, now) - 1
        if idx >= 0 and now < self._schedule_windows[idx].end:
            return self._schedule_windows[idx]
        return None

    def _transition(
        self,
        event: str,
        now: float,
        station: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> str:
        now_f = float(now)
        dt = max(0.0, now_f - self._last_state_change)
        prev_state = self.fsm.state
        self.time_by_state[prev_state] = self.time_by_state.get(prev_state, 0.0) + dt
        self._last_state_change = now_f
        new_state = self.fsm.trigger(event=event, t=now_f, station=station, meta=meta)
        if prev_state in EMPLOYEE_BUSY_STATES:
            self.pool._last_work_end = now_f
        if self.pool._on_staff_state is not None:
            self.pool._on_staff_state(now_f, self.emp_cfg.emp_id, new_state)
        return new_state

    def finalize_stats(self, now: float) -> dict[str, float]:
        """Accumulate elapsed time in current state up to `now` and return `time_by_state`."""
        now_f = float(now)
        if now_f > self._last_state_change:
            dt = now_f - self._last_state_change
            self.time_by_state[self.fsm.state] = self.time_by_state.get(self.fsm.state, 0.0) + dt
            self._last_state_change = now_f
        return dict(self.time_by_state)

    def _can_work_overtime(self, shift_end: float) -> bool:
        close = self.pool.closed_at
        if close is None:
            return False
        opened = self.pool._opened_at if self.pool._opened_at is not None else -math.inf
        if opened < shift_end <= close:
            return True
        # A noninterruptible task can keep an agent busy through another rostered shift.
        # This permits a still-active agent to drain work, not an off-shift agent to restart.
        return any(opened < window.end <= close for window in self._schedule_windows)

    def _should_end_shift_now(self, now: float, shift_end: float) -> bool:
        return now >= shift_end and (
            not self._can_work_overtime(shift_end)
            or (self.pool.queue.length == 0 and self.pool.active_external_holds == 0)
        )

    def _bind_task(self, task: Task, now: float) -> str:
        start_event, resume_event, station = _TASK_KIND_FSM_MAP[task.kind]
        event = resume_event if self.fsm.state == "SUSPENDED" else start_event
        self._transition(
            event,
            now,
            station=station,
            meta={"task_id": task.task_id, "kind": task.kind},
        )
        if self.pool._on_staff_bind is not None:
            self.pool._on_staff_bind(float(now), self.emp_cfg.emp_id, task)
        if self.trace_logger is not None:
            step_name = task.steps[task.i].name if task.i < len(task.steps) else ""
            self.trace_logger.log(
                t=now,
                kind="staff_bind",
                ent=self.entity_id,
                station=station,
                data={
                    "task_id": task.task_id,
                    "kind": task.kind,
                    "target": _task_ent_id(task),
                    "step": step_name,
                    "step_index": task.i,
                },
            )
        if self.pool.mark_task_started(task) and task.on_start is not None:
            task.on_start(task, float(now))
        return station

    def _unbind_task(
        self,
        task: Task,
        now: float,
        station: str,
        *,
        reason: str,
        fsm_event: str,
    ) -> None:
        if self.trace_logger is not None:
            self.trace_logger.log(
                t=now,
                kind="staff_unbind",
                ent=self.entity_id,
                station=station,
                data={
                    "task_id": task.task_id,
                    "kind": task.kind,
                    "target": _task_ent_id(task),
                    "reason": reason,
                    "step_index": task.i,
                },
            )
        self._transition(
            fsm_event,
            now,
            station=station,
            meta={"task_id": task.task_id, "kind": task.kind, "reason": reason},
        )

    @staticmethod
    def _advance_skippable_steps(task: Task) -> None:
        if task.should_skip_step is None:
            return
        while task.i < len(task.steps) and task.should_skip_step(task, task.steps[task.i]):
            task.remaining = None
            task.i += 1

    def _execute_task(
        self,
        task: Task,
        window: _ShiftWindow,
    ) -> Generator[simpy.Event, Any, str]:
        self._advance_skippable_steps(task)
        if task.i >= len(task.steps):
            now_t = float(self.env.now)
            if self.pool.mark_task_started(task) and task.on_start is not None:
                task.on_start(task, now_t)
            self.pool.clear_task_started(task)
            if task.on_done is not None:
                task.on_done(task, now_t)
            return "done"

        station = self._bind_task(task, float(self.env.now))
        while task.i < len(task.steps):
            self._advance_skippable_steps(task)
            if task.i >= len(task.steps):
                break
            step = task.steps[task.i]
            work_time = task.remaining if task.remaining is not None else step.duration
            task.remaining = None
            start = float(self.env.now)
            self._active_step_process = self.process
            try:
                yield self.env.timeout(work_time)
                self._active_step_process = None
                task.i += 1
                done_t = float(self.env.now)
                if task.on_step_complete is not None:
                    task.on_step_complete(task, step, done_t)
                self._advance_skippable_steps(task)
                if task.i < len(task.steps) and step.safe_point_after:
                    if (
                        (done_t >= window.end and not self._can_work_overtime(window.end))
                        or self.pool._should_pause_for_break(self, window, done_t)
                        or self.pool.has_higher_prio(task)
                    ):
                        self._unbind_task(
                            task,
                            done_t,
                            station,
                            reason="yield_safe_point",
                            fsm_event="yield_safe_point",
                        )
                        self.pool.queue.requeue(task, done_t)
                        return "yielded_at_safe_point"
            except simpy.Interrupt:
                self._active_step_process = None
                now_t = float(self.env.now)
                elapsed = now_t - start
                rem = max(0.0, work_time - elapsed)
                if rem > 1e-9:
                    task.remaining = rem
                    self._unbind_task(
                        task,
                        now_t,
                        station,
                        reason="preempted",
                        fsm_event="preempt",
                    )
                    self.pool.queue.requeue(task, now_t)
                    return "preempted"
                task.i += 1
                if task.on_step_complete is not None:
                    task.on_step_complete(task, step, now_t)
                self._advance_skippable_steps(task)
                if task.i < len(task.steps):
                    self._unbind_task(
                        task,
                        now_t,
                        station,
                        reason="preempted",
                        fsm_event="preempt",
                    )
                    self.pool.queue.requeue(task, now_t)
                    return "preempted"

        done_t = float(self.env.now)
        self._unbind_task(
            task,
            done_t,
            station,
            reason="done",
            fsm_event="finish_task",
        )
        self.pool.clear_task_started(task)
        if task.on_done is not None:
            task.on_done(task, done_t)
        return "done"

    def _run_shift(
        self,
        window: _ShiftWindow,
    ) -> Generator[simpy.Event, Any, None]:
        start_t = float(self.env.now)
        self._transition("start_shift", start_t, station="counter")
        self._transition("ready", start_t, station="counter")
        self._on_shift = True
        shift_end = window.end

        try:
            if self.pool._opened_at == start_t:
                yield _OpeningDispatch(self.env)
            while True:
                now = float(self.env.now)
                if self._should_end_shift_now(now, shift_end):
                    break

                if now < shift_end:
                    self.pool._schedule_break(self, window, now)
                if self._break_until > now:
                    self._transition("start_break", now, station="counter")
                    yield self.env.timeout(self._break_until - now)
                    wake_now = float(self.env.now)
                    self.pool._notify_break_change()
                    if self._should_end_shift_now(wake_now, shift_end):
                        break
                    self._transition("end_break", wake_now, station="counter")
                    if wake_now < shift_end:
                        yield _OpeningDispatch(self.env)
                    continue

                task = None
                if not self.pool._waiting_for_common_break(self):
                    task = self.pool.queue.pop_next(now)
                if task is not None:
                    self.current_task = task
                    try:
                        yield from self._execute_task(task, window)
                    finally:
                        self.current_task = None
                    continue

                if self._should_end_shift_now(now, shift_end):
                    break

                events: list[simpy.Event] = [
                    self.pool.queue.wait_signal(),
                    self.pool._boundary_event,
                    self.pool.external_hold_signal(),
                ]
                if self.pool._break_boundaries:
                    events.append(self.pool._break_event)
                if now < shift_end:
                    events.append(self.env.timeout(shift_end - now))
                yield self.env.any_of(events)
        finally:
            end_t = float(self.env.now)
            if self.fsm.state != "OFF_SHIFT":
                self._transition("end_shift", end_t, station="counter")
            self._on_shift = False

    def _build_shift_windows(self) -> list[_ShiftWindow]:
        n_days = (
            1
            if self.horizon_sec <= 0.0
            else max(1, math.ceil(self.horizon_sec / SECONDS_PER_DAY))
        )
        windows: list[_ShiftWindow] = []
        for day in range(n_days):
            day_base = float(day) * SECONDS_PER_DAY
            for shift in employee_shifts_on_day(self.emp_cfg, day):
                s_start = day_base + float(shift.start_sec)
                s_end = day_base + float(shift.end_sec)
                if self.horizon_sec > 0.0 and s_start >= self.horizon_sec:
                    break
                # Continuous coverage is one shift for this employee, including at midnight.
                if windows and s_start <= windows[-1].end:
                    windows[-1].end = max(windows[-1].end, s_end)
                else:
                    windows.append(_ShiftWindow(s_start, s_end))
                if shift.break_start_sec is not None and shift.break_end_sec is not None:
                    b_start = day_base + float(shift.break_start_sec)
                    b_end = day_base + float(shift.break_end_sec)
                    if s_start <= b_start < b_end <= s_end:
                        windows[-1].breaks.append(_BreakWindow(b_start, b_end))
        for window in windows:
            merged: list[_BreakWindow] = []
            for rest in sorted(window.breaks, key=lambda interval: interval.start):
                if merged and rest.start <= merged[-1].end:
                    previous = merged[-1]
                    merged[-1] = _BreakWindow(previous.start, max(previous.end, rest.end))
                else:
                    merged.append(rest)
            window.breaks = merged
        return windows

    def _run(self) -> Generator[simpy.Event, Any, None]:
        for window in self._schedule_windows:
            now = float(self.env.now)
            if window.start > now:
                yield self.env.timeout(window.start - now)
            if self.env.now >= window.end:
                continue
            yield from self._run_shift(window)


class StaffPool:
    """Dispatcher managing shared `TaskQueue` and pool of `StaffAgent` processes."""

    def __init__(
        self,
        env: simpy.Environment,
        staff_cfg: StaffConfig,
        trace_logger: TraceLogger | None = None,
        horizon_sec: float = 0.0,
        on_queue_change: Callable[[float, int], None] | None = None,
        on_task_wait: Callable[[Task, float], None] | None = None,
        on_task_enq: Callable[[Task, float], None] | None = None,
        on_staff_state: Callable[[float, str, str], None] | None = None,
        on_staff_bind: Callable[[float, str, Task], None] | None = None,
    ) -> None:
        self.env: simpy.Environment = env
        self.staff_cfg: StaffConfig = staff_cfg
        self.trace_logger: TraceLogger | None = trace_logger
        self.horizon_sec: float = float(horizon_sec)
        self._on_staff_state: Callable[[float, str, str], None] | None = on_staff_state
        self._on_staff_bind: Callable[[float, str, Task], None] | None = on_staff_bind

        self.closed_at: float | None = None
        self._opened_at: float | None = None
        self._boundary_event: simpy.Event = env.event()
        self._last_work_end: float = float(env.now)
        self._started_task_ids: set[int] = set()
        self._active_external_holds: int = 0
        self._external_hold_event: simpy.Event = env.event()
        self._admitted_visits: set[str] = set()
        self._pending_common: dict[StaffAgent, tuple[_ShiftWindow, list[_BreakWindow]]] = {}
        self._next_common_boundary = 0
        self._common_break_until = -math.inf
        self._break_event = env.event()

        self.queue: TaskQueue = TaskQueue(
            env=env,
            trace_logger=trace_logger,
            on_queue_change=on_queue_change,
            on_task_wait=on_task_wait,
            on_task_enq=on_task_enq,
            dispatch_policy=staff_cfg.dispatch_policy,
            aging_alpha=staff_cfg.aging_alpha,
        )
        self.agents: list[StaffAgent] = [
            StaffAgent(
                env=env,
                emp_cfg=emp_cfg,
                pool=self,
                trace_logger=trace_logger,
                horizon_sec=horizon_sec,
            )
            for emp_cfg in staff_cfg.employees
        ]
        self._break_boundaries, self._common_boundaries = self._build_break_calendar()
        if self._break_boundaries:
            env.process(self._run_break_clock())

    @property
    def active_external_holds(self) -> int:
        """Number of customers still outside the queue who may need staff in overtime."""
        return self._active_external_holds

    def external_hold_signal(self) -> simpy.Event:
        """Return a SimPy event fired when an external hold is released."""
        return self._external_hold_event

    def acquire_external_hold(self) -> None:
        """Increment active external holds counter."""
        self._active_external_holds += 1

    def release_external_hold(self) -> None:
        """Decrement active external holds counter and notify waiting staff agents."""
        self._active_external_holds = max(0, self._active_external_holds - 1)
        if not self._external_hold_event.triggered:
            self._external_hold_event.succeed()
        self._external_hold_event = self.env.event()

    def mark_task_started(self, task: Task) -> bool:
        """Record first start of `task`; return True only on the very first start."""
        key = id(task)
        if key in self._started_task_ids:
            return False
        self._started_task_ids.add(key)
        return True

    def clear_task_started(self, task: Task) -> None:
        """Remove finished task tracking entry."""
        self._started_task_ids.discard(id(task))

    def has_higher_prio(self, task: Task) -> bool:
        """Return whether a queued task precedes ``task`` under the pool policy."""
        return self.queue.has_higher_prio(task, self.env.now)

    def _maybe_preempt(self, incoming: Task) -> None:
        if self.staff_cfg.dispatch_policy != "preemptive_resume":
            return
        incoming_key = self.queue.dispatch_key(incoming, self.env.now)
        candidates = [
            agent for agent in self.agents
            if agent.current_task is not None
            and agent._active_step_process is not None
            and agent.is_available
        ]
        if not candidates:
            return
        worst = max(
            candidates,
            key=lambda agent: self.queue.dispatch_key(agent.current_task, self.env.now),
        )
        worst_key = self.queue.dispatch_key(worst.current_task, self.env.now)
        if incoming_key < worst_key and worst._active_step_process is not None:
            worst._preempt_requested = True
            worst._active_step_process.interrupt("higher_priority_task")

    def enqueue(self, task: Task) -> None:
        """Enqueue a task and, for PR, interrupt a strictly lower-priority task."""
        self.queue.enqueue(task, self.env.now)
        self._maybe_preempt(task)

    def cancel(self, task: Task) -> bool:
        """Cancel a queued task at `self.env.now`."""
        cancelled = self.queue.cancel(task, self.env.now)
        if cancelled:
            self.clear_task_started(task)
        return cancelled

    def queue_len(self) -> int:
        """Return number of active tasks currently waiting in `TaskQueue`."""
        return self.queue.length

    def available_staff_count(self) -> int:
        """Return number of employees currently on shift and available (not `ON_BREAK`)."""
        return sum(1 for agent in self.agents if agent.is_available)

    def active_staff_count(self) -> int:
        """Return number of employees currently available on shift (excluding `ON_BREAK`)."""
        return self.available_staff_count()

    def admit_visit(self, visit_id: str) -> None:
        """Track a visit from admission through its terminal outcome, not just its tasks."""
        if self._common_boundaries:
            self._admitted_visits.add(visit_id)

    def resolve_visit(self, visit_id: str) -> None:
        """Release a visit after service or abandonment, independently of daily closing."""
        if visit_id in self._admitted_visits:
            self._admitted_visits.remove(visit_id)
            if not self._admitted_visits and self._pending_common:
                self._notify_break_change()

    def entrance_closed_for_break(self) -> bool:
        """Close from the scheduled common boundary through the actual loss of coverage."""
        if not self._common_boundaries:
            return False
        now = float(self.env.now)
        self._request_due_common_breaks(now)
        if self._pending_common:
            return True
        # Don't reopen for a temporary overlap if the counter would be uncovered again.
        return now < self._common_break_until and (
            self._covered_until(now, self._common_break_until) < self._common_break_until
        )

    def _build_break_calendar(self) -> tuple[list[float], list[float]]:
        """Find roster boundaries and times when no scheduled employee covers the counter."""
        windows = [window for agent in self.agents for window in agent._schedule_windows]
        if not any(window.breaks for window in windows):
            return [], []
        roster_changes: dict[float, int] = defaultdict(int)
        break_changes: dict[float, int] = defaultdict(int)
        for window in windows:
            roster_changes[window.start] += 1
            roster_changes[window.end] -= 1
            for rest in window.breaks:
                break_changes[rest.start] += 1
                break_changes[rest.end] -= 1

        boundaries: list[float] = []
        common: list[float] = []
        rostered = on_break = 0
        for t in sorted(roster_changes.keys() | break_changes.keys()):
            if 0.0 < self.horizon_sec <= t:
                break
            boundaries.append(t)
            rostered += roster_changes[t]
            on_break += break_changes[t]
            if rostered and on_break == rostered:
                common.append(t)
        return boundaries, common

    def _notify_break_change(self) -> None:
        self._break_event.succeed()
        self._break_event = self.env.event()

    def _run_break_clock(self) -> Generator[simpy.Event, Any, None]:
        for t in self._break_boundaries:
            if t > self.env.now:
                yield self.env.timeout(t - self.env.now)
            self._request_due_common_breaks(float(self.env.now))
            self._notify_break_change()

    def _request_due_common_breaks(self, now: float) -> None:
        for agent, (window, _) in list(self._pending_common.items()):
            if now >= window.end:
                del self._pending_common[agent]
        while self._next_common_boundary < len(self._common_boundaries):
            boundary = self._common_boundaries[self._next_common_boundary]
            if boundary > now:
                break
            self._next_common_boundary += 1
            for agent in self.agents:
                window = agent._scheduled_window_at(boundary)
                if window is None or now >= window.end:
                    continue
                for rest in window.breaks:
                    if rest.start <= boundary < rest.end and rest.remaining > 0.0:
                        _, requested = self._pending_common.setdefault(agent, (window, []))
                        if rest not in requested:
                            requested.append(rest)
                        break

    def _waiting_for_common_break(self, agent: StaffAgent) -> bool:
        request = self._pending_common.get(agent)
        return request is not None and self.env.now < request[0].end and not self._admitted_visits

    def _covered_until(self, now: float, limit: float, excluding: StaffAgent | None = None) -> float:
        """Find continuous roster coverage, accounting for committed break deadlines."""
        coverage = []
        for agent in self.agents:
            if agent is excluding:
                continue
            available_at = max(now, agent._break_until)
            first = max(0, bisect_right(agent._shift_starts, available_at) - 1)
            for i in range(first, len(agent._schedule_windows)):
                window = agent._schedule_windows[i]
                start = max(window.start, available_at)
                if start >= limit:
                    break
                if start < window.end:
                    coverage.append((start, window.end))
        covered_until = now
        for start, end in sorted(coverage):
            if start > covered_until:
                break
            if end >= limit:
                return limit
            covered_until = max(covered_until, end)
        return covered_until

    def _next_common_start(self) -> float:
        if self._next_common_boundary < len(self._common_boundaries):
            return self._common_boundaries[self._next_common_boundary]
        return math.inf

    def _personal_break(
        self, agent: StaffAgent, window: _ShiftWindow, now: float
    ) -> tuple[_BreakWindow, float] | None:
        if self._pending_common:
            return None
        for rest in window.breaks:
            if rest.start > now:
                break
            if rest.remaining > 0.0:
                # End personal segments at a common boundary so staff can drain the visits.
                limit = min(now + rest.remaining, window.end, self._next_common_start())
                end = self._covered_until(now, limit, excluding=agent)
                if end > now:
                    return rest, end
                break
        return None

    def _should_pause_for_break(self, agent: StaffAgent, window: _ShiftWindow, now: float) -> bool:
        if not self._break_boundaries or now >= window.end:
            return False
        self._request_due_common_breaks(now)
        return self._waiting_for_common_break(agent) or self._personal_break(agent, window, now) is not None

    def _start_common_break(self, now: float) -> None:
        ends = {
            agent: min(window.end, now + sum(rest.remaining for rest in rests))
            for agent, (window, rests) in self._pending_common.items()
        }
        common_end = min(
            (end for agent, end in ends.items() if end < self._pending_common[agent][0].end),
            default=max(ends.values()),
        )
        self._common_break_until = max(self._common_break_until, common_end)
        for agent, end in ends.items():
            agent._break_until = min(end, common_end)

        # After the first employee can return, longer budgets are personal again.
        # Reserve only continuously covered tails; defer any remainder.
        for agent, (_, rests) in self._pending_common.items():
            end = ends[agent]
            limit = min(end, self._next_common_start())
            if limit > common_end:
                agent._break_until = self._covered_until(common_end, limit, excluding=agent)
            elapsed = agent._break_until - now
            for rest in rests:
                credited = min(elapsed, rest.remaining)
                rest.remaining = 0.0 if agent._break_until >= end else rest.remaining - credited
                elapsed -= credited
        self._pending_common.clear()
        self._notify_break_change()

    def _schedule_break(self, agent: StaffAgent, window: _ShiftWindow, now: float) -> None:
        if not self._break_boundaries:
            return
        self._request_due_common_breaks(now)
        if self._pending_common:
            # All participants finish their current step at a safe point before resting.
            if not self._admitted_visits and all(
                other.current_task is None and other._break_until <= now
                for other in self._pending_common
            ):
                self._start_common_break(now)
            return
        if agent._break_until <= now:
            personal = self._personal_break(agent, window, now)
            if personal is not None:
                rest, end = personal
                if end >= now + rest.remaining or end >= window.end:
                    rest.remaining = 0.0
                else:
                    rest.remaining -= end - now
                agent._break_until = end

    def _notify_boundary(self) -> None:
        self._boundary_event.succeed()
        self._boundary_event = self.env.event()

    def open_now(self, now: float) -> None:
        """End overtime dispatch from the previous opening window."""
        self._opened_at = float(now)
        self.closed_at = None
        self._notify_boundary()

    def close_now(self, now: float) -> None:
        """Let active staff from the closing window drain already-admitted work."""
        self.closed_at = float(now)
        self._notify_boundary()

    def last_work_at(self, now: float) -> float:
        """Return the latest observed working time, including in-progress tasks."""
        if any(agent.state in EMPLOYEE_BUSY_STATES for agent in self.agents):
            return float(now)
        return self._last_work_end

    def queued_wait_sum(self, now: float) -> float:
        """Return total waiting time accumulated by tasks still in `TaskQueue` at `now`."""
        return self.queue.active_wait_sum(now)

    def get_staff_stats(self, now: float) -> dict[str, Any]:
        """Finalize and aggregate per-state time and utilization across all employees."""
        now_f = float(now)
        total_by_state: dict[str, float] = {state: 0.0 for state in ALL_EMPLOYEE_STATES}
        per_agent: dict[str, dict[str, float]] = {}

        for agent in self.agents:
            agent_times = agent.finalize_stats(now_f)
            per_agent[agent.emp_cfg.emp_id] = agent_times
            for state, dur in agent_times.items():
                total_by_state[state] = total_by_state.get(state, 0.0) + dur

        busy_time = sum(total_by_state.get(state, 0.0) for state in EMPLOYEE_BUSY_STATES)
        idle_time = total_by_state.get("IDLE", 0.0)
        on_shift_state_time = total_by_state.get("ON_SHIFT", 0.0)
        suspended_time = total_by_state.get("SUSPENDED", 0.0)
        total_on_shift_time = busy_time + idle_time + on_shift_state_time + suspended_time
        utilization = (busy_time / total_on_shift_time) if total_on_shift_time > 0.0 else 0.0

        return {
            "utilization": utilization,
            "busy_time": busy_time,
            "idle_time": idle_time,
            "on_shift_time": total_on_shift_time,
            "time_by_state": total_by_state,
            "per_agent": per_agent,
            "active_staff_count": self.active_staff_count(),
        }
