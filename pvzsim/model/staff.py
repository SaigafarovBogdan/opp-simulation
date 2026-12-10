"""Task queue, employee SimPy agent process, and staff pool dispatcher (FIFO base)."""

from __future__ import annotations

import math
from collections.abc import Callable, Generator, Sequence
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
class _ShiftWindow:
    start: float
    end: float
    breaks: list[tuple[float, float]] = field(default_factory=list)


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
        self._schedule_windows = self._build_shift_windows()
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
        return any(window.start <= now < window.end for window in self._schedule_windows)

    def is_in_break_window(self, now: float) -> bool:
        """Return True if `zero_cap` breaks apply and `now` is inside a break window."""
        return any(
            start <= now < end
            for window in self._schedule_windows
            if window.start <= now < window.end
            for start, end in window.breaks
        )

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
        shift_end: float,
        breaks: Sequence[tuple[float, float]],
        break_idx: int,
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
                    while break_idx < len(breaks) and breaks[break_idx][1] <= done_t:
                        break_idx += 1
                    if (
                        (done_t >= shift_end and not self._can_work_overtime(shift_end))
                        or (break_idx < len(breaks) and breaks[break_idx][0] <= done_t)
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
        breaks = window.breaks
        break_idx = 0

        try:
            if self.pool._opened_at == start_t:
                yield _OpeningDispatch(self.env)
            while True:
                now = float(self.env.now)
                if self._should_end_shift_now(now, shift_end):
                    break

                while break_idx < len(breaks) and breaks[break_idx][1] <= now:
                    break_idx += 1
                next_break = breaks[break_idx] if break_idx < len(breaks) else None
                if next_break is not None and next_break[0] <= now:
                    self._transition("start_break", now, station="counter")
                    yield self.env.timeout(next_break[1] - now)
                    wake_now = float(self.env.now)
                    if self._should_end_shift_now(wake_now, shift_end):
                        break
                    self._transition("end_break", wake_now, station="counter")
                    continue

                task = self.pool.queue.pop_next(self.env.now)
                if task is not None:
                    self.current_task = task
                    try:
                        yield from self._execute_task(task, shift_end, breaks, break_idx)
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
                if now < shift_end:
                    deadline = next_break[0] if next_break is not None else shift_end
                    events.append(self.env.timeout(deadline - now))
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
                if (
                    self.pool.staff_cfg.break_policy == "zero_cap"
                    and shift.break_start_sec is not None
                    and shift.break_end_sec is not None
                ):
                    raw_b0 = max(s_start, day_base + float(shift.break_start_sec))
                    raw_b1 = min(s_end, day_base + float(shift.break_end_sec))
                    if raw_b1 > raw_b0:
                        windows[-1].breaks.append((raw_b0, raw_b1))
        for window in windows:
            merged: list[tuple[float, float]] = []
            for start, end in sorted(window.breaks):
                if merged and start <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], end))
                else:
                    merged.append((start, end))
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

    def is_zero_cap_break_active(self, now: float | None = None) -> bool:
        """Return True when all scheduled employees are in a zero-capacity break."""
        if self.staff_cfg.break_policy != "zero_cap":
            return False
        now_f = float(self.env.now if now is None else now)
        scheduled = [agent for agent in self.agents if agent.is_scheduled_active(now_f)]
        return bool(scheduled) and all(agent.is_in_break_window(now_f) for agent in scheduled)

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
