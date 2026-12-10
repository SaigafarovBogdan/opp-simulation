"""Task queue, employee SimPy agent process, and staff pool dispatcher (FIFO base)."""

from __future__ import annotations

import math
from collections.abc import Callable, Generator
from typing import Any

import simpy

from pvzsim.core.fsm import EMPLOYEE_INITIAL_STATE, EMPLOYEE_TRANSITIONS, FSM
from pvzsim.model.config import SECONDS_PER_DAY, EmployeeConfig, ShiftInterval, StaffConfig
from pvzsim.model.entities import Task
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


class StaffAgent:
    """SimPy process modeling a single employee following shifts and executing `Task`s."""

    def __init__(
        self,
        env: simpy.Environment,
        emp_cfg: EmployeeConfig,
        pool: StaffPool,
        trace_logger: TraceLogger | None = None,
        round_the_clock: bool = False,
        horizon_sec: float = 0.0,
    ) -> None:
        self.env: simpy.Environment = env
        self.emp_cfg: EmployeeConfig = emp_cfg
        self.pool: StaffPool = pool
        self.trace_logger: TraceLogger | None = trace_logger
        self.round_the_clock: bool = round_the_clock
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
        self._current_break_end: float | None = None
        self._agent_hard_closed: bool = False
        self._agent_serve_queued: bool = False
        self._local_wake: simpy.Event = env.event()
        self._schedule_windows: list[tuple[float, float, float | None, float | None]] = (
            self._build_shift_windows()
        )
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
        if self.round_the_clock:
            return True
        if self._is_hard_closed():
            return False
        now_f = float(now)
        return any(s0 <= now_f < s1 for s0, s1, _, _ in self._schedule_windows)

    def is_in_break_window(self, now: float) -> bool:
        """Return True if `zero_cap` breaks apply and `now` is inside a break window."""
        if self.round_the_clock or self.pool.staff_cfg.break_policy != "zero_cap":
            return False
        now_f = float(now)
        return any(
            b0 is not None and b1 is not None and b0 <= now_f < b1
            for _, _, b0, b1 in self._schedule_windows
        )

    def _wake(self) -> None:
        if not self._local_wake.triggered:
            self._local_wake.succeed()
        self._local_wake = self.env.event()

    def _transition(
        self,
        event: str,
        now: float,
        station: str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> str:
        now_f = float(now)
        dt = max(0.0, now_f - self._last_state_change)
        self.time_by_state[self.fsm.state] = self.time_by_state.get(self.fsm.state, 0.0) + dt
        self._last_state_change = now_f
        new_state = self.fsm.trigger(event=event, t=now_f, station=station, meta=meta)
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

    def close_now(self, now: float, hard_close: bool = False) -> None:
        """Notify this employee of closing at `now`."""
        if hard_close:
            self._agent_hard_closed = True
            self._agent_serve_queued = False
        else:
            self._agent_serve_queued = True
        self._wake()

    def _reset_day_close_flags(self) -> None:
        self._agent_hard_closed = False
        self._agent_serve_queued = False

    def _is_hard_closed(self) -> bool:
        return self._agent_hard_closed or self.pool.hard_closed

    def _is_serve_queued(self) -> bool:
        return self._agent_serve_queued or self.pool.serve_queued_active

    def _should_end_shift_now(self, now: float, shift_end: float) -> bool:
        if self._is_hard_closed():
            return True
        if math.isinf(shift_end) or now < shift_end:
            return False
        if self._is_serve_queued() and (
            self.pool.queue.length > 0 or self.pool.active_external_holds > 0
        ):
            return False
        return True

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

    def _should_take_break_now(
        self,
        now: float,
        break_start: float | None,
        break_end: float | None,
        break_done: bool,
    ) -> bool:
        if self.round_the_clock or self.pool.staff_cfg.break_policy != "zero_cap":
            return False
        if break_done or break_start is None or break_end is None:
            return False
        return break_start <= now < break_end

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
        *,
        break_start: float | None = None,
        break_end: float | None = None,
        break_done: bool = False,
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
                    if not math.isinf(shift_end) and done_t == shift_end:
                        if self.pool.queue.length > 0 and not self._is_serve_queued():
                            yield self.env.timeout(0.0)
                    if (
                        self._should_end_shift_now(done_t, shift_end)
                        or self._should_take_break_now(done_t, break_start, break_end, break_done)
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
        shift_end: float,
        break_start: float | None = None,
        break_end: float | None = None,
    ) -> Generator[simpy.Event, Any, None]:
        start_t = float(self.env.now)
        self._transition("start_shift", start_t, station="counter")
        self._transition("ready", start_t, station="counter")
        self._on_shift = True
        break_done = False

        try:
            while True:
                now = float(self.env.now)
                if self._is_hard_closed():
                    break

                if not math.isinf(shift_end) and now >= shift_end:
                    if self.pool.queue.length > 0 and not self._is_serve_queued():
                        yield self.env.timeout(0.0)
                    if self._is_hard_closed():
                        break
                    if not (
                        self._is_serve_queued()
                        and (self.pool.queue.length > 0 or self.pool.active_external_holds > 0)
                    ):
                        break

                if self._should_take_break_now(now, break_start, break_end, break_done):
                    assert break_end is not None
                    self._transition("start_break", now, station="counter")
                    self._current_break_end = break_end
                    try:
                        while True:
                            cur = float(self.env.now)
                            if self._is_hard_closed():
                                break
                            if not math.isinf(shift_end) and cur >= shift_end:
                                break
                            if cur >= break_end:
                                break
                            wake_t = (
                                min(break_end, shift_end)
                                if not math.isinf(shift_end)
                                else break_end
                            )
                            b_events: list[simpy.Event] = [
                                self.pool.close_signal(),
                                self._local_wake,
                                self.env.timeout(max(0.0, wake_t - cur)),
                            ]
                            yield self.env.any_of(b_events)
                    finally:
                        self._current_break_end = None
                    break_done = True
                    wake_now = float(self.env.now)
                    if (
                        not math.isinf(shift_end)
                        and wake_now >= shift_end
                        and (self.pool.queue.length > 0 or self.pool.active_external_holds > 0)
                        and not self._is_serve_queued()
                        and not self._is_hard_closed()
                    ):
                        yield self.env.timeout(0.0)
                        wake_now = float(self.env.now)
                    if self._is_hard_closed():
                        break
                    if not math.isinf(shift_end) and wake_now >= shift_end:
                        if not (
                            self._is_serve_queued()
                            and (self.pool.queue.length > 0 or self.pool.active_external_holds > 0)
                        ):
                            break
                    self._transition("end_break", wake_now, station="counter")
                    continue

                task = self.pool.queue.pop_next(self.env.now)
                if task is not None:
                    self.current_task = task
                    try:
                        yield from self._execute_task(
                            task,
                            shift_end,
                            break_start=break_start,
                            break_end=break_end,
                            break_done=break_done,
                        )
                    finally:
                        self.current_task = None
                    continue

                now = float(self.env.now)
                if self._is_hard_closed():
                    break
                if not math.isinf(shift_end) and now >= shift_end:
                    if not (
                        self._is_serve_queued()
                        and (self.pool.queue.length > 0 or self.pool.active_external_holds > 0)
                    ):
                        break
                if self._should_take_break_now(now, break_start, break_end, break_done):
                    continue

                events: list[simpy.Event] = [
                    self.pool.queue.wait_signal(),
                    self.pool.close_signal(),
                    self.pool.external_hold_signal(),
                    self._local_wake,
                ]
                deadlines: list[float] = []
                if not math.isinf(shift_end) and shift_end > now:
                    deadlines.append(shift_end)
                if (
                    self.pool.staff_cfg.break_policy == "zero_cap"
                    and not self.round_the_clock
                    and not break_done
                    and break_start is not None
                    and break_end is not None
                    and break_start > now
                ):
                    deadlines.append(break_start)
                if deadlines:
                    events.append(self.env.timeout(max(0.0, min(deadlines) - now)))
                yield self.env.any_of(events)
        finally:
            self._current_break_end = None
            end_t = float(self.env.now)
            if self.fsm.state != "OFF_SHIFT":
                self._transition("end_shift", end_t, station="counter")
            self._on_shift = False

    def _build_shift_windows(self) -> list[tuple[float, float, float | None, float | None]]:
        if self.round_the_clock:
            return [(0.0, math.inf, None, None)]

        n_days = (
            1
            if self.horizon_sec <= 0.0
            else max(1, math.ceil(self.horizon_sec / SECONDS_PER_DAY))
        )
        sorted_shifts: list[ShiftInterval] = sorted(
            self.emp_cfg.shifts,
            key=lambda s: s.start_sec,
        )
        windows: list[tuple[float, float, float | None, float | None]] = []
        for day in range(n_days):
            if self.emp_cfg.weekdays is not None and (day % 7) not in self.emp_cfg.weekdays:
                continue
            day_base = float(day) * SECONDS_PER_DAY
            for shift in sorted_shifts:
                s_start = day_base + float(shift.start_sec)
                s_end = day_base + float(shift.end_sec)
                if s_end <= s_start:
                    continue
                if self.horizon_sec > 0.0 and s_start >= self.horizon_sec:
                    return windows
                b_start: float | None = None
                b_end: float | None = None
                if shift.break_start_sec is not None and shift.break_end_sec is not None:
                    raw_b0 = max(s_start, day_base + float(shift.break_start_sec))
                    raw_b1 = min(s_end, day_base + float(shift.break_end_sec))
                    if raw_b1 > raw_b0:
                        b_start = raw_b0
                        b_end = raw_b1
                windows.append((s_start, s_end, b_start, b_end))
        return windows

    def _iter_shifts(self) -> Generator[tuple[float, float, float | None, float | None], None, None]:
        yield from self._schedule_windows

    def _run(self) -> Generator[simpy.Event, Any, None]:
        for shift_start, shift_end, break_start, break_end in self._iter_shifts():
            now = float(self.env.now)
            if shift_start > now:
                yield self.env.timeout(shift_start - now)
            now = float(self.env.now)
            if (
                self.pool.closed_at is not None
                and int(now // SECONDS_PER_DAY) > int(self.pool.closed_at // SECONDS_PER_DAY)
            ):
                self.pool.open_now(now)
            self._reset_day_close_flags()
            if now >= shift_end:
                continue
            yield from self._run_shift(shift_end, break_start=break_start, break_end=break_end)


class StaffPool:
    """Dispatcher managing shared `TaskQueue` and pool of `StaffAgent` processes."""

    def __init__(
        self,
        env: simpy.Environment,
        staff_cfg: StaffConfig,
        trace_logger: TraceLogger | None = None,
        round_the_clock: bool = False,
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
        self.round_the_clock: bool = round_the_clock
        self.horizon_sec: float = float(horizon_sec)
        self._on_staff_state: Callable[[float, str, str], None] | None = on_staff_state
        self._on_staff_bind: Callable[[float, str, Task], None] | None = on_staff_bind

        self.hard_closed: bool = False
        self.serve_queued_active: bool = False
        self.closed_at: float | None = None
        self._close_event: simpy.Event = env.event()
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
                round_the_clock=round_the_clock,
                horizon_sec=horizon_sec,
            )
            for emp_cfg in staff_cfg.employees
        ]

    def close_signal(self) -> simpy.Event:
        """Return a SimPy event fired when the pool closes for the day."""
        return self._close_event

    @property
    def active_external_holds(self) -> int:
        """Number of active external holds (e.g., customers in FittingRooms) keeping serve_queued open."""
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
        for agent in self.agents:
            agent._wake()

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
        """Return True iff `break_policy == 'zero_cap'`, not round-the-clock,
        zero employees are available at `now`, and at least one employee is in a break window / `ON_BREAK`.
        """
        if self.round_the_clock or self.staff_cfg.break_policy != "zero_cap":
            return False
        now_f = float(self.env.now if now is None else now)
        any_in_break = False
        available = 0
        for agent in self.agents:
            in_break_win = agent.is_in_break_window(now_f)
            on_active_break = (
                agent.fsm.state == "ON_BREAK"
                and (agent._current_break_end is None or now_f < agent._current_break_end)
            )
            if on_active_break or in_break_win:
                any_in_break = True
                continue
            if agent.is_available or agent.is_scheduled_active(now_f):
                available += 1
        return any_in_break and available == 0

    def cancel_all_queued(self, now: float, reason: str = "hard_close") -> list[Task]:
        """Cancel all active tasks currently waiting in `TaskQueue`."""
        now_f = float(now)
        pending = self.queue.active_tasks()
        cancelled: list[Task] = []
        for task in pending:
            if self.queue.cancel(task, now_f, reason=reason):
                self.clear_task_started(task)
                cancelled.append(task)
        return cancelled

    def open_now(self, now: float) -> None:
        """Reset daily close state when a new operational day opens."""
        self.hard_closed = False
        self.serve_queued_active = False
        self.closed_at = None
        if self._close_event.triggered:
            self._close_event = self.env.event()

    def close_now(self, now: float, hard_close: bool = False) -> list[Task]:
        """Signal daily closing at `now`.

        When `hard_close=True`, cancels all queued tasks immediately and stops
        idle staff. When `hard_close=False` (`serve_queued`), allows active staff
        to drain already-queued tasks in overtime past shift end.
        """
        now_f = float(now)
        self.closed_at = now_f
        if hard_close:
            self.hard_closed = True
            self.serve_queued_active = False
            cancelled = self.cancel_all_queued(now_f, reason="hard_close")
            if not self._close_event.triggered:
                self._close_event.succeed()
            self._close_event = self.env.event()
            for agent in self.agents:
                agent.close_now(now_f, hard_close=True)
            return cancelled

        self.hard_closed = False
        self.serve_queued_active = True
        for agent in self.agents:
            agent.close_now(now_f, hard_close=False)
        return []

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
