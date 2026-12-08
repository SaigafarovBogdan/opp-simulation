"""Simulation statistics accumulators, Little's Law verification, and RunResult."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pvzsim.runtime.trace import TraceEvent, TraceLogger

BUSY_EMPLOYEE_STATES: frozenset[str] = frozenset(
    {
        "SERVING_SESSION",
        "RECEIVING_SHIPMENT",
        "SHELVING",
        "PREPARING_RETURNS",
        "ADMIN",
    }
)

AVAILABLE_SHIFT_STATES: frozenset[str] = frozenset(
    {
        "ON_SHIFT",
        "IDLE",
        "SUSPENDED",
        *BUSY_EMPLOYEE_STATES,
    }
)


def _check_finite(name: str, value: float) -> float:
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return num


class TimeWeightedAccumulator:
    """Exact event-driven time-weighted integral and maximum tracker.

    Tracks a piecewise-constant signal ``x(t)`` over ``[t_start, t_end]``,
    optionally clipping measurements to a post-warmup window
    ``[max(t_start, warmup_end), t_end]``.
    """

    def __init__(
        self,
        t_start: float = 0.0,
        initial_value: float = 0.0,
        *,
        warmup_end: float = 0.0,
    ) -> None:
        start = _check_finite("t_start", t_start)
        init_val = _check_finite("initial_value", initial_value)
        warmup = _check_finite("warmup_end", warmup_end)

        self._t_start: float = start
        self._warmup_end: float = warmup
        self._effective_start: float = max(start, warmup)
        self._last_t: float = start
        self._current_value: float = init_val
        self._integral: float = 0.0
        self._has_window_sample: bool = start >= self._effective_start
        self._max_value: float = init_val if self._has_window_sample else -math.inf

    @property
    def t_start(self) -> float:
        """Return the initial timestamp of the accumulator."""
        return self._t_start

    @property
    def warmup_end(self) -> float:
        """Return the configured warmup cutoff timestamp."""
        return self._warmup_end

    @property
    def effective_start(self) -> float:
        """Return the start of the active integration window ``max(t_start, warmup_end)``."""
        return self._effective_start

    @property
    def last_t(self) -> float:
        """Return the timestamp of the last recorded update."""
        return self._last_t

    @property
    def current_value(self) -> float:
        """Return the current instantaneous value."""
        return self._current_value

    @property
    def max_value(self) -> float:
        """Return the maximum value held over a non-zero interval (or active at end) in the window."""
        if not self._has_window_sample:
            return self._current_value
        return max(self._max_value, self._current_value)

    def _record_window_max(self, value: float) -> None:
        if not self._has_window_sample:
            self._max_value = value
            self._has_window_sample = True
        elif value > self._max_value:
            self._max_value = value

    def update(self, t: float, value: float) -> None:
        """Advance time to ``t`` and set the signal to ``value``."""
        t_val = _check_finite("t", t)
        val = _check_finite("value", value)
        if t_val < self._last_t - 1e-12:
            raise ValueError(f"Time cannot move backwards: t={t_val} < last_t={self._last_t}")
        if t_val < self._last_t:
            t_val = self._last_t

        seg_start = max(self._last_t, self._effective_start)
        if t_val > seg_start:
            self._integral += self._current_value * (t_val - seg_start)
            self._record_window_max(self._current_value)

        self._current_value = val
        self._last_t = t_val

    def add_delta(self, t: float, delta: float) -> None:
        """Advance time to ``t`` and increment the signal by ``delta``."""
        d_val = _check_finite("delta", delta)
        self.update(t, self._current_value + d_val)

    def reset(self, t: float) -> None:
        """Reset the active integration window to start at ``t`` while keeping ``current_value``."""
        t_val = _check_finite("t", t)
        if t_val < self._last_t - 1e-12:
            raise ValueError(f"Reset time cannot move backwards: t={t_val} < last_t={self._last_t}")
        if t_val < self._last_t:
            t_val = self._last_t
        self._t_start = t_val
        self._warmup_end = t_val
        self._effective_start = t_val
        self._last_t = t_val
        self._integral = 0.0
        self._max_value = self._current_value
        self._has_window_sample = True

    def integral(self, t_end: float) -> float:
        """Compute the exact integral over ``[effective_start, t_end]`` without mutating state."""
        end_val = _check_finite("t_end", t_end)
        if end_val < self._last_t - 1e-12:
            raise ValueError(f"t_end={end_val} cannot precede last_t={self._last_t}")
        if end_val < self._last_t:
            end_val = self._last_t
        if end_val <= self._effective_start:
            return 0.0
        seg_start = max(self._last_t, self._effective_start)
        tail = self._current_value * max(0.0, end_val - seg_start)
        return float(self._integral + tail)

    def mean(self, t_end: float) -> float:
        """Compute the time-weighted average over ``[effective_start, t_end]``."""
        end_val = _check_finite("t_end", t_end)
        duration = end_val - self._effective_start
        if duration <= 0.0:
            if end_val < self._last_t - 1e-12:
                raise ValueError(f"t_end={end_val} cannot precede last_t={self._last_t}")
            return 0.0
        return float(self.integral(end_val) / duration)


def _mean_or_zero(values: list[float]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


@dataclass
class RunResult:
    """Aggregated KPIs, Little's Law diagnostics, and trace metadata for a single replication."""

    # Client counts
    arrivals_total: int = 0
    balked_count: int = 0
    reneged_count: int = 0
    served_count: int = 0
    left_at_close_count: int = 0
    abandoned_wait_count: int = 0
    left_not_ready_count: int = 0
    not_ready_count: int = 0

    # Client waiting and service durations
    wq1_list: list[float] = field(default_factory=list)
    wq1_served_list: list[float] = field(default_factory=list)
    wq2_list: list[float] = field(default_factory=list)
    service_total_list: list[float] = field(default_factory=list)
    t_sys_list: list[float] = field(default_factory=list)
    w_deliv_list: list[float] = field(default_factory=list)

    wq1_mean: float = 0.0
    wq2_mean: float = 0.0
    service_total_mean: float = 0.0
    t_sys_mean: float = 0.0
    w_deliv_mean: float = 0.0

    # Probabilities and service level
    sl_threshold_sec: float = 300.0
    p_balk: float = 0.0
    p_renege: float = 0.0
    p_lost: float = 0.0

    # Queue and staff metrics
    lq_mean: float = 0.0
    lq_max: float = 0.0
    lq_integral: float = 0.0
    sum_wait_in_window: float = 0.0
    staff_utilization: float = 0.0
    staff_time_by_state: dict[str, float] = field(default_factory=dict)
    overtime_sec: float = 0.0

    # Horizon & metadata
    t_start: float = 0.0
    t_end: float = 0.0
    warmup_end: float = 0.0
    seed: int = 0
    rep: int = 0
    trace_digest: str = ""
    events_count: int = 0
    little_queue_diff: float = 0.0
    little_queue_diff_full: float = 0.0
    trace_events: list[TraceEvent] | None = None

    def sl(self, tau: float | None = None) -> float:
        """Service level over all arrived visits (BALKED/ABANDONED_QUEUE have W_q = inf)."""
        threshold = self.sl_threshold_sec if tau is None else float(tau)
        if threshold < 0.0:
            raise ValueError(f"SL threshold tau must be >= 0, got {threshold}")
        if self.arrivals_total <= 0:
            return 1.0
        tol = 1e-12
        ok = sum(1 for w in self.wq1_served_list if w <= threshold + tol)
        return float(ok / self.arrivals_total)

    def sl_served(self, tau: float | None = None) -> float:
        """Conditional service level over completed (served) visits."""
        threshold = self.sl_threshold_sec if tau is None else float(tau)
        if threshold < 0.0:
            raise ValueError(f"SL threshold tau must be >= 0, got {threshold}")
        if self.served_count <= 0:
            return 0.0
        tol = 1e-12
        ok = sum(1 for w in self.wq1_served_list if w <= threshold + tol)
        return float(ok / self.served_count)


class StatsCollector:
    """Single-replication collector for client KPIs, queue integrals, staff states, and Little's Law."""

    def __init__(
        self,
        t_start: float = 0.0,
        *,
        warmup_end: float = 0.0,
    ) -> None:
        start = _check_finite("t_start", t_start)
        warmup = _check_finite("warmup_end", warmup_end)
        self._t_start: float = start
        self._warmup_end: float = max(start, warmup)

        # Queue length accumulators (windowed + full [0, T] for cross-check)
        self._lq_acc = TimeWeightedAccumulator(
            t_start=start, initial_value=0.0, warmup_end=self._warmup_end
        )
        self._lq_acc_full = TimeWeightedAccumulator(
            t_start=start, initial_value=0.0, warmup_end=start
        )

        # Exact queue occupancy intervals for finite-horizon Little's Law
        self._active_queue_enq: dict[str, float] = {}
        self._closed_queue_intervals: list[tuple[float, float]] = []

        # Visit tracking within [warmup_end, t_end]
        self._seen_visits: set[str] = set()
        self._in_window_visits: set[str] = set()
        self.arrivals_total: int = 0
        self.balked_count: int = 0
        self.reneged_count: int = 0
        self.served_count: int = 0
        self.left_at_close_count: int = 0
        self.abandoned_wait_count: int = 0
        self.left_not_ready_count: int = 0
        self.not_ready_count: int = 0
        self._lost_count: int = 0

        self.wq1_list: list[float] = []
        self.wq1_served_list: list[float] = []
        self.wq2_list: list[float] = []
        self.service_total_list: list[float] = []
        self.t_sys_list: list[float] = []
        self.w_deliv_list: list[float] = []

        # Staff state tracking: emp_id -> (last_t, current_state)
        self._staff_state: dict[str, tuple[float, str]] = {}
        self._staff_time_by_state: dict[str, float] = {}
        self.overtime_sec: float = 0.0

    @property
    def lq_current(self) -> float:
        """Return current queue length tracked by the accumulator."""
        return self._lq_acc.current_value

    def _is_visit_in_window(self, customer_id: str, fallback_t: float) -> bool:
        if customer_id in self._seen_visits:
            return customer_id in self._in_window_visits
        return fallback_t >= self._warmup_end - 1e-12

    def record_arrival(self, t: float, customer_id: str) -> None:
        """Record a customer arrival at time ``t``."""
        t_val = _check_finite("t", t)
        self._seen_visits.add(customer_id)
        if t_val >= self._warmup_end - 1e-12:
            self._in_window_visits.add(customer_id)
            self.arrivals_total += 1

    def record_queue_enq(self, t: float, task_id: str) -> None:
        """Record task entry into ``StaffPool.TaskQueue``."""
        t_val = _check_finite("t", t)
        if task_id in self._active_queue_enq:
            raise ValueError(f"Task {task_id!r} is already marked active in queue")
        self._active_queue_enq[task_id] = t_val
        self._lq_acc.add_delta(t_val, 1.0)
        self._lq_acc_full.add_delta(t_val, 1.0)

    def record_queue_deq(self, t: float, task_id: str) -> None:
        """Record task exit from ``StaffPool.TaskQueue`` (served, cancelled, or hard_close)."""
        t_val = _check_finite("t", t)
        if task_id not in self._active_queue_enq:
            raise ValueError(f"Task {task_id!r} is not currently active in queue")
        t_enq = self._active_queue_enq.pop(task_id)
        if t_val < t_enq - 1e-12:
            raise ValueError(f"Dequeue time {t_val} precedes enqueue time {t_enq} for {task_id!r}")
        self._closed_queue_intervals.append((t_enq, max(t_enq, t_val)))
        self._lq_acc.add_delta(t_val, -1.0)
        self._lq_acc_full.add_delta(t_val, -1.0)

    def record_balk(self, t: float, customer_id: str) -> None:
        """Record immediate balking at arrival."""
        t_val = _check_finite("t", t)
        if self._is_visit_in_window(customer_id, t_val):
            self.balked_count += 1
            self._lost_count += 1

    def record_renege(self, t: float, customer_id: str) -> None:
        """Record queue abandonment (reneging)."""
        t_val = _check_finite("t", t)
        if self._is_visit_in_window(customer_id, t_val):
            self.reneged_count += 1
            self._lost_count += 1

    def record_left_at_close(self, t: float, customer_id: str) -> None:
        """Record departure due to PVZ closing."""
        t_val = _check_finite("t", t)
        if self._is_visit_in_window(customer_id, t_val):
            self.left_at_close_count += 1
            self._lost_count += 1

    def record_not_ready_encounter(self, t: float, customer_id: str) -> None:
        """Record that a visit encountered a NOT_READY order at counter 1."""
        t_val = _check_finite("t", t)
        if self._is_visit_in_window(customer_id, t_val):
            self.not_ready_count += 1

    def record_left_not_ready(
        self,
        t: float,
        customer_id: str,
        *,
        will_retry: bool = False,
    ) -> None:
        """Record departure after encountering NOT_READY without waiting."""
        t_val = _check_finite("t", t)
        if self._is_visit_in_window(customer_id, t_val):
            self.left_not_ready_count += 1
            if not will_retry:
                self._lost_count += 1

    def record_abandoned_wait(self, t: float, customer_id: str) -> None:
        """Record abandonment from delivery waiting area (WAITING_DELIVERY)."""
        t_val = _check_finite("t", t)
        if self._is_visit_in_window(customer_id, t_val):
            self.abandoned_wait_count += 1
            self._lost_count += 1

    def record_start_service_1(self, t: float, customer_id: str, t_arr: float) -> float:
        """Record start of session 1 and return realized W_q^(1)."""
        t_val = _check_finite("t", t)
        arr_val = _check_finite("t_arr", t_arr)
        wq1 = max(0.0, t_val - arr_val)
        if self._is_visit_in_window(customer_id, arr_val):
            self.wq1_list.append(wq1)
        return wq1

    def record_start_service_2(self, t: float, customer_id: str, t_enq_2: float) -> float:
        """Record start of session 2 and return realized W_q^(2)."""
        t_val = _check_finite("t", t)
        enq_val = _check_finite("t_enq_2", t_enq_2)
        wq2 = max(0.0, t_val - enq_val)
        if self._is_visit_in_window(customer_id, t_val):
            self.wq2_list.append(wq2)
        return wq2

    def record_served(
        self,
        t: float,
        customer_id: str,
        *,
        t_arr: float,
        wq1: float,
        service_total: float,
        wq2: float | None = None,
        w_deliv: float | None = None,
    ) -> None:
        """Record a completed visit (DONE)."""
        t_val = _check_finite("t", t)
        arr_val = _check_finite("t_arr", t_arr)
        wq1_val = _check_finite("wq1", wq1)
        srv_val = _check_finite("service_total", service_total)
        if self._is_visit_in_window(customer_id, arr_val):
            self.served_count += 1
            self.wq1_served_list.append(wq1_val)
            self.service_total_list.append(srv_val)
            self.t_sys_list.append(max(0.0, t_val - arr_val))
            if wq2 is not None:
                self.wq2_list.append(_check_finite("wq2", wq2))
            if w_deliv is not None:
                self.w_deliv_list.append(_check_finite("w_deliv", w_deliv))

    def record_staff_state(
        self,
        t: float,
        emp_id: str,
        state: str,
        *,
        initial: bool = False,
    ) -> None:
        """Record an employee FSM state transition for time-by-state accounting."""
        t_val = _check_finite("t", t)
        if emp_id not in self._staff_state or initial:
            self._staff_state[emp_id] = (t_val, state)
            self._staff_time_by_state.setdefault(state, 0.0)
            return

        prev_t, prev_state = self._staff_state[emp_id]
        if t_val < prev_t - 1e-12:
            raise ValueError(
                f"Staff timestamp cannot move backwards for {emp_id!r}: {t_val} < {prev_t}"
            )
        if t_val < prev_t:
            t_val = prev_t

        seg_start = max(prev_t, self._warmup_end)
        if t_val > seg_start:
            self._staff_time_by_state[prev_state] = (
                self._staff_time_by_state.get(prev_state, 0.0) + (t_val - seg_start)
            )
        self._staff_time_by_state.setdefault(state, 0.0)
        self._staff_state[emp_id] = (t_val, state)

    def record_overtime(self, t_end_work: float, close_t: float) -> float:
        """Record post-CLOSE overtime if work finished after ``close_t``."""
        end_val = _check_finite("t_end_work", t_end_work)
        close_val = _check_finite("close_t", close_t)
        if end_val > close_val and end_val > self._warmup_end:
            effective_close = max(close_val, self._warmup_end)
            ot = max(0.0, end_val - effective_close)
            self.overtime_sec += ot
            return ot
        return 0.0

    def _sum_queue_wait_in_interval(self, win_start: float, win_end: float) -> float:
        if win_end <= win_start:
            return 0.0
        total = 0.0
        for t_enq, t_deq in self._closed_queue_intervals:
            lo = max(t_enq, win_start)
            hi = min(t_deq, win_end)
            if hi > lo:
                total += hi - lo
        for t_enq in self._active_queue_enq.values():
            lo = max(t_enq, win_start)
            hi = win_end
            if hi > lo:
                total += hi - lo
        return float(total)

    def compute_staff_time_by_state(self, t_end: float) -> dict[str, float]:
        """Compute finalized time spent by all employees in each state over ``[warmup_end, t_end]``."""
        end_val = _check_finite("t_end", t_end)
        totals: dict[str, float] = dict(self._staff_time_by_state)
        for emp_id, (prev_t, prev_state) in self._staff_state.items():
            if end_val < prev_t - 1e-12:
                raise ValueError(
                    f"t_end={end_val} precedes last staff update {prev_t} for {emp_id!r}"
                )
            seg_start = max(prev_t, self._warmup_end)
            if end_val > seg_start:
                totals[prev_state] = totals.get(prev_state, 0.0) + (end_val - seg_start)
        return totals

    def finalize(
        self,
        t_end: float,
        *,
        seed: int = 0,
        rep: int = 0,
        trace_logger: TraceLogger | None = None,
        sl_threshold_sec: float = 300.0,
        staff_time_by_state: dict[str, float] | None = None,
    ) -> RunResult:
        """Finalize metrics at ``t_end`` and verify finite-horizon Little's Law."""
        end_val = _check_finite("t_end", t_end)
        if end_val < self._t_start - 1e-12:
            raise ValueError(f"t_end={end_val} cannot precede t_start={self._t_start}")
        if sl_threshold_sec < 0.0:
            raise ValueError(f"sl_threshold_sec must be >= 0, got {sl_threshold_sec}")

        lq_integral = self._lq_acc.integral(end_val)
        lq_mean = self._lq_acc.mean(end_val)
        lq_max = self._lq_acc.max_value
        sum_wait_win = self._sum_queue_wait_in_interval(self._warmup_end, end_val)
        little_diff = abs(lq_integral - sum_wait_win)

        lq_integral_full = self._lq_acc_full.integral(end_val)
        sum_wait_full = self._sum_queue_wait_in_interval(self._t_start, end_val)
        little_diff_full = abs(lq_integral_full - sum_wait_full)

        staff_by_state = (
            dict(staff_time_by_state)
            if staff_time_by_state is not None
            else self.compute_staff_time_by_state(end_val)
        )
        total_busy = sum(staff_by_state.get(s, 0.0) for s in BUSY_EMPLOYEE_STATES)
        total_on_shift = sum(staff_by_state.get(s, 0.0) for s in AVAILABLE_SHIFT_STATES)
        staff_util = float(total_busy / total_on_shift) if total_on_shift > 0.0 else 0.0

        p_balk = float(self.balked_count / self.arrivals_total) if self.arrivals_total > 0 else 0.0
        p_renege = float(self.reneged_count / self.arrivals_total) if self.arrivals_total > 0 else 0.0
        p_lost = float(self._lost_count / self.arrivals_total) if self.arrivals_total > 0 else 0.0

        trace_digest = ""
        events_count = 0
        trace_events: list[TraceEvent] | None = None
        if trace_logger is not None:
            trace_digest = trace_logger.digest()
            events = trace_logger.events
            events_count = len(events)
            if trace_logger.level != "off":
                trace_events = events

        return RunResult(
            arrivals_total=self.arrivals_total,
            balked_count=self.balked_count,
            reneged_count=self.reneged_count,
            served_count=self.served_count,
            left_at_close_count=self.left_at_close_count,
            abandoned_wait_count=self.abandoned_wait_count,
            left_not_ready_count=self.left_not_ready_count,
            not_ready_count=self.not_ready_count,
            wq1_list=list(self.wq1_list),
            wq1_served_list=list(self.wq1_served_list),
            wq2_list=list(self.wq2_list),
            service_total_list=list(self.service_total_list),
            t_sys_list=list(self.t_sys_list),
            w_deliv_list=list(self.w_deliv_list),
            wq1_mean=_mean_or_zero(self.wq1_list),
            wq2_mean=_mean_or_zero(self.wq2_list),
            service_total_mean=_mean_or_zero(self.service_total_list),
            t_sys_mean=_mean_or_zero(self.t_sys_list),
            w_deliv_mean=_mean_or_zero(self.w_deliv_list),
            sl_threshold_sec=float(sl_threshold_sec),
            p_balk=p_balk,
            p_renege=p_renege,
            p_lost=p_lost,
            lq_mean=lq_mean,
            lq_max=lq_max,
            lq_integral=lq_integral,
            sum_wait_in_window=sum_wait_win,
            staff_utilization=staff_util,
            staff_time_by_state=staff_by_state,
            overtime_sec=float(self.overtime_sec),
            t_start=self._t_start,
            t_end=end_val,
            warmup_end=self._warmup_end,
            seed=int(seed),
            rep=int(rep),
            trace_digest=trace_digest,
            events_count=events_count,
            little_queue_diff=little_diff,
            little_queue_diff_full=little_diff_full,
            trace_events=trace_events,
        )


__all__ = [
    "AVAILABLE_SHIFT_STATES",
    "BUSY_EMPLOYEE_STATES",
    "RunResult",
    "StatsCollector",
    "TimeWeightedAccumulator",
]
