"""Simulation statistics accumulators, Little's Law verification, and RunResult."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy import stats as scipy_stats

if TYPE_CHECKING:
    from pvzsim.runtime.trace import TraceEvent, TraceLogger

SECONDS_PER_DAY: float = 86400.0
DEFAULT_COST_C_W: float = 300.0
DEFAULT_COST_C_L: float = 150.0
DEFAULT_COST_C_WAIT: float = 0.05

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
        self._integral_comp: float = 0.0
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
            term = self._current_value * (t_val - seg_start)
            t_sum = self._integral + term
            if abs(self._integral) >= abs(term):
                self._integral_comp += (self._integral - t_sum) + term
            else:
                self._integral_comp += (term - t_sum) + self._integral
            self._integral = t_sum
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
        self._integral_comp = 0.0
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
        return float(self._integral + (self._integral_comp + tail))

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

    # Stage 8 Mode B KPIs & invariants (defaults keep Stage 1-7 compatibility)
    lost_count: int = 0
    instant_fill_rate_visit: float = 0.0
    instant_fill_rate_parcel: float = 0.0
    primary_pickup_visits: int = 0
    instant_ready_visits: int = 0
    primary_pickup_parcels: int = 0
    instant_ready_parcels: int = 0

    dock_to_ready_mean: float = 0.0
    dock_to_stock_mean: float = 0.0
    throughput_per_hour: float = 0.0
    dock_backlog_mean: float = 0.0
    dock_backlog_max: float = 0.0
    class_switches_count: int = 0
    rho_profile_sim: list[dict[str, float]] = field(default_factory=list)

    staff_max_continuous_busy_sec: float = 0.0
    staff_peak_rolling_15min_util: float = 0.0

    shelf_mean: float = 0.0
    shelf_max: float = 0.0
    shelf_fill_ratio: float = 0.0
    overflow_prob: float = 0.0
    stock_age_mean: float = 0.0
    expiry_rate: float = 0.0
    turnover_rate: float = 0.0
    dwell_time_mean: float = 0.0
    carry_over_count: int = 0

    economic_cost_C: float = 0.0

    little_dock_diff: float = 0.0
    little_dock_diff_full: float = 0.0
    little_shelf_diff: float = 0.0
    little_shelf_diff_full: float = 0.0
    order_conservation_ok: bool = True
    order_conservation_expected: int = 0
    order_conservation_observed: int = 0
    order_state_counts: dict[str, int] = field(default_factory=dict)

    def compute_economic_cost(
        self,
        *,
        c_w: float = DEFAULT_COST_C_W,
        c_l: float = DEFAULT_COST_C_L,
        c_wait: float = DEFAULT_COST_C_WAIT,
    ) -> float:
        """Compute economic criterion ``C = c_w * staff_hours + c_l * lost_count + c_wait * sum_wq``."""
        on_shift_sec = sum(
            float(self.staff_time_by_state.get(s, 0.0)) for s in AVAILABLE_SHIFT_STATES
        )
        staff_hours = on_shift_sec / 3600.0
        lost = (
            self.lost_count
            if self.lost_count > 0 or self.arrivals_total == 0
            else int(round(self.p_lost * self.arrivals_total))
        )
        return float(
            float(c_w) * staff_hours
            + float(c_l) * float(lost)
            + float(c_wait) * float(self.sum_wait_in_window)
        )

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
        self._staff_state_history: dict[str, list[tuple[float, float, str]]] = {}
        self._staff_time_by_state: dict[str, float] = {}
        self._last_emp_class: dict[str, int | None] = {}
        self.class_switches_count: int = 0
        self.overtime_sec: float = 0.0

        # Mode B instant fill rate & storage tracking
        self.primary_pickup_visits: int = 0
        self.instant_ready_visits: int = 0
        self.primary_pickup_parcels: int = 0
        self.instant_ready_parcels: int = 0
        self._overflow_ind_acc = TimeWeightedAccumulator(
            t_start=start, initial_value=0.0, warmup_end=self._warmup_end
        )
        self._window_handover_slots: int = 0
        self._window_refusal_slots: int = 0
        self._window_expired_slots: int = 0
        self._dwell_times: list[float] = []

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
        """Record task exit from ``StaffPool.TaskQueue`` by dispatch or cancellation."""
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
            self._staff_state_history.setdefault(emp_id, [])
            self._staff_time_by_state.setdefault(state, 0.0)
            if state == "OFF_SHIFT":
                self._last_emp_class[emp_id] = None
            return

        prev_t, prev_state = self._staff_state[emp_id]
        if t_val < prev_t - 1e-12:
            raise ValueError(
                f"Staff timestamp cannot move backwards for {emp_id!r}: {t_val} < {prev_t}"
            )
        if t_val < prev_t:
            t_val = prev_t

        if t_val > prev_t:
            self._staff_state_history.setdefault(emp_id, []).append((prev_t, t_val, prev_state))

        seg_start = max(prev_t, self._warmup_end)
        if t_val > seg_start:
            self._staff_time_by_state[prev_state] = (
                self._staff_time_by_state.get(prev_state, 0.0) + (t_val - seg_start)
            )
        self._staff_time_by_state.setdefault(state, 0.0)
        self._staff_state[emp_id] = (t_val, state)
        if state == "OFF_SHIFT":
            self._last_emp_class[emp_id] = None

    def record_staff_bind(self, t: float, emp_id: str, task: Any) -> None:
        """Track employee task class switches within the measurement window."""
        t_val = _check_finite("t", t)
        raw_cls = getattr(task, "priority_class", None)
        cls = int(raw_cls if raw_cls is not None else getattr(task, "base_prio", 0))
        prev_cls = self._last_emp_class.get(emp_id)
        if prev_cls is not None and prev_cls != cls and t_val >= self._warmup_end - 1e-12:
            self.class_switches_count += 1
        self._last_emp_class[emp_id] = cls

    def record_instant_fill_check(
        self,
        t: float,
        customer_id: str,
        *,
        total_parcels: int,
        ready_parcels: int,
        instant_issued_parcels: int,
    ) -> None:
        """Record first-visit readiness for instant fill rate (visit and parcel levels)."""
        t_val = _check_finite("t", t)
        if self._is_visit_in_window(customer_id, t_val):
            n_tot = max(0, int(total_parcels))
            n_ready = max(0, int(ready_parcels))
            n_issued = max(0, int(instant_issued_parcels))
            self.primary_pickup_visits += 1
            if n_tot > 0 and n_ready >= n_tot:
                self.instant_ready_visits += 1
            self.primary_pickup_parcels += n_tot
            self.instant_ready_parcels += min(n_tot, n_issued)

    def update_overflow_indicator(self, t: float, is_overflow: bool) -> None:
        """Update time-weighted shelf overflow indicator I(shelf_occupied >= K_s)."""
        t_val = _check_finite("t", t)
        self._overflow_ind_acc.update(t_val, 1.0 if is_overflow else 0.0)

    def record_parcel_exit(
        self,
        t: float,
        *,
        outcome: str,
        slots: int = 1,
        arrived_at: float | None = None,
    ) -> None:
        """Record parcel/order exit from storage (handover, refusal, expiry) for dwell/turnover."""
        t_val = _check_finite("t", t)
        if t_val < self._warmup_end - 1e-12:
            return
        n_slots = max(0, int(slots))
        if outcome == "handover":
            self._window_handover_slots += n_slots
        elif outcome == "refuse":
            self._window_refusal_slots += n_slots
        elif outcome == "expire":
            self._window_expired_slots += n_slots
        if arrived_at is not None:
            self._dwell_times.append(max(0.0, t_val - float(arrived_at)))

    def record_overtime(self, t_end_work: float, close_t: float) -> float:
        """Record time from closure to the last work, capped by reopening or run end."""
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
        terms: list[float] = []
        for t_enq, t_deq in self._closed_queue_intervals:
            lo = max(t_enq, win_start)
            hi = min(t_deq, win_end)
            if hi > lo:
                terms.append(hi - lo)
        for t_enq in self._active_queue_enq.values():
            lo = max(t_enq, win_start)
            hi = win_end
            if hi > lo:
                terms.append(hi - lo)
        return float(math.fsum(terms))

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

    def _all_staff_segments(self, end_val: float) -> dict[str, list[tuple[float, float, str]]]:
        segs: dict[str, list[tuple[float, float, str]]] = {}
        for emp_id, hist in self._staff_state_history.items():
            segs[emp_id] = list(hist)
        for emp_id, (prev_t, prev_state) in self._staff_state.items():
            if end_val > prev_t:
                segs.setdefault(emp_id, []).append((prev_t, end_val, prev_state))
        return segs

    def _compute_max_continuous_busy(self, end_val: float) -> float:
        if end_val <= self._warmup_end:
            return 0.0
        segs = self._all_staff_segments(end_val)
        max_busy = 0.0
        for emp_segs in segs.values():
            busy_ivs: list[tuple[float, float]] = []
            for t0, t1, st in emp_segs:
                if st not in BUSY_EMPLOYEE_STATES:
                    continue
                lo = max(t0, self._warmup_end)
                hi = min(t1, end_val)
                if hi > lo:
                    busy_ivs.append((lo, hi))
            if not busy_ivs:
                continue
            busy_ivs.sort()
            cur_lo, cur_hi = busy_ivs[0]
            for lo, hi in busy_ivs[1:]:
                if lo <= cur_hi + 1e-12:
                    if hi > cur_hi:
                        cur_hi = hi
                else:
                    max_busy = max(max_busy, cur_hi - cur_lo)
                    cur_lo, cur_hi = lo, hi
            max_busy = max(max_busy, cur_hi - cur_lo)
        return float(max_busy)

    def _build_staff_timeline(
        self, end_val: float
    ) -> tuple[list[float], list[float], list[float]]:
        """Return `(ts, busy_levels, on_shift_levels)` over `[warmup_end, end_val]`."""
        if end_val <= self._warmup_end or not self._staff_state:
            return [], [], []
        segs = self._all_staff_segments(end_val)
        busy_delta: dict[float, float] = {}
        on_delta: dict[float, float] = {}
        points: set[float] = {self._warmup_end, end_val}
        for emp_segs in segs.values():
            for t0, t1, st in emp_segs:
                lo = max(t0, self._warmup_end)
                hi = min(t1, end_val)
                if hi <= lo:
                    continue
                points.add(lo)
                points.add(hi)
                if st in BUSY_EMPLOYEE_STATES:
                    busy_delta[lo] = busy_delta.get(lo, 0.0) + 1.0
                    busy_delta[hi] = busy_delta.get(hi, 0.0) - 1.0
                if st in AVAILABLE_SHIFT_STATES:
                    on_delta[lo] = on_delta.get(lo, 0.0) + 1.0
                    on_delta[hi] = on_delta.get(hi, 0.0) - 1.0

        ts = sorted(points)
        if len(ts) < 2:
            return [], [], []
        busy_levels: list[float] = []
        on_levels: list[float] = []
        cur_b = 0.0
        cur_o = 0.0
        for idx in range(len(ts) - 1):
            t_cur = ts[idx]
            cur_b += busy_delta.get(t_cur, 0.0)
            cur_o += on_delta.get(t_cur, 0.0)
            busy_levels.append(max(0.0, cur_b))
            on_levels.append(max(0.0, cur_o))
        return ts, busy_levels, on_levels

    def _compute_peak_rolling_15min_util(
        self, end_val: float, window_sec: float = 900.0
    ) -> float:
        ts, busy_levels, on_levels = self._build_staff_timeline(end_val)
        win_len = end_val - self._warmup_end
        if not ts or win_len <= 0.0:
            return 0.0
        w = min(float(window_sec), win_len)
        if w <= 0.0:
            return 0.0

        ts_arr = np.asarray(ts, dtype=float)
        dt_arr = np.diff(ts_arr)
        cum_busy = np.concatenate([[0.0], np.cumsum(np.asarray(busy_levels, dtype=float) * dt_arr)])
        cum_on = np.concatenate([[0.0], np.cumsum(np.asarray(on_levels, dtype=float) * dt_arr)])

        max_start = end_val - w
        cands: list[float] = [self._warmup_end, max_start]
        for t in ts:
            if self._warmup_end <= t <= max_start:
                cands.append(t)
            t_shifted = t - w
            if self._warmup_end <= t_shifted <= max_start:
                cands.append(t_shifted)
        grid = np.arange(self._warmup_end, max_start + 1e-9, 60.0)
        t_cands = np.unique(np.concatenate([np.asarray(cands, dtype=float), grid]))
        t_cands = t_cands[(t_cands >= self._warmup_end - 1e-12) & (t_cands <= max_start + 1e-12)]
        t_cands = np.clip(t_cands, self._warmup_end, max_start)
        if t_cands.size == 0:
            return 0.0

        b_win = np.interp(t_cands + w, ts_arr, cum_busy) - np.interp(t_cands, ts_arr, cum_busy)
        o_win = np.interp(t_cands + w, ts_arr, cum_on) - np.interp(t_cands, ts_arr, cum_on)

        mask = o_win >= (w - 1e-6)
        if not np.any(mask):
            mask = o_win > 1e-9
        if not np.any(mask):
            return 0.0
        peak = float(np.max(b_win[mask] / o_win[mask]))
        return float(min(1.0, max(0.0, peak)))

    def _compute_rho_profile_sim(
        self, end_val: float, breaks_sec: Sequence[float] | None = None
    ) -> list[dict[str, float]]:
        if breaks_sec is not None and len(breaks_sec) >= 2:
            bins = [
                (float(breaks_sec[i]), float(breaks_sec[i + 1]))
                for i in range(len(breaks_sec) - 1)
                if float(breaks_sec[i + 1]) > float(breaks_sec[i])
            ]
        else:
            bins = [(h * 3600.0, (h + 1) * 3600.0) for h in range(24)]
        if not bins:
            return []

        ts, busy_levels, on_levels = self._build_staff_timeline(end_val)
        n_bins = len(bins)
        busy_acc = [0.0] * n_bins
        on_acc = [0.0] * n_bins

        if ts:
            for idx in range(len(ts) - 1):
                s0 = ts[idx]
                s1 = ts[idx + 1]
                if s1 <= s0:
                    continue
                b_lvl = busy_levels[idx]
                o_lvl = on_levels[idx]
                if b_lvl <= 0.0 and o_lvl <= 0.0:
                    continue
                d_start = int(s0 // SECONDS_PER_DAY)
                d_end = int((s1 - 1e-12) // SECONDS_PER_DAY)
                for day in range(d_start, d_end + 1):
                    day_base = float(day) * SECONDS_PER_DAY
                    loc0 = max(0.0, s0 - day_base)
                    loc1 = min(SECONDS_PER_DAY, s1 - day_base)
                    if loc1 <= loc0:
                        continue
                    for b_idx, (b0, b1) in enumerate(bins):
                        ov = min(loc1, b1) - max(loc0, b0)
                        if ov > 0.0:
                            busy_acc[b_idx] += b_lvl * ov
                            on_acc[b_idx] += o_lvl * ov

        profile: list[dict[str, float]] = []
        for b_idx, (b0, b1) in enumerate(bins):
            b_sec = float(busy_acc[b_idx])
            o_sec = float(on_acc[b_idx])
            util = float(b_sec / o_sec) if o_sec > 0.0 else 0.0
            profile.append(
                {
                    "start_sec": b0,
                    "end_sec": b1,
                    "busy_sec": b_sec,
                    "on_shift_sec": o_sec,
                    "utilization": util,
                }
            )
        return profile

    def finalize(
        self,
        t_end: float,
        *,
        seed: int = 0,
        rep: int = 0,
        trace_logger: TraceLogger | None = None,
        sl_threshold_sec: float = 300.0,
        staff_time_by_state: dict[str, float] | None = None,
        storage: Any | None = None,
        breaks_sec: Sequence[float] | None = None,
        c_w: float = DEFAULT_COST_C_W,
        c_l: float = DEFAULT_COST_C_L,
        c_wait: float = DEFAULT_COST_C_WAIT,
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

        win_sec = max(0.0, end_val - self._warmup_end)
        throughput_per_hour = (
            float(self.served_count / (win_sec / 3600.0)) if win_sec > 0.0 else 0.0
        )

        instant_fill_rate_visit = (
            float(self.instant_ready_visits / self.primary_pickup_visits)
            if self.primary_pickup_visits > 0
            else 0.0
        )
        instant_fill_rate_parcel = (
            float(self.instant_ready_parcels / self.primary_pickup_parcels)
            if self.primary_pickup_parcels > 0
            else 0.0
        )

        max_cont_busy = self._compute_max_continuous_busy(end_val)
        peak_15m_util = self._compute_peak_rolling_15min_util(end_val)
        rho_profile_sim = self._compute_rho_profile_sim(end_val, breaks_sec=breaks_sec)

        staff_hours = total_on_shift / 3600.0
        economic_cost_c = float(
            float(c_w) * staff_hours
            + float(c_l) * float(self._lost_count)
            + float(c_wait) * float(sum_wait_win)
        )

        # Storage & logistics KPIs (Mode B)
        dock_to_ready_mean = 0.0
        dock_to_stock_mean = 0.0
        dock_backlog_mean = 0.0
        dock_backlog_max = 0.0
        shelf_mean = 0.0
        shelf_max = 0.0
        shelf_fill_ratio = 0.0
        overflow_prob = 0.0
        stock_age_mean = 0.0
        expiry_rate = 0.0
        turnover_rate = 0.0
        dwell_time_mean = 0.0
        carry_over_count = 0
        little_dock_diff = 0.0
        little_dock_diff_full = 0.0
        little_shelf_diff = 0.0
        little_shelf_diff_full = 0.0
        order_conservation_ok = True
        order_conservation_expected = 0
        order_conservation_observed = 0
        order_state_counts: dict[str, int] = {}

        if storage is not None:
            st = storage.get_stats(end_val)
            dock_backlog_mean = float(st["dock_mean"])
            dock_backlog_max = float(st["dock_max"])
            shelf_mean = float(st["shelf_mean"])
            shelf_max = float(st["shelf_max"])
            shelf_fill_ratio = float(st["shelf_utilization"])
            little_dock_diff = float(st["little_dock_diff"])
            little_dock_diff_full = float(st["little_dock_diff_full"])
            little_shelf_diff = float(st["little_shelf_diff"])
            little_shelf_diff_full = float(st["little_shelf_diff_full"])
            order_state_counts = dict(st["state_counts"])

            order_conservation_expected = sum(
                (len(o.parcels) if o.parcels else int(o.parcel_count))
                for o in storage.orders.values()
            )
            order_conservation_observed = sum(order_state_counts.values())
            order_conservation_ok = order_conservation_expected == order_conservation_observed

            d2r_vals: list[float] = []
            d2s_vals: list[float] = []
            for order in storage.orders.values():
                if order.order_id.startswith("INIT:"):
                    continue
                units = order.parcels if order.parcels else [order]
                for u in units:
                    if (
                        u.ready_at is not None
                        and float(u.ready_at) >= self._warmup_end - 1e-12
                        and u.dock_to_ready is not None
                    ):
                        d2r_vals.append(float(u.dock_to_ready))
                    if (
                        u.shelved_at is not None
                        and float(u.shelved_at) >= self._warmup_end - 1e-12
                        and u.dock_to_stock is not None
                    ):
                        d2s_vals.append(float(u.dock_to_stock))
            dock_to_ready_mean = _mean_or_zero(d2r_vals)
            dock_to_stock_mean = _mean_or_zero(d2s_vals)

            overflow_prob = float(self._overflow_ind_acc.mean(end_val))

            active_ages: list[float] = []
            for u in storage._active_tracked_units():
                if (
                    u.state in ("SHELVED", "ACCEPTED", "RESERVED_FOR_HANDOUT")
                    and u.arrived_at is not None
                ):
                    active_ages.append(max(0.0, end_val - float(u.arrived_at)))
            stock_age_mean = _mean_or_zero(active_ages)

            exits = (
                self._window_handover_slots
                + self._window_refusal_slots
                + self._window_expired_slots
            )
            expiry_rate = (
                float(self._window_expired_slots / exits) if exits > 0 else 0.0
            )
            dwell_time_mean = _mean_or_zero(self._dwell_times)
            days_in_win = win_sec / SECONDS_PER_DAY
            turnover_rate = (
                float((exits / days_in_win) / shelf_mean)
                if (days_in_win > 0.0 and shelf_mean > 0.0)
                else 0.0
            )

            carry_over_states = (
                "AT_DOCK",
                "RECEIVING",
                "ACCEPTED",
                "SHELVED",
                "RESERVED_FOR_HANDOUT",
                "EXPIRED",
                "REFUSED",
                "RETURN_TO_WH",
            )
            carry_over_count = sum(int(order_state_counts.get(s, 0)) for s in carry_over_states)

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
            lost_count=self._lost_count,
            instant_fill_rate_visit=instant_fill_rate_visit,
            instant_fill_rate_parcel=instant_fill_rate_parcel,
            primary_pickup_visits=self.primary_pickup_visits,
            instant_ready_visits=self.instant_ready_visits,
            primary_pickup_parcels=self.primary_pickup_parcels,
            instant_ready_parcels=self.instant_ready_parcels,
            dock_to_ready_mean=dock_to_ready_mean,
            dock_to_stock_mean=dock_to_stock_mean,
            throughput_per_hour=throughput_per_hour,
            dock_backlog_mean=dock_backlog_mean,
            dock_backlog_max=dock_backlog_max,
            class_switches_count=self.class_switches_count,
            rho_profile_sim=rho_profile_sim,
            staff_max_continuous_busy_sec=max_cont_busy,
            staff_peak_rolling_15min_util=peak_15m_util,
            shelf_mean=shelf_mean,
            shelf_max=shelf_max,
            shelf_fill_ratio=shelf_fill_ratio,
            overflow_prob=overflow_prob,
            stock_age_mean=stock_age_mean,
            expiry_rate=expiry_rate,
            turnover_rate=turnover_rate,
            dwell_time_mean=dwell_time_mean,
            carry_over_count=carry_over_count,
            economic_cost_C=economic_cost_c,
            little_dock_diff=little_dock_diff,
            little_dock_diff_full=little_dock_diff_full,
            little_shelf_diff=little_shelf_diff,
            little_shelf_diff_full=little_shelf_diff_full,
            order_conservation_ok=order_conservation_ok,
            order_conservation_expected=order_conservation_expected,
            order_conservation_observed=order_conservation_observed,
            order_state_counts=order_state_counts,
        )


# ---------------------------------------------------------------------------
# Stage 9: Replication statistics, sequential stopping, bootstrap, CRN, bands
# ---------------------------------------------------------------------------

SUMMARY_KPI_NAMES: tuple[str, ...] = (
    "wq1_mean",
    "wq2_mean",
    "service_total_mean",
    "t_sys_mean",
    "w_deliv_mean",
    "sl",
    "sl_served",
    "p_balk",
    "p_renege",
    "p_lost",
    "instant_fill_rate_visit",
    "instant_fill_rate_parcel",
    "lq_mean",
    "staff_utilization",
    "shelf_mean",
    "shelf_fill_ratio",
    "dock_to_ready_mean",
    "dock_to_stock_mean",
    "overtime_sec",
    "economic_cost_C",
)


def _check_alpha(alpha: float) -> float:
    if isinstance(alpha, bool):
        raise ValueError(f"alpha must be a float in (0, 1), got {alpha!r}")
    val = float(alpha)
    if not math.isfinite(val) or not (0.0 < val < 1.0):
        raise ValueError(f"alpha must be finite and in (0, 1), got {alpha!r}")
    return val


def _check_non_negative(name: str, value: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a non-negative float, got {value!r}")
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return val


def _to_1d_finite_array(values: Sequence[float], name: str = "values") -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1D sequence, got shape {arr.shape}")
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise ValueError(f"All elements in {name} must be finite")
    return arr


@dataclass(frozen=True)
class ConfidenceInterval:
    """Two-sided Student-t confidence interval over independent replications."""

    mean: float
    std: float
    se: float
    n: int
    half_width: float
    ci_low: float
    ci_high: float
    alpha: float = 0.05

    def contains(self, target: float, *, tol: float = 0.0) -> bool:
        """Return True iff ``target`` lies within ``[ci_low - tol, ci_high + tol]``."""
        return (self.ci_low - tol) <= float(target) <= (self.ci_high + tol)


def compute_student_ci(
    values: Sequence[float],
    *,
    alpha: float = 0.05,
) -> ConfidenceInterval:
    """Compute a two-sided Student-t confidence interval ``mean +/- t * s / sqrt(n)``."""
    alpha_val = _check_alpha(alpha)
    arr = _to_1d_finite_array(values, name="values")
    n = int(arr.size)
    if n == 0:
        return ConfidenceInterval(
            mean=0.0,
            std=0.0,
            se=0.0,
            n=0,
            half_width=0.0,
            ci_low=0.0,
            ci_high=0.0,
            alpha=alpha_val,
        )
    if n == 1:
        m = float(arr[0])
        return ConfidenceInterval(
            mean=m,
            std=0.0,
            se=0.0,
            n=1,
            half_width=0.0,
            ci_low=m,
            ci_high=m,
            alpha=alpha_val,
        )

    mean = float(np.mean(arr))
    if bool(np.all(arr == arr[0])):
        std = 0.0
    else:
        std = float(np.std(arr, ddof=1))
    if std <= 0.0:
        return ConfidenceInterval(
            mean=mean,
            std=0.0,
            se=0.0,
            n=n,
            half_width=0.0,
            ci_low=mean,
            ci_high=mean,
            alpha=alpha_val,
        )

    se = std / math.sqrt(n)
    t_crit = float(scipy_stats.t.ppf(1.0 - alpha_val / 2.0, df=n - 1))
    half_width = t_crit * se
    return ConfidenceInterval(
        mean=mean,
        std=std,
        se=se,
        n=n,
        half_width=half_width,
        ci_low=mean - half_width,
        ci_high=mean + half_width,
        alpha=alpha_val,
    )


@dataclass(frozen=True)
class SequentialStopStatus:
    """Result of evaluating the multi-metric sequential stopping criterion."""

    converged: bool
    n: int
    n_min: int
    alpha: float
    alpha_adj: float
    rel_tol: float
    abs_tols: dict[str, float]
    worst_metric: str
    worst_ratio: float
    metric_cis: dict[str, ConfidenceInterval]
    ratios: dict[str, float]


def evaluate_sequential_stopping(
    values_by_metric: Mapping[str, Sequence[float]],
    *,
    n_min: int = 20,
    rel_tol: float = 0.05,
    abs_tols: Mapping[str, float] | float = 1e-3,
    alpha: float = 0.05,
    bonferroni: bool = True,
) -> SequentialStopStatus:
    """Evaluate relative + absolute CI precision stopping across one or more metrics."""
    if not values_by_metric:
        raise ValueError("values_by_metric must not be empty")
    if isinstance(n_min, bool) or int(n_min) < 1:
        raise ValueError(f"n_min must be an integer >= 1, got {n_min!r}")
    n_min_val = int(n_min)
    rel_tol_val = _check_non_negative("rel_tol", rel_tol)
    alpha_val = _check_alpha(alpha)

    lengths = {k: len(v) for k, v in values_by_metric.items()}
    unique_lengths = set(lengths.values())
    if len(unique_lengths) != 1:
        raise ValueError(f"All metrics must have the same replication count, got {lengths}")
    n = next(iter(unique_lengths))

    if isinstance(abs_tols, Mapping):
        resolved_abs_tols: dict[str, float] = {
            k: _check_non_negative(f"abs_tols[{k!r}]", abs_tols.get(k, 1e-3))
            for k in values_by_metric
        }
    else:
        delta_default = _check_non_negative("abs_tols", abs_tols)
        resolved_abs_tols = {k: delta_default for k in values_by_metric}

    m = len(values_by_metric)
    alpha_adj = alpha_val / max(1, m) if bonferroni else alpha_val

    metric_cis: dict[str, ConfidenceInterval] = {}
    ratios: dict[str, float] = {}
    ok_flags: list[bool] = []
    for k, vals in values_by_metric.items():
        ci = compute_student_ci(vals, alpha=alpha_adj)
        delta_k = resolved_abs_tols[k]
        allowed = max(delta_k, rel_tol_val * abs(ci.mean))
        if ci.half_width == 0.0:
            ratio = 0.0
        elif allowed <= 0.0:
            ratio = math.inf
        else:
            ratio = ci.half_width / allowed
        metric_cis[k] = ci
        ratios[k] = ratio
        ok_flags.append(ci.half_width <= allowed)

    worst_metric = max(ratios, key=lambda name: ratios[name])
    worst_ratio = ratios[worst_metric]
    converged = (n >= n_min_val) and all(ok_flags)
    return SequentialStopStatus(
        converged=converged,
        n=n,
        n_min=n_min_val,
        alpha=alpha_val,
        alpha_adj=alpha_adj,
        rel_tol=rel_tol_val,
        abs_tols=resolved_abs_tols,
        worst_metric=worst_metric,
        worst_ratio=worst_ratio,
        metric_cis=metric_cis,
        ratios=ratios,
    )


@dataclass(frozen=True)
class BootstrapCI:
    """Cluster-bootstrap percentile confidence interval for a pooled quantile."""

    q: float
    estimate: float
    ci_low: float
    ci_high: float
    se: float
    n_reps: int
    n_boot: int
    alpha: float = 0.05


def cluster_bootstrap_quantile_ci(
    samples_by_rep: Sequence[Sequence[float]],
    q: float,
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> BootstrapCI:
    """Compute a cluster-bootstrap percentile CI by resampling whole replications."""
    if isinstance(q, bool):
        raise ValueError(f"q must be a float in [0, 1], got {q!r}")
    q_val = float(q)
    if not math.isfinite(q_val) or not (0.0 <= q_val <= 1.0):
        raise ValueError(f"q must be finite and in [0, 1], got {q!r}")
    if isinstance(n_boot, bool) or int(n_boot) < 1:
        raise ValueError(f"n_boot must be an integer >= 1, got {n_boot!r}")
    boot_count = int(n_boot)
    alpha_val = _check_alpha(alpha)

    non_empty: list[np.ndarray] = []
    for idx, rep_samples in enumerate(samples_by_rep):
        arr = _to_1d_finite_array(rep_samples, name=f"samples_by_rep[{idx}]")
        if arr.size > 0:
            non_empty.append(arr)

    n_reps = len(non_empty)
    if n_reps == 0:
        return BootstrapCI(
            q=q_val,
            estimate=0.0,
            ci_low=0.0,
            ci_high=0.0,
            se=0.0,
            n_reps=0,
            n_boot=boot_count,
            alpha=alpha_val,
        )
    if n_reps == 1:
        est = float(np.quantile(non_empty[0], q_val))
        return BootstrapCI(
            q=q_val,
            estimate=est,
            ci_low=est,
            ci_high=est,
            se=0.0,
            n_reps=1,
            n_boot=boot_count,
            alpha=alpha_val,
        )

    pooled = np.concatenate(non_empty)
    estimate = float(np.quantile(pooled, q_val))

    rng = np.random.default_rng(seed)
    boot_estimates = np.empty(boot_count, dtype=float)
    for b in range(boot_count):
        chosen = rng.integers(0, n_reps, size=n_reps)
        boot_sample = np.concatenate([non_empty[int(i)] for i in chosen])
        boot_estimates[b] = float(np.quantile(boot_sample, q_val))

    ci_low = float(np.quantile(boot_estimates, alpha_val / 2.0))
    ci_high = float(np.quantile(boot_estimates, 1.0 - alpha_val / 2.0))
    se = float(np.std(boot_estimates, ddof=1)) if boot_count >= 2 else 0.0
    return BootstrapCI(
        q=q_val,
        estimate=estimate,
        ci_low=ci_low,
        ci_high=ci_high,
        se=se,
        n_reps=n_reps,
        n_boot=boot_count,
        alpha=alpha_val,
    )


@dataclass(frozen=True)
class PairedComparisonResult:
    """Paired CRN comparison (Student-t CI/test + Wilcoxon signed-rank test) on ``x_a - x_b``."""

    n: int
    mean_a: float
    mean_b: float
    mean_diff: float
    std_diff: float
    se_diff: float
    ci_low: float
    ci_high: float
    t_stat: float
    t_pvalue: float
    wilcoxon_stat: float
    wilcoxon_pvalue: float
    alpha: float = 0.05


def paired_crn_comparison(
    x_a: Sequence[float],
    x_b: Sequence[float],
    *,
    alpha: float = 0.05,
) -> PairedComparisonResult:
    """Run paired t-test and Wilcoxon signed-rank test on CRN differences ``x_a - x_b``."""
    alpha_val = _check_alpha(alpha)
    arr_a = _to_1d_finite_array(x_a, name="x_a")
    arr_b = _to_1d_finite_array(x_b, name="x_b")
    if arr_a.size != arr_b.size:
        raise ValueError(
            f"x_a and x_b must have equal length, got {arr_a.size} and {arr_b.size}"
        )

    n = int(arr_a.size)
    if n == 0:
        return PairedComparisonResult(
            n=0,
            mean_a=0.0,
            mean_b=0.0,
            mean_diff=0.0,
            std_diff=0.0,
            se_diff=0.0,
            ci_low=0.0,
            ci_high=0.0,
            t_stat=0.0,
            t_pvalue=1.0,
            wilcoxon_stat=0.0,
            wilcoxon_pvalue=1.0,
            alpha=alpha_val,
        )

    d = arr_a - arr_b
    mean_a = float(np.mean(arr_a))
    mean_b = float(np.mean(arr_b))
    if n == 1:
        diff_val = float(d[0])
        return PairedComparisonResult(
            n=1,
            mean_a=mean_a,
            mean_b=mean_b,
            mean_diff=diff_val,
            std_diff=0.0,
            se_diff=0.0,
            ci_low=diff_val,
            ci_high=diff_val,
            t_stat=0.0,
            t_pvalue=1.0,
            wilcoxon_stat=0.0,
            wilcoxon_pvalue=1.0,
            alpha=alpha_val,
        )

    ci = compute_student_ci(d, alpha=alpha_val)
    if bool(np.all(d == 0.0)):
        t_stat = 0.0
        t_pvalue = 1.0
        w_stat = 0.0
        w_pvalue = 1.0
    else:
        if ci.se == 0.0:
            t_stat = math.copysign(math.inf, ci.mean)
            t_pvalue = 0.0
        else:
            t_res = scipy_stats.ttest_1samp(d, popmean=0.0)
            t_stat = float(t_res.statistic)
            t_pvalue = float(t_res.pvalue)
        w_res = scipy_stats.wilcoxon(d)
        w_stat = float(w_res.statistic)
        w_pvalue = float(w_res.pvalue)

    return PairedComparisonResult(
        n=n,
        mean_a=mean_a,
        mean_b=mean_b,
        mean_diff=ci.mean,
        std_diff=ci.std,
        se_diff=ci.se,
        ci_low=ci.ci_low,
        ci_high=ci.ci_high,
        t_stat=t_stat,
        t_pvalue=t_pvalue,
        wilcoxon_stat=w_stat,
        wilcoxon_pvalue=w_pvalue,
        alpha=alpha_val,
    )


@dataclass(frozen=True)
class TimeProfileBand:
    """Time-of-day binned profile with per-bin Student-t confidence bands."""

    bin_starts_sec: list[float]
    bin_ends_sec: list[float]
    mean: list[float]
    std: list[float]
    ci_low: list[float]
    ci_high: list[float]
    n_reps: int
    alpha: float = 0.05


def aggregate_time_profiles(
    profiles_by_rep: Sequence[Sequence[float]],
    bin_starts_sec: Sequence[float],
    bin_ends_sec: Sequence[float],
    *,
    alpha: float = 0.05,
) -> TimeProfileBand:
    """Aggregate per-replication binned profiles into a ``TimeProfileBand``."""
    alpha_val = _check_alpha(alpha)
    starts_arr = _to_1d_finite_array(bin_starts_sec, name="bin_starts_sec")
    ends_arr = _to_1d_finite_array(bin_ends_sec, name="bin_ends_sec")
    if starts_arr.size != ends_arr.size:
        raise ValueError(
            f"bin_starts_sec and bin_ends_sec must have equal length, got {starts_arr.size} and {ends_arr.size}"
        )

    starts = [float(x) for x in starts_arr]
    ends = [float(x) for x in ends_arr]
    n_bins = len(starts)
    n_reps = len(profiles_by_rep)
    if n_reps == 0:
        return TimeProfileBand(
            bin_starts_sec=starts,
            bin_ends_sec=ends,
            mean=[0.0] * n_bins,
            std=[0.0] * n_bins,
            ci_low=[0.0] * n_bins,
            ci_high=[0.0] * n_bins,
            n_reps=0,
            alpha=alpha_val,
        )

    rows: list[np.ndarray] = []
    for idx, prof in enumerate(profiles_by_rep):
        arr = _to_1d_finite_array(prof, name=f"profiles_by_rep[{idx}]")
        if arr.size != n_bins:
            raise ValueError(
                f"profiles_by_rep[{idx}] has length {arr.size}, expected {n_bins}"
            )
        rows.append(arr)

    mat = np.vstack(rows) if n_bins > 0 else np.empty((n_reps, 0), dtype=float)
    means: list[float] = []
    stds: list[float] = []
    lows: list[float] = []
    highs: list[float] = []
    for b in range(n_bins):
        ci = compute_student_ci(mat[:, b], alpha=alpha_val)
        means.append(ci.mean)
        stds.append(ci.std)
        lows.append(ci.ci_low)
        highs.append(ci.ci_high)

    return TimeProfileBand(
        bin_starts_sec=starts,
        bin_ends_sec=ends,
        mean=means,
        std=stds,
        ci_low=lows,
        ci_high=highs,
        n_reps=n_reps,
        alpha=alpha_val,
    )


def aggregate_rho_profiles(
    results: Sequence[RunResult],
    *,
    alpha: float = 0.05,
) -> TimeProfileBand:
    """Aggregate ``RunResult.rho_profile_sim`` utilization profiles across replications."""
    alpha_val = _check_alpha(alpha)
    if not results:
        return TimeProfileBand(
            bin_starts_sec=[],
            bin_ends_sec=[],
            mean=[],
            std=[],
            ci_low=[],
            ci_high=[],
            n_reps=0,
            alpha=alpha_val,
        )

    ref_bins = results[0].rho_profile_sim
    bin_starts = [float(b["start_sec"]) for b in ref_bins]
    bin_ends = [float(b["end_sec"]) for b in ref_bins]
    n_bins = len(ref_bins)

    profiles: list[list[float]] = []
    for rep_idx, res in enumerate(results):
        prof = res.rho_profile_sim
        if len(prof) != n_bins:
            raise ValueError(
                f"results[{rep_idx}].rho_profile_sim has {len(prof)} bins, expected {n_bins}"
            )
        for b_idx, b in enumerate(prof):
            if (
                abs(float(b["start_sec"]) - bin_starts[b_idx]) > 1e-9
                or abs(float(b["end_sec"]) - bin_ends[b_idx]) > 1e-9
            ):
                raise ValueError(
                    f"results[{rep_idx}].rho_profile_sim bin {b_idx} boundaries mismatch"
                )
        profiles.append([float(b["utilization"]) for b in prof])

    return aggregate_time_profiles(profiles, bin_starts, bin_ends, alpha=alpha_val)


@dataclass(frozen=True)
class ScenarioResultSummary:
    """Aggregated multi-replication KPIs, bootstrap quantiles, and rho(t) confidence band."""

    n_reps: int
    metrics: dict[str, ConfidenceInterval]
    wq1_quantiles: dict[str, BootstrapCI]
    t_sys_quantiles: dict[str, BootstrapCI]
    rho_band: TimeProfileBand


def extract_run_metric(
    res: RunResult,
    metric_name: str,
    *,
    sl_tau: float | None = None,
) -> float:
    """Extract a scalar KPI from a ``RunResult`` (supports ``sl``, ``sl_served``, and numeric fields)."""
    if metric_name == "sl":
        return float(res.sl(sl_tau))
    if metric_name == "sl_served":
        return float(res.sl_served(sl_tau))
    if not hasattr(res, metric_name):
        raise ValueError(f"Unknown RunResult metric: {metric_name!r}")
    val = getattr(res, metric_name)
    if callable(val) or isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
        raise ValueError(
            f"RunResult.{metric_name} is not a scalar numeric metric (got {type(val).__name__})"
        )
    return _check_finite(metric_name, float(val))


def aggregate_run_results(
    results: Sequence[RunResult],
    *,
    alpha: float = 0.05,
    sl_tau: float | None = None,
    bootstrap_seed: int = 42,
    n_boot: int = 500,
) -> ScenarioResultSummary:
    """Aggregate a sequence of ``RunResult`` replications into ``ScenarioResultSummary``."""
    alpha_val = _check_alpha(alpha)
    if sl_tau is not None:
        _check_non_negative("sl_tau", sl_tau)

    metrics: dict[str, ConfidenceInterval] = {}
    for name in SUMMARY_KPI_NAMES:
        vals = [extract_run_metric(r, name, sl_tau=sl_tau) for r in results]
        metrics[name] = compute_student_ci(vals, alpha=alpha_val)

    quantile_specs = (("p90", 0.90), ("p95", 0.95), ("p99", 0.99))
    wq1_samples = [r.wq1_served_list for r in results]
    t_sys_samples = [r.t_sys_list for r in results]

    wq1_quantiles = {
        label: cluster_bootstrap_quantile_ci(
            wq1_samples,
            q,
            n_boot=n_boot,
            alpha=alpha_val,
            seed=bootstrap_seed,
        )
        for label, q in quantile_specs
    }
    t_sys_quantiles = {
        label: cluster_bootstrap_quantile_ci(
            t_sys_samples,
            q,
            n_boot=n_boot,
            alpha=alpha_val,
            seed=bootstrap_seed,
        )
        for label, q in quantile_specs
    }
    rho_band = aggregate_rho_profiles(results, alpha=alpha_val)

    return ScenarioResultSummary(
        n_reps=len(results),
        metrics=metrics,
        wq1_quantiles=wq1_quantiles,
        t_sys_quantiles=t_sys_quantiles,
        rho_band=rho_band,
    )


__all__ = [
    "AVAILABLE_SHIFT_STATES",
    "BUSY_EMPLOYEE_STATES",
    "BootstrapCI",
    "ConfidenceInterval",
    "DEFAULT_COST_C_L",
    "DEFAULT_COST_C_WAIT",
    "DEFAULT_COST_C_W",
    "PairedComparisonResult",
    "RunResult",
    "SUMMARY_KPI_NAMES",
    "ScenarioResultSummary",
    "SequentialStopStatus",
    "StatsCollector",
    "TimeProfileBand",
    "TimeWeightedAccumulator",
    "aggregate_rho_profiles",
    "aggregate_run_results",
    "aggregate_time_profiles",
    "cluster_bootstrap_quantile_ci",
    "compute_student_ci",
    "evaluate_sequential_stopping",
    "extract_run_metric",
    "paired_crn_comparison",
]
