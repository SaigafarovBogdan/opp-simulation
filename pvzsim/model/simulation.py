"""SimPy simulation builder for PVZ modes (Mode A and Mode B logistics contour)."""

from __future__ import annotations

import math
from collections.abc import Callable, Generator, Sequence
from typing import Any

import numpy as np
import simpy

from pvzsim.core.arrivals import daily_rates, nhpp_by_inversion
from pvzsim.core.distributions import DistributionSampler, effective_moments, make_sampler
from pvzsim.core.rng import make_rng
from pvzsim.core.stats import BUSY_EMPLOYEE_STATES, RunResult, StatsCollector
from pvzsim.model.config import SECONDS_PER_DAY, FlightSchedule, ScenarioConfig
from pvzsim.model.entities import Customer, Order, Parcel, Shipment, Step, Task
from pvzsim.model.staff import StaffPool
from pvzsim.model.storage import Storage, StorageItem
from pvzsim.runtime.trace import TraceLogger


def _sample_discrete_pmf(pmf: dict[int, float], rng: np.random.Generator) -> int:
    """Sample an integer key from a discrete probability mass function."""
    if not pmf:
        return 1
    keys = sorted(pmf.keys())
    weights = np.asarray([max(0.0, float(pmf[k])) for k in keys], dtype=float)
    total = float(np.sum(weights))
    if total <= 0.0:
        return int(keys[0])
    probs = weights / total
    idx = int(rng.choice(len(keys), p=probs))
    return int(keys[idx])


def _sample_tod_from_profile_u(
    breaks_sec: Sequence[float],
    rates_per_sec: Sequence[float],
    win_low: float,
    win_high: float,
    u: float,
) -> float:
    """Deterministically invert truncated piecewise-constant rate profile on ``[win_low, win_high)``."""
    lo = float(win_low)
    hi = float(win_high)
    if hi <= lo:
        return lo
    u_clamped = min(1.0 - 1e-12, max(0.0, float(u)))

    segs: list[tuple[float, float, float]] = []
    total_mass = 0.0
    for b0_raw, b1_raw, r_raw in zip(breaks_sec[:-1], breaks_sec[1:], rates_per_sec):
        a = max(lo, float(b0_raw))
        b = min(hi, float(b1_raw))
        r = max(0.0, float(r_raw))
        if b > a and r > 0.0:
            mass = r * (b - a)
            segs.append((a, b, mass))
            total_mass += mass

    if total_mass <= 0.0 or not segs:
        val = lo + u_clamped * (hi - lo)
        return min(val, math.nextafter(hi, lo))

    target = u_clamped * total_mass
    cum = 0.0
    n_segs = len(segs)
    for idx, (a, b, mass) in enumerate(segs):
        if cum + mass >= target or idx == n_segs - 1:
            frac = min(1.0, max(0.0, (target - cum) / mass)) if mass > 0.0 else 0.0
            val = a + frac * (b - a)
            return min(max(val, lo), math.nextafter(hi, lo))
        cum += mass
    return min(lo, math.nextafter(hi, lo))


def _compute_balk_prob(queue_len: int, k_q: int, balk_gamma: float) -> float:
    """Compute entry balking probability p_balk(L_q) from SMO.md section 2.4."""
    if k_q <= 0 or queue_len >= k_q:
        return 1.0
    if queue_len <= 0:
        return 0.0
    ratio = float(queue_len) / float(k_q)
    if math.isinf(balk_gamma):
        return 0.0
    if balk_gamma == 0.0:
        return 1.0
    try:
        val = ratio ** float(balk_gamma)
    except OverflowError:
        return 0.0
    return float(min(1.0, max(0.0, val)))


class ModeASimulation:
    """Exogenous Mode A (`exogenous_A`) SimPy assembly using `StaffPool` (FIFO)."""

    def __init__(
        self,
        env: simpy.Environment,
        config: ScenarioConfig,
        *,
        seed: int = 42,
        rep: int = 0,
        trace_logger: TraceLogger | None = None,
        sl_threshold_sec: float = 300.0,
        arrival_times: Sequence[float] | None = None,
        deterministic_rate_per_sec: float | None = None,
    ) -> None:
        self.env: simpy.Environment = env
        self.config: ScenarioConfig = config
        self.seed: int = int(seed)
        self.rep: int = int(rep)
        self.trace_logger: TraceLogger = (
            trace_logger if trace_logger is not None else TraceLogger(level="off")
        )
        self.sl_threshold_sec: float = float(sl_threshold_sec)
        self._explicit_arrival_times: Sequence[float] | None = arrival_times
        self._deterministic_rate_per_sec: float | None = deterministic_rate_per_sec

        self.horizon_sec: float = float(config.general.horizon_days) * SECONDS_PER_DAY
        self.warmup_end: float = min(
            self.horizon_sec,
            max(0.0, float(config.general.warmup_days) * SECONDS_PER_DAY),
        )
        self.round_the_clock: bool = bool(config.general.round_the_clock)

        self.stats: StatsCollector = StatsCollector(t_start=0.0, warmup_end=self.warmup_end)
        self.pool: StaffPool = StaffPool(
            env=env,
            staff_cfg=config.staff,
            trace_logger=self.trace_logger,
            round_the_clock=self.round_the_clock,
            horizon_sec=self.horizon_sec,
            on_task_wait=self._on_task_wait,
        )
        self.fitting_rooms: simpy.Resource | None = (
            simpy.Resource(env, capacity=int(config.staff.c_fitting))
            if int(config.staff.c_fitting) > 0
            else None
        )

        # Precompile distribution samplers once per replication
        ops = config.operations
        self._sam_identify: DistributionSampler = make_sampler(ops.identify)
        self._sam_search: DistributionSampler = make_sampler(ops.search)
        self._sam_handover: DistributionSampler = make_sampler(ops.handover)
        self._sam_fitting: DistributionSampler = make_sampler(ops.fitting)
        self._sam_return: DistributionSampler = make_sampler(ops.return_process)
        self._sam_q_patience: DistributionSampler = make_sampler(config.customer.queue_patience)
        self._sam_d_patience: DistributionSampler = make_sampler(config.customer.delivery_patience)

        self.is_open: bool = self.round_the_clock
        self._staff_warmup_snapshot: dict[str, float] | None = None
        self._active_watchers: dict[str, simpy.Event] = {}

        # Overtime tracking per operational day (for serve_queued)
        self._current_close_t: float | None = None
        self._current_day_max_work_end: float = 0.0

        # Arrival schedule & customer registry
        self._arrival_schedule: list[float] = self._build_arrival_schedule()
        self.customers: list[Customer] = []

        # Launch SimPy processes
        if self.warmup_end > 0.0 and self.warmup_end < self.horizon_sec:
            self.env.process(self._warmup_snapshot_proc())
        if not self.round_the_clock:
            self.env.process(self._clock_proc())
        self.env.process(self._customer_arrival_proc())

    def _on_task_wait(self, task: Task, wait_sec: float) -> None:
        self.stats.record_queue_deq(float(self.env.now), task.task_id)

    def _build_arrival_schedule(self) -> list[float]:
        """Generate or validate sorted arrival timestamps in [0, horizon_sec)."""
        if self._explicit_arrival_times is not None:
            times = sorted(float(t) for t in self._explicit_arrival_times)
            return [t for t in times if 0.0 <= t < self.horizon_sec]

        if self._deterministic_rate_per_sec is not None:
            rate = float(self._deterministic_rate_per_sec)
            if rate <= 0.0:
                return []
            dt = 1.0 / rate
            out: list[float] = []
            if self.round_the_clock:
                t = 0.0
                while t < self.horizon_sec:
                    out.append(t)
                    t += dt
            else:
                n_days = max(1, math.ceil(self.config.general.horizon_days))
                for day_idx in range(n_days):
                    day_base = day_idx * SECONDS_PER_DAY
                    t = day_base + float(self.config.general.open_sec)
                    day_close = min(
                        self.horizon_sec, day_base + float(self.config.general.close_sec)
                    )
                    while t < day_close:
                        out.append(t)
                        t += dt
            return out

        arr_cfg = self.config.arrivals
        n_days = max(1, math.ceil(self.config.general.horizon_days))
        n_weekdays = len(arr_cfg.weekday_mults)
        all_chunks: list[np.ndarray] = []

        for day_idx in range(n_days):
            rng_arr = make_rng(self.seed, self.rep, "arrivals", day_idx)
            rng_cox = (
                make_rng(self.seed, self.rep, "cox", day_idx)
                if arr_cfg.cox_cv > 0.0
                else None
            )
            wd_idx = (day_idx % n_weekdays) if n_weekdays > 0 else 0
            rates, _ = daily_rates(
                arr_cfg,
                day_idx,
                kind="visit",
                rng_cox=rng_cox,
                weekday_index=wd_idx,
            )
            local_times = nhpp_by_inversion(arr_cfg.breaks_sec, rates, rng_arr)
            if local_times.size == 0:
                continue
            day_times = local_times + float(day_idx) * SECONDS_PER_DAY
            if not self.round_the_clock:
                open_t = float(day_idx) * SECONDS_PER_DAY + float(self.config.general.open_sec)
                close_t = float(day_idx) * SECONDS_PER_DAY + float(self.config.general.close_sec)
                day_times = day_times[(day_times >= open_t) & (day_times < close_t)]
            if day_times.size > 0:
                all_chunks.append(day_times)

        if not all_chunks:
            return []
        merged = np.concatenate(all_chunks)
        merged = merged[(merged >= 0.0) & (merged < self.horizon_sec)]
        merged.sort()
        return [float(t) for t in merged]

    def _warmup_snapshot_proc(self) -> Generator[simpy.Event, Any, None]:
        yield self.env.timeout(self.warmup_end)
        snap = self.pool.get_staff_stats(self.warmup_end)
        self._staff_warmup_snapshot = dict(snap["time_by_state"])

    def _flush_day_overtime(self) -> None:
        if (
            self._current_close_t is not None
            and self.config.general.close_policy == "serve_queued"
            and self._current_day_max_work_end > self._current_close_t
        ):
            self.stats.record_overtime(
                self._current_day_max_work_end, self._current_close_t
            )
        self._current_close_t = None
        self._current_day_max_work_end = 0.0

    def _clock_proc(self) -> Generator[simpy.Event, Any, None]:
        n_days = max(1, math.ceil(self.config.general.horizon_days))
        open_sec = float(self.config.general.open_sec)
        close_sec = float(self.config.general.close_sec)
        hard_close = self.config.general.close_policy == "hard_close"

        for day_idx in range(n_days):
            day_base = float(day_idx) * SECONDS_PER_DAY
            open_t = day_base + open_sec
            close_t = day_base + close_sec

            if open_t >= self.horizon_sec:
                break
            now = float(self.env.now)
            if open_t > now:
                yield self.env.timeout(open_t - now)

            # Flush any overtime accumulated after previous day's CLOSE before opening
            self._flush_day_overtime()

            open_now = float(self.env.now)
            self.is_open = True
            self.pool.open_now(open_now)
            self.trace_logger.log(
                open_now,
                "signal",
                "CLOCK",
                "entrance",
                {"signal": "OPEN", "day": day_idx},
            )

            if close_t >= self.horizon_sec:
                break
            if close_t > open_now:
                yield self.env.timeout(close_t - open_now)

            close_now = float(self.env.now)
            self.is_open = False
            self._current_close_t = close_now
            self._current_day_max_work_end = close_now

            cancelled_tasks = self.pool.close_now(close_now, hard_close=hard_close)
            self.trace_logger.log(
                close_now,
                "signal",
                "CLOCK",
                "entrance",
                {
                    "signal": "CLOSE",
                    "day": day_idx,
                    "close_policy": self.config.general.close_policy,
                    "cancelled_count": len(cancelled_tasks),
                },
            )

            for task in cancelled_tasks:
                cust = task.entity
                watcher_ev = self._active_watchers.pop(task.task_id, None)
                if watcher_ev is not None and not watcher_ev.triggered:
                    watcher_ev.succeed()
                if isinstance(cust, Customer) and cust.can_trigger("hard_close"):
                    cust.transition("hard_close", close_now, station="queue")
                    cust.t_exit = close_now
                    self.stats.record_left_at_close(close_now, cust.entity_id)
                    self.trace_logger.log(
                        close_now,
                        "end",
                        cust.entity_id,
                        "queue",
                        {"outcome": "LEFT_AT_CLOSE"},
                    )

    def _sample_customer(self, idx: int, arrival_time: float) -> tuple[Customer, float]:
        """Sample all random attributes of customer `idx` strictly at arrival (CRN)."""
        rng_cust = make_rng(self.seed, self.rep, "customer", idx)
        arr_cfg = self.config.arrivals
        cust_cfg = self.config.customer

        n_parcels = _sample_discrete_pmf(arr_cfg.parcels_per_order_pmf, rng_cust)
        is_return_only = bool(float(rng_cust.random()) < arr_cfg.return_only_share)

        d_identify = float(self._sam_identify.sample(rng_cust))
        d_search = float(self._sam_search.sample(rng_cust))
        d_handover = float(self._sam_handover.sample(rng_cust))
        d_fitting = float(self._sam_fitting.sample(rng_cust))
        d_return = float(self._sam_return.sample(rng_cust))
        patience_q = float(self._sam_q_patience.sample(rng_cust))
        patience_d = float(self._sam_d_patience.sample(rng_cust))

        wants_fitting = (not is_return_only) and bool(float(rng_cust.random()) < cust_cfg.p_fitting)
        will_refuse = (not is_return_only) and bool(float(rng_cust.random()) < cust_cfg.p_refusal)
        will_retry = bool(float(rng_cust.random()) < cust_cfg.p_retry)
        is_not_ready = (not is_return_only) and bool(float(rng_cust.random()) < arr_cfg.p_notready)
        u_balk = float(rng_cust.random())

        customer = Customer(
            customer_id=idx + 1,
            arrival_time=float(arrival_time),
            visit_type="return_only" if is_return_only else "pickup",
            n_parcels=n_parcels,
            service_durations={
                "identify": d_identify,
                "search": d_search,
                "handover": d_handover,
                "fitting": d_fitting,
                "return_process": d_return,
            },
            patience_queue=patience_q,
            patience_delivery=patience_d,
            wants_fitting=wants_fitting,
            will_refuse=will_refuse,
            will_retry=will_retry,
            is_not_ready=is_not_ready,
            trace_logger=self.trace_logger,
        )
        return customer, u_balk

    def _build_session_2_task(self, customer: Customer) -> Task:
        """Build the post-fitting counter session without duplicating Wq(2)."""
        durs = customer.service_durations
        prio = int(self.config.staff.class_priorities.get(0, 0))
        final = (
            Step("RETURN_PROCESS", durs["return_process"], safe_point_after=False)
            if customer.will_refuse
            else Step("HANDOVER", durs["handover"], safe_point_after=False)
        )
        task_id = f"T:{customer.customer_id}:2"

        def _on_start(t_obj: Task, now: float) -> None:
            customer.t_start_2 = now
            customer.transition("start_service_2", now, station="counter")
            self.stats.record_start_service_2(now, customer.entity_id, float(customer.t_enq_2))

        def _on_done(t_obj: Task, now: float) -> None:
            customer.t_end_2 = now
            customer.t_exit = now
            customer.transition(
                "complete_return" if customer.will_refuse else "complete_handover",
                now,
                station="counter",
            )
            wq1 = max(0.0, float(customer.t_start_1 or now) - customer.arrival_time)
            first_start = customer.t_start_1 if customer.t_start_1 is not None else now
            first_end = customer.t_end_1 if customer.t_end_1 is not None else first_start
            service_total = float(first_end - first_start) + float(
                customer.service_durations["fitting"]
            ) + t_obj.total_duration
            self.stats.record_served(
                now,
                customer.entity_id,
                t_arr=customer.arrival_time,
                wq1=wq1,
                service_total=service_total,
            )
            self.trace_logger.log(
                now,
                "end",
                customer.entity_id,
                "counter",
                {"outcome": "DONE", "service_total": service_total, "wq1": wq1},
            )

        return Task(
            task_id=task_id,
            kind="session_2",
            base_prio=prio,
            priority_class=0,
            steps=[final],
            entity=customer,
            on_start=_on_start,
            on_done=_on_done,
        )

    def _fitting_proc(self, customer: Customer) -> Generator[simpy.Event, Any, None]:
        """Run the fitting-room hold and enqueue the second staff session."""
        if self.fitting_rooms is None:
            raise RuntimeError("FittingRooms capacity is zero but a fitting was requested")
        request = self.fitting_rooms.request()
        acquired = False
        lock_task: Task | None = None
        try:
            if self.config.staff.lock_staff_on_fitting:
                lock_task = Task(
                    task_id=f"FITLOCK:{customer.customer_id}",
                    kind="session_1",
                    base_prio=int(self.config.staff.class_priorities.get(0, 0)),
                    priority_class=0,
                    steps=[Step("FITTING_LOCK", float(customer.service_durations["fitting"]))],
                    entity=None,
                )
                self.stats.record_queue_enq(float(self.env.now), lock_task.task_id)
                self.pool.enqueue(lock_task)
            yield request
            acquired = True
            start = float(self.env.now)
            if customer.can_trigger("start_fitting"):
                customer.transition("start_fitting", start, station="fitting")
            yield self.env.timeout(float(customer.service_durations["fitting"]))
            end = float(self.env.now)
            if customer.can_trigger("finish_fitting"):
                customer.transition("finish_fitting", end, station="fitting")
            customer.t_enq_2 = end
            task = self._build_session_2_task(customer)
            self.stats.record_queue_enq(end, task.task_id)
            self.pool.enqueue(task)
        finally:
            if acquired:
                self.fitting_rooms.release(request)
            elif not request.triggered:
                request.cancel()

    def _build_mode_a_task(self, customer: Customer) -> Task:
        durs = customer.service_durations
        prios = self.config.staff.class_priorities

        if customer.visit_type == "return_only":
            kind = "return_only"
            base_prio = int(prios.get(2, 2))
            steps = [
                Step("IDENTIFY", durs["identify"], safe_point_after=False),
                Step("RETURN_PROCESS", durs["return_process"], safe_point_after=False),
            ]
        elif customer.is_not_ready:
            # Stage 3 Mode A: exogenous NOT_READY discovers unavailability at counter 1
            # and leaves as LEFT_NOT_READY (full delivery wait + warehouse comes in Stage 8).
            kind = "session_1"
            base_prio = int(prios.get(1, 1))
            steps = [
                Step("IDENTIFY", durs["identify"], safe_point_after=False),
            ]
        else:
            kind = "session_1"
            base_prio = int(prios.get(1, 1))
            if customer.wants_fitting:
                steps = [
                    Step("IDENTIFY", durs["identify"], safe_point_after=False),
                    Step("SEARCH", durs["search"], safe_point_after=False),
                ]
            else:
                final_step = (
                    Step("RETURN_PROCESS", durs["return_process"], safe_point_after=False)
                    if customer.will_refuse
                    else Step("HANDOVER", durs["handover"], safe_point_after=False)
                )
                steps = [
                    Step("IDENTIFY", durs["identify"], safe_point_after=False),
                    Step("SEARCH", durs["search"], safe_point_after=False),
                    final_step,
                ]

        task_id = f"T:{customer.customer_id}:1"
        stop_watch = self.env.event()
        self._active_watchers[task_id] = stop_watch

        def _on_start(t_obj: Task, now: float) -> None:
            ev = self._active_watchers.pop(t_obj.task_id, None)
            if ev is not None and not ev.triggered:
                ev.succeed()
            customer.t_start_1 = now
            customer.transition("start_service_1", now, station="counter")
            self.stats.record_start_service_1(now, customer.entity_id, customer.arrival_time)

        def _on_done(t_obj: Task, now: float) -> None:
            customer.t_end_1 = now
            customer.t_exit = now
            if self._current_close_t is not None and now > self._current_day_max_work_end:
                self._current_day_max_work_end = now

            if customer.is_not_ready and customer.visit_type != "return_only":
                self.stats.record_not_ready_encounter(now, customer.entity_id)
                customer.transition("leave_not_ready", now, station="counter")
                self.stats.record_left_not_ready(now, customer.entity_id, will_retry=False)
                self.trace_logger.log(
                    now,
                    "end",
                    customer.entity_id,
                    "counter",
                    {"outcome": "LEFT_NOT_READY", "mode": "exogenous_A"},
                )
                return

            if customer.wants_fitting and customer.visit_type == "pickup" and not customer.is_not_ready:
                self.env.process(self._fitting_proc(customer))
                return

            fsm_event = (
                "complete_return"
                if (customer.visit_type == "return_only" or customer.will_refuse)
                else "complete_handover"
            )
            customer.transition(fsm_event, now, station="counter")
            wq1 = max(0.0, (customer.t_start_1 or now) - customer.arrival_time)
            service_total = t_obj.total_duration
            self.stats.record_served(
                now,
                customer.entity_id,
                t_arr=customer.arrival_time,
                wq1=wq1,
                service_total=service_total,
            )
            self.trace_logger.log(
                now,
                "end",
                customer.entity_id,
                "counter",
                {"outcome": "DONE", "service_total": service_total, "wq1": wq1},
            )

        return Task(
            task_id=task_id,
            kind=kind,
            base_prio=base_prio,
            priority_class=2 if customer.visit_type == "return_only" else 1,
            steps=steps,
            entity=customer,
            on_start=_on_start,
            on_done=_on_done,
        )

    def _renege_watcher(
        self,
        customer: Customer,
        task: Task,
        patience_sec: float,
    ) -> Generator[simpy.Event, Any, None]:
        stop_event = self._active_watchers.get(task.task_id)
        timeout_ev = self.env.timeout(patience_sec)
        if stop_event is not None:
            yield self.env.any_of([timeout_ev, stop_event])
        else:
            yield timeout_ev

        if stop_event is not None and stop_event.triggered:
            return

        now = float(self.env.now)
        if self.pool.cancel(task):
            self._active_watchers.pop(task.task_id, None)
            if customer.can_trigger("renege"):
                customer.transition("renege", now, station="queue")
            customer.t_exit = now
            self.stats.record_renege(now, customer.entity_id)
            self.trace_logger.log(
                now,
                "end",
                customer.entity_id,
                "queue",
                {"outcome": "ABANDONED_QUEUE"},
            )

    def _is_within_open_hours(self, now: float) -> bool:
        if self.round_the_clock:
            return True
        if self.is_open:
            return True
        day_idx = int(now // SECONDS_PER_DAY)
        tod = now - float(day_idx) * SECONDS_PER_DAY
        return float(self.config.general.open_sec) <= tod < float(self.config.general.close_sec)

    def _customer_arrival_proc(self) -> Generator[simpy.Event, Any, None]:
        for idx, t_arr in enumerate(self._arrival_schedule):
            now = float(self.env.now)
            if t_arr > now:
                yield self.env.timeout(t_arr - now)
            now = float(self.env.now)
            if not self._is_within_open_hours(now) or self.pool.is_zero_cap_break_active(now):
                continue

            customer, u_balk = self._sample_customer(idx, now)
            self.customers.append(customer)
            self.stats.record_arrival(now, customer.entity_id)
            self.trace_logger.log(
                now,
                "spawn",
                customer.entity_id,
                "entrance",
                {
                    "visit_type": customer.visit_type,
                    "n_parcels": customer.n_parcels,
                    "is_not_ready": customer.is_not_ready,
                },
            )

            q_len = self.pool.queue_len()
            p_balk = _compute_balk_prob(
                q_len,
                int(self.config.customer.K_q),
                float(self.config.customer.balk_gamma),
            )
            if u_balk < p_balk:
                customer.transition("balk", now, station="entrance")
                customer.t_exit = now
                self.stats.record_balk(now, customer.entity_id)
                self.trace_logger.log(
                    now,
                    "end",
                    customer.entity_id,
                    "entrance",
                    {"outcome": "BALKED", "queue_len": q_len, "p_balk": p_balk},
                )
                continue

            customer.transition("enqueue_1", now, station="queue")
            customer.t_enq_1 = now
            task = self._build_mode_a_task(customer)
            self.stats.record_queue_enq(now, task.task_id)
            self.pool.enqueue(task)

            if math.isfinite(customer.patience_queue):
                self.env.process(
                    self._renege_watcher(customer, task, float(customer.patience_queue))
                )

    def finalize(self) -> RunResult:
        """Finalize statistics, staff utilization, and Little's Law at `horizon_sec`."""
        t_end = float(self.env.now)
        self._flush_day_overtime()

        end_staff = self.pool.get_staff_stats(t_end)["time_by_state"]
        if self._staff_warmup_snapshot is not None:
            staff_in_window = {
                state: max(0.0, dur - self._staff_warmup_snapshot.get(state, 0.0))
                for state, dur in end_staff.items()
            }
        else:
            staff_in_window = dict(end_staff)

        return self.stats.finalize(
            t_end=t_end,
            seed=self.seed,
            rep=self.rep,
            trace_logger=self.trace_logger,
            sl_threshold_sec=self.sl_threshold_sec,
            staff_time_by_state=staff_in_window,
        )


class ShipmentScheduler:
    """Schedules daily inbound/outbound flights with CRN cancellation and delays."""

    def __init__(
        self,
        env: simpy.Environment,
        config: ScenarioConfig,
        storage: Storage,
        *,
        seed: int = 42,
        rep: int = 0,
        trace_logger: TraceLogger | None = None,
        on_inbound_arrived: Callable[[Shipment, float], None] | None = None,
        on_outbound_arrived: Callable[[Shipment, float], None] | None = None,
        auto_start: bool = True,
    ) -> None:
        self.env: simpy.Environment = env
        self.config: ScenarioConfig = config
        self.storage: Storage = storage
        self.seed: int = int(seed)
        self.rep: int = int(rep)
        self.trace_logger: TraceLogger = (
            trace_logger if trace_logger is not None else TraceLogger(level="off")
        )
        self.on_inbound_arrived: Callable[[Shipment, float], None] | None = on_inbound_arrived
        self.on_outbound_arrived: Callable[[Shipment, float], None] | None = on_outbound_arrived

        self.horizon_sec: float = float(config.general.horizon_days) * SECONDS_PER_DAY
        self._sam_delay: DistributionSampler = make_sampler(config.logistics.delay_dist)
        self._sam_unload: DistributionSampler = make_sampler(config.operations.unload)
        self._sam_outbound_prep: DistributionSampler = make_sampler(config.operations.outbound_prep)

        self.shipments: list[Shipment] = []
        self.shipments_by_id: dict[str, Shipment] = {}
        self.inbound_shipments: list[Shipment] = []
        self.outbound_shipments: list[Shipment] = []
        self._processes_started: bool = False

        self._build_schedule()
        if auto_start:
            self.start_processes()

    def _build_schedule(self) -> None:
        n_days = max(1, math.ceil(float(self.config.general.horizon_days)))
        log_cfg = self.config.logistics
        explicit_flights = list(log_cfg.flights)

        # Include daily outbound_arrival_sec unless an explicit outbound flight matches that exact time
        outbound_sec = float(log_cfg.outbound_arrival_sec)
        has_matching_outbound = any(
            fl.is_outbound and abs(float(fl.arrival_sec) - outbound_sec) <= 1e-6
            for fl in explicit_flights
        )

        raw_entries: list[tuple[float, bool, float, str, int, FlightSchedule]] = []
        for day_idx in range(n_days):
            day_base = float(day_idx) * SECONDS_PER_DAY
            day_flights = list(explicit_flights)
            if not has_matching_outbound:
                day_flights.append(
                    FlightSchedule(
                        flight_id="OUT",
                        arrival_sec=outbound_sec,
                        cutoff_sec=outbound_sec,
                        is_outbound=True,
                    )
                )
            for fl in day_flights:
                sched_arr = day_base + float(fl.arrival_sec)
                cutoff_t = day_base + float(fl.cutoff_sec)
                raw_entries.append(
                    (sched_arr, bool(fl.is_outbound), cutoff_t, str(fl.flight_id), day_idx, fl)
                )

        raw_entries.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        p_cancel = float(log_cfg.p_cancel)

        for idx, (sched_arr, is_out, cutoff_t, flight_id, day_idx, _fl) in enumerate(raw_entries):
            rng_ship = make_rng(self.seed, self.rep, "shipment", idx)
            u_cancel = float(rng_ship.random())
            is_cancelled = bool(u_cancel < p_cancel)
            delay_sec = max(0.0, float(self._sam_delay.sample(rng_ship)))
            unload_dur = max(0.0, float(self._sam_unload.sample(rng_ship)))
            outbound_prep_dur = max(0.0, float(self._sam_outbound_prep.sample(rng_ship)))

            base_id = f"{flight_id}:D{day_idx}"
            shipment_id = base_id if base_id not in self.shipments_by_id else f"{base_id}#{idx}"
            departure_t = min(cutoff_t, sched_arr)

            shipment = Shipment(
                shipment_id=shipment_id,
                scheduled_arrival=sched_arr,
                flight_id=flight_id,
                is_outbound=is_out,
                cutoff_time=cutoff_t,
                departure_time=departure_t,
                delay_sec=delay_sec,
                cancelled=is_cancelled,
                unload_duration=unload_dur,
                outbound_prep_duration=outbound_prep_dur,
                day_index=day_idx,
                shipment_index=idx,
                trace_logger=self.trace_logger,
            )
            self.shipments.append(shipment)
            self.shipments_by_id[shipment.shipment_id] = shipment
            if is_out:
                self.outbound_shipments.append(shipment)
            else:
                self.inbound_shipments.append(shipment)

        self.inbound_shipments.sort(
            key=lambda s: (s.cutoff_time, s.scheduled_arrival, s.shipment_index)
        )
        self.outbound_shipments.sort(key=lambda s: (s.scheduled_arrival, s.shipment_index))

    def start_processes(self) -> None:
        """Start SimPy lifecycle processes for all scheduled shipments."""
        if self._processes_started:
            return
        self._processes_started = True
        for shipment in self.shipments:
            self.env.process(self._run_shipment(shipment))

    def assign_order(self, order: Order, now: float) -> Shipment | None:
        """Assign an order created at `now` to the earliest planned inbound flight with `cutoff_t >= now`."""
        now_f = float(now)
        for shipment in self.inbound_shipments:
            if shipment.state == "SCHEDULED" and shipment.cutoff_time >= now_f - 1e-12:
                order.shipment_id = shipment.shipment_id
                for parcel in order.parcels:
                    parcel.shipment_id = shipment.shipment_id
                shipment.order_ids.append(order.order_id)
                return shipment
        order.shipment_id = None
        for parcel in order.parcels:
            parcel.shipment_id = None
        return None

    def find_next_non_cancelled_inbound(self, after_shipment: Shipment) -> Shipment | None:
        """Find the earliest non-cancelled inbound shipment scheduled after `after_shipment`."""
        after_key = (
            after_shipment.cutoff_time,
            after_shipment.scheduled_arrival,
            after_shipment.shipment_index,
        )
        for cand in self.inbound_shipments:
            cand_key = (cand.cutoff_time, cand.scheduled_arrival, cand.shipment_index)
            if cand is after_shipment or cand_key <= after_key:
                continue
            if not cand.cancelled and cand.state == "SCHEDULED":
                return cand
        return None

    def _transfer_cancelled_orders(self, cancelled_shipment: Shipment) -> Shipment | None:
        if cancelled_shipment.is_outbound or not cancelled_shipment.order_ids:
            return None
        next_ship = self.find_next_non_cancelled_inbound(cancelled_shipment)
        moved_ids = list(cancelled_shipment.order_ids)
        cancelled_shipment.order_ids.clear()
        for oid in moved_ids:
            order = self.storage.orders.get(oid)
            if order is None:
                continue
            if next_ship is not None:
                order.shipment_id = next_ship.shipment_id
                for parcel in order.parcels:
                    parcel.shipment_id = next_ship.shipment_id
                next_ship.order_ids.append(oid)
            else:
                order.shipment_id = None
                for parcel in order.parcels:
                    parcel.shipment_id = None
        return next_ship

    def _run_shipment(self, shipment: Shipment) -> Generator[simpy.Event, Any, None]:
        now = float(self.env.now)
        if shipment.departure_time > now:
            yield self.env.timeout(shipment.departure_time - now)

        now = float(self.env.now)
        if shipment.cancelled:
            if shipment.can_trigger("cancel"):
                shipment.transition("cancel", now, station="dock")
            self._transfer_cancelled_orders(shipment)
            return

        shipment.transition("depart", now, station="dock")

        if shipment.scheduled_arrival > now:
            yield self.env.timeout(shipment.scheduled_arrival - now)

        now = float(self.env.now)
        if shipment.delay_sec > 0.0:
            shipment.transition(
                "delay",
                now,
                station="dock",
                meta={"delay_sec": shipment.delay_sec},
            )
            yield self.env.timeout(shipment.delay_sec)
            now = float(self.env.now)

        shipment.actual_arrival = now
        shipment.transition("arrive", now, station="dock", meta={"actual_arrival": now})
        if not shipment.is_outbound:
            if self.on_inbound_arrived is not None:
                self.on_inbound_arrived(shipment, now)
        else:
            if self.on_outbound_arrived is not None:
                self.on_outbound_arrived(shipment, now)


class OrderGenerator:
    """NHPP + Cox order stream generator with per-order CRN attribute sampling."""

    def __init__(
        self,
        env: simpy.Environment,
        config: ScenarioConfig,
        storage: Storage,
        scheduler: ShipmentScheduler,
        *,
        seed: int = 42,
        rep: int = 0,
        trace_logger: TraceLogger | None = None,
        order_times: Sequence[float] | None = None,
        on_order_created: Callable[[Order, Shipment | None, float], None] | None = None,
        auto_start: bool = True,
    ) -> None:
        self.env: simpy.Environment = env
        self.config: ScenarioConfig = config
        self.storage: Storage = storage
        self.scheduler: ShipmentScheduler = scheduler
        self.seed: int = int(seed)
        self.rep: int = int(rep)
        self.trace_logger: TraceLogger = (
            trace_logger if trace_logger is not None else TraceLogger(level="off")
        )
        self._explicit_order_times: Sequence[float] | None = order_times
        self.on_order_created: Callable[[Order, Shipment | None, float], None] | None = on_order_created

        self.horizon_sec: float = float(config.general.horizon_days) * SECONDS_PER_DAY
        self._sam_scan: DistributionSampler = make_sampler(config.operations.scan)
        self._sam_shelve: DistributionSampler = make_sampler(config.operations.shelve)

        self.order_schedule: list[float] = self._build_order_schedule()
        self.orders: list[Order] = []
        self._started: bool = False

        if auto_start:
            self.start()

    def _build_order_schedule(self) -> list[float]:
        if self._explicit_order_times is not None:
            times = sorted(float(t) for t in self._explicit_order_times)
            return [t for t in times if 0.0 <= t < self.horizon_sec]

        arr_cfg = self.config.arrivals
        n_days = max(1, math.ceil(float(self.config.general.horizon_days)))
        n_weekdays = len(arr_cfg.weekday_mults)
        chunks: list[np.ndarray] = []

        for day_idx in range(n_days):
            rng_orders = make_rng(self.seed, self.rep, "orders", day_idx)
            rng_cox = (
                make_rng(self.seed, self.rep, "cox", day_idx)
                if arr_cfg.cox_cv > 0.0
                else None
            )
            wd_idx = (day_idx % n_weekdays) if n_weekdays > 0 else 0
            rates, _ = daily_rates(
                arr_cfg,
                day_idx,
                kind="order",
                rng_cox=rng_cox,
                weekday_index=wd_idx,
            )
            local_times = nhpp_by_inversion(arr_cfg.breaks_sec, rates, rng_orders)
            if local_times.size == 0:
                continue
            day_times = local_times + float(day_idx) * SECONDS_PER_DAY
            chunks.append(day_times)

        if not chunks:
            return []
        merged = np.concatenate(chunks)
        merged = merged[(merged >= 0.0) & (merged < self.horizon_sec)]
        merged.sort()
        return [float(t) for t in merged]

    def _sample_order(self, idx: int, created_at: float) -> Order:
        """Sample all attributes for order `idx` strictly at creation (CRN)."""
        rng_ord = make_rng(self.seed, self.rep, "order", idx)
        parcel_count = max(
            1, _sample_discrete_pmf(self.config.arrivals.parcels_per_order_pmf, rng_ord)
        )
        order_id = str(idx + 1)

        parcels: list[Parcel] = []
        for j in range(1, parcel_count + 1):
            scan_dur = max(0.0, float(self._sam_scan.sample(rng_ord)))
            shelve_dur = max(0.0, float(self._sam_shelve.sample(rng_ord)))
            parcels.append(
                Parcel(
                    parcel_id=f"{order_id}-{j}",
                    order_id=order_id,
                    created_at=float(created_at),
                    ready_event=self.env.event(),
                    scan_duration=scan_dur,
                    shelve_duration=shelve_dur,
                    trace_logger=self.trace_logger,
                )
            )

        return Order(
            order_id=order_id,
            parcel_count=parcel_count,
            created_at=float(created_at),
            ready_event=self.env.event(),
            order_index=idx,
            parcels=parcels,
            trace_logger=self.trace_logger,
        )

    def start(self) -> None:
        """Start the SimPy order generation process."""
        if self._started:
            return
        self._started = True
        self.env.process(self._run())

    def _run(self) -> Generator[simpy.Event, Any, None]:
        for idx, t_ord in enumerate(self.order_schedule):
            now = float(self.env.now)
            if t_ord > now:
                yield self.env.timeout(t_ord - now)
            now = float(self.env.now)
            order = self._sample_order(idx, now)
            self.orders.append(order)
            self.storage.register_order(order)
            self.trace_logger.log(
                now,
                "spawn",
                order.entity_id,
                "dock",
                {"parcel_count": order.parcel_count, "order_index": idx},
            )
            assigned = self.scheduler.assign_order(order, now)
            if self.on_order_created is not None:
                self.on_order_created(order, assigned, now)


class LogisticsController:
    """Coordinates dock receiving, shelving (with BLOCK deadlock guard), expiry, and carry-over."""

    def __init__(
        self,
        env: simpy.Environment,
        config: ScenarioConfig,
        storage: Storage,
        pool: StaffPool,
        scheduler: ShipmentScheduler,
        *,
        seed: int = 42,
        rep: int = 0,
        trace_logger: TraceLogger | None = None,
        seed_initial_stock: bool = True,
        is_open: bool = True,
        on_stock_change: Callable[[float], None] | None = None,
        on_units_expired: Callable[[list[StorageItem], float], None] | None = None,
    ) -> None:
        self.env: simpy.Environment = env
        self.config: ScenarioConfig = config
        self.storage: Storage = storage
        self.pool: StaffPool = pool
        self.scheduler: ShipmentScheduler = scheduler
        self.seed: int = int(seed)
        self.rep: int = int(rep)
        self.trace_logger: TraceLogger = (
            trace_logger if trace_logger is not None else TraceLogger(level="off")
        )
        self.round_the_clock: bool = bool(config.general.round_the_clock)
        self.is_open: bool = True if self.round_the_clock else bool(is_open)
        self.on_stock_change: Callable[[float], None] | None = on_stock_change
        self.on_units_expired: Callable[[list[StorageItem], float], None] | None = on_units_expired

        self._sam_shelve: DistributionSampler = make_sampler(config.operations.shelve)
        self._task_seq: int = 0
        self._waiting_reshelve_parcel_ids: set[str] = set()
        self._expiry_day_counter: int = 0

        if self.scheduler.on_inbound_arrived is None:
            self.scheduler.on_inbound_arrived = self.on_inbound_arrived
        if self.scheduler.on_outbound_arrived is None:
            self.scheduler.on_outbound_arrived = self.on_outbound_arrived

        self.initial_orders: list[Order] = (
            self.storage.seed_initial_stock(seed=self.seed, rep=self.rep, now=0.0)
            if seed_initial_stock
            else []
        )
        self._notify_stock_change(0.0)

    def _notify_stock_change(self, now: float) -> None:
        if self.on_stock_change is not None:
            self.on_stock_change(float(now))

    def _next_task_id(self, prefix: str) -> str:
        self._task_seq += 1
        return f"L:{prefix}:{self._task_seq}"

    def _should_defer_to_open(self) -> bool:
        return (not self.round_the_clock) and (not self.is_open)

    def _active_and_queued_tasks(self, kind: str | None = None) -> list[Task]:
        tasks: list[Task] = []
        for t in self.pool.queue.active_tasks():
            if kind is None or t.kind == kind:
                tasks.append(t)
        for agent in self.pool.agents:
            t = agent.current_task
            if t is not None and not t.cancelled and (kind is None or t.kind == kind):
                tasks.append(t)
        return tasks

    def _covered_unit_keys(self, kind: str) -> set[tuple[str, str]]:
        keys: set[tuple[str, str]] = set()
        for task in self._active_and_queued_tasks(kind):
            for step in task.steps[task.i :]:
                parcel = step.meta.get("parcel")
                if isinstance(parcel, Parcel):
                    keys.add(("parcel", parcel.parcel_id))
                unit = step.meta.get("unit")
                if isinstance(unit, Parcel):
                    keys.add(("parcel", unit.parcel_id))
                elif isinstance(unit, Order):
                    keys.add(("order", unit.order_id))
        return keys

    def _covered_outbound_shipment_ids(self) -> set[str]:
        ids: set[str] = set()
        for task in self._active_and_queued_tasks("outbound"):
            if isinstance(task.entity, Shipment):
                ids.add(task.entity.shipment_id)
            for step in task.steps[task.i :]:
                ship = step.meta.get("shipment")
                if isinstance(ship, Shipment):
                    ids.add(ship.shipment_id)
        return ids

    def _order_units(self, order_id: str) -> list[Parcel]:
        order = self.storage.orders.get(order_id)
        if order is None:
            return []
        return list(order.parcels)

    def on_inbound_arrived(self, shipment: Shipment, now: float) -> None:
        """Handle inbound shipment arrival: move orders to `AT_DOCK` and start intake."""
        now_f = float(now)
        for oid in shipment.order_ids:
            order = self.storage.orders.get(oid)
            if order is not None and order.can_trigger("arrive_at_dock"):
                self.storage.arrive_at_dock(order, now=now_f)

        if not shipment.order_ids:
            if shipment.can_trigger("start_unloading"):
                shipment.transition("start_unloading", now_f, station="dock")
            if shipment.can_trigger("finish_processing"):
                shipment.transition("finish_processing", now_f, station="dock")
            return

        if self._should_defer_to_open():
            return

        at_dock_parcels = [
            p
            for oid in shipment.order_ids
            for p in self._order_units(oid)
            if p.state == "AT_DOCK"
        ]
        if at_dock_parcels:
            self._enqueue_receive_task(
                at_dock_parcels,
                shipment=shipment,
                include_unload=(shipment.state == "ARRIVED"),
            )

    def _handle_scan_step(self, parcel: Parcel, done_t: float) -> None:
        if parcel.state == "AT_DOCK":
            self.storage.start_receiving(parcel, now=done_t)
            parent = self.storage.orders.get(parcel.order_id)
            if parent is not None and parent.can_trigger("start_receiving"):
                parent.transition("start_receiving", done_t, station="dock")

        if parcel.state == "RECEIVING":
            notify_scan = self.config.logistics.notify_at == "scan"
            self.storage.complete_scan(parcel, now=done_t, notify=notify_scan)
            if notify_scan and parcel.ready_at is None:
                parcel.ready_at = done_t

            parent = self.storage.orders.get(parcel.order_id)
            if parent is not None and parent.parcels:
                all_scanned = all(
                    pr.state not in ("IN_TRANSIT", "AT_DOCK", "RECEIVING")
                    for pr in parent.parcels
                )
                if all_scanned:
                    if parent.can_trigger("scan_complete"):
                        parent.transition("scan_complete", done_t, station="dock")
                    if notify_scan:
                        if parent.ready_event is not None and not parent.ready_event.triggered:
                            parent.ready_event.succeed()
                        if parent.ready_at is None:
                            parent.ready_at = done_t

    def _enqueue_receive_task(
        self,
        parcels: list[Parcel],
        *,
        shipment: Shipment | None,
        include_unload: bool,
    ) -> Task | None:
        covered = self._covered_unit_keys("receive")
        pending = [
            p
            for p in parcels
            if p.state == "AT_DOCK" and ("parcel", p.parcel_id) not in covered
        ]
        if not pending:
            return None

        steps: list[Step] = []
        if include_unload and shipment is not None:
            steps.append(
                Step(
                    name="UNLOAD",
                    duration=float(shipment.unload_duration),
                    safe_point_after=True,
                    meta={"shipment": shipment},
                )
            )
        for parcel in pending:
            steps.append(
                Step(
                    name="SCAN",
                    duration=float(parcel.scan_duration),
                    safe_point_after=True,
                    meta={"parcel": parcel, "shipment": shipment},
                )
            )

        prio = int(self.config.staff.class_priorities.get(3, 3))
        task_id = self._next_task_id("RECV")

        def _on_start(_task: Task, t: float) -> None:
            if shipment is not None and shipment.can_trigger("start_unloading"):
                shipment.transition("start_unloading", t, station="dock")

        def _on_step_complete(_task: Task, step: Step, done_t: float) -> None:
            if step.name == "UNLOAD":
                if shipment is not None and shipment.can_trigger("start_unloading"):
                    shipment.transition("start_unloading", done_t, station="dock")
            elif step.name == "SCAN":
                p = step.meta["parcel"]
                self._handle_scan_step(p, done_t)

        def _on_done(_task: Task, done_t: float) -> None:
            if shipment is not None:
                ship_parcels = [
                    pr
                    for oid in shipment.order_ids
                    for pr in self._order_units(oid)
                ]
                all_received = all(
                    pr.state not in ("IN_TRANSIT", "AT_DOCK", "RECEIVING")
                    for pr in ship_parcels
                )
                if all_received and shipment.can_trigger("finish_processing"):
                    shipment.transition("finish_processing", done_t, station="dock")
                accepted = [pr for pr in ship_parcels if pr.state == "ACCEPTED"]
            else:
                accepted = [pr for pr in pending if pr.state == "ACCEPTED"]

            if accepted:
                self._schedule_shelving(accepted, shipment=shipment, now=done_t)

        def _should_skip_receive_step(_task: Task, step: Step) -> bool:
            if step.name == "SCAN":
                parcel = step.meta.get("parcel")
                return isinstance(parcel, Parcel) and parcel.state not in ("AT_DOCK", "RECEIVING")
            return False

        task = Task(
            task_id=task_id,
            kind="receive",
            base_prio=prio,
            priority_class=3,
            steps=steps,
            entity=shipment if shipment is not None else pending[0],
            on_start=_on_start,
            on_step_complete=_on_step_complete,
            on_done=_on_done,
            should_skip_step=_should_skip_receive_step,
        )
        self.pool.enqueue(task)
        return task

    def _sync_order_after_shelve(
        self,
        parcel: Parcel,
        done_t: float,
        *,
        notify_shelve: bool,
    ) -> None:
        parent = self.storage.orders.get(parcel.order_id)
        if parent is None or not parent.parcels:
            return
        if all(pr.state == "SHELVED" for pr in parent.parcels):
            if parent.shelved_at is None:
                parent.shelved_at = done_t
        if notify_shelve and (
            all((pr.ready_event is not None and pr.ready_event.triggered) for pr in parent.parcels)
            or (
                all(
                    pr.state in ("SHELVED", "RETURN_TO_WH", "RETURNED_TO_WH", "EXPIRED", "REFUSED", "HANDED_OVER")
                    for pr in parent.parcels
                )
                and any(pr.ready_event is not None and pr.ready_event.triggered for pr in parent.parcels)
            )
        ):
            if parent.ready_event is not None and not parent.ready_event.triggered:
                parent.ready_event.succeed()
            if parent.ready_at is None:
                parent.ready_at = done_t

    def _start_wait_and_reshelve(
        self,
        parcels: list[Parcel],
        shipment: Shipment | None,
    ) -> None:
        candidates = [
            p
            for p in parcels
            if p.state == "ACCEPTED" and p.parcel_id not in self._waiting_reshelve_parcel_ids
        ]
        if not candidates:
            return
        for p in candidates:
            self._waiting_reshelve_parcel_ids.add(p.parcel_id)

        def _waiter() -> Generator[simpy.Event, Any, None]:
            try:
                while True:
                    pending = [p for p in candidates if p.state == "ACCEPTED"]
                    if not pending:
                        return
                    if self.storage.available_shelf_slots > 0:
                        for p in pending:
                            self._waiting_reshelve_parcel_ids.discard(p.parcel_id)
                        self._schedule_shelving(
                            pending,
                            shipment=shipment,
                            now=float(self.env.now),
                        )
                        return
                    yield self.storage.wait_for_space()
            finally:
                for p in candidates:
                    self._waiting_reshelve_parcel_ids.discard(p.parcel_id)

        self.env.process(_waiter())

    def _schedule_shelving(
        self,
        parcels: list[Parcel],
        *,
        shipment: Shipment | None,
        now: float,
    ) -> Task | None:
        covered = self._covered_unit_keys("shelve")
        pending = [
            p
            for p in parcels
            if p.state == "ACCEPTED"
            and p.parcel_id not in self._waiting_reshelve_parcel_ids
            and ("parcel", p.parcel_id) not in covered
        ]
        if not pending:
            return None

        if (
            self.storage.overflow_policy == "BLOCK"
            and self.storage.available_shelf_slots <= 0
        ):
            self._start_wait_and_reshelve(pending, shipment)
            return None

        steps = [
            Step(
                name="SHELVE",
                duration=float(p.shelve_duration),
                safe_point_after=True,
                meta={"parcel": p, "shipment": shipment},
            )
            for p in pending
        ]
        prio = int(self.config.staff.class_priorities.get(4, 4))
        task_id = self._next_task_id("SHLV")
        notify_shelve = self.config.logistics.notify_at == "shelve"

        def _on_step_complete(task: Task, step: Step, done_t: float) -> None:
            p: Parcel = step.meta["parcel"]
            if p.state != "ACCEPTED":
                return

            ok = self.storage.try_shelve(p, now=done_t, notify=notify_shelve)
            if ok:
                if p.state == "SHELVED":
                    p.shelved_at = done_t
                    if notify_shelve and p.ready_at is None:
                        p.ready_at = done_t
                self._sync_order_after_shelve(p, done_t, notify_shelve=notify_shelve)
                self._notify_stock_change(done_t)
                return

            # BLOCK deadlock protection: release staff immediately and wait on space_freed_event
            cur_idx = max(0, task.i - 1)
            remaining = [
                st.meta["parcel"]
                for st in task.steps[cur_idx:]
                if st.meta["parcel"].state == "ACCEPTED"
            ]
            task.i = len(task.steps)
            if remaining:
                self._start_wait_and_reshelve(remaining, shipment)

        def _should_skip_shelve_step(_task: Task, step: Step) -> bool:
            if step.name == "SHELVE":
                parcel = step.meta.get("parcel")
                return isinstance(parcel, Parcel) and parcel.state != "ACCEPTED"
            return False

        task = Task(
            task_id=task_id,
            kind="shelve",
            base_prio=prio,
            priority_class=4,
            steps=steps,
            entity=shipment if shipment is not None else pending[0],
            on_step_complete=_on_step_complete,
            should_skip_step=_should_skip_shelve_step,
        )
        self.pool.enqueue(task)
        return task

    def _enqueue_expired_return_prep(self, units: list[StorageItem], now: float) -> Task | None:
        covered = self._covered_unit_keys("outbound")
        pending: list[StorageItem] = []
        for u in units:
            if u.state != "EXPIRED":
                continue
            key = ("parcel", u.parcel_id) if isinstance(u, Parcel) else ("order", u.order_id)
            if key not in covered:
                pending.append(u)
        if not pending:
            return None

        day_idx = max(self._expiry_day_counter, int(now // SECONDS_PER_DAY))
        self._expiry_day_counter += 1
        rng_exp = make_rng(self.seed, self.rep, "expiry", day_idx)

        steps: list[Step] = []
        for u in pending:
            if isinstance(u, Parcel):
                dur = float(u.shelve_duration)
            else:
                dur = max(0.0, float(self._sam_shelve.sample(rng_exp)))
            steps.append(
                Step(
                    name="MOVE_TO_RETURN",
                    duration=dur,
                    safe_point_after=True,
                    meta={"unit": u},
                )
            )

        prio = int(self.config.staff.class_priorities.get(5, 5))
        task_id = self._next_task_id("EXP")

        def _on_step_complete(_task: Task, step: Step, done_t: float) -> None:
            u: StorageItem = step.meta["unit"]
            if u.state in ("EXPIRED", "REFUSED"):
                self.storage.move_to_return(u, now=done_t)
                self._notify_stock_change(done_t)

        task = Task(
            task_id=task_id,
            kind="outbound",
            base_prio=prio,
            priority_class=5,
            steps=steps,
            entity=pending[0],
            on_step_complete=_on_step_complete,
        )
        self.pool.enqueue(task)
        return task

    def _enqueue_outbound_prep(self, shipment: Shipment) -> Task:
        prio = int(self.config.staff.class_priorities.get(5, 5))
        task_id = self._next_task_id("OUT")

        def _on_done(_task: Task, done_t: float) -> None:
            if self.storage.return_ids:
                self.storage.dispatch_outbound_returns(now=done_t)
                self._notify_stock_change(done_t)
            if shipment.can_trigger("finish_processing"):
                shipment.transition("finish_processing", done_t, station="dock")

        task = Task(
            task_id=task_id,
            kind="outbound",
            base_prio=prio,
            priority_class=5,
            steps=[
                Step(
                    name="OUTBOUND_PREP",
                    duration=float(shipment.outbound_prep_duration),
                    safe_point_after=True,
                    meta={"shipment": shipment},
                )
            ],
            entity=shipment,
            on_done=_on_done,
        )
        self.pool.enqueue(task)
        return task

    def on_outbound_arrived(self, shipment: Shipment, now: float) -> None:
        """Handle outbound flight arrival: prepare (if needed) and dispatch `RETURN_TO_WH`."""
        now_f = float(now)
        if shipment.can_trigger("start_unloading"):
            shipment.transition("start_unloading", now_f, station="dock")

        has_pending_expiry = any(
            step.name == "MOVE_TO_RETURN"
            for t in self._active_and_queued_tasks("outbound")
            for step in t.steps[t.i :]
        )
        if not self.storage.return_ids and not has_pending_expiry:
            if shipment.can_trigger("finish_processing"):
                shipment.transition("finish_processing", now_f, station="dock")
            return

        if shipment.outbound_prep_duration <= 0.0 and not has_pending_expiry:
            self.storage.dispatch_outbound_returns(now=now_f)
            self._notify_stock_change(now_f)
            if shipment.can_trigger("finish_processing"):
                shipment.transition("finish_processing", now_f, station="dock")
            return

        if self._should_defer_to_open():
            return

        self._enqueue_outbound_prep(shipment)

    def on_open(self, now: float) -> None:
        """Run daily `OPEN` expiry check and resume any carry-over dock/shelf/return work."""
        now_f = float(now)
        self.is_open = True

        # Cancel stale queued shelve/outbound tasks before scan_expired so expired units
        # are not shelved and tasks are cleanly rebuilt from current storage state.
        for task in list(self.pool.queue.active_tasks()):
            if task.kind in ("shelve", "outbound"):
                self.pool.cancel(task)

        # 1. Scan expired parcels/orders (SHELVED/ACCEPTED with age >= T_store_sec)
        expired_now = self.storage.scan_expired(now=now_f)
        if expired_now:
            if self.on_units_expired is not None:
                self.on_units_expired(expired_now, now_f)
            self._notify_stock_change(now_f)

        # 2. Resume carry-over AT_DOCK parcels not already covered by active/queued receive tasks
        covered_recv = self._covered_unit_keys("receive")
        by_shipment: dict[str | None, list[Parcel]] = {}
        for unit in self.storage._active_tracked_units():
            if isinstance(unit, Parcel) and unit.state == "AT_DOCK":
                if ("parcel", unit.parcel_id) not in covered_recv:
                    by_shipment.setdefault(unit.shipment_id, []).append(unit)
        for ship_id, parcels in by_shipment.items():
            ship = self.scheduler.shipments_by_id.get(ship_id) if ship_id is not None else None
            self._enqueue_receive_task(
                parcels,
                shipment=ship,
                include_unload=(ship is not None and ship.state == "ARRIVED"),
            )

        # 3. Resume carry-over ACCEPTED parcels not covered by active/waiting shelve tasks
        covered_shelve = self._covered_unit_keys("shelve")
        accepted_parcels: list[Parcel] = []
        for unit in self.storage._active_tracked_units():
            if isinstance(unit, Parcel) and unit.state == "ACCEPTED":
                if (
                    unit.parcel_id not in self._waiting_reshelve_parcel_ids
                    and ("parcel", unit.parcel_id) not in covered_shelve
                ):
                    accepted_parcels.append(unit)
        if accepted_parcels:
            self._schedule_shelving(accepted_parcels, shipment=None, now=now_f)

        # 4. Schedule class-5 move_to_return for any EXPIRED units
        expired_units = [
            u for u in self.storage._active_tracked_units() if u.state == "EXPIRED"
        ]
        if expired_units:
            self._enqueue_expired_return_prep(expired_units, now_f)

        # 5. Resume any outbound shipments left in UNLOADING (e.g. due to overnight arrival / hard_close)
        covered_out = self._covered_outbound_shipment_ids()
        for ship in self.scheduler.outbound_shipments:
            if ship.state == "UNLOADING" and ship.shipment_id not in covered_out:
                if self.storage.return_ids or expired_units:
                    self._enqueue_outbound_prep(ship)
                elif ship.can_trigger("finish_processing"):
                    ship.transition("finish_processing", now_f, station="dock")

    def on_close(self, now: float) -> None:
        """Mark PVZ closed for overnight deferral of late arrivals."""
        if not self.round_the_clock:
            self.is_open = False

    def get_metrics(self, t_end: float | None = None) -> dict[str, Any]:
        """Collect dock-to-ready, dock-to-stock, storage stats, and order conservation summary."""
        end_val = float(self.env.now if t_end is None else t_end)
        parcel_d2r: list[float] = []
        parcel_d2s: list[float] = []
        order_d2r: list[float] = []
        order_d2s: list[float] = []

        for order in self.storage.orders.values():
            if order.order_id.startswith("INIT:"):
                continue
            if order.dock_to_ready is not None:
                order_d2r.append(order.dock_to_ready)
            if order.dock_to_stock is not None:
                order_d2s.append(order.dock_to_stock)
            for p in order.parcels:
                if p.dock_to_ready is not None:
                    parcel_d2r.append(p.dock_to_ready)
                if p.dock_to_stock is not None:
                    parcel_d2s.append(p.dock_to_stock)

        storage_stats = self.storage.get_stats(end_val)
        state_counts = storage_stats["state_counts"]
        expected_parcel_slots = sum(
            (len(o.parcels) if o.parcels else int(o.parcel_count))
            for o in self.storage.orders.values()
        )
        observed_parcel_slots = sum(state_counts.values())

        return {
            "t_end": end_val,
            "orders_generated": sum(
                1 for o in self.storage.orders.values() if not o.order_id.startswith("INIT:")
            ),
            "initial_stock_orders": len(self.initial_orders),
            "expected_parcel_slots": expected_parcel_slots,
            "observed_parcel_slots": observed_parcel_slots,
            "conservation_ok": expected_parcel_slots == observed_parcel_slots,
            "dock_to_ready_parcel_list": parcel_d2r,
            "dock_to_stock_parcel_list": parcel_d2s,
            "dock_to_ready_order_list": order_d2r,
            "dock_to_stock_order_list": order_d2s,
            "dock_to_ready_mean": float(sum(parcel_d2r) / len(parcel_d2r)) if parcel_d2r else 0.0,
            "dock_to_stock_mean": float(sum(parcel_d2s) / len(parcel_d2s)) if parcel_d2s else 0.0,
            "dock_to_ready_order_mean": float(sum(order_d2r) / len(order_d2r)) if order_d2r else 0.0,
            "dock_to_stock_order_mean": float(sum(order_d2s) / len(order_d2s)) if order_d2s else 0.0,
            "storage": storage_stats,
        }


class LogisticsSimulation:
    """Base Mode B logistics assembly (orders, shipments, storage, staff, and daily clock)."""

    def __init__(
        self,
        env: simpy.Environment,
        config: ScenarioConfig,
        *,
        seed: int = 42,
        rep: int = 0,
        trace_logger: TraceLogger | None = None,
        order_times: Sequence[float] | None = None,
        seed_initial_stock: bool = True,
    ) -> None:
        self.env: simpy.Environment = env
        self.config: ScenarioConfig = config
        self.seed: int = int(seed)
        self.rep: int = int(rep)
        self.trace_logger: TraceLogger = (
            trace_logger if trace_logger is not None else TraceLogger(level="off")
        )

        self.horizon_sec: float = float(config.general.horizon_days) * SECONDS_PER_DAY
        self.warmup_end: float = min(
            self.horizon_sec,
            max(0.0, float(config.general.warmup_days) * SECONDS_PER_DAY),
        )
        self.round_the_clock: bool = bool(config.general.round_the_clock)

        self.storage: Storage = Storage(
            env=env,
            logistics_cfg=config,
            trace_logger=self.trace_logger,
            warmup_end=self.warmup_end,
            t_start=0.0,
        )
        self.pool: StaffPool = StaffPool(
            env=env,
            staff_cfg=config.staff,
            trace_logger=self.trace_logger,
            round_the_clock=self.round_the_clock,
            horizon_sec=self.horizon_sec,
        )
        self.scheduler: ShipmentScheduler = ShipmentScheduler(
            env=env,
            config=config,
            storage=self.storage,
            seed=self.seed,
            rep=self.rep,
            trace_logger=self.trace_logger,
            auto_start=False,
        )
        self.order_generator: OrderGenerator = OrderGenerator(
            env=env,
            config=config,
            storage=self.storage,
            scheduler=self.scheduler,
            seed=self.seed,
            rep=self.rep,
            trace_logger=self.trace_logger,
            order_times=order_times,
            auto_start=False,
        )
        self.logistics: LogisticsController = LogisticsController(
            env=env,
            config=config,
            storage=self.storage,
            pool=self.pool,
            scheduler=self.scheduler,
            seed=self.seed,
            rep=self.rep,
            trace_logger=self.trace_logger,
            seed_initial_stock=seed_initial_stock,
            is_open=self.round_the_clock,
        )

        # Start OrderGenerator before ShipmentScheduler so orders at exact t == cutoff_time bind first.
        self.order_generator.start()
        self.scheduler.start_processes()
        self.env.process(self._clock_proc())

    def _clock_proc(self) -> Generator[simpy.Event, Any, None]:
        n_days = max(1, math.ceil(float(self.config.general.horizon_days)))
        open_sec = float(self.config.general.open_sec)
        close_sec = float(self.config.general.close_sec)
        hard_close = self.config.general.close_policy == "hard_close"

        for day_idx in range(n_days):
            day_base = float(day_idx) * SECONDS_PER_DAY
            open_t = day_base + open_sec
            close_t = day_base + close_sec

            if open_t >= self.horizon_sec:
                break
            now = float(self.env.now)
            if open_t > now:
                yield self.env.timeout(open_t - now)

            open_now = float(self.env.now)
            if not self.round_the_clock:
                self.pool.open_now(open_now)
                self.trace_logger.log(
                    open_now,
                    "signal",
                    "CLOCK",
                    "entrance",
                    {"signal": "OPEN", "day": day_idx},
                )
            self.logistics.on_open(open_now)

            if self.round_the_clock or close_t >= self.horizon_sec:
                continue
            if close_t > open_now:
                yield self.env.timeout(close_t - open_now)

            close_now = float(self.env.now)
            self.logistics.on_close(close_now)
            cancelled_tasks = self.pool.close_now(close_now, hard_close=hard_close)
            self.trace_logger.log(
                close_now,
                "signal",
                "CLOCK",
                "entrance",
                {
                    "signal": "CLOSE",
                    "day": day_idx,
                    "close_policy": self.config.general.close_policy,
                    "cancelled_count": len(cancelled_tasks),
                },
            )

    def finalize(self) -> dict[str, Any]:
        """Return combined logistics, storage, and staff metrics at `env.now`."""
        t_end = float(self.env.now)
        metrics = self.logistics.get_metrics(t_end)
        metrics["staff"] = self.pool.get_staff_stats(t_end)
        metrics["trace_digest"] = self.trace_logger.digest()
        metrics["events_count"] = len(self.trace_logger.events)
        return metrics


class ModeBSimulation:
    """Endogenous Mode B (`endogenous_B`) SimPy assembly integrating logistics and customers."""

    def __init__(
        self,
        env: simpy.Environment,
        config: ScenarioConfig,
        *,
        seed: int = 42,
        rep: int = 0,
        trace_logger: TraceLogger | None = None,
        sl_threshold_sec: float = 300.0,
        order_times: Sequence[float] | None = None,
        return_visit_times: Sequence[float] | None = None,
        seed_initial_stock: bool = True,
    ) -> None:
        self.env: simpy.Environment = env
        self.config: ScenarioConfig = config
        self.seed: int = int(seed)
        self.rep: int = int(rep)
        self.trace_logger: TraceLogger = (
            trace_logger if trace_logger is not None else TraceLogger(level="off")
        )
        self.sl_threshold_sec: float = float(sl_threshold_sec)
        self._explicit_return_times: Sequence[float] | None = return_visit_times

        self.horizon_sec: float = float(config.general.horizon_days) * SECONDS_PER_DAY
        self.warmup_end: float = min(
            self.horizon_sec,
            max(0.0, float(config.general.warmup_days) * SECONDS_PER_DAY),
        )
        self.round_the_clock: bool = bool(config.general.round_the_clock)
        self.is_open: bool = self.round_the_clock

        # Precompile operation and patience samplers
        ops = config.operations
        self._sam_identify: DistributionSampler = make_sampler(ops.identify)
        self._sam_search: DistributionSampler = make_sampler(ops.search)
        self._sam_handover: DistributionSampler = make_sampler(ops.handover)
        self._sam_fitting: DistributionSampler = make_sampler(ops.fitting)
        self._sam_return: DistributionSampler = make_sampler(ops.return_process)
        self._sam_q_patience: DistributionSampler = make_sampler(config.customer.queue_patience)
        self._sam_d_patience: DistributionSampler = make_sampler(config.customer.delivery_patience)

        self._mean_unload, _, _ = effective_moments(ops.unload)
        self._mean_scan, _, _ = effective_moments(ops.scan)
        self._mean_shelve, _, _ = effective_moments(ops.shelve)

        self.stats: StatsCollector = StatsCollector(t_start=0.0, warmup_end=self.warmup_end)

        # Overtime tracking per operational day
        self._current_close_t: float | None = None
        self._current_day_max_work_end: float = 0.0

        # Active customer state tracking
        self._cust_seq: int = 0
        self._session2_seq: int = 0
        self.customers: list[Customer] = []
        self._active_watchers: dict[str, simpy.Event] = {}
        self._customer_reserved_units: dict[str, list[StorageItem]] = {}
        self._customer_fitted: set[str] = set()
        self._waiting_delivery_customers: dict[str, Customer] = {}
        self._delivery_close_event: simpy.Event = env.event()
        self._hard_close_fitting_event: simpy.Event = env.event()

        self.storage: Storage = Storage(
            env=env,
            logistics_cfg=config,
            trace_logger=self.trace_logger,
            warmup_end=self.warmup_end,
            t_start=0.0,
        )
        self.pool: StaffPool = StaffPool(
            env=env,
            staff_cfg=config.staff,
            trace_logger=self.trace_logger,
            round_the_clock=self.round_the_clock,
            horizon_sec=self.horizon_sec,
            on_task_wait=self._on_task_wait,
            on_task_enq=self._on_task_enq,
            on_staff_state=self._on_staff_state_change,
            on_staff_bind=self.stats.record_staff_bind,
        )
        self.fitting_rooms: simpy.Resource | None = (
            simpy.Resource(env, capacity=int(config.staff.c_fitting))
            if int(config.staff.c_fitting) > 0
            else None
        )

        self.scheduler: ShipmentScheduler = ShipmentScheduler(
            env=env,
            config=config,
            storage=self.storage,
            seed=self.seed,
            rep=self.rep,
            trace_logger=self.trace_logger,
            auto_start=False,
        )
        self.order_generator: OrderGenerator = OrderGenerator(
            env=env,
            config=config,
            storage=self.storage,
            scheduler=self.scheduler,
            seed=self.seed,
            rep=self.rep,
            trace_logger=self.trace_logger,
            order_times=order_times,
            on_order_created=self._on_order_created,
            auto_start=False,
        )
        self.logistics: LogisticsController = LogisticsController(
            env=env,
            config=config,
            storage=self.storage,
            pool=self.pool,
            scheduler=self.scheduler,
            seed=self.seed,
            rep=self.rep,
            trace_logger=self.trace_logger,
            seed_initial_stock=seed_initial_stock,
            is_open=self.round_the_clock,
            on_stock_change=self._on_stock_change,
            on_units_expired=self._on_units_expired,
        )

        self._return_schedule: list[float] = self._build_return_visit_schedule()

        # Start Clock first so OPEN runs before t == open_sec arrivals,
        # and OrderGenerator before ShipmentScheduler for exact t == cutoff_time.
        if not self.round_the_clock:
            self.env.process(self._clock_proc())
        self.order_generator.start()
        self.scheduler.start_processes()
        self._schedule_initial_stock_visits()
        if self._return_schedule:
            self.env.process(self._return_arrival_proc())

    # ------------------------------------------------------------------
    # Event hooks & overtime accounting
    # ------------------------------------------------------------------

    def _on_task_enq(self, task: Task, now: float) -> None:
        self.stats.record_queue_enq(float(now), task.task_id)

    def _on_task_wait(self, task: Task, wait_sec: float) -> None:
        self.stats.record_queue_deq(float(self.env.now), task.task_id)

    def _on_staff_state_change(self, now: float, emp_id: str, new_state: str) -> None:
        prev_rec = self.stats._staff_state.get(emp_id)
        prev_state = prev_rec[1] if prev_rec is not None else None
        self.stats.record_staff_state(now, emp_id, new_state)
        if (
            self._current_close_t is not None
            and not self.is_open
            and self.config.general.close_policy == "serve_queued"
            and prev_state in BUSY_EMPLOYEE_STATES
            and now > self._current_day_max_work_end
        ):
            self._current_day_max_work_end = now

    def _on_stock_change(self, now: float) -> None:
        is_ovf = (
            self.storage.shelf_occupied >= self.storage.K_s
            or self.storage.overflow_count > 0
        )
        self.stats.update_overflow_indicator(float(now), is_ovf)

    def _on_units_expired(self, units: list[StorageItem], now: float) -> None:
        for u in units:
            slots = 1 if isinstance(u, Parcel) else (len(u.parcels) if u.parcels else int(u.parcel_count))
            self.stats.record_parcel_exit(
                float(now),
                outcome="expire",
                slots=slots,
                arrived_at=u.arrived_at,
            )

    def _flush_day_overtime(self) -> None:
        if (
            self._current_close_t is not None
            and self.config.general.close_policy == "serve_queued"
            and self._current_day_max_work_end > self._current_close_t
        ):
            self.stats.record_overtime(
                self._current_day_max_work_end, self._current_close_t
            )
        self._current_close_t = None
        self._current_day_max_work_end = 0.0

    # ------------------------------------------------------------------
    # Clock (OPEN / CLOSE)
    # ------------------------------------------------------------------

    def _clock_proc(self) -> Generator[simpy.Event, Any, None]:
        n_days = max(1, math.ceil(float(self.config.general.horizon_days)))
        open_sec = float(self.config.general.open_sec)
        close_sec = float(self.config.general.close_sec)
        hard_close = self.config.general.close_policy == "hard_close"

        for day_idx in range(n_days):
            day_base = float(day_idx) * SECONDS_PER_DAY
            open_t = day_base + open_sec
            close_t = day_base + close_sec

            if open_t >= self.horizon_sec:
                break
            now = float(self.env.now)
            if open_t > now:
                yield self.env.timeout(open_t - now)

            self._flush_day_overtime()

            open_now = float(self.env.now)
            self.is_open = True
            self.pool.open_now(open_now)
            self.trace_logger.log(
                open_now,
                "signal",
                "CLOCK",
                "entrance",
                {"signal": "OPEN", "day": day_idx},
            )
            self.logistics.on_open(open_now)

            if close_t >= self.horizon_sec:
                break
            if close_t > open_now:
                yield self.env.timeout(close_t - open_now)

            close_now = float(self.env.now)
            self.is_open = False
            self._current_close_t = close_now
            self._current_day_max_work_end = close_now
            self.logistics.on_close(close_now)

            # Clear WAITING_DELIVERY unconditionally at CLOSE (orders stay in Storage)
            deliv_ev = self._delivery_close_event
            self._delivery_close_event = self.env.event()
            if not deliv_ev.triggered:
                deliv_ev.succeed()

            if hard_close:
                fit_ev = self._hard_close_fitting_event
                self._hard_close_fitting_event = self.env.event()
                if not fit_ev.triggered:
                    fit_ev.succeed()

            cancelled_tasks = self.pool.close_now(close_now, hard_close=hard_close)
            self.trace_logger.log(
                close_now,
                "signal",
                "CLOCK",
                "entrance",
                {
                    "signal": "CLOSE",
                    "day": day_idx,
                    "close_policy": self.config.general.close_policy,
                    "cancelled_count": len(cancelled_tasks),
                },
            )

            for task in cancelled_tasks:
                cust = task.entity
                watcher_ev = self._active_watchers.pop(task.task_id, None)
                if watcher_ev is not None and not watcher_ev.triggered:
                    watcher_ev.succeed()
                if isinstance(cust, Customer) and cust.can_trigger("hard_close"):
                    self._release_customer_reservations(cust, close_now)
                    cust.transition("hard_close", close_now, station="queue")
                    cust.t_exit = close_now
                    self.stats.record_left_at_close(close_now, cust.entity_id)
                    self.trace_logger.log(
                        close_now,
                        "end",
                        cust.entity_id,
                        "queue",
                        {"outcome": "LEFT_AT_CLOSE"},
                    )

    # ------------------------------------------------------------------
    # Visit schedule generation (initial stock, order-driven, returns)
    # ------------------------------------------------------------------

    def _day_open_close(self, day_idx: int) -> tuple[float, float]:
        day_base = float(day_idx) * SECONDS_PER_DAY
        if self.round_the_clock:
            return day_base, day_base + SECONDS_PER_DAY
        return (
            day_base + float(self.config.general.open_sec),
            day_base + float(self.config.general.close_sec),
        )

    def _current_day_close_t(self, now: float) -> float:
        if self.round_the_clock:
            return math.inf
        day_idx = int(now // SECONDS_PER_DAY)
        return float(day_idx) * SECONDS_PER_DAY + float(self.config.general.close_sec)

    def _is_within_open_hours(self, now: float) -> bool:
        if self.round_the_clock:
            return True
        if self.is_open:
            return True
        day_idx = int(now // SECONDS_PER_DAY)
        tod = now - float(day_idx) * SECONDS_PER_DAY
        return float(self.config.general.open_sec) <= tod < float(self.config.general.close_sec)

    def _compute_post_ready_visit_time(
        self,
        base_t: float,
        lag_days: int,
        u_tod: float,
    ) -> float:
        arr_cfg = self.config.arrivals
        base_day = int(base_t // SECONDS_PER_DAY)
        base_tod = base_t - float(base_day) * SECONDS_PER_DAY
        lag = max(0, int(lag_days))

        if self.round_the_clock:
            if lag == 0:
                target_day = base_day
                low_tod = base_tod
            else:
                target_day = base_day + lag
                low_tod = 0.0
            high_tod = SECONDS_PER_DAY
        else:
            open_sec = float(self.config.general.open_sec)
            close_sec = float(self.config.general.close_sec)
            if lag == 0:
                if base_tod >= close_sec:
                    target_day = base_day + 1
                    low_tod = open_sec
                else:
                    target_day = base_day
                    low_tod = max(base_tod, open_sec)
            else:
                target_day = base_day + lag
                low_tod = open_sec
            high_tod = close_sec

        tod = _sample_tod_from_profile_u(
            arr_cfg.breaks_sec,
            arr_cfg.rates_visit_per_sec,
            low_tod,
            high_tod,
            u_tod,
        )
        return float(target_day) * SECONDS_PER_DAY + tod

    def _build_return_visit_schedule(self) -> list[float]:
        if self._explicit_return_times is not None:
            times = sorted(float(t) for t in self._explicit_return_times)
            return [t for t in times if 0.0 <= t < self.horizon_sec]

        arr_cfg = self.config.arrivals
        share = float(arr_cfg.return_only_share)
        if share <= 0.0:
            return []

        n_days = max(1, math.ceil(float(self.config.general.horizon_days)))
        n_weekdays = len(arr_cfg.weekday_mults)
        chunks: list[np.ndarray] = []

        for day_idx in range(n_days):
            rng_ret = make_rng(self.seed, self.rep, "return_visits", day_idx)
            rng_cox = (
                make_rng(self.seed, self.rep, "cox", day_idx)
                if arr_cfg.cox_cv > 0.0
                else None
            )
            wd_idx = (day_idx % n_weekdays) if n_weekdays > 0 else 0
            rates, _ = daily_rates(
                arr_cfg,
                day_idx,
                kind="visit",
                rng_cox=rng_cox,
                weekday_index=wd_idx,
            )
            ret_rates = rates * share
            local_times = nhpp_by_inversion(arr_cfg.breaks_sec, ret_rates, rng_ret)
            if local_times.size == 0:
                continue
            day_times = local_times + float(day_idx) * SECONDS_PER_DAY
            if not self.round_the_clock:
                open_t = float(day_idx) * SECONDS_PER_DAY + float(self.config.general.open_sec)
                close_t = float(day_idx) * SECONDS_PER_DAY + float(self.config.general.close_sec)
                day_times = day_times[(day_times >= open_t) & (day_times < close_t)]
            if day_times.size > 0:
                chunks.append(day_times)

        if not chunks:
            return []
        merged = np.concatenate(chunks)
        merged = merged[(merged >= 0.0) & (merged < self.horizon_sec)]
        merged.sort()
        return [float(t) for t in merged]

    def _schedule_initial_stock_visits(self) -> None:
        arr_cfg = self.config.arrivals
        t_store = float(self.config.logistics.T_store_sec)
        open_sec = 0.0 if self.round_the_clock else float(self.config.general.open_sec)
        close_sec = SECONDS_PER_DAY if self.round_the_clock else float(self.config.general.close_sec)

        for idx, order in enumerate(self.logistics.initial_orders):
            rng_init = make_rng(self.seed, self.rep, "init_visit", idx)
            pmf = arr_cfg.visit_lag_days_pmf
            if t_store > 0.0:
                valid_pmf = {
                    k: v
                    for k, v in pmf.items()
                    if float(k) * SECONDS_PER_DAY + open_sec < t_store
                }
                if not valid_pmf:
                    valid_pmf = {0: 1.0}
            else:
                valid_pmf = pmf
            lag_days = max(0, _sample_discrete_pmf(valid_pmf, rng_init))
            u_tod = float(rng_init.random())
            tod = _sample_tod_from_profile_u(
                arr_cfg.breaks_sec,
                arr_cfg.rates_visit_per_sec,
                open_sec,
                close_sec,
                u_tod,
            )
            visit_t = float(lag_days) * SECONDS_PER_DAY + tod
            if t_store > 0.0 and visit_t >= t_store:
                max_day = max(0, int((t_store - 1e-6) // SECONDS_PER_DAY))
                day_open = float(max_day) * SECONDS_PER_DAY + open_sec
                day_hi = min(float(max_day) * SECONDS_PER_DAY + close_sec, t_store)
                if day_hi > day_open:
                    visit_t = float(max_day) * SECONDS_PER_DAY + _sample_tod_from_profile_u(
                        arr_cfg.breaks_sec,
                        arr_cfg.rates_visit_per_sec,
                        open_sec,
                        day_hi - float(max_day) * SECONDS_PER_DAY,
                        u_tod,
                    )
                else:
                    visit_t = max(0.0, math.nextafter(t_store, 0.0))

            if 0.0 <= visit_t < self.horizon_sec:
                self.env.process(
                    self._delayed_customer_arrival(visit_t, visit_type="pickup", order=order, is_retry=False)
                )

    def _on_order_created(
        self,
        order: Order,
        assigned_shipment: Shipment | None,
        created_at: float,
    ) -> None:
        arr_cfg = self.config.arrivals
        rng_plan = make_rng(self.seed, self.rep, "visit_plan", order.order_index)
        u_early = float(rng_plan.random())
        lag_days = max(0, _sample_discrete_pmf(arr_cfg.visit_lag_days_pmf, rng_plan))
        u_tod = float(rng_plan.random())

        if assigned_shipment is None:
            return

        if u_early < float(arr_cfg.p_early_visit):
            sched_arr = float(assigned_shipment.scheduled_arrival)
            day_d = int(sched_arr // SECONDS_PER_DAY)
            day_open, day_close = self._day_open_close(day_d)
            w_lo = max(created_at, day_open)
            w_hi = min(day_close, sched_arr + 1800.0)
            if w_hi <= w_lo:
                if created_at < day_close and day_open < day_close:
                    w_lo = max(created_at, day_open)
                    w_hi = min(day_close, w_lo + 1800.0)
                else:
                    next_open, next_close = self._day_open_close(day_d + 1)
                    w_lo = next_open
                    w_hi = min(next_close, next_open + 1800.0)
                    day_d = day_d + 1
            day_base = float(day_d) * SECONDS_PER_DAY
            early_tod = _sample_tod_from_profile_u(
                arr_cfg.breaks_sec,
                arr_cfg.rates_visit_per_sec,
                w_lo - day_base,
                w_hi - day_base,
                u_tod,
            )
            early_t = day_base + early_tod
            if early_t < self.horizon_sec:
                self.env.process(
                    self._delayed_customer_arrival(early_t, visit_type="pickup", order=order, is_retry=False)
                )
            return

        self.env.process(
            self._order_visit_planner(order, assigned_shipment, lag_days, u_tod)
        )

    def _order_visit_planner(
        self,
        order: Order,
        orig_shipment: Shipment,
        lag_days: int,
        u_tod: float,
    ) -> Generator[simpy.Event, Any, None]:
        planned_ready_base = float(orig_shipment.scheduled_arrival) + 3600.0
        planned_visit_t = self._compute_post_ready_visit_time(planned_ready_base, lag_days, u_tod)
        ready_ev = order.ready_event
        if ready_ev is None:
            return

        if not ready_ev.triggered:
            now = float(self.env.now)
            deadline_dt = max(0.0, planned_visit_t - now)
            res = yield self.env.any_of([ready_ev, self.env.timeout(deadline_dt)])
            if ready_ev in res:
                visit_t = self._compute_post_ready_visit_time(float(self.env.now), lag_days, u_tod)
            else:
                visit_t = planned_visit_t
        else:
            visit_t = self._compute_post_ready_visit_time(float(self.env.now), lag_days, u_tod)

        if visit_t >= self.horizon_sec:
            return
        now = float(self.env.now)
        if visit_t > now:
            yield self.env.timeout(visit_t - now)
        if not self.round_the_clock and not self.is_open:
            yield self.env.timeout(0.0)
        self._handle_customer_arrival(visit_type="pickup", order=order, is_retry=False)

    def _delayed_customer_arrival(
        self,
        visit_t: float,
        *,
        visit_type: str,
        order: Order | None,
        is_retry: bool,
    ) -> Generator[simpy.Event, Any, None]:
        now = float(self.env.now)
        if visit_t > now:
            yield self.env.timeout(visit_t - now)
        if not self.round_the_clock and not self.is_open:
            yield self.env.timeout(0.0)
        self._handle_customer_arrival(visit_type=visit_type, order=order, is_retry=is_retry)

    def _return_arrival_proc(self) -> Generator[simpy.Event, Any, None]:
        for t_arr in self._return_schedule:
            now = float(self.env.now)
            if t_arr > now:
                yield self.env.timeout(t_arr - now)
            if not self.round_the_clock and not self.is_open:
                yield self.env.timeout(0.0)
            self._handle_customer_arrival(visit_type="return_only", order=None, is_retry=False)

    # ------------------------------------------------------------------
    # Customer creation, CRN sampling, and arrival handling
    # ------------------------------------------------------------------

    def _sample_customer(
        self,
        cust_idx: int,
        arrival_time: float,
        *,
        visit_type: str,
        order: Order | None,
    ) -> tuple[Customer, float]:
        rng_cust = make_rng(self.seed, self.rep, "customer", cust_idx)
        cust_cfg = self.config.customer

        d_identify = float(self._sam_identify.sample(rng_cust))
        d_search = float(self._sam_search.sample(rng_cust))
        d_handover = float(self._sam_handover.sample(rng_cust))
        d_fitting = float(self._sam_fitting.sample(rng_cust))
        d_return = float(self._sam_return.sample(rng_cust))
        patience_q = float(self._sam_q_patience.sample(rng_cust))
        patience_d = float(self._sam_d_patience.sample(rng_cust))

        is_return_only = visit_type == "return_only"
        wants_fitting = (not is_return_only) and bool(float(rng_cust.random()) < cust_cfg.p_fitting)
        will_refuse = (not is_return_only) and bool(float(rng_cust.random()) < cust_cfg.p_refusal)
        will_retry = bool(float(rng_cust.random()) < cust_cfg.p_retry)
        u_balk = float(rng_cust.random())

        if order is not None:
            n_parcels = len(order.parcels) if order.parcels else int(order.parcel_count)
            order_ids = [order.order_id]
        else:
            n_parcels = 1
            order_ids = []

        customer = Customer(
            customer_id=cust_idx + 1,
            arrival_time=float(arrival_time),
            visit_type=visit_type,
            order_ids=order_ids,
            n_parcels=n_parcels,
            service_durations={
                "identify": d_identify,
                "search": d_search,
                "handover": d_handover,
                "fitting": d_fitting,
                "return_process": d_return,
            },
            patience_queue=patience_q,
            patience_delivery=patience_d,
            wants_fitting=wants_fitting,
            will_refuse=will_refuse,
            will_retry=will_retry,
            is_not_ready=False,
            trace_logger=self.trace_logger,
        )
        return customer, u_balk

    def _handle_customer_arrival(
        self,
        *,
        visit_type: str,
        order: Order | None,
        is_retry: bool,
    ) -> None:
        now = float(self.env.now)
        if now >= self.horizon_sec:
            return
        if not self.round_the_clock and not self.is_open:
            return
        if self.pool.is_zero_cap_break_active(now):
            return

        cust_idx = self._cust_seq
        self._cust_seq += 1
        customer, u_balk = self._sample_customer(
            cust_idx, now, visit_type=visit_type, order=order
        )
        self.customers.append(customer)
        self.stats.record_arrival(now, customer.entity_id)
        self.trace_logger.log(
            now,
            "spawn",
            customer.entity_id,
            "entrance",
            {
                "visit_type": customer.visit_type,
                "n_parcels": customer.n_parcels,
                "order_id": order.order_id if order is not None else None,
                "is_retry": is_retry,
            },
        )

        q_len = self.pool.queue_len()
        p_balk = _compute_balk_prob(
            q_len,
            int(self.config.customer.K_q),
            float(self.config.customer.balk_gamma),
        )
        if u_balk < p_balk:
            customer.transition("balk", now, station="entrance")
            customer.t_exit = now
            self.stats.record_balk(now, customer.entity_id)
            self.trace_logger.log(
                now,
                "end",
                customer.entity_id,
                "entrance",
                {"outcome": "BALKED", "queue_len": q_len, "p_balk": p_balk},
            )
            return

        customer.transition("enqueue_1", now, station="queue")
        customer.t_enq_1 = now
        if visit_type == "return_only" or order is None:
            task = self._build_return_only_task(customer)
        else:
            task = self._build_pickup_session_1_task(customer, order, is_retry=is_retry)
        self.pool.enqueue(task)

        if math.isfinite(customer.patience_queue):
            self.env.process(
                self._renege_watcher(customer, task, float(customer.patience_queue))
            )

    # ------------------------------------------------------------------
    # Storage & ETA helpers for counter interaction
    # ------------------------------------------------------------------

    def _is_unit_ready(self, unit: StorageItem) -> bool:
        if unit.state == "SHELVED":
            return True
        if self.config.logistics.notify_at == "scan" and unit.state == "ACCEPTED":
            return True
        if self.config.logistics.hot_pick and unit.state == "AT_DOCK":
            return True
        return False

    def _classify_order_units(
        self, order: Order
    ) -> tuple[list[StorageItem], list[StorageItem]]:
        units: list[StorageItem] = list(order.parcels) if order.parcels else [order]
        ready: list[StorageItem] = []
        pending: list[StorageItem] = []
        for u in units:
            if self._is_unit_ready(u):
                ready.append(u)
            elif u.state in ("IN_TRANSIT", "AT_DOCK", "RECEIVING", "ACCEPTED"):
                pending.append(u)
        return ready, pending

    def _compute_scaled_search_duration(
        self, units: list[StorageItem], base_duration: float
    ) -> float:
        if not units:
            return float(base_duration)
        in_ovf = any(bool(u.in_overflow) for u in units)
        use_hot_pick = any(u.state == "AT_DOCK" for u in units)
        return self.storage.compute_search_duration(
            base_duration,
            in_overflow=in_ovf,
            hot_pick=use_hot_pick,
        )

    def _reserve_units(self, customer: Customer, units: list[StorageItem], now: float) -> list[StorageItem]:
        reserved: list[StorageItem] = []
        for u in units:
            if self._is_unit_ready(u):
                self.storage.reserve_for_handout(u, now=now)
                reserved.append(u)
        if reserved:
            self._customer_reserved_units.setdefault(customer.entity_id, []).extend(reserved)
            self._on_stock_change(now)
        return reserved

    def _release_customer_reservations(self, customer: Customer, now: float) -> None:
        reserved = self._customer_reserved_units.pop(customer.entity_id, [])
        changed = False
        accepted_released: list[Parcel] = []
        for u in reserved:
            if u.state == "RESERVED_FOR_HANDOUT":
                self.storage.release_reservation(u, now=now)
                changed = True
                if isinstance(u, Parcel) and u.state == "ACCEPTED":
                    accepted_released.append(u)
        if accepted_released and (self.round_the_clock or self.is_open):
            self.logistics._schedule_shelving(accepted_released, shipment=None, now=now)
        if changed:
            self._on_stock_change(now)

    def _finalize_reserved_units(self, customer: Customer, now: float) -> None:
        reserved = self._customer_reserved_units.pop(customer.entity_id, [])
        if not reserved:
            return
        for u in reserved:
            if u.state != "RESERVED_FOR_HANDOUT":
                continue
            slots = 1 if isinstance(u, Parcel) else (len(u.parcels) if u.parcels else int(u.parcel_count))
            if customer.will_refuse:
                self.storage.record_refusal(u, now=now, move_to_returns=True)
                self.stats.record_parcel_exit(
                    now, outcome="refuse", slots=slots, arrived_at=u.arrived_at
                )
            else:
                self.storage.complete_handover(u, now=now)
                self.stats.record_parcel_exit(
                    now, outcome="handover", slots=slots, arrived_at=u.arrived_at
                )
        self._on_stock_change(now)

    def _estimate_units_eta(self, pending_units: list[StorageItem], now: float) -> float:
        if not pending_units:
            return now
        staff_c = max(1, self.pool.active_staff_count(), len(self.pool.agents))
        notify_shelve = self.config.logistics.notify_at == "shelve"
        dock_scan_backlog = sum(
            1 for p in self.storage.parcels.values() if p.state in ("AT_DOCK", "RECEIVING")
        )
        accepted_backlog = sum(
            1 for p in self.storage.parcels.values() if p.state == "ACCEPTED"
        )

        max_eta = now
        for u in pending_units:
            if u.state == "IN_TRANSIT":
                ship_id = u.shipment_id
                ship = self.scheduler.shipments_by_id.get(ship_id) if ship_id else None
                if ship is None or ship.state == "CANCELLED":
                    return math.inf
                arr_est = (
                    float(ship.actual_arrival)
                    if ship.actual_arrival is not None
                    else float(ship.scheduled_arrival) + (float(ship.delay_sec) if ship.state == "DELAYED" else 0.0)
                )
                arr_est = max(now, arr_est)
                batch_slots = sum(
                    (len(o.parcels) if o.parcels else int(o.parcel_count))
                    for oid in ship.order_ids
                    for o in [self.storage.orders.get(oid)]
                    if o is not None
                )
                batch_slots = max(1, batch_slots)
                per_parcel = self._mean_scan + (self._mean_shelve if notify_shelve else 0.0)
                proc_est = (self._mean_unload + float(batch_slots) * per_parcel) / float(staff_c)
                eta_u = arr_est + proc_est
            elif u.state in ("AT_DOCK", "RECEIVING"):
                n_scan = max(1, dock_scan_backlog)
                eta_u = now + float(n_scan) * self._mean_scan / float(staff_c)
                if notify_shelve:
                    eta_u += float(n_scan + accepted_backlog) * self._mean_shelve / float(staff_c)
            elif u.state == "ACCEPTED":
                if not notify_shelve:
                    eta_u = now
                elif (
                    self.storage.overflow_policy == "BLOCK"
                    and self.storage.available_shelf_slots <= 0
                ):
                    return math.inf
                else:
                    n_acc = max(1, accepted_backlog)
                    eta_u = now + float(n_acc) * self._mean_shelve / float(staff_c)
            else:
                return math.inf
            if eta_u > max_eta:
                max_eta = eta_u
        return float(max_eta)

    def _should_wait_for_delivery(self, pending_units: list[StorageItem], now: float) -> bool:
        if not pending_units:
            return False
        if not self.round_the_clock and not self.is_open:
            return False
        if self.config.customer.wait_policy == "uninformed":
            return True
        eta = self._estimate_units_eta(pending_units, now)
        if not math.isfinite(eta):
            return False
        close_t = self._current_day_close_t(now)
        return (eta - now) <= float(self.config.customer.eta_max_wait_sec) and eta < close_t

    # ------------------------------------------------------------------
    # Tasks, Fitting, Waiting Delivery, and Reneging
    # ------------------------------------------------------------------

    def _renege_watcher(
        self,
        customer: Customer,
        task: Task,
        patience_sec: float,
    ) -> Generator[simpy.Event, Any, None]:
        stop_event = self._active_watchers.get(task.task_id)
        timeout_ev = self.env.timeout(patience_sec)
        if stop_event is not None:
            yield self.env.any_of([timeout_ev, stop_event])
        else:
            yield timeout_ev

        if stop_event is not None and stop_event.triggered:
            return

        now = float(self.env.now)
        if self.pool.cancel(task):
            self._active_watchers.pop(task.task_id, None)
            self._release_customer_reservations(customer, now)
            if customer.can_trigger("renege"):
                customer.transition("renege", now, station="queue")
            customer.t_exit = now
            self.stats.record_renege(now, customer.entity_id)
            self.trace_logger.log(
                now,
                "end",
                customer.entity_id,
                "queue",
                {"outcome": "ABANDONED_QUEUE"},
            )

    def _build_return_only_task(self, customer: Customer) -> Task:
        durs = customer.service_durations
        prios = self.config.staff.class_priorities
        task_id = f"T:{customer.customer_id}:1"
        stop_watch = self.env.event()
        self._active_watchers[task_id] = stop_watch

        def _on_start(t_obj: Task, now: float) -> None:
            ev = self._active_watchers.pop(t_obj.task_id, None)
            if ev is not None and not ev.triggered:
                ev.succeed()
            customer.t_start_1 = now
            customer.transition("start_service_1", now, station="counter")
            self.stats.record_start_service_1(now, customer.entity_id, customer.arrival_time)

        def _on_done(t_obj: Task, now: float) -> None:
            customer.t_end_1 = now
            customer.t_exit = now
            customer.transition("complete_return", now, station="counter")
            wq1 = max(0.0, float(customer.t_start_1 or now) - customer.arrival_time)
            service_total = t_obj.total_duration
            self.stats.record_served(
                now,
                customer.entity_id,
                t_arr=customer.arrival_time,
                wq1=wq1,
                service_total=service_total,
            )
            self.trace_logger.log(
                now,
                "end",
                customer.entity_id,
                "counter",
                {"outcome": "DONE", "service_total": service_total, "wq1": wq1},
            )

        return Task(
            task_id=task_id,
            kind="return_only",
            base_prio=int(prios.get(2, 2)),
            priority_class=2,
            steps=[
                Step("IDENTIFY", durs["identify"], safe_point_after=False),
                Step("RETURN_PROCESS", durs["return_process"], safe_point_after=False),
            ],
            entity=customer,
            on_start=_on_start,
            on_done=_on_done,
        )

    def _record_customer_done(self, customer: Customer, now: float, service_total: float) -> None:
        customer.t_exit = now
        wq1 = max(0.0, float(customer.t_start_1 or now) - customer.arrival_time)
        w_deliv: float | None = None
        if customer.t_wait_start is not None and customer.t_wait_end is not None:
            w_deliv = max(0.0, float(customer.t_wait_end) - float(customer.t_wait_start))
        self.stats.record_served(
            now,
            customer.entity_id,
            t_arr=customer.arrival_time,
            wq1=wq1,
            service_total=service_total,
            w_deliv=w_deliv,
        )
        self.trace_logger.log(
            now,
            "end",
            customer.entity_id,
            "counter",
            {"outcome": "DONE", "service_total": service_total, "wq1": wq1},
        )

    def _handle_leave_not_ready(
        self,
        customer: Customer,
        order: Order,
        pending_units: list[StorageItem],
        now: float,
        *,
        can_retry: bool,
        split: bool,
    ) -> None:
        will_retry = bool(customer.will_retry and can_retry and len(pending_units) > 0)
        event_name = "split_and_leave" if split else "leave_not_ready"
        customer.transition(event_name, now, station="counter")
        customer.t_exit = now
        self.stats.record_left_not_ready(now, customer.entity_id, will_retry=will_retry)
        self.trace_logger.log(
            now,
            "end",
            customer.entity_id,
            "counter",
            {"outcome": "LEFT_NOT_READY", "will_retry": will_retry, "split": split},
        )
        if will_retry:
            self.env.process(self._schedule_retry_proc(customer, order, pending_units))

    def _schedule_retry_proc(
        self,
        prev_customer: Customer,
        order: Order,
        pending_units: list[StorageItem],
    ) -> Generator[simpy.Event, Any, None]:
        events = [
            u.ready_event
            for u in pending_units
            if u.ready_event is not None and not u.ready_event.triggered
        ]
        if events:
            yield self.env.all_of(events)
        ready_t = float(self.env.now)
        if ready_t >= self.horizon_sec:
            return
        # Ensure at least one unit is actually deliverable (not expired/returned)
        ready_now, _ = self._classify_order_units(order)
        if not ready_now:
            return

        rng_ret = make_rng(self.seed, self.rep, "retry_visit", prev_customer.customer_id)
        u_lag = float(rng_ret.random())
        u_tod = float(rng_ret.random())
        lag = 0 if u_lag < 0.7 else 1
        retry_t = self._compute_post_ready_visit_time(ready_t, lag, u_tod)
        if retry_t >= self.horizon_sec:
            return
        if retry_t > ready_t:
            yield self.env.timeout(retry_t - ready_t)
        if not self.round_the_clock and not self.is_open:
            yield self.env.timeout(0.0)
        self._handle_customer_arrival(visit_type="pickup", order=order, is_retry=True)

    def _handle_post_handout_pending(
        self,
        customer: Customer,
        order: Order,
        pending_units: list[StorageItem],
        now: float,
    ) -> None:
        self.stats.record_not_ready_encounter(now, customer.entity_id)
        if self._should_wait_for_delivery(pending_units, now):
            customer.transition("split_and_wait", now, station="counter")
            self.env.process(
                self._waiting_delivery_proc(customer, order, pending_units)
            )
        else:
            self._handle_leave_not_ready(
                customer,
                order,
                pending_units,
                now,
                can_retry=True,
                split=True,
            )

    def _build_pickup_session_1_task(
        self,
        customer: Customer,
        order: Order,
        *,
        is_retry: bool,
    ) -> Task:
        durs = customer.service_durations
        prios = self.config.staff.class_priorities
        task_id = f"T:{customer.customer_id}:1"
        stop_watch = self.env.event()
        self._active_watchers[task_id] = stop_watch

        ctx: dict[str, Any] = {"branch": "NOT_READY", "pending": [], "reserved": []}

        def _on_start(t_obj: Task, now: float) -> None:
            ev = self._active_watchers.pop(t_obj.task_id, None)
            if ev is not None and not ev.triggered:
                ev.succeed()
            customer.t_start_1 = now
            customer.transition("start_service_1", now, station="counter")
            self.stats.record_start_service_1(now, customer.entity_id, customer.arrival_time)

        def _on_step_complete(t_obj: Task, step: Step, done_t: float) -> None:
            if step.name != "IDENTIFY":
                return
            ready_units, pending_units = self._classify_order_units(order)
            n_ready = len(ready_units)
            n_pend = len(pending_units)
            partial_pol = self.config.customer.partial_policy

            if not is_retry:
                total_p = n_ready + n_pend
                if total_p <= 0:
                    total_p = len(order.parcels) if order.parcels else int(order.parcel_count)
                if n_ready > 0 and (n_pend == 0 or partial_pol == "split_pickup"):
                    instant_issued = n_ready
                else:
                    instant_issued = 0
                self.stats.record_instant_fill_check(
                    done_t,
                    customer.entity_id,
                    total_parcels=total_p,
                    ready_parcels=n_ready,
                    instant_issued_parcels=instant_issued,
                )

            if n_ready == 0:
                ctx["branch"] = "NOT_READY"
                ctx["pending"] = pending_units
                return

            if n_pend > 0:
                if partial_pol == "leave_all":
                    ctx["branch"] = "LEAVE_ALL"
                    ctx["pending"] = pending_units
                    return
                if partial_pol == "wait_all":
                    ctx["branch"] = "WAIT_ALL"
                    ctx["pending"] = pending_units
                    return
                ctx["branch"] = "SPLIT_PICKUP"
            else:
                ctx["branch"] = "READY"

            ctx["pending"] = pending_units
            d_search = self._compute_scaled_search_duration(ready_units, durs["search"])
            reserved = self._reserve_units(customer, ready_units, done_t)
            ctx["reserved"] = reserved
            t_obj.steps.append(Step("SEARCH", d_search, safe_point_after=False))
            if not customer.wants_fitting:
                final_step = (
                    Step("RETURN_PROCESS", durs["return_process"], safe_point_after=False)
                    if customer.will_refuse
                    else Step("HANDOVER", durs["handover"], safe_point_after=False)
                )
                t_obj.steps.append(final_step)

        def _on_done(t_obj: Task, now: float) -> None:
            customer.t_end_1 = now
            branch = ctx["branch"]
            pending_units: list[StorageItem] = ctx["pending"]

            if branch in ("NOT_READY", "WAIT_ALL", "LEAVE_ALL"):
                self.stats.record_not_ready_encounter(now, customer.entity_id)
                if branch == "LEAVE_ALL" or not pending_units:
                    self._handle_leave_not_ready(
                        customer,
                        order,
                        pending_units,
                        now,
                        can_retry=bool(pending_units),
                        split=False,
                    )
                    return
                if self._should_wait_for_delivery(pending_units, now):
                    customer.transition("wait_delivery", now, station="counter")
                    self.env.process(
                        self._waiting_delivery_proc(customer, order, pending_units)
                    )
                else:
                    self._handle_leave_not_ready(
                        customer,
                        order,
                        pending_units,
                        now,
                        can_retry=True,
                        split=False,
                    )
                return

            if customer.wants_fitting and customer.entity_id not in self._customer_fitted:
                self.env.process(
                    self._fitting_proc(customer, order, pending_units=pending_units)
                )
                return

            self._finalize_reserved_units(customer, now)
            if branch == "SPLIT_PICKUP" and pending_units:
                self._handle_post_handout_pending(customer, order, pending_units, now)
                return

            fsm_event = "complete_return" if customer.will_refuse else "complete_handover"
            customer.transition(fsm_event, now, station="counter")
            self._record_customer_done(customer, now, t_obj.total_duration)

        return Task(
            task_id=task_id,
            kind="session_1",
            base_prio=int(prios.get(1, 1)),
            priority_class=1,
            steps=[Step("IDENTIFY", durs["identify"], safe_point_after=False)],
            entity=customer,
            on_start=_on_start,
            on_step_complete=_on_step_complete,
            on_done=_on_done,
        )

    def _waiting_delivery_proc(
        self,
        customer: Customer,
        order: Order,
        pending_units: list[StorageItem],
    ) -> Generator[simpy.Event, Any, None]:
        now = float(self.env.now)
        customer.t_wait_start = now
        self._waiting_delivery_customers[customer.entity_id] = customer

        ready_evs = [
            u.ready_event
            for u in pending_units
            if u.ready_event is not None and not u.ready_event.triggered
        ]
        ready_all_ev = self.env.all_of(ready_evs) if ready_evs else self.env.timeout(0.0)
        close_ev = self._delivery_close_event

        wait_events: list[simpy.Event] = [ready_all_ev, close_ev]
        patience_ev: simpy.Event | None = None
        if (
            self.config.customer.wait_policy == "uninformed"
            and math.isfinite(customer.patience_delivery)
        ):
            patience_ev = self.env.timeout(float(customer.patience_delivery))
            wait_events.append(patience_ev)

        res = yield self.env.any_of(wait_events)
        self._waiting_delivery_customers.pop(customer.entity_id, None)
        end_t = float(self.env.now)
        customer.t_wait_end = end_t

        if close_ev in res or close_ev.triggered or (not self.round_the_clock and not self.is_open):
            if customer.can_trigger("close"):
                customer.transition("close", end_t, station="waiting_room")
            customer.t_exit = end_t
            self.stats.record_left_at_close(end_t, customer.entity_id)
            self.trace_logger.log(
                end_t,
                "end",
                customer.entity_id,
                "waiting_room",
                {"outcome": "LEFT_AT_CLOSE"},
            )
            return

        if ready_all_ev in res or ready_all_ev.triggered:
            customer.transition("delivery_ready", end_t, station="waiting_room")
            customer.t_enq_2 = end_t
            task = self._build_delivery_session_2_task(customer, order, pending_units)
            self.pool.enqueue(task)
            if math.isfinite(customer.patience_queue):
                self.env.process(
                    self._renege_watcher(customer, task, float(customer.patience_queue))
                )
            return

        # Uninformed delivery patience expired
        if patience_ev is not None and patience_ev in res:
            if customer.can_trigger("renege_wait"):
                customer.transition("renege_wait", end_t, station="waiting_room")
            customer.t_exit = end_t
            self.stats.record_abandoned_wait(end_t, customer.entity_id)
            self.trace_logger.log(
                end_t,
                "end",
                customer.entity_id,
                "waiting_room",
                {"outcome": "ABANDONED_WAIT"},
            )

    def _next_session2_task_id(self, customer: Customer) -> str:
        self._session2_seq += 1
        return f"T:{customer.customer_id}:2:{self._session2_seq}"

    def _build_delivery_session_2_task(
        self,
        customer: Customer,
        order: Order,
        target_units: list[StorageItem],
    ) -> Task:
        durs = customer.service_durations
        prio = int(self.config.staff.class_priorities.get(0, 0))
        task_id = self._next_session2_task_id(customer)
        stop_watch = self.env.event()
        self._active_watchers[task_id] = stop_watch

        ctx: dict[str, Any] = {"reserved": []}

        def _on_start(t_obj: Task, now: float) -> None:
            ev = self._active_watchers.pop(t_obj.task_id, None)
            if ev is not None and not ev.triggered:
                ev.succeed()
            customer.t_start_2 = now
            customer.transition("start_service_2", now, station="counter")
            self.stats.record_start_service_2(now, customer.entity_id, float(customer.t_enq_2 or now))

            ready_now, _ = self._classify_order_units(order)
            d_search = (
                self._compute_scaled_search_duration(ready_now, durs["search"])
                if ready_now
                else durs["search"]
            )
            reserved = self._reserve_units(customer, ready_now, now)
            ctx["reserved"] = reserved
            if reserved:
                t_obj.steps.append(Step("SEARCH", d_search, safe_point_after=False))
                if not (customer.wants_fitting and customer.entity_id not in self._customer_fitted):
                    final_step = (
                        Step("RETURN_PROCESS", durs["return_process"], safe_point_after=False)
                        if customer.will_refuse
                        else Step("HANDOVER", durs["handover"], safe_point_after=False)
                    )
                    t_obj.steps.append(final_step)

        def _on_done(t_obj: Task, now: float) -> None:
            customer.t_end_2 = now
            reserved: list[StorageItem] = ctx["reserved"]
            if not reserved:
                # Units expired or were returned before session 2 started
                _, pend = self._classify_order_units(order)
                self._handle_leave_not_ready(
                    customer, order, pend, now, can_retry=False, split=True
                )
                return

            if customer.wants_fitting and customer.entity_id not in self._customer_fitted:
                self.env.process(
                    self._fitting_proc(customer, order, pending_units=[])
                )
                return

            self._finalize_reserved_units(customer, now)
            fsm_event = "complete_return" if customer.will_refuse else "complete_handover"
            customer.transition(fsm_event, now, station="counter")
            first_dur = (
                float(customer.t_end_1 - customer.t_start_1)
                if customer.t_start_1 is not None and customer.t_end_1 is not None
                else 0.0
            )
            fit_dur = (
                float(customer.service_durations["fitting"])
                if customer.entity_id in self._customer_fitted
                else 0.0
            )
            self._record_customer_done(customer, now, first_dur + fit_dur + t_obj.total_duration)

        return Task(
            task_id=task_id,
            kind="session_2",
            base_prio=prio,
            priority_class=0,
            steps=[],
            entity=customer,
            on_start=_on_start,
            on_done=_on_done,
        )

    def _fitting_proc(
        self,
        customer: Customer,
        order: Order,
        *,
        pending_units: list[StorageItem],
    ) -> Generator[simpy.Event, Any, None]:
        if self.fitting_rooms is None:
            raise RuntimeError("FittingRooms capacity is zero but a fitting was requested")

        self._customer_fitted.add(customer.entity_id)
        enter_t = float(self.env.now)
        if customer.can_trigger("start_fitting"):
            customer.transition("start_fitting", enter_t, station="fitting")

        self.pool.acquire_external_hold()
        request = self.fitting_rooms.request()
        acquired = False
        close_fit_ev = self._hard_close_fitting_event
        try:
            res_req = yield self.env.any_of([request, close_fit_ev])
            if close_fit_ev in res_req or close_fit_ev.triggered:
                if request.triggered:
                    self.fitting_rooms.release(request)
                else:
                    request.cancel()
                now_c = float(self.env.now)
                self._release_customer_reservations(customer, now_c)
                if customer.can_trigger("hard_close"):
                    customer.transition("hard_close", now_c, station="fitting")
                customer.t_exit = now_c
                self.stats.record_left_at_close(now_c, customer.entity_id)
                self.trace_logger.log(
                    now_c,
                    "end",
                    customer.entity_id,
                    "fitting",
                    {"outcome": "LEFT_AT_CLOSE"},
                )
                return

            acquired = True
            fit_dur = float(customer.service_durations["fitting"])
            if self.config.staff.lock_staff_on_fitting and fit_dur > 0.0:
                lock_task = Task(
                    task_id=f"FITLOCK:{customer.customer_id}:{self._session2_seq + 1}",
                    kind="session_1",
                    base_prio=int(self.config.staff.class_priorities.get(0, 0)),
                    priority_class=0,
                    steps=[Step("FITTING_LOCK", fit_dur)],
                    entity=None,
                )
                self.pool.enqueue(lock_task)

            res_fit = yield self.env.any_of([self.env.timeout(fit_dur), close_fit_ev])
            end = float(self.env.now)
            if close_fit_ev in res_fit or close_fit_ev.triggered:
                self._release_customer_reservations(customer, end)
                if customer.can_trigger("hard_close"):
                    customer.transition("hard_close", end, station="fitting")
                customer.t_exit = end
                self.stats.record_left_at_close(end, customer.entity_id)
                self.trace_logger.log(
                    end,
                    "end",
                    customer.entity_id,
                    "fitting",
                    {"outcome": "LEFT_AT_CLOSE"},
                )
                return

            if customer.can_trigger("finish_fitting"):
                customer.transition("finish_fitting", end, station="fitting")
            customer.t_enq_2 = end
            task = self._build_fitting_session_2_task(customer, order, pending_units)
            self.pool.enqueue(task)
            if math.isfinite(customer.patience_queue):
                self.env.process(
                    self._renege_watcher(customer, task, float(customer.patience_queue))
                )
        finally:
            if acquired:
                self.fitting_rooms.release(request)
            self.pool.release_external_hold()

    def _build_fitting_session_2_task(
        self,
        customer: Customer,
        order: Order,
        pending_units: list[StorageItem],
    ) -> Task:
        durs = customer.service_durations
        prio = int(self.config.staff.class_priorities.get(0, 0))
        final = (
            Step("RETURN_PROCESS", durs["return_process"], safe_point_after=False)
            if customer.will_refuse
            else Step("HANDOVER", durs["handover"], safe_point_after=False)
        )
        task_id = self._next_session2_task_id(customer)
        stop_watch = self.env.event()
        self._active_watchers[task_id] = stop_watch

        def _on_start(t_obj: Task, now: float) -> None:
            ev = self._active_watchers.pop(t_obj.task_id, None)
            if ev is not None and not ev.triggered:
                ev.succeed()
            customer.t_start_2 = now
            customer.transition("start_service_2", now, station="counter")
            self.stats.record_start_service_2(now, customer.entity_id, float(customer.t_enq_2 or now))

        def _on_done(t_obj: Task, now: float) -> None:
            customer.t_end_2 = now
            self._finalize_reserved_units(customer, now)
            if pending_units:
                self._handle_post_handout_pending(customer, order, pending_units, now)
                return

            fsm_event = "complete_return" if customer.will_refuse else "complete_handover"
            customer.transition(fsm_event, now, station="counter")
            first_start = customer.t_start_1 if customer.t_start_1 is not None else now
            first_end = customer.t_end_1 if customer.t_end_1 is not None else first_start
            service_total = (
                float(first_end - first_start)
                + float(customer.service_durations["fitting"])
                + t_obj.total_duration
            )
            self._record_customer_done(customer, now, service_total)

        return Task(
            task_id=task_id,
            kind="session_2",
            base_prio=prio,
            priority_class=0,
            steps=[final],
            entity=customer,
            on_start=_on_start,
            on_done=_on_done,
        )

    def finalize(self) -> RunResult:
        """Finalize Mode B KPIs, staff utilization, storage metrics, and invariants."""
        t_end = float(self.env.now)
        self._flush_day_overtime()
        return self.stats.finalize(
            t_end=t_end,
            seed=self.seed,
            rep=self.rep,
            trace_logger=self.trace_logger,
            sl_threshold_sec=self.sl_threshold_sec,
            storage=self.storage,
            breaks_sec=self.config.arrivals.breaks_sec,
        )


__all__ = [
    "LogisticsController",
    "LogisticsSimulation",
    "ModeASimulation",
    "ModeBSimulation",
    "OrderGenerator",
    "ShipmentScheduler",
]
