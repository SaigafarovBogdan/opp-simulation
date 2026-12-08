"""SimPy simulation builder for PVZ modes (Stage 3: exogenous Mode A)."""

from __future__ import annotations

import math
from collections.abc import Generator, Sequence
from typing import Any

import numpy as np
import simpy

from pvzsim.core.arrivals import daily_rates, nhpp_by_inversion
from pvzsim.core.distributions import DistributionSampler, make_sampler
from pvzsim.core.rng import make_rng
from pvzsim.core.stats import RunResult, StatsCollector
from pvzsim.model.config import SECONDS_PER_DAY, ScenarioConfig
from pvzsim.model.entities import Customer, Step, Task
from pvzsim.model.staff import StaffPool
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
            if not self._is_within_open_hours(now):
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


__all__ = ["ModeASimulation"]
