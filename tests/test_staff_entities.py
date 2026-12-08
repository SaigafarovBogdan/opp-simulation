"""Unit and SimPy integration tests for entities (`entities.py`) and `StaffPool` (`staff.py`)."""

from __future__ import annotations

import math

import pytest
import simpy

from pvzsim.core.fsm import IllegalTransitionError
from pvzsim.model.config import SECONDS_PER_DAY, SECONDS_PER_HOUR, EmployeeConfig, ShiftInterval, StaffConfig
from pvzsim.model.entities import Customer, Order, Parcel, Shipment, Step, Task
from pvzsim.model.staff import ALL_EMPLOYEE_STATES, StaffPool, TaskQueue
from pvzsim.runtime.trace import TraceLogger


def test_step_and_task_validation_and_properties() -> None:
    s1 = Step(name="identify", duration=15.0)
    s2 = Step(name="search", duration=30.0, safe_point_after=True, meta={"zone": "A"})
    assert s1.duration == 15.0
    assert not s1.safe_point_after
    assert s2.safe_point_after
    assert s2.meta == {"zone": "A"}

    with pytest.raises(ValueError):
        Step(name="bad", duration=-1.0)
    with pytest.raises(ValueError):
        Step(name="bad_nan", duration=float("nan"))

    task = Task(task_id="T:1", kind="session_1", base_prio=1, steps=[s1, s2])
    assert task.current_step is s1
    assert not task.is_finished
    assert task.total_duration == 45.0
    task.i = 2
    assert task.current_step is None
    assert task.is_finished

    with pytest.raises(ValueError):
        Task(task_id="T:bad", kind="unknown_kind", base_prio=1, steps=[s1])
    with pytest.raises(ValueError):
        Task(task_id="T:bad2", kind="admin", base_prio=5, steps=[s1], i=-1)
    with pytest.raises(ValueError):
        Task(task_id="T:bad3", kind="admin", base_prio=5, steps=[s1], remaining=-0.1)


def test_customer_order_parcel_shipment_fsm_wrappers() -> None:
    tl = TraceLogger(level="full")

    # Customer happy path with fitting
    cust = Customer(
        customer_id=42,
        arrival_time=100.0,
        visit_type="pickup",
        order_ids=["101"],
        n_parcels=1,
        service_durations={"identify": 12.0, "search": 25.0, "fitting": 180.0, "handover": 20.0},
        patience_queue=300.0,
        patience_delivery=600.0,
        wants_fitting=True,
        trace_logger=tl,
    )
    assert cust.entity_id == "C:42"
    assert cust.state == "ARRIVED"
    assert cust.can_trigger("enqueue_1")
    cust.transition("enqueue_1", t=100.0)
    cust.transition("start_service_1", t=110.0, station="counter")
    cust.transition("start_fitting", t=147.0, station="fitting")
    cust.transition("finish_fitting", t=327.0)
    cust.transition("start_service_2", t=330.0, station="counter")
    cust.transition("complete_handover", t=350.0, station="counter")
    assert cust.state == "DONE"

    with pytest.raises(IllegalTransitionError):
        cust.transition("renege", t=360.0)
    with pytest.raises(ValueError):
        Customer(customer_id=99, visit_type="invalid")

    # Order + Parcel
    env = simpy.Environment()
    ready_ev = env.event()
    order = Order(
        order_id="101",
        parcel_count=2,
        created_at=10.0,
        ready_event=ready_ev,
        trace_logger=tl,
    )
    assert order.entity_id == "O:101"
    assert order.state == "IN_TRANSIT"
    order.transition("arrive_at_dock", t=50.0)
    order.arrived_at = 50.0
    order.transition("start_receiving", t=55.0)
    order.transition("scan_complete", t=69.0)
    order.transition("shelve", t=87.0, station="shelves")
    assert order.state == "SHELVED"

    parcel = Parcel(parcel_id="101-1", order_id="101", trace_logger=tl)
    assert parcel.entity_id == "P:101-1"
    assert parcel.state == "IN_TRANSIT"
    parcel.transition("arrive_at_dock", t=50.0)
    assert parcel.state == "AT_DOCK"

    # Shipment
    ship = Shipment(
        shipment_id="S:7",
        scheduled_arrival=36000.0,
        order_ids=["101"],
        trace_logger=tl,
    )
    assert ship.entity_id == "S:7"
    assert ship.state == "SCHEDULED"
    ship.transition("depart", t=28800.0)
    ship.transition("delay", t=36000.0)
    ship.transition("arrive", t=36600.0)
    ship.actual_arrival = 36600.0
    ship.transition("start_unloading", t=36610.0)
    ship.transition("finish_processing", t=37000.0)
    assert ship.state == "PROCESSED"

    # Trace events recorded
    assert any(ev.kind == "fsm" and ev.ent == "C:42" and ev.station == "queue" for ev in tl.events)
    assert any(ev.kind == "fsm" and ev.ent == "O:101" and ev.station == "shelves" for ev in tl.events)
    assert any(ev.kind == "fsm" and ev.ent == "S:7" and ev.data["to"] == "PROCESSED" for ev in tl.events)


def test_task_queue_fifo_cancel_requeue_and_callbacks() -> None:
    env = simpy.Environment()
    tl = TraceLogger(level="full")
    q_changes: list[tuple[float, int]] = []
    waits: list[tuple[str, float, bool]] = []

    tq = TaskQueue(
        env=env,
        trace_logger=tl,
        on_queue_change=lambda t, q_len: q_changes.append((t, q_len)),
        on_task_wait=lambda task, w: waits.append((task.task_id, w, task.cancelled)),
    )

    c1 = Customer(customer_id=1, arrival_time=10.0, trace_logger=tl)
    c2 = Customer(customer_id=2, arrival_time=10.0, trace_logger=tl)
    c3 = Customer(customer_id=3, arrival_time=12.0, trace_logger=tl)

    t1 = Task(task_id="T:1", kind="session_1", base_prio=1, steps=[Step("s", 5.0)], entity=c1)
    t2 = Task(task_id="T:2", kind="session_1", base_prio=1, steps=[Step("s", 5.0)], entity=c2)
    t3 = Task(task_id="T:3", kind="session_1", base_prio=1, steps=[Step("s", 5.0)], entity=c3)

    tq.enqueue(t1, now=10.0)
    tq.enqueue(t2, now=10.0)
    tq.enqueue(t3, now=12.0)
    assert tq.length == 3

    # Cancel middle task t2 at t=15
    assert tq.cancel(t2, now=15.0) is True
    assert t2.cancelled is True
    assert tq.length == 2
    assert tq.cancel(t2, now=16.0) is False  # already cancelled

    # Mark t1 externally cancelled? No, test normal pop of t1 then t3
    popped1 = tq.pop_next(now=20.0)
    assert popped1 is t1
    assert tq.cancel(t1, now=21.0) is False  # already popped

    # Requeue t1 at t=25 preserving original t_enq=10.0 and step i=1
    t1.i = 1
    tq.requeue(t1, now=25.0)
    assert t1.t_enq == 10.0
    assert t1.i == 1
    assert tq.length == 2

    # Because t1 kept t_enq=10.0 < t3.t_enq=12.0, t1 pops before t3
    assert tq.pop_next(now=30.0) is t1
    assert tq.pop_next(now=35.0) is t3
    assert tq.pop_next(now=40.0) is None
    assert tq.length == 0

    assert q_changes == [
        (10.0, 1),
        (10.0, 2),
        (12.0, 3),
        (15.0, 2),
        (20.0, 1),
        (25.0, 2),
        (30.0, 1),
        (35.0, 0),
    ]
    assert waits == [
        ("T:2", 5.0, True),
        ("T:1", 10.0, False),
        ("T:1", 5.0, False),
        ("T:3", 23.0, False),
    ]
    deq_events = [ev for ev in tl.events if ev.kind == "queue_deq"]
    assert len(deq_events) == 4
    assert deq_events[0].data["reason"] == "cancelled"
    assert deq_events[0].ent == "C:2"


def test_cancelled_task_not_served_by_staff_pool() -> None:
    env = simpy.Environment()
    tl = TraceLogger(level="full")
    staff_cfg = StaffConfig(
        employees=[
            EmployeeConfig(
                emp_id="E1",
                shifts=[ShiftInterval(start_sec=0.0, end_sec=200.0)],
            )
        ]
    )
    pool = StaffPool(env=env, staff_cfg=staff_cfg, trace_logger=tl)

    started: list[str] = []
    done: list[str] = []

    c1 = Customer(customer_id=1, arrival_time=0.0)
    c2 = Customer(customer_id=2, arrival_time=1.0)
    c3 = Customer(customer_id=3, arrival_time=2.0)

    t1 = Task(
        task_id="T:1",
        kind="session_1",
        base_prio=1,
        steps=[Step("serve", 30.0)],
        entity=c1,
        on_start=lambda t, now: started.append(t.task_id),
        on_done=lambda t, now: done.append(t.task_id),
    )
    t2 = Task(
        task_id="T:2",
        kind="session_1",
        base_prio=1,
        steps=[Step("serve", 20.0)],
        entity=c2,
        on_start=lambda t, now: started.append(t.task_id),
        on_done=lambda t, now: done.append(t.task_id),
    )
    t3 = Task(
        task_id="T:3",
        kind="session_1",
        base_prio=1,
        steps=[Step("serve", 15.0)],
        entity=c3,
        on_start=lambda t, now: started.append(t.task_id),
        on_done=lambda t, now: done.append(t.task_id),
    )

    def driver() -> object:
        pool.enqueue(t1)
        yield env.timeout(1.0)
        pool.enqueue(t2)
        yield env.timeout(1.0)
        pool.enqueue(t3)
        # Customer 2 reneges at t=10 while E1 is still busy with Customer 1 (until t=30)
        yield env.timeout(8.0)
        assert pool.cancel(t2) is True

    env.process(driver())
    env.run(until=200.0)

    assert started == ["T:1", "T:3"]
    assert done == ["T:1", "T:3"]
    assert t2.cancelled is True

    stats = pool.get_staff_stats(200.0)
    assert math.isclose(stats["busy_time"], 45.0, abs_tol=1e-9)
    assert math.isclose(stats["idle_time"], 155.0, abs_tol=1e-9)
    assert math.isclose(stats["utilization"], 45.0 / 200.0, abs_tol=1e-9)
    assert math.isclose(sum(stats["per_agent"]["E1"].values()), 200.0, abs_tol=1e-9)


def test_staff_agent_finishes_current_task_on_shift_end() -> None:
    env = simpy.Environment()
    tl = TraceLogger(level="full")
    staff_cfg = StaffConfig(
        employees=[
            EmployeeConfig(
                emp_id="E1",
                shifts=[ShiftInterval(start_sec=0.0, end_sec=100.0)],
            )
        ]
    )
    pool = StaffPool(env=env, staff_cfg=staff_cfg, trace_logger=tl)

    events_log: list[tuple[str, float]] = []
    t1 = Task(
        task_id="T:over_shift",
        kind="session_1",
        base_prio=1,
        steps=[Step("identify", 10.0, safe_point_after=False), Step("handover", 20.0, safe_point_after=False)],
        on_start=lambda t, now: events_log.append(("t1_start", now)),
        on_done=lambda t, now: events_log.append(("t1_done", now)),
    )
    t2 = Task(
        task_id="T:after_shift",
        kind="session_1",
        base_prio=1,
        steps=[Step("serve", 10.0)],
        on_start=lambda t, now: events_log.append(("t2_start", now)),
    )

    def driver() -> object:
        yield env.timeout(90.0)
        pool.enqueue(t1)
        yield env.timeout(5.0)
        pool.enqueue(t2)

    env.process(driver())
    env.run(until=200.0)

    # t1 started at 90, finishes completely at 120 despite shift_end=100; t2 is NOT started
    assert events_log == [("t1_start", 90.0), ("t1_done", 120.0)]
    assert pool.queue_len() == 1
    assert pool.active_staff_count() == 0
    assert pool.agents[0].state == "OFF_SHIFT"

    stats = pool.get_staff_stats(200.0)
    e1_times = stats["per_agent"]["E1"]
    assert math.isclose(e1_times["IDLE"], 90.0, abs_tol=1e-9)
    assert math.isclose(e1_times["SERVING_SESSION"], 30.0, abs_tol=1e-9)
    assert math.isclose(e1_times["OFF_SHIFT"], 80.0, abs_tol=1e-9)
    assert math.isclose(sum(e1_times.values()), 200.0, abs_tol=1e-9)


def test_staff_agent_yields_at_safe_point_on_shift_end_and_handoff() -> None:
    env = simpy.Environment()
    staff_cfg = StaffConfig(
        employees=[
            EmployeeConfig(emp_id="E1", shifts=[ShiftInterval(start_sec=0.0, end_sec=50.0)]),
            EmployeeConfig(emp_id="E2", shifts=[ShiftInterval(start_sec=60.0, end_sec=120.0)]),
        ]
    )
    pool = StaffPool(env=env, staff_cfg=staff_cfg)

    completed_steps: list[tuple[str, float]] = []
    done_times: list[float] = []
    task = Task(
        task_id="T:receive",
        kind="receive",
        base_prio=3,
        steps=[
            Step("unload", 20.0, safe_point_after=True),
            Step("scan_1", 15.0, safe_point_after=True),
        ],
        on_step_complete=lambda t, s, now: completed_steps.append((s.name, now)),
        on_done=lambda t, now: done_times.append(now),
    )

    def driver() -> object:
        yield env.timeout(40.0)
        pool.enqueue(task)

    env.process(driver())
    env.run(until=120.0)

    # E1 finishes step 0 ("unload") at t=60 (> shift_end=50), yields at safe_point_after,
    # requeues task with i=1, goes OFF_SHIFT; E2 starts at t=60 and finishes step 1 at t=75.
    assert completed_steps == [("unload", 60.0), ("scan_1", 75.0)]
    assert done_times == [75.0]
    assert task.is_finished
    assert task.t_enq == 40.0  # preserved on requeue!


def test_close_policies_serve_queued_vs_hard_close() -> None:
    # 1) serve_queued: queued customers are drained in overtime past shift_end
    env1 = simpy.Environment()
    cfg1 = StaffConfig(employees=[EmployeeConfig(emp_id="E1", shifts=[ShiftInterval(0.0, 100.0)])])
    pool1 = StaffPool(env=env1, staff_cfg=cfg1)
    done1: list[tuple[str, float]] = []

    def sim1() -> object:
        yield env1.timeout(90.0)
        pool1.enqueue(Task("T1", "session_1", 1, [Step("s", 20.0)], on_done=lambda t, n: done1.append((t.task_id, n))))
        pool1.enqueue(Task("T2", "session_1", 1, [Step("s", 15.0)], on_done=lambda t, n: done1.append((t.task_id, n))))
        yield env1.timeout(10.0)  # t = 100.0
        pool1.close_now(100.0, hard_close=False)

    env1.process(sim1())
    env1.run(until=200.0)
    assert done1 == [("T1", 110.0), ("T2", 125.0)]
    assert pool1.queue_len() == 0
    assert pool1.agents[0].state == "OFF_SHIFT"

    # 2) hard_close: queued customers are cancelled immediately at close, active task finishes
    env2 = simpy.Environment()
    tl2 = TraceLogger(level="full")
    cfg2 = StaffConfig(employees=[EmployeeConfig(emp_id="E1", shifts=[ShiftInterval(0.0, 100.0)])])
    pool2 = StaffPool(env=env2, staff_cfg=cfg2, trace_logger=tl2)
    done2: list[tuple[str, float]] = []
    cancelled_list: list[Task] = []

    def sim2() -> object:
        yield env2.timeout(90.0)
        pool2.enqueue(Task("T1", "session_1", 1, [Step("s", 20.0)], on_done=lambda t, n: done2.append((t.task_id, n))))
        pool2.enqueue(Task("T2", "session_1", 1, [Step("s", 15.0)], on_done=lambda t, n: done2.append((t.task_id, n))))
        yield env2.timeout(10.0)  # t = 100.0
        cancelled_list.extend(pool2.close_now(100.0, hard_close=True))

    env2.process(sim2())
    env2.run(until=200.0)
    assert done2 == [("T1", 110.0)]
    assert [t.task_id for t in cancelled_list] == ["T2"]
    assert cancelled_list[0].cancelled is True
    assert pool2.queue_len() == 0
    assert pool2.agents[0].state == "OFF_SHIFT"
    assert any(ev.kind == "queue_deq" and ev.data.get("reason") == "hard_close" for ev in tl2.events)


def test_round_the_clock_and_overlapping_shifts_and_littles_law() -> None:
    # 1) round_the_clock with idle and busy accounting
    env = simpy.Environment()
    cfg = StaffConfig(employees=[EmployeeConfig(emp_id="E1", shifts=[ShiftInterval(9 * 3600.0, 21 * 3600.0)])])
    wait_sum = 0.0
    q_integral = 0.0
    last_q_t = 0.0
    last_q_len = 0

    def on_q_change(t: float, q_len: int) -> None:
        nonlocal q_integral, last_q_t, last_q_len
        q_integral += last_q_len * (t - last_q_t)
        last_q_t = t
        last_q_len = q_len

    def on_wait(task: Task, w: float) -> None:
        nonlocal wait_sum
        wait_sum += w

    horizon = 2.0 * SECONDS_PER_DAY
    pool = StaffPool(
        env=env,
        staff_cfg=cfg,
        round_the_clock=True,
        horizon_sec=horizon,
        on_queue_change=on_q_change,
        on_task_wait=on_wait,
    )

    def arrivals() -> object:
        # Three overlapping tasks -> queueing happens, plus one left in queue at horizon
        for k in range(4):
            pool.enqueue(Task(f"T:{k}", "session_1", 1, [Step("s", 100.0)]))
            yield env.timeout(10.0)
        # Task at horizon boundary: arrives at horizon - 20, waits 20s in queue while another runs?
        yield env.timeout(horizon - env.now - 20.0)
        pool.enqueue(Task("T:last1", "session_1", 1, [Step("s", 50.0)]))
        pool.enqueue(Task("T:last2", "session_1", 1, [Step("s", 50.0)]))

    env.process(arrivals())
    env.run(until=horizon)

    on_q_change(horizon, last_q_len)
    total_wait = wait_sum + pool.queued_wait_sum(horizon)
    assert math.isclose(q_integral, total_wait, abs_tol=1e-9)

    stats = pool.get_staff_stats(horizon)
    assert set(stats["time_by_state"].keys()) == set(ALL_EMPLOYEE_STATES)
    assert math.isclose(stats["on_shift_time"], horizon, abs_tol=1e-9)
    assert math.isclose(stats["busy_time"], 420.0, abs_tol=1e-9)
    assert stats["active_staff_count"] == 1

    # 2) Multi-employee overlapping shifts (default Ozon: E1 09-21, E2 16-21)
    env2 = simpy.Environment()
    cfg2 = StaffConfig()
    pool2 = StaffPool(env=env2, staff_cfg=cfg2, horizon_sec=SECONDS_PER_DAY)
    counts: dict[float, int] = {}

    def probe() -> object:
        for h in (8, 10, 17, 22):
            yield env2.timeout(h * SECONDS_PER_HOUR - env2.now)
            counts[float(h)] = pool2.active_staff_count()

    env2.process(probe())
    env2.run(until=SECONDS_PER_DAY)
    assert counts == {8.0: 0, 10.0: 1, 17.0: 2, 22.0: 0}
