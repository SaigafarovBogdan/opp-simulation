from __future__ import annotations

import math

import simpy

from pvzsim.experiments import solve_cobham, solve_kleinrock_aging, solve_preemptive_resume
from pvzsim.model.config import EmployeeConfig, ShiftInterval, StaffConfig
from pvzsim.model.entities import Step, Task
from pvzsim.model.staff import StaffPool, TaskQueue


def test_priority_queue_and_requeue_preserve_original_enqueue_time() -> None:
    env = simpy.Environment()
    queue = TaskQueue(env, dispatch_policy="non_preemptive_steps")
    low = Task("low", "admin", 3, [Step("x", 1)])
    high = Task("high", "admin", 0, [Step("x", 1)])
    queue.enqueue(low, 0.0)
    queue.enqueue(high, 1.0)
    assert queue.pop_next(2.0) is high
    assert queue.pop_next(2.0) is low
    low.i = 1
    queue.requeue(low, 3.0)
    assert low.t_enq == 0.0


def test_preemptive_resume_keeps_remaining_and_finishes_once() -> None:
    env = simpy.Environment()
    pool = StaffPool(
        env,
        StaffConfig(
            employees=[EmployeeConfig(emp_id="E1", shifts=[ShiftInterval(0.0, 100.0)])],
            dispatch_policy="preemptive_resume",
        ),
    )
    done: list[str] = []
    low = Task("low", "admin", 3, [Step("work", 10.0)], on_done=lambda t, n: done.append(t.task_id))
    high = Task("high", "admin", 0, [Step("work", 1.0)], on_done=lambda t, n: done.append(t.task_id))

    def arrivals():
        pool.enqueue(low)
        yield env.timeout(2.0)
        pool.enqueue(high)

    env.process(arrivals())
    env.run(until=20.0)
    assert done == ["high", "low"]
    assert low.remaining is None and low.is_finished
    assert math.isclose(low.total_duration, 10.0)


def test_priority_benchmark_limits() -> None:
    args = ([0.01, 0.01], [10.0, 20.0], [200.0, 800.0])
    cobham = solve_cobham(*args)
    preemptive = solve_preemptive_resume(*args)
    aging = solve_kleinrock_aging(*args, alpha=0.0)
    assert cobham.queue_wait[0] == aging.queue_wait[0]
    assert cobham.queue_wait[1] == aging.queue_wait[1]
    assert preemptive.effective_service[1] == 20.0 / (1.0 - 0.1)
    assert all(x >= 0.0 for x in preemptive.response_time)
