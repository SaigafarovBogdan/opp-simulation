"""Tests for Stage 7 logistics contour: OrderGenerator, ShipmentScheduler, LogisticsController."""

from __future__ import annotations

import pytest
import simpy

from pvzsim.model.config import (
    SECONDS_PER_DAY,
    SECONDS_PER_HOUR,
    DistConfig,
    EmployeeConfig,
    FlightSchedule,
    ScenarioConfig,
    ShiftInterval,
)
from pvzsim.model.entities import Step, Task
from pvzsim.model.simulation import (
    LogisticsSimulation,
)
from pvzsim.runtime.trace import TraceLogger


def _make_logistics_config(
    *,
    horizon_days: float = 1.0,
    warmup_days: float = 0.0,
    round_the_clock: bool = False,
    close_policy: str = "serve_queued",
    open_sec: float = 9.0 * SECONDS_PER_HOUR,
    close_sec: float = 21.0 * SECONDS_PER_HOUR,
    notify_at: str = "shelve",
    overflow_policy: str = "BLOCK",
    k_s: int = 100,
    k_ret: int = 50,
    t_store_days: float = 7.0,
    p_cancel: float = 0.0,
    delay_mean: float = 0.0,
    unload_mean: float = 60.0,
    scan_mean: float = 10.0,
    shelve_mean: float = 15.0,
    outbound_prep_mean: float = 30.0,
    initial_stock_mode: str = "empty",
    initial_stock_count: int = 0,
    flights: list[FlightSchedule] | None = None,
    outbound_arrival_sec: float = 20.0 * SECONDS_PER_HOUR,
    n_staff: int = 1,
) -> ScenarioConfig:
    cfg = ScenarioConfig.default_ozon()
    cfg.general.mode = "endogenous_B"
    cfg.general.horizon_days = horizon_days
    cfg.general.warmup_days = warmup_days
    cfg.general.round_the_clock = round_the_clock
    cfg.general.close_policy = close_policy
    cfg.general.open_sec = open_sec
    cfg.general.close_sec = close_sec

    cfg.arrivals.parcels_per_order_pmf = {1: 1.0}
    cfg.arrivals.cox_cv = 0.0
    cfg.arrivals.weekday_mults = [1.0]
    cfg.arrivals.promo_mults = [1.0]

    cfg.operations.unload = DistConfig(family="det", mean=unload_mean, scv=0.0)
    cfg.operations.scan = DistConfig(family="det", mean=scan_mean, scv=0.0)
    cfg.operations.shelve = DistConfig(family="det", mean=shelve_mean, scv=0.0)
    cfg.operations.outbound_prep = DistConfig(family="det", mean=outbound_prep_mean, scv=0.0)

    cfg.logistics.notify_at = notify_at
    cfg.logistics.overflow_policy = overflow_policy
    cfg.logistics.K_s = k_s
    cfg.logistics.K_ret = k_ret
    cfg.logistics.T_store_sec = t_store_days * SECONDS_PER_DAY
    cfg.logistics.p_cancel = p_cancel
    cfg.logistics.delay_dist = DistConfig(family="det", mean=delay_mean, scv=0.0)
    cfg.logistics.initial_stock_mode = initial_stock_mode
    cfg.logistics.initial_stock_count = initial_stock_count
    cfg.logistics.outbound_arrival_sec = outbound_arrival_sec
    if flights is not None:
        cfg.logistics.flights = flights

    shifts = (
        [ShiftInterval(start_sec=0.0, end_sec=SECONDS_PER_DAY)]
        if round_the_clock
        else [ShiftInterval(start_sec=open_sec, end_sec=close_sec)]
    )
    cfg.staff.employees = [
        EmployeeConfig(emp_id=f"E{i+1}", name=f"Staff {i+1}", shifts=list(shifts))
        for i in range(n_staff)
    ]
    return cfg


# ---------------------------------------------------------------------------
# 1. Cut-off rule and flight cancellation (orders transferred without loss)
# ---------------------------------------------------------------------------


def test_cutoff_assignment_and_after_last_flight_in_transit() -> None:
    """Orders bind to earliest inbound flight with cutoff >= t; late orders stay IN_TRANSIT."""
    flights = [
        FlightSchedule(flight_id="F2", arrival_sec=17.5 * 3600, cutoff_sec=15.0 * 3600, is_outbound=False),
        FlightSchedule(flight_id="F1", arrival_sec=10.0 * 3600, cutoff_sec=8.0 * 3600, is_outbound=False),
    ]
    cfg = _make_logistics_config(
        horizon_days=1.0,
        flights=flights,
        p_cancel=0.0,
    )
    # t1 <= F1 cutoff (exact boundary), t2 between F1 and F2 cutoffs, t3 > F2 cutoff
    order_times = [
        8.0 * 3600.0,   # exact cutoff of F1 -> F1:D0
        12.0 * 3600.0,  # after F1 cutoff, before F2 cutoff -> F2:D0
        16.0 * 3600.0,  # after last cutoff of horizon -> IN_TRANSIT (None)
    ]
    env = simpy.Environment()
    tl = TraceLogger(level="full")
    sim = LogisticsSimulation(env, cfg, seed=42, rep=0, trace_logger=tl, order_times=order_times)
    env.run(until=sim.horizon_sec)
    metrics = sim.finalize()

    assert len(sim.order_generator.orders) == 3
    o1, o2, o3 = sim.order_generator.orders

    assert o1.shipment_id == "F1:D0"
    assert o1.state == "SHELVED"
    assert o1.arrived_at == pytest.approx(10.0 * 3600.0)

    assert o2.shipment_id == "F2:D0"
    assert o2.state == "SHELVED"
    assert o2.arrived_at == pytest.approx(17.5 * 3600.0)

    assert o3.shipment_id is None
    assert o3.state == "IN_TRANSIT"
    assert o3.arrived_at is None
    assert metrics["conservation_ok"] is True


def test_flight_cancellation_reroutes_orders_without_loss() -> None:
    """When F1 is cancelled, its accumulated orders transfer to next non-cancelled inbound flight."""
    flights = [
        FlightSchedule(flight_id="F1", arrival_sec=10.0 * 3600, cutoff_sec=8.0 * 3600, is_outbound=False),
        FlightSchedule(flight_id="F2", arrival_sec=14.0 * 3600, cutoff_sec=12.0 * 3600, is_outbound=False),
    ]
    # Find a seed/rep where F1:D0 cancels while F2:D0 does NOT cancel under p_cancel=0.5
    chosen_seed = None
    for cand_seed in range(1, 50):
        probe_cfg = _make_logistics_config(horizon_days=1.0, flights=flights, p_cancel=0.5)
        probe_env = simpy.Environment()
        probe_sim = LogisticsSimulation(probe_env, probe_cfg, seed=cand_seed, rep=0, order_times=[])
        if probe_sim.scheduler.shipments_by_id["F1:D0"].cancelled and not probe_sim.scheduler.shipments_by_id["F2:D0"].cancelled:
            chosen_seed = cand_seed
            break
    assert chosen_seed is not None

    cfg = _make_logistics_config(horizon_days=1.0, flights=flights, p_cancel=0.5)
    order_times = [6.0 * 3600.0, 7.5 * 3600.0, 10.5 * 3600.0]
    env = simpy.Environment()
    tl = TraceLogger(level="full")
    sim = LogisticsSimulation(env, cfg, seed=chosen_seed, rep=0, trace_logger=tl, order_times=order_times)
    env.run(until=sim.horizon_sec)
    metrics = sim.finalize()

    f1 = sim.scheduler.shipments_by_id["F1:D0"]
    f2 = sim.scheduler.shipments_by_id["F2:D0"]
    assert f1.state == "CANCELLED"
    assert f1.order_ids == []
    assert f2.state == "PROCESSED"
    assert set(f2.order_ids) == {"1", "2", "3"}

    for o in sim.order_generator.orders:
        assert o.shipment_id == "F2:D0"
        assert all(p.shipment_id == "F2:D0" for p in o.parcels)
        assert o.state == "SHELVED"
        assert o.arrived_at == pytest.approx(14.0 * 3600.0)

    assert metrics["conservation_ok"] is True


def test_all_flights_cancelled_keeps_orders_in_transit() -> None:
    """If every inbound flight cancels (p_cancel=1.0), orders stay IN_TRANSIT without loss."""
    cfg = _make_logistics_config(horizon_days=1.0, p_cancel=1.0)
    env = simpy.Environment()
    sim = LogisticsSimulation(env, cfg, seed=42, rep=0, order_times=[7.0 * 3600.0, 13.0 * 3600.0])
    env.run(until=sim.horizon_sec)
    metrics = sim.finalize()

    assert all(s.state == "CANCELLED" for s in sim.scheduler.shipments)
    for o in sim.order_generator.orders:
        assert o.state == "IN_TRANSIT"
        assert o.shipment_id is None
    assert metrics["conservation_ok"] is True


# ---------------------------------------------------------------------------
# 2. Preemption of receive at safe_point_after by priority-1 customer stub
# ---------------------------------------------------------------------------


def test_receive_yields_at_safe_point_and_resumes_from_next_step() -> None:
    """Class-1 customer stub preempts class-3 receive at safe_point_after and resumes at step i."""
    flights = [
        FlightSchedule(flight_id="F1", arrival_sec=100.0, cutoff_sec=50.0, is_outbound=False),
    ]
    cfg = _make_logistics_config(
        horizon_days=1.0,
        round_the_clock=True,
        flights=flights,
        unload_mean=10.0,
        scan_mean=10.0,
        shelve_mean=10.0,
        n_staff=1,
    )
    cfg.arrivals.parcels_per_order_pmf = {3: 1.0}  # 1 order -> 3 parcels -> UNLOAD + 3 SCAN steps

    env = simpy.Environment()
    tl = TraceLogger(level="full")
    sim = LogisticsSimulation(env, cfg, seed=7, rep=0, trace_logger=tl, order_times=[10.0])

    cust_events: list[tuple[str, float]] = []

    def inject_customer() -> object:
        # At t=100: receive starts UNLOAD (100..110), then SCAN p1 (110..120), SCAN p2 (120..130), SCAN p3 (130..140).
        # Inject priority-1 customer at t=115 (mid-SCAN of parcel 1).
        yield env.timeout(115.0)
        cust_task = Task(
            task_id="CUST:STUB:1",
            kind="session_1",
            base_prio=int(cfg.staff.class_priorities[1]),
            priority_class=1,
            steps=[Step("SERVE_CLIENT", 25.0, safe_point_after=False)],
            on_start=lambda _t, now: cust_events.append(("cust_start", now)),
            on_done=lambda _t, now: cust_events.append(("cust_done", now)),
        )
        sim.pool.enqueue(cust_task)

    env.process(inject_customer())
    env.run(until=300.0)

    # Customer did NOT preempt mid-step at 115; waited until safe_point_after SCAN p1 at 120!
    assert cust_events == [("cust_start", 120.0), ("cust_done", 145.0)]

    # Verify trace events: receive yielded at step_index=2 (after UNLOAD=0, SCAN_1=1),
    # customer ran 120..145, then receive resumed at exact step_index=2 (SCAN_2)!
    unbind_recv = [
        ev for ev in tl.events
        if ev.kind == "staff_unbind" and ev.data.get("kind") == "receive"
    ]
    bind_recv = [
        ev for ev in tl.events
        if ev.kind == "staff_bind" and ev.data.get("kind") == "receive"
    ]
    assert len(unbind_recv) == 2
    assert unbind_recv[0].t == pytest.approx(120.0)
    assert unbind_recv[0].data["reason"] == "yield_safe_point"
    assert unbind_recv[0].data["step_index"] == 2

    assert len(bind_recv) == 2
    assert bind_recv[0].t == pytest.approx(100.0)
    assert bind_recv[0].data["step_index"] == 0
    assert bind_recv[1].t == pytest.approx(145.0)
    assert bind_recv[1].data["step_index"] == 2

    # Shipment finished UNLOAD(10) + 3*SCAN(30) + 25s customer gap = 165.0
    assert unbind_recv[1].t == pytest.approx(165.0)
    assert unbind_recv[1].data["reason"] == "done"

    ship = sim.scheduler.shipments_by_id["F1:D0"]
    assert ship.state == "PROCESSED"
    order = sim.order_generator.orders[0]
    assert order.state == "SHELVED"
    assert order.shelved_at == pytest.approx(195.0)  # 165 + 3*10s shelve


# ---------------------------------------------------------------------------
# 3. dock-to-ready vs dock-to-stock under notify_at == "scan" vs "shelve"
# ---------------------------------------------------------------------------


def test_dock_to_ready_vs_dock_to_stock_by_notify_at() -> None:
    """notify_at=='scan' gives dock-to-ready < dock-to-stock; 'shelve' gives equality."""
    flights = [
        FlightSchedule(flight_id="F1", arrival_sec=1000.0, cutoff_sec=500.0, is_outbound=False),
    ]
    order_times = [100.0, 200.0]

    def run_for_notify(notify_at: str) -> tuple[dict[str, object], list[tuple[float, float]]]:
        cfg = _make_logistics_config(
            horizon_days=1.0,
            round_the_clock=True,
            flights=flights,
            notify_at=notify_at,
            unload_mean=50.0,
            scan_mean=12.0,
            shelve_mean=20.0,
        )
        cfg.arrivals.parcels_per_order_pmf = {2: 1.0}
        env = simpy.Environment()
        sim = LogisticsSimulation(env, cfg, seed=99, rep=1, order_times=order_times)
        env.run(until=3000.0)
        metrics = sim.finalize()
        parcel_pairs = [
            (p.dock_to_ready, p.dock_to_stock)
            for o in sim.order_generator.orders
            for p in o.parcels
        ]
        return metrics, parcel_pairs

    m_scan, p_scan = run_for_notify("scan")
    m_shelve, p_shelve = run_for_notify("shelve")

    # Under "scan": ready_event fires at SCAN completion, before SHELVE
    assert len(p_scan) == 4
    for d2r, d2s in p_scan:
        assert d2r is not None and d2s is not None
        assert d2r < d2s
    assert m_scan["dock_to_ready_mean"] < m_scan["dock_to_stock_mean"]
    assert m_scan["dock_to_ready_order_mean"] < m_scan["dock_to_stock_order_mean"]

    # Under "shelve": ready_event fires at SHELVE completion -> exact equality
    assert len(p_shelve) == 4
    for d2r, d2s in p_shelve:
        assert d2r is not None and d2s is not None
        assert d2r == pytest.approx(d2s)
    assert m_shelve["dock_to_ready_mean"] == pytest.approx(m_shelve["dock_to_stock_mean"])
    assert m_shelve["dock_to_ready_order_mean"] == pytest.approx(m_shelve["dock_to_stock_order_mean"])

    # Physical dock-to-stock is identical under CRN
    assert m_scan["dock_to_stock_mean"] == pytest.approx(m_shelve["dock_to_stock_mean"])


# ---------------------------------------------------------------------------
# 4. 3-day carry-over, expiry at OPEN, outbound return dispatch, conservation
# ---------------------------------------------------------------------------


def test_three_day_carryover_expiry_outbound_and_conservation() -> None:
    """3-day run with hard_close carry-over, OPEN expiry scan, outbound returns, and Little's Law."""
    # F1 arrives at 10:00 (processed same day), F2 arrives at 20:55 (only 5 min before hard_close at 21:00 ->
    # carry-over AT_DOCK / ACCEPTED across midnight to next day OPEN at 09:00!).
    flights = [
        FlightSchedule(flight_id="F1", arrival_sec=10.0 * 3600, cutoff_sec=8.0 * 3600, is_outbound=False),
        FlightSchedule(flight_id="F2", arrival_sec=20.9 * 3600, cutoff_sec=18.0 * 3600, is_outbound=False),
    ]
    cfg = _make_logistics_config(
        horizon_days=3.0,
        round_the_clock=False,
        close_policy="hard_close",
        open_sec=9.0 * 3600,
        close_sec=21.0 * 3600,
        flights=flights,
        outbound_arrival_sec=19.5 * 3600,
        t_store_days=1.0,  # 24h retention -> items from Day 0 expire by Day 2 OPEN
        p_cancel=0.0,
        unload_mean=240.0,  # 4 min unload -> F2 at 20:54 won't finish shelving before 21:00 hard_close!
        scan_mean=30.0,
        shelve_mean=40.0,
        outbound_prep_mean=60.0,
        initial_stock_mode="fixed",
        initial_stock_count=5,
    )
    cfg.arrivals.breaks_sec = [0.0, SECONDS_PER_DAY]
    cfg.arrivals.rates_order_per_sec = [8.0 / SECONDS_PER_DAY]
    cfg.arrivals.parcels_per_order_pmf = {1: 0.7, 2: 0.3}

    env = simpy.Environment()
    tl = TraceLogger(level="full")
    sim = LogisticsSimulation(env, cfg, seed=123, rep=0, trace_logger=tl)
    env.run(until=sim.horizon_sec)
    metrics = sim.finalize()

    storage_stats = metrics["storage"]
    state_counts = storage_stats["state_counts"]

    # Order conservation holds strictly
    assert metrics["conservation_ok"] is True
    assert metrics["orders_generated"] > 0
    assert metrics["initial_stock_orders"] == 5

    # Carry-over happened across close/open: check day-0 F2 had uncompleted work at 21:00 CLOSE
    # and was completed next day (no orders lost; all F2:D0 and F2:D1 orders finished processing)
    assert sim.scheduler.shipments_by_id["F2:D0"].state == "PROCESSED"
    assert sim.scheduler.shipments_by_id["F2:D1"].state == "PROCESSED"

    # Expiry and outbound return dispatch occurred
    assert storage_stats["expired_count"] >= 5  # at least all 5 InitialStock items expired
    assert storage_stats["return_dispatched_count"] > 0
    assert state_counts.get("RETURNED_TO_WH", 0) == storage_stats["return_dispatched_count"]

    # Little's Law residuals for Storage dock & shelves are near 0
    assert storage_stats["little_dock_diff_full"] < 1e-6
    assert storage_stats["little_shelf_diff_full"] < 1e-6


def test_overnight_carryover_dock_and_accepted_snapshot_and_resume() -> None:
    """Verify AT_DOCK/ACCEPTED items remain overnight after hard_close and finish after OPEN."""
    flights = [
        FlightSchedule(flight_id="F_LATE", arrival_sec=20.95 * 3600, cutoff_sec=18.0 * 3600, is_outbound=False),
    ]
    cfg = _make_logistics_config(
        horizon_days=2.0,
        round_the_clock=False,
        close_policy="hard_close",
        open_sec=9.0 * 3600,
        close_sec=21.0 * 3600,
        flights=flights,
        unload_mean=120.0,
        scan_mean=60.0,
        shelve_mean=60.0,
    )
    cfg.arrivals.parcels_per_order_pmf = {2: 1.0}
    env = simpy.Environment()
    tl = TraceLogger(level="full")
    sim = LogisticsSimulation(
        env,
        cfg,
        seed=42,
        rep=0,
        trace_logger=tl,
        order_times=[10.0 * 3600, 11.0 * 3600, 12.0 * 3600],
    )

    overnight_counts: dict[str, int] = {}

    def probe_midnight() -> object:
        yield env.timeout(24.0 * 3600.0)
        overnight_counts.update(sim.storage.state_counts())

    env.process(probe_midnight())
    env.run(until=1.8 * SECONDS_PER_DAY)
    metrics = sim.finalize()

    # At midnight (Day 0 -> Day 1), F_LATE:D0 had 3 orders * 2 parcels = 6 slots,
    # partially received/shelved before 21:00 hard_close, leaving dock backlog overnight.
    assert overnight_counts.get("AT_DOCK", 0) + overnight_counts.get("ACCEPTED", 0) > 0
    assert sim.scheduler.shipments_by_id["F_LATE:D0"].state == "PROCESSED"
    for oid in ("1", "2", "3"):
        assert sim.storage.orders[oid].state == "SHELVED"
    assert metrics["conservation_ok"] is True


# ---------------------------------------------------------------------------
# 5. Overflow policies (BLOCK deadlock guard, PARTIAL, OVERFLOW_ZONE) & delays
# ---------------------------------------------------------------------------


def test_block_overflow_no_staff_deadlock_and_resumes_on_space_freed() -> None:
    """When K_s is full under BLOCK, shelve releases staff and resumes once space is freed."""
    flights = [
        FlightSchedule(flight_id="F1", arrival_sec=100.0, cutoff_sec=50.0, is_outbound=False),
    ]
    cfg = _make_logistics_config(
        horizon_days=1.0,
        round_the_clock=True,
        flights=flights,
        overflow_policy="BLOCK",
        k_s=2,
        unload_mean=10.0,
        scan_mean=10.0,
        shelve_mean=10.0,
        notify_at="shelve",
        n_staff=1,
    )
    cfg.arrivals.parcels_per_order_pmf = {1: 1.0}

    env = simpy.Environment()
    tl = TraceLogger(level="full")
    # 4 single-parcel orders arrive at t=100 -> only 2 fit in K_s=2
    sim = LogisticsSimulation(
        env, cfg, seed=5, rep=0, trace_logger=tl, order_times=[10.0, 20.0, 30.0, 40.0]
    )

    cust_served_at: list[float] = []

    def consumer_and_customer_check() -> object:
        # Wait until first 2 orders are shelved and remaining 2 are blocked in ACCEPTED
        yield env.timeout(250.0)
        assert sim.storage.shelf_count == 2
        assert sim.storage.state_counts().get("ACCEPTED", 0) == 2

        # Employee MUST NOT be deadlocked: enqueue a customer task and verify immediate service!
        cust_task = Task(
            task_id="CUST:CHECK",
            kind="session_1",
            base_prio=1,
            priority_class=1,
            steps=[Step("HANDOUT", 15.0)],
            on_done=lambda _t, now: cust_served_at.append(now),
        )
        sim.pool.enqueue(cust_task)
        yield env.timeout(20.0)
        assert cust_served_at == [265.0]

        # Now free both shelf slots via handover of orders 1 and 2 at t=300
        yield env.timeout(30.0)
        for oid in ("1", "2"):
            o = sim.storage.orders[oid]
            sim.storage.reserve_for_handout(o, now=float(env.now))
            sim.storage.complete_handover(o, now=float(env.now))

    env.process(consumer_and_customer_check())
    env.run(until=500.0)
    metrics = sim.finalize()

    assert cust_served_at == [265.0]
    assert sim.storage.orders["3"].state == "SHELVED"
    assert sim.storage.orders["4"].state == "SHELVED"
    assert sim.storage.shelf_count == 2
    assert metrics["conservation_ok"] is True


def test_partial_and_overflow_zone_policies_and_delayed_flight() -> None:
    """Verify PARTIAL, OVERFLOW_ZONE, explicit outbound FlightSchedule, and DELAYED FSM state."""
    flights = [
        FlightSchedule(flight_id="F1", arrival_sec=1000.0, cutoff_sec=500.0, is_outbound=False),
        FlightSchedule(flight_id="OUT2", arrival_sec=5000.0, cutoff_sec=4900.0, is_outbound=True),
    ]
    # Test PARTIAL with K_s=2 and 3 parcels + delay=300s
    cfg_partial = _make_logistics_config(
        horizon_days=1.0,
        round_the_clock=True,
        flights=flights,
        outbound_arrival_sec=20.0 * 3600,
        overflow_policy="PARTIAL",
        k_s=2,
        delay_mean=300.0,
        unload_mean=10.0,
        scan_mean=10.0,
        shelve_mean=10.0,
        outbound_prep_mean=20.0,
    )
    cfg_partial.arrivals.parcels_per_order_pmf = {3: 1.0}
    env = simpy.Environment()
    tl = TraceLogger(level="full")
    sim_p = LogisticsSimulation(env, cfg_partial, seed=11, rep=0, trace_logger=tl, order_times=[100.0])
    env.run(until=10000.0)
    m_p = sim_p.finalize()

    f1 = sim_p.scheduler.shipments_by_id["F1:D0"]
    assert f1.actual_arrival == pytest.approx(1300.0)
    assert f1.state == "PROCESSED"
    assert any(
        ev.kind == "fsm" and ev.ent == f1.entity_id and ev.data.get("to") == "DELAYED"
        for ev in tl.events
    )
    # 2 parcels shelved, 1 overflow parcel routed to RETURN_TO_WH and dispatched by OUT2:D0 at t=5300
    assert sim_p.storage.shelf_count == 2
    assert sim_p.storage.return_dispatched_count == 1
    assert sim_p.scheduler.shipments_by_id["OUT2:D0"].state == "PROCESSED"
    assert m_p["conservation_ok"] is True

    # Test OVERFLOW_ZONE with K_s=2 and 3 parcels
    cfg_ovf = _make_logistics_config(
        horizon_days=1.0,
        round_the_clock=True,
        flights=flights,
        overflow_policy="OVERFLOW_ZONE",
        k_s=2,
        delay_mean=0.0,
        unload_mean=10.0,
        scan_mean=10.0,
        shelve_mean=10.0,
    )
    cfg_ovf.arrivals.parcels_per_order_pmf = {3: 1.0}
    env2 = simpy.Environment()
    sim_o = LogisticsSimulation(env2, cfg_ovf, seed=11, rep=0, order_times=[100.0])
    env2.run(until=3000.0)
    m_o = sim_o.finalize()

    assert sim_o.storage.shelf_count == 2
    assert sim_o.storage.overflow_count == 1
    assert sim_o.order_generator.orders[0].state == "SHELVED"
    assert m_o["conservation_ok"] is True


def test_nhpp_cox_order_generator_and_trace_determinism() -> None:
    """NHPP + Cox order stream and full logistics run produce identical trace digest under CRN."""
    cfg = _make_logistics_config(horizon_days=2.0, initial_stock_mode="little")
    cfg.arrivals.cox_cv = 0.25
    cfg.arrivals.parcels_per_order_pmf = {1: 0.75, 2: 0.20, 3: 0.05}

    digests: list[str] = []
    counts: list[int] = []
    for _ in range(2):
        env = simpy.Environment()
        tl = TraceLogger(level="full")
        sim = LogisticsSimulation(env, cfg, seed=2025, rep=3, trace_logger=tl)
        env.run(until=sim.horizon_sec)
        m = sim.finalize()
        assert m["conservation_ok"] is True
        digests.append(m["trace_digest"])
        counts.append(m["orders_generated"])

    assert counts[0] > 0
    assert counts[0] == counts[1]
    assert digests[0] == digests[1]
