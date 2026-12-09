"""Unit and SimPy integration tests for `pvzsim.model.storage.Storage` (Stage 6)."""

from __future__ import annotations

import math

import pytest
import simpy

from pvzsim.core.fsm import IllegalTransitionError
from pvzsim.model.config import (
    SECONDS_PER_DAY,
    ArrivalsConfig,
    LogisticsConfig,
    ScenarioConfig,
)
from pvzsim.model.entities import Order, Parcel
from pvzsim.model.storage import Storage, estimate_little_initial_stock
from pvzsim.runtime.trace import TraceLogger


def _make_accepted_order(
    order_id: str,
    *,
    parcel_count: int = 1,
    arrived_at: float = 0.0,
    parcels: list[Parcel] | None = None,
    env: simpy.Environment | None = None,
    trace_logger: TraceLogger | None = None,
) -> Order:
    ready_ev = env.event() if env is not None else None
    order = Order(
        order_id=order_id,
        parcel_count=parcel_count,
        created_at=arrived_at,
        arrived_at=arrived_at,
        ready_event=ready_ev,
        parcels=parcels if parcels is not None else [],
        trace_logger=trace_logger,
    )
    order.transition("arrive_at_dock", arrived_at, station="dock")
    order.transition("start_receiving", arrived_at, station="dock")
    order.transition("scan_complete", arrived_at, station="dock")
    for p in order.parcels:
        p.arrived_at = arrived_at
        p.transition("arrive_at_dock", arrived_at, station="dock")
        p.transition("start_receiving", arrived_at, station="dock")
        p.transition("scan_complete", arrived_at, station="dock")
    return order


def _make_storage_and_intake(
    storage: Storage,
    order: Order,
    t_arr: float,
    t_recv: float,
    t_scan: float,
) -> None:
    storage.arrive_at_dock(order, now=t_arr)
    storage.start_receiving(order, now=t_recv)
    storage.complete_scan(order, now=t_scan)


# ---------------------------------------------------------------------------
# 1. BLOCK overflow policy (handout wakeup, expiry wakeup, explicit wait)
# ---------------------------------------------------------------------------


def test_block_policy_wakes_waiting_process_on_handout() -> None:
    env = simpy.Environment()
    tl = TraceLogger(level="full")
    cfg = LogisticsConfig(K_s=2, overflow_policy="BLOCK", T_store_sec=5 * SECONDS_PER_DAY)
    storage = Storage(env, cfg, trace_logger=tl)

    o1 = Order(order_id="O1", parcel_count=1, ready_event=env.event(), trace_logger=tl)
    o2 = Order(order_id="O2", parcel_count=1, ready_event=env.event(), trace_logger=tl)
    o3 = Order(order_id="O3", parcel_count=1, ready_event=env.event(), trace_logger=tl)

    _make_storage_and_intake(storage, o1, 0.0, 1.0, 2.0)
    _make_storage_and_intake(storage, o2, 0.0, 1.0, 2.0)
    _make_storage_and_intake(storage, o3, 0.0, 1.0, 2.0)

    assert storage.try_shelve(o1, now=3.0) is True
    assert storage.try_shelve(o2, now=4.0) is True
    assert storage.shelf_count == 2
    assert storage.try_shelve(o3, now=5.0) is False
    assert o3.state == "ACCEPTED"
    assert "O3" in storage.dock_ids

    shelved_at: list[float] = []
    observed_shelf_levels: list[int] = []

    def waiter_proc() -> simpy.events.Process:
        ok = yield from storage.shelve_blocking(env, o3, notify=True)
        assert ok is True
        shelved_at.append(float(env.now))
        observed_shelf_levels.append(storage.shelf_count)

    def releaser_proc() -> simpy.events.Process:
        yield env.timeout(25.0)
        observed_shelf_levels.append(storage.shelf_count)
        assert storage.reserve_for_handout(o1, now=float(env.now)) is True
        observed_shelf_levels.append(storage.shelf_count)
        assert storage.complete_handover(o1, now=float(env.now)) is True

    env.process(waiter_proc())
    env.process(releaser_proc())
    env.run(until=50.0)

    assert shelved_at == [25.0]
    assert o3.state == "SHELVED"
    assert o3.ready_event is not None and o3.ready_event.triggered
    assert o1.state == "HANDED_OVER"
    assert "O3" in storage.shelf_ids
    assert "O1" not in storage.shelf_ids
    assert "O1" not in storage.reserved_ids
    assert all(0 <= lvl <= cfg.K_s for lvl in observed_shelf_levels)
    assert storage.shelf_count == 2


def test_block_policy_wakes_on_expiry_and_explicit_wait_for_space() -> None:
    env = simpy.Environment()
    cfg = LogisticsConfig(K_s=1, overflow_policy="BLOCK", T_store_sec=100.0)
    storage = Storage(env, cfg)

    o1 = _make_accepted_order("O1", arrived_at=0.0, env=env)
    o2 = _make_accepted_order("O2", arrived_at=50.0, env=env)
    storage.register_order(o1)
    storage.register_order(o2)

    assert storage.try_shelve(o1, now=10.0) is True
    assert storage.shelf_count == 1
    assert storage.try_shelve(o2, now=55.0) is False

    woken_times: list[float] = []

    def explicit_waiter() -> simpy.events.Process:
        ev = storage.space_freed_event
        assert ev is storage.wait_for_space()
        yield ev
        woken_times.append(float(env.now))
        assert storage.try_shelve(o2, now=float(env.now)) is True

    def expiry_driver() -> simpy.events.Process:
        yield env.timeout(90.0)
        assert storage.scan_expired(now=float(env.now)) == []
        yield env.timeout(10.0)
        expired = storage.scan_expired(now=float(env.now))
        assert expired == [o1]
        assert o1.state == "EXPIRED"

    env.process(explicit_waiter())
    env.process(expiry_driver())
    env.run(until=120.0)

    assert woken_times == [100.0]
    assert o2.state == "SHELVED"
    assert storage.shelf_count == 1
    assert "O2" in storage.shelf_ids
    # A new un-triggered event must have been created after wake-up
    assert not storage.space_freed_event.triggered


# ---------------------------------------------------------------------------
# 2. PARTIAL & OVERFLOW_ZONE policies & K_s invariant
# ---------------------------------------------------------------------------


def test_partial_policy_routes_remainder_to_return_to_wh_with_parcels_and_plain_order() -> None:
    env = simpy.Environment()
    cfg = LogisticsConfig(K_s=3, K_ret=10, overflow_policy="PARTIAL")
    storage = Storage(env, cfg)

    # Occupy 1 slot first
    o0 = _make_accepted_order("O0", parcel_count=1, arrived_at=0.0)
    assert storage.try_shelve(o0, now=1.0) is True
    assert storage.shelf_count == 1

    # Order with explicit Parcel objects (3 parcels, only 2 slots left)
    p1 = Parcel(parcel_id="O1-1", order_id="O1")
    p2 = Parcel(parcel_id="O1-2", order_id="O1")
    p3 = Parcel(parcel_id="O1-3", order_id="O1")
    o1 = _make_accepted_order("O1", parcel_count=3, arrived_at=2.0, parcels=[p1, p2, p3])
    storage.register_order(o1)
    assert storage.try_shelve(o1, now=5.0) is True

    assert storage.shelf_count == 3
    assert p1.state == "SHELVED"
    assert p2.state == "SHELVED"
    assert p3.state == "RETURN_TO_WH"
    assert "O1-1" in storage.shelf_ids
    assert "O1-2" in storage.shelf_ids
    assert "O1-3" in storage.return_ids
    assert storage.return_count == 1

    # Free 1 slot, then test plain Order (without pre-populated parcels) splitting 2 slots -> 1 shelf, 1 return
    assert storage.reserve_for_handout(o0, now=6.0) is True
    assert storage.shelf_count == 2
    o2 = Order(order_id="O2", parcel_count=2)
    _make_storage_and_intake(storage, o2, 6.0, 7.0, 8.0)
    assert storage.try_shelve(o2, now=9.0) is True

    assert len(o2.parcels) == 2
    assert o2.parcels[0].state == "SHELVED"
    assert o2.parcels[1].state == "RETURN_TO_WH"
    assert storage.shelf_count == 3
    assert storage.return_count == 2
    assert storage.dock_count == 0
    assert storage.little_dock_diff(10.0) < 1e-9
    assert storage.little_shelf_diff(10.0) < 1e-9


def test_overflow_zone_policy_sets_in_overflow_and_applies_k_ovf() -> None:
    env = simpy.Environment()
    cfg = LogisticsConfig(
        K_s=1,
        overflow_policy="OVERFLOW_ZONE",
        k_ovf=1.75,
        search_beta=0.0,
    )
    storage = Storage(env, cfg)

    o1 = _make_accepted_order("O1", arrived_at=0.0)
    o2 = _make_accepted_order("O2", arrived_at=0.0)
    assert storage.try_shelve(o1, now=1.0) is True
    assert storage.try_shelve(o2, now=2.0) is True

    assert storage.shelf_count == 1
    assert storage.overflow_count == 1
    assert "O1" in storage.shelf_ids
    assert "O2" in storage.overflow_ids
    assert o1.in_overflow is False
    assert o2.in_overflow is True
    assert o2.state == "SHELVED"

    base = 20.0
    assert storage.compute_search_duration_for(o1, base) == base
    assert storage.compute_search_duration_for(o2, base) == pytest.approx(base * 1.75)


@pytest.mark.parametrize("policy", ["BLOCK", "PARTIAL"])
def test_shelf_capacity_invariant_under_block_and_partial(policy: str) -> None:
    env = simpy.Environment()
    k_s = 5
    cfg = LogisticsConfig(K_s=k_s, overflow_policy=policy, T_store_sec=40.0)
    storage = Storage(env, cfg)

    orders = [Order(order_id=f"O{i}", parcel_count=2) for i in range(6)]
    max_seen = 0

    def driver() -> simpy.events.Process:
        nonlocal max_seen
        for idx, order in enumerate(orders):
            t = float(idx * 5)
            _make_storage_and_intake(storage, order, t, t + 1.0, t + 2.0)
            if policy == "BLOCK":
                env.process(storage.shelve_blocking(env, order))
            else:
                storage.try_shelve(order, now=float(env.now))
            assert 0 <= storage.shelf_count <= k_s
            max_seen = max(max_seen, storage.shelf_count)
            yield env.timeout(5.0)

        # Periodically expire or hand out so any BLOCK waiters finish
        for step in range(10):
            yield env.timeout(10.0)
            storage.scan_expired(now=float(env.now))
            assert 0 <= storage.shelf_count <= k_s
            for oid in list(storage.shelf_ids):
                item = storage.orders.get(oid) or storage.parcels.get(oid)
                if item is not None and item.state == "SHELVED":
                    storage.reserve_for_handout(item, now=float(env.now))
                    storage.complete_handover(item, now=float(env.now))
                    break
            assert 0 <= storage.shelf_count <= k_s

    env.process(driver())
    env.run(until=200.0)
    assert max_seen <= k_s
    assert 0 <= storage.shelf_count <= k_s


# ---------------------------------------------------------------------------
# 3. return_uses_shelf vs K_ret, expiry, returns, refusal, hot_pick
# ---------------------------------------------------------------------------


def test_return_uses_shelf_blocks_new_shelving_until_outbound_dispatch() -> None:
    env = simpy.Environment()
    cfg = LogisticsConfig(
        K_s=2,
        K_ret=0,
        return_uses_shelf=True,
        overflow_policy="BLOCK",
        T_store_sec=50.0,
    )
    storage = Storage(env, cfg)

    o1 = _make_accepted_order("O1", arrived_at=0.0)
    o2 = _make_accepted_order("O2", arrived_at=0.0)
    o3 = _make_accepted_order("O3", parcel_count=2, arrived_at=52.0)
    shelved_at: list[float] = []

    def waiter() -> simpy.events.Process:
        ok = yield from storage.shelve_blocking(env, o3)
        assert ok is True
        shelved_at.append(float(env.now))

    def driver() -> simpy.events.Process:
        yield env.timeout(1.0)
        assert storage.try_shelve(o1, now=float(env.now)) is True
        yield env.timeout(1.0)
        assert storage.try_shelve(o2, now=float(env.now)) is True

        # Expire both at t=50 and move o1 to RETURN_TO_WH -> still occupies 1 slot in K_s!
        yield env.timeout(48.0)  # t = 50
        expired = storage.scan_expired(now=float(env.now))
        assert len(expired) == 2
        assert storage.shelf_count == 0
        yield env.timeout(1.0)  # t = 51
        storage.move_to_return(o1, now=float(env.now))
        assert storage.return_count == 1
        assert storage.shelf_occupied == 1
        assert storage.available_shelf_slots == 1

        # Incoming 2-parcel order cannot fit in remaining 1 slot while o1 is in RETURN_TO_WH
        yield env.timeout(1.0)  # t = 52
        assert storage.try_shelve(o3, now=float(env.now)) is False
        env.process(waiter())

        yield env.timeout(18.0)  # t = 70.0
        dispatched = storage.dispatch_outbound_returns(now=float(env.now))
        assert dispatched == [o1]
        assert o1.state == "RETURNED_TO_WH"

    env.process(driver())
    env.run(until=90.0)

    assert shelved_at == [70.0]
    assert o3.state == "SHELVED"
    assert storage.shelf_count == 2
    assert storage.return_count == 0


def test_expiry_at_exact_t_store_and_refusal_return_lifecycle() -> None:
    env = simpy.Environment()
    cfg = LogisticsConfig(
        K_s=10,
        K_ret=5,
        return_uses_shelf=False,
        T_store_sec=7.0 * SECONDS_PER_DAY,
        hot_pick=False,
    )
    storage = Storage(env, cfg)

    o_ref = Order("O_REF")
    _make_storage_and_intake(storage, o_ref, 50.0, 55.0, 60.0)
    assert storage.try_shelve(o_ref, now=70.0) is True

    o_shelf = Order("O_SHELF")
    _make_storage_and_intake(storage, o_shelf, 100.0, 105.0, 110.0)
    assert storage.try_shelve(o_shelf, now=120.0) is True

    o_acc = Order("O_ACC")
    _make_storage_and_intake(storage, o_acc, 200.0, 205.0, 210.0)

    # Before T_store_sec: nothing expires (reserve and refuse o_ref at t=220..230)
    storage.reserve_for_handout(o_ref, now=220.0)
    storage.record_refusal(o_ref, now=230.0)
    assert o_ref.state == "REFUSED"
    assert storage.scan_expired(now=100.0 + cfg.T_store_sec - 1.0) == []

    # At 100 + T_store_sec: o_shelf expires
    exp1 = storage.scan_expired(now=100.0 + cfg.T_store_sec)
    assert exp1 == [o_shelf]
    assert o_shelf.state == "EXPIRED"
    assert storage.shelf_count == 0

    # At 200 + T_store_sec: o_acc (in ACCEPTED on dock) also expires
    exp2 = storage.scan_expired(now=200.0 + cfg.T_store_sec)
    assert exp2 == [o_acc]
    assert o_acc.state == "EXPIRED"
    assert storage.dock_count == 0

    storage.move_to_return(o_ref, now=200.0 + cfg.T_store_sec + 1.0)
    storage.move_to_return(o_shelf, now=200.0 + cfg.T_store_sec + 2.0)
    assert storage.return_count == 2
    dispatched = storage.dispatch_outbound_returns(now=200.0 + cfg.T_store_sec + 10.0)
    assert {x.order_id for x in dispatched} == {"O_REF", "O_SHELF"}
    assert o_ref.state == "RETURNED_TO_WH"
    assert o_shelf.state == "RETURNED_TO_WH"
    assert storage.return_count == 0


def test_hot_pick_and_release_reservation() -> None:
    env = simpy.Environment()
    s_no_hot = Storage(env, LogisticsConfig(K_s=5, hot_pick=False))
    o1 = Order("O1")
    s_no_hot.arrive_at_dock(o1, now=10.0)
    with pytest.raises(IllegalTransitionError):
        s_no_hot.reserve_for_handout(o1, now=11.0)

    s_hot = Storage(env, LogisticsConfig(K_s=5, hot_pick=True, hot_pick_penalty_sec=45.0))
    o2 = Order("O2")
    s_hot.arrive_at_dock(o2, now=10.0)
    assert s_hot.compute_search_duration_for(o2, 30.0) == pytest.approx(75.0)
    assert s_hot.reserve_for_handout(o2, now=12.0) is True
    assert o2.state == "RESERVED_FOR_HANDOUT"
    assert s_hot.dock_count == 0
    assert s_hot.reserved_count == 1
    assert s_hot.release_reservation(o2, now=15.0) is True
    assert o2.state == "SHELVED"
    assert s_hot.shelf_count == 1
    assert s_hot.reserved_count == 0


# ---------------------------------------------------------------------------
# 4. Search duration scaling formula
# ---------------------------------------------------------------------------


def test_compute_search_duration_exact_zero_beta_and_positive_beta() -> None:
    env = simpy.Environment()

    # search_beta == 0 -> exact base_duration
    s0 = Storage(env, LogisticsConfig(K_s=100, search_beta=0.0, k_ovf=1.5, hot_pick_penalty_sec=60.0))
    o = _make_accepted_order("O1", parcel_count=10, arrived_at=0.0)
    s0.try_shelve(o, now=1.0)
    assert s0.shelf_count == 10
    assert s0.compute_search_duration(27.123456789) == 27.123456789
    assert s0.compute_search_duration(20.0, in_overflow=True) == pytest.approx(30.0)
    assert s0.compute_search_duration(20.0, hot_pick=True) == pytest.approx(80.0)

    # search_beta > 0
    beta = 0.25
    k_ovf = 1.6
    s1 = Storage(env, LogisticsConfig(K_s=100, search_beta=beta, k_ovf=k_ovf, hot_pick_penalty_sec=30.0))
    o2 = _make_accepted_order("O2", parcel_count=9, arrived_at=0.0)
    s1.try_shelve(o2, now=1.0)
    assert s1.shelf_count == 9
    expected_norm = 40.0 * (1.0 + beta * math.log1p(9.0))
    expected_ovf = expected_norm * k_ovf
    expected_ovf_hot = expected_ovf + 30.0
    assert s1.compute_search_duration(40.0) == pytest.approx(expected_norm)
    assert s1.compute_search_duration(40.0, in_overflow=True) == pytest.approx(expected_ovf)
    assert s1.compute_search_duration(40.0, in_overflow=True, hot_pick=True) == pytest.approx(expected_ovf_hot)


# ---------------------------------------------------------------------------
# 5. InitialStock (empty, fixed, little): determinism and age bounds
# ---------------------------------------------------------------------------


def test_initial_stock_modes_determinism_and_age_bounds() -> None:
    # empty
    env_e = simpy.Environment()
    s_empty = Storage(env_e, LogisticsConfig(K_s=50, initial_stock_mode="empty"))
    assert s_empty.seed_initial_stock(seed=123, rep=0, now=0.0) == []
    assert s_empty.shelf_count == 0

    # fixed + determinism
    t_store = 7.0 * SECONDS_PER_DAY
    cfg_fixed = LogisticsConfig(
        K_s=50,
        T_store_sec=t_store,
        initial_stock_mode="fixed",
        initial_stock_count=20,
    )
    s_f1 = Storage(simpy.Environment(), cfg_fixed)
    s_f2 = Storage(simpy.Environment(), cfg_fixed)
    seeded1 = s_f1.seed_initial_stock(seed=99, rep=3, now=0.0)
    seeded2 = s_f2.seed_initial_stock(seed=99, rep=3, now=0.0)

    assert len(seeded1) == 20
    assert s_f1.shelf_count == 20
    assert [o.arrived_at for o in seeded1] == [o.arrived_at for o in seeded2]
    for o in seeded1:
        assert o.state == "SHELVED"
        assert o.arrived_at is not None
        age = 0.0 - o.arrived_at
        assert 0.0 <= age < t_store
        assert o.arrived_at <= 0.0
        assert o.ready_event is not None and o.ready_event.triggered

    # Different rep produces different ages
    s_f3 = Storage(simpy.Environment(), cfg_fixed)
    seeded3 = s_f3.seed_initial_stock(seed=99, rep=4, now=0.0)
    assert [o.arrived_at for o in seeded3] != [o.arrived_at for o in seeded1]

    # little mode with ScenarioConfig.default_ozon() and cap by K_s
    sc = ScenarioConfig.default_ozon()
    est = estimate_little_initial_stock(sc.logistics, sc.arrivals)
    # 165 orders/day * 1.30 parcels/order * 1.30 days = 278.85 -> 279
    assert est == 279

    s_lit = Storage(simpy.Environment(), sc)
    seeded_lit = s_lit.seed_initial_stock(seed=42, rep=0, now=0.0)
    assert len(seeded_lit) == est
    assert s_lit.shelf_count == est
    for o in seeded_lit:
        assert o.state == "SHELVED"
        assert o.arrived_at is not None
        assert 0.0 <= (0.0 - o.arrived_at) < sc.logistics.T_store_sec

    # Capped by K_s when K_s < Little estimate
    sc_small = ScenarioConfig.default_ozon()
    sc_small.logistics.K_s = 100
    s_cap = Storage(simpy.Environment(), sc_small)
    seeded_cap = s_cap.seed_initial_stock(seed=42, rep=0, now=0.0)
    assert len(seeded_cap) == 100
    assert s_cap.shelf_count == 100

    # Custom ArrivalsConfig with 0 rates yields 0
    zero_arr = ArrivalsConfig(
        breaks_sec=[0.0, 3600.0],
        rates_visit_per_sec=[0.0],
        rates_order_per_sec=[0.0],
    )
    assert estimate_little_initial_stock(sc.logistics, zero_arr) == 0


# ---------------------------------------------------------------------------
# 6. Exact finite-horizon Little's Law (dock & shelf, including warmup_end > 0)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("warmup_end", [0.0, 50.0, 120.0])
def test_little_law_exact_for_dock_and_shelf(warmup_end: float) -> None:
    env = simpy.Environment()
    tl = TraceLogger(level="aggregates")
    cfg = LogisticsConfig(
        K_s=10,
        overflow_policy="PARTIAL",
        T_store_sec=200.0,
        initial_stock_mode="fixed",
        initial_stock_count=3,
    )
    storage = Storage(env, cfg, trace_logger=tl, warmup_end=warmup_end, t_start=0.0)
    storage.seed_initial_stock(seed=7, rep=1, now=0.0)

    def scenario() -> simpy.events.Process:
        # Order A (2 parcels): dock [10, 25), shelf [25, 80)
        yield env.timeout(10.0)  # t = 10
        o_a = Order("OA", parcel_count=2)
        storage.arrive_at_dock(o_a, now=float(env.now))
        yield env.timeout(5.0)  # t = 15
        storage.start_receiving(o_a, now=float(env.now))
        yield env.timeout(10.0)  # t = 25
        storage.complete_scan(o_a, now=float(env.now))
        storage.try_shelve(o_a, now=float(env.now))

        # Order B (3 parcels): dock [30, 60), shelf [60, 140)
        yield env.timeout(5.0)  # t = 30
        o_b = Order("OB", parcel_count=3)
        storage.arrive_at_dock(o_b, now=float(env.now))
        yield env.timeout(10.0)  # t = 40
        storage.start_receiving(o_b, now=float(env.now))
        yield env.timeout(15.0)  # t = 55
        storage.complete_scan(o_b, now=float(env.now))
        yield env.timeout(5.0)  # t = 60
        storage.try_shelve(o_b, now=float(env.now))

        # Handout OA at t = 80
        yield env.timeout(20.0)  # t = 80
        storage.reserve_for_handout(o_a, now=float(env.now))
        yield env.timeout(5.0)  # t = 85
        storage.complete_handover(o_a, now=float(env.now))

        # Order C (2 parcels): stays on dock across warmup boundary and t_end
        yield env.timeout(20.0)  # t = 105
        o_c = Order("OC", parcel_count=2)
        storage.arrive_at_dock(o_c, now=float(env.now))

        # Handout OB at t = 140
        yield env.timeout(35.0)  # t = 140
        storage.reserve_for_handout(o_b, now=float(env.now))
        yield env.timeout(2.0)  # t = 142
        storage.complete_handover(o_b, now=float(env.now))

        # Expire initial stock at t = 200
        yield env.timeout(58.0)  # t = 200
        storage.scan_expired(now=float(env.now))

    env.process(scenario())
    env.run(until=220.0)

    t_end = 220.0
    assert storage.little_dock_diff(t_end) < 1e-9
    assert storage.little_shelf_diff(t_end) < 1e-9
    assert storage.little_dock_diff_full(t_end) < 1e-9
    assert storage.little_shelf_diff_full(t_end) < 1e-9

    stats = storage.get_stats(t_end)
    assert stats["little_dock_diff"] < 1e-9
    assert stats["little_shelf_diff"] < 1e-9
    assert math.isfinite(stats["shelf_mean"])
    assert math.isfinite(stats["dock_mean"])

    # Verify stock trace events were recorded
    stock_events = [ev for ev in tl.events if ev.kind == "stock"]
    assert len(stock_events) > 0
    assert any(ev.data["action"] == "initial_stock" for ev in stock_events)
    assert any(ev.data["action"] == "shelve" for ev in stock_events)
    assert any(ev.data["action"] == "expire" for ev in stock_events)


def test_notify_at_scan_reserve_from_accepted_and_blocking_expiry_safety() -> None:
    env = simpy.Environment()
    tl1 = TraceLogger(level="full")
    cfg = LogisticsConfig(K_s=1, overflow_policy="BLOCK", T_store_sec=30.0, notify_at="scan")
    storage = Storage(env, cfg, trace_logger=tl1)

    o1 = Order("O1", ready_event=env.event(), trace_logger=tl1)
    o2 = Order("O2", ready_event=env.event(), trace_logger=tl1)
    o3 = Order("O3", ready_event=env.event(), trace_logger=tl1)

    results: list[bool] = []

    def sim_proc() -> simpy.events.Process:
        storage.arrive_at_dock(o1, now=0.0)
        storage.start_receiving(o1, now=1.0)
        storage.complete_scan(o1, now=2.0, notify=True)
        assert o1.ready_event is not None and o1.ready_event.triggered
        assert storage.try_shelve(o1, now=3.0) is True

        # o2 arrives at dock, scanned (notify_at='scan'), customer picks up directly from ACCEPTED!
        storage.arrive_at_dock(o2, now=4.0)
        storage.start_receiving(o2, now=5.0)
        storage.complete_scan(o2, now=6.0, notify=True)
        assert o2.state == "ACCEPTED"
        assert storage.reserve_for_handout(o2, now=7.0) is True
        assert storage.complete_handover(o2, now=8.0) is True
        assert o2.state == "HANDED_OVER"
        assert storage.dock_count == 0

        # o3 blocks waiting for shelf slot, then o1 expires at t=30 -> o3 was arrived_at=10 so still valid
        storage.arrive_at_dock(o3, now=10.0)
        storage.start_receiving(o3, now=11.0)
        storage.complete_scan(o3, now=12.0, notify=True)
        env.process(_wait_o3())

        yield env.timeout(30.0)  # t = 30.0: o1 expires, freeing shelf slot
        expired = storage.scan_expired(now=float(env.now))
        assert expired == [o1]

    def _wait_o3() -> simpy.events.Process:
        ok = yield from storage.shelve_blocking(env, o3)
        results.append(ok)

    env.process(sim_proc())
    env.run(until=40.0)

    assert results == [True]
    assert o3.state == "SHELVED"
    assert storage.little_dock_diff(40.0) < 1e-9
    assert storage.little_shelf_diff(40.0) < 1e-9

