"""Addressable PVZ warehouse storage with capacity policies, InitialStock, expiry, and Little's Law.

Implements Stage 6 storage mechanics (SMO.md sections 2.3, 3.1, 3.4, 5.1-5.3, 6.2, 7.1):
- Order and Parcel registries with zone ID sets (`dock_ids`, `shelf_ids`,
  `overflow_ids`, `return_ids`, `reserved_ids`) and `return_uses_shelf` support.
- `ACCEPTED -> SHELVED` transition with overflow policies `BLOCK` (using
  `simpy.Event` `space_freed_event` / `wait_for_space()`), `PARTIAL` (shelving
  up to `K_s` and routing remainder via `overflow_return` to `RETURN_TO_WH`),
  and `OVERFLOW_ZONE` (`in_overflow = True`, `SHELVED`).
- Dynamic search duration scaling `compute_search_duration` (SMO.md 2.3).
- Deterministic `InitialStock` seeding (`"empty"`, `"fixed"`, `"little"`).
- Expiry scan `scan_expired(now)` (`T_store_sec`), returns (`move_to_return`,
  `dispatch_outbound_returns`), and handout/refusal lifecycle.
- Exact event-driven `TimeWeightedAccumulator` tracking and finite-horizon
  Little's Law verification (`little_dock_diff`, `little_shelf_diff`).
"""

from __future__ import annotations

import math
from collections.abc import Generator
from typing import Any

import numpy as np
import simpy

from pvzsim.core.fsm import IllegalTransitionError
from pvzsim.core.rng import make_rng
from pvzsim.core.stats import TimeWeightedAccumulator
from pvzsim.model.config import (
    SECONDS_PER_DAY,
    ArrivalsConfig,
    CustomerConfig,
    LogisticsConfig,
    ScenarioConfig,
)
from pvzsim.model.entities import Order, Parcel
from pvzsim.runtime.trace import TraceLogger

StorageItem = Order | Parcel

VALID_OVERFLOW_POLICIES: frozenset[str] = frozenset({"BLOCK", "PARTIAL", "OVERFLOW_ZONE"})
VALID_INITIAL_STOCK_MODES: frozenset[str] = frozenset({"empty", "fixed", "little"})


def _check_finite(name: str, value: float) -> float:
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return num


def _item_key(item: StorageItem) -> tuple[str, str]:
    if isinstance(item, Parcel):
        return ("parcel", item.parcel_id)
    return ("order", item.order_id)


def _item_id(item: StorageItem) -> str:
    if isinstance(item, Parcel):
        return item.parcel_id
    return item.order_id


def _item_slots(item: StorageItem) -> int:
    if isinstance(item, Parcel):
        return 1
    if item.parcels:
        return len(item.parcels)
    return int(item.parcel_count)


def _mean_pmf(pmf: dict[int, float]) -> float:
    if not pmf:
        return 0.0
    total_w = 0.0
    weighted = 0.0
    for k, p in pmf.items():
        w = max(0.0, float(p))
        total_w += w
        weighted += float(k) * w
    if total_w <= 0.0:
        return 0.0
    return weighted / total_w


def estimate_little_initial_stock(
    logistics_cfg: LogisticsConfig,
    arrivals_cfg: ArrivalsConfig | None = None,
    *,
    expected_dwell_days: float | None = None,
) -> int:
    """Estimate equilibrium parcel stock ``I_0 = lambda_parcel * D_dwell`` capped by ``K_s``."""
    k_s = max(0, int(logistics_cfg.K_s))
    if k_s == 0:
        return 0

    arr = arrivals_cfg if arrivals_cfg is not None else ArrivalsConfig()
    breaks = np.asarray(arr.breaks_sec, dtype=float)
    rates = np.asarray(arr.rates_order_per_sec, dtype=float)
    if breaks.size >= 2 and rates.size == breaks.size - 1:
        base_daily_orders = float(np.sum(rates * np.diff(breaks)))
    else:
        base_daily_orders = 0.0

    wd_mult = float(np.mean(arr.weekday_mults)) if arr.weekday_mults else 1.0
    promo_mult = float(np.mean(arr.promo_mults)) if arr.promo_mults else 1.0
    mean_parcels_per_order = _mean_pmf(arr.parcels_per_order_pmf) if arr.parcels_per_order_pmf else 1.0
    lambda_parcel_per_day = max(0.0, base_daily_orders * wd_mult * promo_mult * mean_parcels_per_order)

    if expected_dwell_days is not None:
        dwell_days = max(0.0, _check_finite("expected_dwell_days", expected_dwell_days))
    else:
        dwell_days = max(0.0, _mean_pmf(arr.visit_lag_days_pmf))

    t_store_sec = float(logistics_cfg.T_store_sec)
    if t_store_sec > 0.0:
        dwell_days = min(dwell_days, t_store_sec / SECONDS_PER_DAY)

    raw_stock = int(round(lambda_parcel_per_day * dwell_days))
    return max(0, min(k_s, raw_stock))


class Storage:
    """Addressable warehouse storage for PVZ orders and parcels in SimPy."""

    def __init__(
        self,
        env: simpy.Environment,
        logistics_cfg: LogisticsConfig | ScenarioConfig,
        *,
        arrivals_cfg: ArrivalsConfig | None = None,
        customer_cfg: CustomerConfig | None = None,
        trace_logger: TraceLogger | None = None,
        warmup_end: float = 0.0,
        t_start: float = 0.0,
    ) -> None:
        self.env: simpy.Environment = env
        if isinstance(logistics_cfg, ScenarioConfig):
            self.logistics_cfg: LogisticsConfig = logistics_cfg.logistics
            self.arrivals_cfg: ArrivalsConfig | None = (
                arrivals_cfg if arrivals_cfg is not None else logistics_cfg.arrivals
            )
            self.customer_cfg: CustomerConfig | None = (
                customer_cfg if customer_cfg is not None else logistics_cfg.customer
            )
        elif isinstance(logistics_cfg, LogisticsConfig):
            self.logistics_cfg = logistics_cfg
            self.arrivals_cfg = arrivals_cfg
            self.customer_cfg = customer_cfg
        else:
            raise TypeError(
                f"logistics_cfg must be LogisticsConfig or ScenarioConfig, got {type(logistics_cfg).__name__}"
            )

        if self.logistics_cfg.overflow_policy not in VALID_OVERFLOW_POLICIES:
            raise ValueError(
                f"Invalid overflow_policy {self.logistics_cfg.overflow_policy!r}; "
                f"expected one of {sorted(VALID_OVERFLOW_POLICIES)}"
            )
        if int(self.logistics_cfg.K_s) < 0:
            raise ValueError(f"K_s must be >= 0, got {self.logistics_cfg.K_s}")
        if int(self.logistics_cfg.K_ret) < 0:
            raise ValueError(f"K_ret must be >= 0, got {self.logistics_cfg.K_ret}")
        if float(self.logistics_cfg.k_ovf) < 1.0:
            raise ValueError(f"k_ovf must be >= 1.0, got {self.logistics_cfg.k_ovf}")
        if float(self.logistics_cfg.search_beta) < 0.0:
            raise ValueError(f"search_beta must be >= 0.0, got {self.logistics_cfg.search_beta}")
        if float(self.logistics_cfg.T_store_sec) < 0.0:
            raise ValueError(f"T_store_sec must be >= 0.0, got {self.logistics_cfg.T_store_sec}")

        start_val = _check_finite("t_start", t_start)
        warmup_val = max(start_val, _check_finite("warmup_end", warmup_end))
        self.t_start: float = start_val
        self.warmup_end: float = warmup_val
        self.trace_logger: TraceLogger | None = trace_logger

        # Domain registries and zone ID sets
        self.orders: dict[str, Order] = {}
        self.parcels: dict[str, Parcel] = {}
        self.dock_ids: set[str] = set()
        self.shelf_ids: set[str] = set()
        self.overflow_ids: set[str] = set()
        self.return_ids: set[str] = set()
        self.reserved_ids: set[str] = set()

        # Internal per-unit slot & zone tracking to support both Order-level and Parcel-level items
        self._zone_of: dict[tuple[str, str], str] = {}
        self._slots_of: dict[tuple[str, str], int] = {}
        self._dock_slots: int = 0
        self._shelf_slots: int = 0
        self._overflow_slots: int = 0
        self._return_slots: int = 0
        self._reserved_slots: int = 0

        # SimPy event for BLOCK policy space-freed notifications
        self.space_freed_event: simpy.Event = env.event()

        # Time-weighted accumulators (windowed from warmup_end, plus full [t_start, t_end])
        self._shelf_acc = TimeWeightedAccumulator(t_start=start_val, initial_value=0.0, warmup_end=warmup_val)
        self._shelf_acc_full = TimeWeightedAccumulator(t_start=start_val, initial_value=0.0, warmup_end=start_val)
        self._dock_acc = TimeWeightedAccumulator(t_start=start_val, initial_value=0.0, warmup_end=warmup_val)
        self._dock_acc_full = TimeWeightedAccumulator(t_start=start_val, initial_value=0.0, warmup_end=start_val)
        self._ret_acc = TimeWeightedAccumulator(t_start=start_val, initial_value=0.0, warmup_end=warmup_val)
        self._ovf_acc = TimeWeightedAccumulator(t_start=start_val, initial_value=0.0, warmup_end=warmup_val)

        # Exact occupancy intervals (t_enter, t_exit, slots) for finite-horizon Little's Law
        self._active_dock_enter: dict[tuple[str, str], tuple[float, int]] = {}
        self._closed_dock_intervals: list[tuple[float, float, int]] = []
        self._active_shelf_enter: dict[tuple[str, str], tuple[float, int]] = {}
        self._closed_shelf_intervals: list[tuple[float, float, int]] = []
        self._active_ret_enter: dict[tuple[str, str], tuple[float, int]] = {}
        self._closed_ret_intervals: list[tuple[float, float, int]] = []
        self._active_ovf_enter: dict[tuple[str, str], tuple[float, int]] = {}
        self._closed_ovf_intervals: list[tuple[float, float, int]] = []

        # Operational counters
        self.overflow_events_count: int = 0
        self.partial_return_count: int = 0
        self.expired_count: int = 0
        self.handover_count: int = 0
        self.refusal_count: int = 0
        self.return_dispatched_count: int = 0

    # ------------------------------------------------------------------
    # Configuration & capacity properties
    # ------------------------------------------------------------------

    @property
    def K_s(self) -> int:
        return int(self.logistics_cfg.K_s)

    @property
    def K_ret(self) -> int:
        return int(self.logistics_cfg.K_ret)

    @property
    def return_uses_shelf(self) -> bool:
        return bool(self.logistics_cfg.return_uses_shelf)

    @property
    def overflow_policy(self) -> str:
        return str(self.logistics_cfg.overflow_policy)

    @property
    def k_ovf(self) -> float:
        return float(self.logistics_cfg.k_ovf)

    @property
    def search_beta(self) -> float:
        return float(self.logistics_cfg.search_beta)

    @property
    def T_store_sec(self) -> float:
        return float(self.logistics_cfg.T_store_sec)

    @property
    def hot_pick_penalty_sec(self) -> float:
        return float(self.logistics_cfg.hot_pick_penalty_sec)

    @property
    def shelf_count(self) -> int:
        """Current number of parcel slots stored on main shelves (`shelf_ids`)."""
        return self._shelf_slots

    @property
    def I_shelf(self) -> int:
        """Alias for current parcel slots on main shelves."""
        return self._shelf_slots

    @property
    def dock_count(self) -> int:
        """Current number of parcel slots in the dock/receiving area (`dock_ids`)."""
        return self._dock_slots

    @property
    def overflow_count(self) -> int:
        """Current number of parcel slots in the overflow reserve (`overflow_ids`)."""
        return self._overflow_slots

    @property
    def return_count(self) -> int:
        """Current number of parcel slots in the outbound return zone (`return_ids`)."""
        return self._return_slots

    @property
    def I_ret(self) -> int:
        """Alias for current parcel slots in the outbound return zone."""
        return self._return_slots

    @property
    def reserved_count(self) -> int:
        """Current number of parcel slots reserved at the counter (`reserved_ids`)."""
        return self._reserved_slots

    @property
    def shelf_occupied(self) -> int:
        """Total shelf capacity consumed, including `return_count` when `return_uses_shelf=True`."""
        if self.return_uses_shelf:
            return self._shelf_slots + self._return_slots
        return self._shelf_slots

    @property
    def available_shelf_slots(self) -> int:
        """Free shelf slots remaining within `K_s`."""
        return max(0, self.K_s - self.shelf_occupied)

    @property
    def available_return_slots(self) -> int:
        """Free return zone slots within `K_s` (if `return_uses_shelf`) or `K_ret`."""
        if self.return_uses_shelf:
            return self.available_shelf_slots
        return max(0, self.K_ret - self._return_slots)

    @property
    def is_shelf_full(self) -> bool:
        return self.available_shelf_slots <= 0

    def wait_for_space(self) -> simpy.Event:
        """Return the current SimPy event that succeeds when shelf space is freed."""
        return self.space_freed_event

    def _notify_space_freed(self) -> None:
        if not self.space_freed_event.triggered:
            self.space_freed_event.succeed()
        self.space_freed_event = self.env.event()

    # ------------------------------------------------------------------
    # Internal registration, zone movement, and trace logging
    # ------------------------------------------------------------------

    def _resolve_now(self, now: float | None) -> float:
        return float(self.env.now if now is None else now)

    def _bind_trace(self, item: StorageItem) -> None:
        if self.trace_logger is not None and item.trace_logger is None:
            item.trace_logger = self.trace_logger
            item.fsm.trace_logger = self.trace_logger

    def register_parcel(self, parcel: Parcel) -> None:
        """Register an individual `Parcel` in `self.parcels`."""
        self.parcels[parcel.parcel_id] = parcel
        self._bind_trace(parcel)
        key = _item_key(parcel)
        if key not in self._slots_of:
            self._slots_of[key] = 1

    def register_order(self, order: Order) -> None:
        """Register an `Order` (and its `order.parcels` if present) in storage registries."""
        self.orders[order.order_id] = order
        self._bind_trace(order)
        if order.parcels:
            for parcel in order.parcels:
                self.register_parcel(parcel)
        else:
            key = _item_key(order)
            if key not in self._slots_of:
                self._slots_of[key] = int(order.parcel_count)

    def _ensure_registered(self, item: StorageItem) -> None:
        if isinstance(item, Parcel):
            if item.parcel_id not in self.parcels:
                self.register_parcel(item)
        else:
            if item.order_id not in self.orders:
                self.register_order(item)
            elif item.parcels:
                for p in item.parcels:
                    if p.parcel_id not in self.parcels:
                        self.register_parcel(p)

    def _log_stock(
        self,
        now: float,
        ent: str,
        station: str,
        action: str,
        extra: dict[str, Any] | None = None,
    ) -> None:
        if self.trace_logger is None:
            return
        payload: dict[str, Any] = {
            "action": action,
            "stock_count": self._shelf_slots,
            "shelf_occupied": self.shelf_occupied,
            "dock_count": self._dock_slots,
            "overflow_count": self._overflow_slots,
            "return_count": self._return_slots,
            "reserved_count": self._reserved_slots,
            "shelf_capacity": self.K_s,
        }
        if extra:
            payload.update(extra)
        self.trace_logger.log(
            t=float(now),
            kind="stock",
            ent=ent,
            station=station,
            data=payload,
        )

    def _enter_zone(self, item: StorageItem, zone: str, now: float) -> bool:
        """Place `item` into `zone`, updating zone sets, accumulators, and intervals."""
        key = _item_key(item)
        item_id = _item_id(item)
        slots = self._slots_of.get(key, _item_slots(item))
        self._slots_of[key] = slots

        prev_zone = self._zone_of.get(key)
        if prev_zone == zone:
            return False
        if prev_zone is not None:
            self._leave_zone(item, now)

        self._zone_of[key] = zone
        if zone == "dock":
            self.dock_ids.add(item_id)
            self._dock_slots += slots
            self._dock_acc.add_delta(now, float(slots))
            self._dock_acc_full.add_delta(now, float(slots))
            self._active_dock_enter[key] = (now, slots)
        elif zone == "shelf":
            self.shelf_ids.add(item_id)
            self._shelf_slots += slots
            self._shelf_acc.add_delta(now, float(slots))
            self._shelf_acc_full.add_delta(now, float(slots))
            self._active_shelf_enter[key] = (now, slots)
        elif zone == "overflow":
            self.overflow_ids.add(item_id)
            self._overflow_slots += slots
            self._ovf_acc.add_delta(now, float(slots))
            self._active_ovf_enter[key] = (now, slots)
        elif zone == "return":
            self.return_ids.add(item_id)
            self._return_slots += slots
            self._ret_acc.add_delta(now, float(slots))
            self._active_ret_enter[key] = (now, slots)
        elif zone == "reserved":
            self.reserved_ids.add(item_id)
            self._reserved_slots += slots
        else:
            raise ValueError(f"Unknown storage zone {zone!r}")
        return True

    def _leave_zone(self, item: StorageItem, now: float) -> tuple[str | None, bool]:
        """Remove `item` from its current zone; return `(prev_zone, freed_shelf_space)`."""
        key = _item_key(item)
        item_id = _item_id(item)
        prev_zone = self._zone_of.pop(key, None)
        if prev_zone is None:
            return None, False

        slots = self._slots_of.get(key, _item_slots(item))
        freed_shelf = False

        if prev_zone == "dock":
            self.dock_ids.discard(item_id)
            self._dock_slots = max(0, self._dock_slots - slots)
            self._dock_acc.add_delta(now, -float(slots))
            self._dock_acc_full.add_delta(now, -float(slots))
            enter_rec = self._active_dock_enter.pop(key, None)
            if enter_rec is not None:
                t_en, w = enter_rec
                self._closed_dock_intervals.append((t_en, max(t_en, now), w))
        elif prev_zone == "shelf":
            self.shelf_ids.discard(item_id)
            self._shelf_slots = max(0, self._shelf_slots - slots)
            self._shelf_acc.add_delta(now, -float(slots))
            self._shelf_acc_full.add_delta(now, -float(slots))
            enter_rec = self._active_shelf_enter.pop(key, None)
            if enter_rec is not None:
                t_en, w = enter_rec
                self._closed_shelf_intervals.append((t_en, max(t_en, now), w))
            freed_shelf = True
        elif prev_zone == "overflow":
            self.overflow_ids.discard(item_id)
            self._overflow_slots = max(0, self._overflow_slots - slots)
            self._ovf_acc.add_delta(now, -float(slots))
            enter_rec = self._active_ovf_enter.pop(key, None)
            if enter_rec is not None:
                t_en, w = enter_rec
                self._closed_ovf_intervals.append((t_en, max(t_en, now), w))
        elif prev_zone == "return":
            self.return_ids.discard(item_id)
            self._return_slots = max(0, self._return_slots - slots)
            self._ret_acc.add_delta(now, -float(slots))
            enter_rec = self._active_ret_enter.pop(key, None)
            if enter_rec is not None:
                t_en, w = enter_rec
                self._closed_ret_intervals.append((t_en, max(t_en, now), w))
            if self.return_uses_shelf:
                freed_shelf = True
        elif prev_zone == "reserved":
            self.reserved_ids.discard(item_id)
            self._reserved_slots = max(0, self._reserved_slots - slots)

        return prev_zone, freed_shelf

    def _materialize_order_parcels(self, order: Order, now: float) -> list[Parcel]:
        """Split a plain multi-parcel `Order` into individual `Parcel` instances."""
        if order.parcels:
            return order.parcels

        prev_zone, freed_shelf = self._leave_zone(order, now)
        created: list[Parcel] = []
        for idx in range(1, int(order.parcel_count) + 1):
            p = Parcel(
                parcel_id=f"{order.order_id}-{idx}",
                order_id=order.order_id,
                created_at=order.created_at,
                arrived_at=order.arrived_at,
                ready_event=order.ready_event,
                in_overflow=order.in_overflow,
                trace_logger=order.trace_logger if order.trace_logger is not None else self.trace_logger,
            )
            p.fsm.state = order.state
            self.register_parcel(p)
            if prev_zone is not None:
                self._enter_zone(p, prev_zone, now)
            created.append(p)
        order.parcels = created
        if freed_shelf:
            self._notify_space_freed()
        return created

    def _sync_parent_order_state(
        self,
        order_id: str,
        preferred_event: str,
        now: float,
        station: str,
    ) -> None:
        order = self.orders.get(order_id)
        if order is None or not order.parcels:
            return
        if order.can_trigger(preferred_event):
            order.transition(preferred_event, now, station=station)

    def _has_accepted_units(self, item: StorageItem) -> bool:
        if isinstance(item, Parcel):
            return item.state == "ACCEPTED"
        if item.parcels:
            return any(p.state == "ACCEPTED" for p in item.parcels)
        return item.state == "ACCEPTED"

    # ------------------------------------------------------------------
    # Dock intake lifecycle (`IN_TRANSIT -> AT_DOCK -> RECEIVING -> ACCEPTED`)
    # ------------------------------------------------------------------

    def arrive_at_dock(self, item: StorageItem, now: float | None = None) -> None:
        """Transition an order or parcel `IN_TRANSIT -> AT_DOCK` and place it in `dock_ids`."""
        now_f = self._resolve_now(now)
        self._ensure_registered(item)

        if isinstance(item, Order) and item.parcels:
            for p in item.parcels:
                p.arrived_at = now_f if p.arrived_at is None else p.arrived_at
                p.transition("arrive_at_dock", now_f, station="dock")
                self._enter_zone(p, "dock", now_f)
            item.arrived_at = now_f if item.arrived_at is None else item.arrived_at
            if item.can_trigger("arrive_at_dock"):
                item.transition("arrive_at_dock", now_f, station="dock")
        else:
            item.arrived_at = now_f if item.arrived_at is None else item.arrived_at
            item.transition("arrive_at_dock", now_f, station="dock")
            self._enter_zone(item, "dock", now_f)

        self._log_stock(now_f, item.entity_id, "dock", "arrive_at_dock", {"slots": _item_slots(item)})

    def start_receiving(self, item: StorageItem, now: float | None = None) -> None:
        """Transition an order or parcel `AT_DOCK -> RECEIVING`."""
        now_f = self._resolve_now(now)
        self._ensure_registered(item)
        if isinstance(item, Order) and item.parcels:
            for p in item.parcels:
                if p.state == "AT_DOCK":
                    p.transition("start_receiving", now_f, station="dock")
            if item.can_trigger("start_receiving"):
                item.transition("start_receiving", now_f, station="dock")
        else:
            item.transition("start_receiving", now_f, station="dock")

    def complete_scan(
        self,
        item: StorageItem,
        now: float | None = None,
        *,
        notify: bool = False,
    ) -> None:
        """Transition an order or parcel `RECEIVING -> ACCEPTED` and optionally trigger `ready_event`."""
        now_f = self._resolve_now(now)
        self._ensure_registered(item)
        if isinstance(item, Order) and item.parcels:
            for p in item.parcels:
                if p.state == "RECEIVING":
                    p.transition("scan_complete", now_f, station="dock")
                    if notify and p.ready_event is not None and not p.ready_event.triggered:
                        p.ready_event.succeed()
            if item.can_trigger("scan_complete"):
                item.transition("scan_complete", now_f, station="dock")
            if notify and item.ready_event is not None and not item.ready_event.triggered:
                item.ready_event.succeed()
        else:
            item.transition("scan_complete", now_f, station="dock")
            if notify and item.ready_event is not None and not item.ready_event.triggered:
                item.ready_event.succeed()

    # ------------------------------------------------------------------
    # Shelving (`ACCEPTED -> SHELVED`) and overflow policies
    # ------------------------------------------------------------------

    def _shelve_single_unit(
        self,
        unit: StorageItem,
        now_f: float,
        *,
        in_overflow: bool = False,
        notify: bool = False,
    ) -> None:
        self._leave_zone(unit, now_f)
        unit.in_overflow = in_overflow
        unit.transition("shelve", now_f, station="shelves")
        self._enter_zone(unit, "overflow" if in_overflow else "shelf", now_f)
        if notify and unit.ready_event is not None and not unit.ready_event.triggered:
            unit.ready_event.succeed()

    def _overflow_return_single_unit(self, unit: StorageItem, now_f: float) -> None:
        self._leave_zone(unit, now_f)
        unit.in_overflow = False
        unit.transition("overflow_return", now_f, station="returns")
        self._enter_zone(unit, "return", now_f)
        self.partial_return_count += _item_slots(unit)

    def try_shelve(
        self,
        item: StorageItem,
        now: float | None = None,
        *,
        notify: bool = False,
    ) -> bool:
        """Attempt `ACCEPTED -> SHELVED` according to `overflow_policy`.

        Returns ``True`` if the transition succeeded (or was resolved via
        ``PARTIAL`` / ``OVERFLOW_ZONE``), and ``False`` only under ``BLOCK``
        when insufficient shelf capacity remains in ``K_s``.
        """
        now_f = self._resolve_now(now)
        self._ensure_registered(item)
        policy = self.overflow_policy

        # Case 1: Individual Parcel
        if isinstance(item, Parcel):
            if item.state != "ACCEPTED":
                raise IllegalTransitionError(
                    f"Illegal shelving attempt for {item.entity_id!r}: state={item.state!r}"
                )
            avail = self.available_shelf_slots
            if avail >= 1:
                self._shelve_single_unit(item, now_f, in_overflow=False, notify=notify)
                self._sync_parent_order_state(item.order_id, "shelve", now_f, "shelves")
                self._log_stock(now_f, item.entity_id, "shelves", "shelve", {"slots": 1})
                return True

            self.overflow_events_count += 1
            if policy == "BLOCK":
                return False
            if policy == "OVERFLOW_ZONE":
                self._shelve_single_unit(item, now_f, in_overflow=True, notify=notify)
                if item.order_id in self.orders:
                    self.orders[item.order_id].in_overflow = True
                    self._sync_parent_order_state(item.order_id, "shelve", now_f, "shelves")
                self._log_stock(
                    now_f,
                    item.entity_id,
                    "shelves",
                    "shelve_overflow",
                    {"slots": 1, "in_overflow": True},
                )
                return True
            # PARTIAL
            self._overflow_return_single_unit(item, now_f)
            self._log_stock(now_f, item.entity_id, "returns", "overflow_return", {"slots": 1})
            return True

        # Case 2: Order with explicit Parcel list
        if item.parcels:
            accepted = [p for p in item.parcels if p.state == "ACCEPTED"]
            if not accepted:
                raise IllegalTransitionError(
                    f"Illegal shelving attempt for {item.entity_id!r}: no parcels in ACCEPTED"
                )
            needed = len(accepted)
            avail = self.available_shelf_slots

            if avail >= needed:
                for p in accepted:
                    self._shelve_single_unit(p, now_f, in_overflow=False, notify=notify)
                item.in_overflow = False
                if item.can_trigger("shelve"):
                    item.transition("shelve", now_f, station="shelves")
                if notify and item.ready_event is not None and not item.ready_event.triggered:
                    item.ready_event.succeed()
                self._log_stock(now_f, item.entity_id, "shelves", "shelve", {"slots": needed})
                return True

            self.overflow_events_count += 1
            if policy == "BLOCK":
                return False
            if policy == "OVERFLOW_ZONE":
                for p in accepted:
                    self._shelve_single_unit(p, now_f, in_overflow=True, notify=notify)
                item.in_overflow = True
                if item.can_trigger("shelve"):
                    item.transition("shelve", now_f, station="shelves")
                if notify and item.ready_event is not None and not item.ready_event.triggered:
                    item.ready_event.succeed()
                self._log_stock(
                    now_f,
                    item.entity_id,
                    "shelves",
                    "shelve_overflow",
                    {"slots": needed, "in_overflow": True},
                )
                return True

            # PARTIAL
            shelved_n = 0
            returned_n = 0
            for idx, p in enumerate(accepted):
                if idx < avail:
                    self._shelve_single_unit(p, now_f, in_overflow=False, notify=notify)
                    shelved_n += 1
                else:
                    self._overflow_return_single_unit(p, now_f)
                    returned_n += 1
            if shelved_n > 0 and item.can_trigger("shelve"):
                item.transition("shelve", now_f, station="shelves")
            elif shelved_n == 0 and item.can_trigger("overflow_return"):
                item.transition("overflow_return", now_f, station="returns")
            if notify and shelved_n > 0 and item.ready_event is not None and not item.ready_event.triggered:
                item.ready_event.succeed()
            self._log_stock(
                now_f,
                item.entity_id,
                "shelves" if shelved_n > 0 else "returns",
                "partial_shelve",
                {"shelved_slots": shelved_n, "returned_slots": returned_n},
            )
            return True

        # Case 3: Plain Order without pre-populated parcels
        if item.state != "ACCEPTED":
            raise IllegalTransitionError(
                f"Illegal shelving attempt for {item.entity_id!r}: state={item.state!r}"
            )
        needed = int(item.parcel_count)
        avail = self.available_shelf_slots

        if avail >= needed:
            self._shelve_single_unit(item, now_f, in_overflow=False, notify=notify)
            self._log_stock(now_f, item.entity_id, "shelves", "shelve", {"slots": needed})
            return True

        self.overflow_events_count += 1
        if policy == "BLOCK":
            return False
        if policy == "OVERFLOW_ZONE":
            self._shelve_single_unit(item, now_f, in_overflow=True, notify=notify)
            self._log_stock(
                now_f,
                item.entity_id,
                "shelves",
                "shelve_overflow",
                {"slots": needed, "in_overflow": True},
            )
            return True

        # PARTIAL
        if avail <= 0:
            self._overflow_return_single_unit(item, now_f)
            self._log_stock(now_f, item.entity_id, "returns", "overflow_return", {"slots": needed})
            return True

        # Split plain Order into Parcels when 0 < avail < parcel_count
        self._materialize_order_parcels(item, now_f)
        shelved_n = 0
        returned_n = 0
        for idx, p in enumerate(item.parcels):
            if idx < avail:
                self._shelve_single_unit(p, now_f, in_overflow=False, notify=notify)
                shelved_n += 1
            else:
                self._overflow_return_single_unit(p, now_f)
                returned_n += 1
        if item.can_trigger("shelve"):
            item.transition("shelve", now_f, station="shelves")
        if notify and item.ready_event is not None and not item.ready_event.triggered:
            item.ready_event.succeed()
        self._log_stock(
            now_f,
            item.entity_id,
            "shelves",
            "partial_shelve",
            {"shelved_slots": shelved_n, "returned_slots": returned_n},
        )
        return True

    def shelve_blocking(
        self,
        env: simpy.Environment | StorageItem,
        item: StorageItem | None = None,
        *,
        notify: bool = False,
    ) -> Generator[simpy.Event, Any, bool]:
        """SimPy generator that shelves `item`, waiting on `space_freed_event` under `BLOCK`."""
        if item is None and isinstance(env, (Order, Parcel)):
            target: StorageItem = env
            sim_env = self.env
        elif isinstance(env, simpy.Environment) and item is not None:
            sim_env = env
            target = item
        else:
            raise TypeError("shelve_blocking expects (env, item) or (item)")

        while True:
            if not self._has_accepted_units(target):
                return False
            if self.try_shelve(target, now=float(sim_env.now), notify=notify):
                return True
            yield self.wait_for_space()

    # ------------------------------------------------------------------
    # Search duration scaling (SMO.md 2.3)
    # ------------------------------------------------------------------

    def compute_search_duration(
        self,
        base_duration: float,
        *,
        in_overflow: bool = False,
        hot_pick: bool = False,
    ) -> float:
        """Compute search duration scaled by shelf fill and overflow/hot_pick flags.

        ``T_search = base_duration * (1 + search_beta * ln(1 + N_shelf)) * (k_ovf if in_overflow else 1.0)``
        plus ``hot_pick_penalty_sec`` when ``hot_pick=True``.
        Returns exact ``float(base_duration)`` when ``search_beta == 0``,
        ``in_overflow=False``, and ``hot_pick=False``.
        """
        base = _check_finite("base_duration", base_duration)
        if base < 0.0:
            raise ValueError(f"base_duration must be >= 0, got {base}")
        if self.search_beta == 0.0 and not in_overflow and not hot_pick:
            return base

        n_shelf = max(0, self._shelf_slots)
        factor = 1.0 + self.search_beta * math.log1p(float(n_shelf))
        if in_overflow:
            factor *= self.k_ovf
        duration = base * factor
        if hot_pick:
            duration += self.hot_pick_penalty_sec
        return float(duration)

    def compute_search_duration_for(
        self,
        item: StorageItem,
        base_duration: float,
        *,
        hot_pick: bool | None = None,
    ) -> float:
        """Convenience wrapper inferring `in_overflow` and `hot_pick` from `item` state."""
        if isinstance(item, Order) and item.parcels:
            in_ovf = any(p.in_overflow for p in item.parcels)
            is_at_dock = any(p.state == "AT_DOCK" for p in item.parcels)
        else:
            in_ovf = bool(item.in_overflow)
            is_at_dock = item.state == "AT_DOCK"
        use_hot_pick = is_at_dock if hot_pick is None else bool(hot_pick)
        return self.compute_search_duration(
            base_duration,
            in_overflow=in_ovf,
            hot_pick=use_hot_pick,
        )

    # ------------------------------------------------------------------
    # InitialStock seeding
    # ------------------------------------------------------------------

    def seed_initial_stock(
        self,
        *,
        seed: int = 42,
        rep: int = 0,
        now: float | None = None,
        arrivals_cfg: ArrivalsConfig | None = None,
        customer_cfg: CustomerConfig | None = None,
        expected_dwell_days: float | None = None,
        mode: str | None = None,
        count: int | None = None,
    ) -> list[Order]:
        """Seed initial shelved stock deterministically using `make_rng(seed, rep, 'initial_stock', 0)`.

        Supports modes ``"empty"``, ``"fixed"`` (`initial_stock_count`), and
        ``"little"`` (``I_0 ~ lambda_parcel * D_dwell`` capped by ``K_s``).
        Ages are sampled uniformly in ``[0, T_store_sec)``, setting
        ``arrived_at = now - age`` and order state ``SHELVED``.
        """
        now_f = self._resolve_now(now)
        resolved_mode = self.logistics_cfg.initial_stock_mode if mode is None else str(mode)
        if resolved_mode not in VALID_INITIAL_STOCK_MODES:
            raise ValueError(
                f"Invalid initial_stock_mode {resolved_mode!r}; "
                f"expected one of {sorted(VALID_INITIAL_STOCK_MODES)}"
            )

        arr = arrivals_cfg if arrivals_cfg is not None else self.arrivals_cfg
        _ = customer_cfg if customer_cfg is not None else self.customer_cfg

        if resolved_mode == "empty":
            target = 0
        elif resolved_mode == "fixed":
            raw_count = self.logistics_cfg.initial_stock_count if count is None else int(count)
            if raw_count < 0:
                raise ValueError(f"initial_stock_count must be >= 0, got {raw_count}")
            target = min(raw_count, self.available_shelf_slots)
        else:  # "little"
            est = estimate_little_initial_stock(
                self.logistics_cfg,
                arr,
                expected_dwell_days=expected_dwell_days,
            )
            target = min(est, self.available_shelf_slots)

        if target <= 0:
            return []

        rng = make_rng(seed, rep, "initial_stock", 0)
        t_store = self.T_store_sec
        seeded: list[Order] = []

        for idx in range(target):
            if t_store > 0.0:
                age = float(rng.uniform(0.0, t_store))
                if age >= t_store:
                    age = math.nextafter(t_store, 0.0)
            else:
                age = 0.0
            arrived_at = now_f - age
            ready_ev = self.env.event()
            ready_ev.succeed()

            # Construct quietly then bind trace_logger so t=0 pre-existing stock
            # does not emit synthetic dock transitions while future transitions trace normally.
            order = Order(
                order_id=f"INIT:{idx}",
                parcel_count=1,
                created_at=arrived_at,
                arrived_at=arrived_at,
                ready_event=ready_ev,
                in_overflow=False,
                trace_logger=None,
            )
            order.fsm.state = "SHELVED"
            self.register_order(order)
            self._enter_zone(order, "shelf", now_f)
            seeded.append(order)

        self._log_stock(
            now_f,
            "STORAGE",
            "shelves",
            "initial_stock",
            {"mode": resolved_mode, "count": len(seeded)},
        )
        return seeded

    # ------------------------------------------------------------------
    # Expiry scan, returns, reservations, handover, and refusals
    # ------------------------------------------------------------------

    def _active_tracked_units(self) -> list[StorageItem]:
        """Return deterministic list of active units (Parcels if present, else plain Orders)."""
        units: list[StorageItem] = []
        seen: set[tuple[str, str]] = set()
        for oid in sorted(self.orders.keys()):
            order = self.orders[oid]
            if order.parcels:
                for p in order.parcels:
                    k = _item_key(p)
                    if k not in seen:
                        seen.add(k)
                        units.append(p)
            else:
                k = _item_key(order)
                if k not in seen:
                    seen.add(k)
                    units.append(order)
        for pid in sorted(self.parcels.keys()):
            p = self.parcels[pid]
            k = _item_key(p)
            if k not in seen:
                seen.add(k)
                units.append(p)
        return units

    def scan_expired(self, now: float | None = None) -> list[StorageItem]:
        """Expire all `SHELVED` / `ACCEPTED` units with ``(now - arrived_at) >= T_store_sec``.

        Returns the list of expired units (for creating class-5 return prep tasks),
        frees shelf capacity, and triggers `space_freed_event` if any shelf slot freed.
        """
        now_f = self._resolve_now(now)
        t_store = self.T_store_sec
        if t_store <= 0.0:
            return []

        expired: list[StorageItem] = []
        freed_shelf = False

        for unit in self._active_tracked_units():
            if unit.state not in ("SHELVED", "ACCEPTED"):
                continue
            if unit.arrived_at is None:
                continue
            age = now_f - float(unit.arrived_at)
            if age < t_store:
                continue

            prev_zone, unit_freed = self._leave_zone(unit, now_f)
            if unit_freed:
                freed_shelf = True
            unit.in_overflow = False
            station = "dock" if prev_zone == "dock" or unit.state == "ACCEPTED" else "shelves"
            unit.transition("expire", now_f, station=station)
            self.expired_count += _item_slots(unit)
            expired.append(unit)

            if isinstance(unit, Parcel):
                parent = self.orders.get(unit.order_id)
                if parent is not None and parent.parcels and all(p.state == "EXPIRED" for p in parent.parcels):
                    if parent.can_trigger("expire"):
                        parent.transition("expire", now_f, station=station)

        if freed_shelf:
            self._notify_space_freed()
        if expired:
            self._log_stock(
                now_f,
                "STORAGE",
                "shelves",
                "expire",
                {"expired_units": len(expired), "expired_slots": sum(_item_slots(u) for u in expired)},
            )
        return expired

    def move_to_return(self, item: StorageItem, now: float | None = None) -> bool:
        """Transition an `EXPIRED` or `REFUSED` item to `RETURN_TO_WH` in `return_ids`."""
        now_f = self._resolve_now(now)
        self._ensure_registered(item)

        if isinstance(item, Order) and item.parcels:
            targets = [p for p in item.parcels if p.state in ("EXPIRED", "REFUSED")]
            if not targets:
                raise IllegalTransitionError(
                    f"Cannot move {item.entity_id!r} to return: no parcels in EXPIRED or REFUSED"
                )
            for p in targets:
                self._leave_zone(p, now_f)
                p.in_overflow = False
                p.transition("move_to_return", now_f, station="returns")
                self._enter_zone(p, "return", now_f)
            if all(p.state == "RETURN_TO_WH" for p in item.parcels) and item.can_trigger("move_to_return"):
                item.transition("move_to_return", now_f, station="returns")
            self._log_stock(
                now_f,
                item.entity_id,
                "returns",
                "move_to_return",
                {"slots": len(targets)},
            )
            return True

        self._leave_zone(item, now_f)
        item.in_overflow = False
        item.transition("move_to_return", now_f, station="returns")
        self._enter_zone(item, "return", now_f)
        if isinstance(item, Parcel):
            parent = self.orders.get(item.order_id)
            if parent is not None and parent.parcels and all(p.state == "RETURN_TO_WH" for p in parent.parcels):
                if parent.can_trigger("move_to_return"):
                    parent.transition("move_to_return", now_f, station="returns")
        self._log_stock(
            now_f,
            item.entity_id,
            "returns",
            "move_to_return",
            {"slots": _item_slots(item)},
        )
        return True

    def dispatch_outbound_returns(self, now: float | None = None) -> list[StorageItem]:
        """Dispatch all items in `RETURN_TO_WH` (`return_ids`) to `RETURNED_TO_WH`."""
        now_f = self._resolve_now(now)
        dispatched: list[StorageItem] = []
        freed_shelf = False

        for unit in self._active_tracked_units():
            key = _item_key(unit)
            if self._zone_of.get(key) != "return" and unit.state != "RETURN_TO_WH":
                continue
            if unit.state != "RETURN_TO_WH":
                continue
            _, unit_freed = self._leave_zone(unit, now_f)
            if unit_freed:
                freed_shelf = True
            unit.transition("return_shipment", now_f, station="dock")
            slots = _item_slots(unit)
            self.return_dispatched_count += slots
            dispatched.append(unit)

            if isinstance(unit, Parcel):
                parent = self.orders.get(unit.order_id)
                if parent is not None and parent.parcels and all(p.state == "RETURNED_TO_WH" for p in parent.parcels):
                    if parent.can_trigger("return_shipment"):
                        parent.transition("return_shipment", now_f, station="dock")

        if freed_shelf:
            self._notify_space_freed()
        if dispatched:
            self._log_stock(
                now_f,
                "STORAGE",
                "dock",
                "dispatch_returns",
                {"dispatched_units": len(dispatched), "dispatched_slots": sum(_item_slots(u) for u in dispatched)},
            )
        return dispatched

    def reserve_for_handout(self, item: StorageItem, now: float | None = None) -> bool:
        """Reserve an item (`SHELVED`, `ACCEPTED`, or `AT_DOCK` with `hot_pick`) for handout."""
        now_f = self._resolve_now(now)
        self._ensure_registered(item)
        hot_pick_enabled = bool(self.logistics_cfg.hot_pick)

        def _reserve_unit(u: StorageItem) -> bool:
            if u.state == "AT_DOCK" and not hot_pick_enabled:
                raise IllegalTransitionError(
                    f"Cannot reserve {u.entity_id!r} from AT_DOCK when hot_pick is False"
                )
            prev_zone, freed_shelf = self._leave_zone(u, now_f)
            u.transition("reserve_for_handout", now_f, station="counter")
            self._enter_zone(u, "reserved", now_f)
            return freed_shelf

        if isinstance(item, Order) and item.parcels:
            reservable = [
                p for p in item.parcels
                if p.state in ("SHELVED", "ACCEPTED") or (p.state == "AT_DOCK" and hot_pick_enabled)
            ]
            if not reservable:
                if any(p.state == "AT_DOCK" for p in item.parcels) and not hot_pick_enabled:
                    raise IllegalTransitionError(
                        f"Cannot reserve {item.entity_id!r} from AT_DOCK when hot_pick is False"
                    )
                raise IllegalTransitionError(
                    f"Cannot reserve {item.entity_id!r}: no parcels ready for handout"
                )
            freed_any = False
            for p in reservable:
                if _reserve_unit(p):
                    freed_any = True
            if item.can_trigger("reserve_for_handout"):
                item.transition("reserve_for_handout", now_f, station="counter")
            if freed_any:
                self._notify_space_freed()
            self._log_stock(now_f, item.entity_id, "counter", "reserve", {"slots": len(reservable)})
            return True

        freed = _reserve_unit(item)
        if isinstance(item, Parcel):
            self._sync_parent_order_state(item.order_id, "reserve_for_handout", now_f, "counter")
        if freed:
            self._notify_space_freed()
        self._log_stock(now_f, item.entity_id, "counter", "reserve", {"slots": _item_slots(item)})
        return True

    def release_reservation(self, item: StorageItem, now: float | None = None) -> bool:
        """Release a `RESERVED_FOR_HANDOUT` item back to shelves, overflow, accepted, or return."""
        now_f = self._resolve_now(now)
        self._ensure_registered(item)

        def _trigger_ready_if_needed(u: StorageItem) -> None:
            if u.ready_event is not None and not u.ready_event.triggered:
                u.ready_event.succeed()

        def _release_unit(u: StorageItem) -> str:
            if u.state != "RESERVED_FOR_HANDOUT":
                raise IllegalTransitionError(
                    f"Illegal FSM transition for {u.entity_id!r}: "
                    f"state={u.state!r}, event='release_reservation'"
                )
            self._leave_zone(u, now_f)
            slots = _item_slots(u)
            target_zone = "overflow" if u.in_overflow else "shelf"
            if target_zone == "shelf" and self.available_shelf_slots < slots:
                policy = self.overflow_policy
                if policy == "OVERFLOW_ZONE":
                    u.in_overflow = True
                    u.transition("release_reservation", now_f, station="shelves")
                    self._enter_zone(u, "overflow", now_f)
                    _trigger_ready_if_needed(u)
                    return "SHELVED"
                if policy == "PARTIAL":
                    u.in_overflow = False
                    u.transition("overflow_return", now_f, station="returns")
                    self._enter_zone(u, "return", now_f)
                    self.partial_return_count += slots
                    return "RETURN_TO_WH"
                # BLOCK: cannot exceed K_s; return to dock/accepted staging until shelf space frees
                u.in_overflow = False
                u.transition("release_to_accepted", now_f, station="dock")
                self._enter_zone(u, "dock", now_f)
                return "ACCEPTED"

            u.transition("release_reservation", now_f, station="shelves")
            self._enter_zone(u, target_zone, now_f)
            _trigger_ready_if_needed(u)
            return "SHELVED"

        def _sync_parent_after_release(parent: Order) -> None:
            if not parent.parcels:
                return
            states = [p.state for p in parent.parcels]
            if all(st == "RETURN_TO_WH" for st in states) and parent.can_trigger("overflow_return"):
                parent.in_overflow = False
                parent.transition("overflow_return", now_f, station="returns")
            elif all(st == "ACCEPTED" for st in states) and parent.can_trigger("release_to_accepted"):
                parent.in_overflow = False
                parent.transition("release_to_accepted", now_f, station="dock")
            elif any(st == "SHELVED" for st in states) and parent.can_trigger("release_reservation"):
                parent.in_overflow = any(p.in_overflow for p in parent.parcels)
                parent.transition("release_reservation", now_f, station="shelves")
            if (
                any(st == "SHELVED" for st in states)
                and all(
                    st in ("SHELVED", "RETURN_TO_WH", "RETURNED_TO_WH", "EXPIRED", "REFUSED", "HANDED_OVER")
                    for st in states
                )
            ):
                _trigger_ready_if_needed(parent)

        if (
            isinstance(item, Order)
            and not item.parcels
            and item.state == "RESERVED_FOR_HANDOUT"
            and self.overflow_policy == "PARTIAL"
            and 0 < self.available_shelf_slots < int(item.parcel_count)
        ):
            self._materialize_order_parcels(item, now_f)

        if isinstance(item, Order) and item.parcels:
            reserved = [p for p in item.parcels if p.state == "RESERVED_FOR_HANDOUT"]
            if not reserved:
                raise IllegalTransitionError(
                    f"Cannot release reservation for {item.entity_id!r}: no reserved parcels"
                )
            for p in reserved:
                _release_unit(p)
            _sync_parent_after_release(item)
            self._log_stock(now_f, item.entity_id, "shelves", "release_reservation", {"slots": len(reserved)})
            return True

        _release_unit(item)
        if isinstance(item, Parcel):
            parent = self.orders.get(item.order_id)
            if parent is not None:
                _sync_parent_after_release(parent)
        self._log_stock(now_f, item.entity_id, "shelves", "release_reservation", {"slots": _item_slots(item)})
        return True

    def complete_handover(self, item: StorageItem, now: float | None = None) -> bool:
        """Complete handover `RESERVED_FOR_HANDOUT -> HANDED_OVER`."""
        now_f = self._resolve_now(now)
        self._ensure_registered(item)

        if isinstance(item, Order) and item.parcels:
            reserved = [p for p in item.parcels if p.state == "RESERVED_FOR_HANDOUT"]
            if not reserved:
                raise IllegalTransitionError(
                    f"Cannot complete handover for {item.entity_id!r}: no reserved parcels"
                )
            for p in reserved:
                self._leave_zone(p, now_f)
                p.in_overflow = False
                p.transition("handover", now_f, station="counter")
                self.handover_count += 1
            if all(p.state == "HANDED_OVER" for p in item.parcels) and item.can_trigger("handover"):
                item.in_overflow = False
                item.transition("handover", now_f, station="counter")
            self._log_stock(now_f, item.entity_id, "counter", "handover", {"slots": len(reserved)})
            return True

        self._leave_zone(item, now_f)
        item.in_overflow = False
        item.transition("handover", now_f, station="counter")
        self.handover_count += _item_slots(item)
        if isinstance(item, Parcel):
            parent = self.orders.get(item.order_id)
            if parent is not None and parent.parcels and all(p.state == "HANDED_OVER" for p in parent.parcels):
                if parent.can_trigger("handover"):
                    parent.in_overflow = False
                    parent.transition("handover", now_f, station="counter")
        self._log_stock(now_f, item.entity_id, "counter", "handover", {"slots": _item_slots(item)})
        return True

    def record_refusal(
        self,
        item: StorageItem,
        now: float | None = None,
        *,
        move_to_returns: bool = False,
    ) -> bool:
        """Record customer refusal `RESERVED_FOR_HANDOUT -> REFUSED` (and optionally move to return)."""
        now_f = self._resolve_now(now)
        self._ensure_registered(item)

        if isinstance(item, Order) and item.parcels:
            reserved = [p for p in item.parcels if p.state == "RESERVED_FOR_HANDOUT"]
            if not reserved:
                raise IllegalTransitionError(
                    f"Cannot record refusal for {item.entity_id!r}: no reserved parcels"
                )
            for p in reserved:
                self._leave_zone(p, now_f)
                p.in_overflow = False
                p.transition("refuse", now_f, station="counter")
                self.refusal_count += 1
            if all(p.state == "REFUSED" for p in item.parcels) and item.can_trigger("refuse"):
                item.in_overflow = False
                item.transition("refuse", now_f, station="counter")
            self._log_stock(now_f, item.entity_id, "counter", "refuse", {"slots": len(reserved)})
        else:
            self._leave_zone(item, now_f)
            item.in_overflow = False
            item.transition("refuse", now_f, station="counter")
            self.refusal_count += _item_slots(item)
            if isinstance(item, Parcel):
                parent = self.orders.get(item.order_id)
                if parent is not None and parent.parcels and all(p.state == "REFUSED" for p in parent.parcels):
                    if parent.can_trigger("refuse"):
                        parent.in_overflow = False
                        parent.transition("refuse", now_f, station="counter")
            self._log_stock(now_f, item.entity_id, "counter", "refuse", {"slots": _item_slots(item)})

        if move_to_returns:
            self.move_to_return(item, now=now_f)
        return True

    # ------------------------------------------------------------------
    # Time-weighted accumulators & Little's Law verification
    # ------------------------------------------------------------------

    @staticmethod
    def _sum_intervals(
        closed: list[tuple[float, float, int]],
        active: dict[tuple[str, str], tuple[float, int]],
        win_start: float,
        win_end: float,
    ) -> float:
        if win_end <= win_start:
            return 0.0
        terms: list[float] = []
        for t_en, t_ex, w in closed:
            lo = max(t_en, win_start)
            hi = min(t_ex, win_end)
            if hi > lo:
                terms.append(float(w) * (hi - lo))
        for t_en, w in active.values():
            lo = max(t_en, win_start)
            if win_end > lo:
                terms.append(float(w) * (win_end - lo))
        return float(math.fsum(terms))

    def shelf_integral(self, t_end: float | None = None) -> float:
        end_val = self._resolve_now(t_end)
        return self._shelf_acc.integral(end_val)

    def shelf_mean(self, t_end: float | None = None) -> float:
        end_val = self._resolve_now(t_end)
        return self._shelf_acc.mean(end_val)

    def shelf_max(self) -> float:
        return self._shelf_acc.max_value

    def dock_integral(self, t_end: float | None = None) -> float:
        end_val = self._resolve_now(t_end)
        return self._dock_acc.integral(end_val)

    def dock_mean(self, t_end: float | None = None) -> float:
        end_val = self._resolve_now(t_end)
        return self._dock_acc.mean(end_val)

    def dock_max(self) -> float:
        return self._dock_acc.max_value

    def return_integral(self, t_end: float | None = None) -> float:
        end_val = self._resolve_now(t_end)
        return self._ret_acc.integral(end_val)

    def return_mean(self, t_end: float | None = None) -> float:
        end_val = self._resolve_now(t_end)
        return self._ret_acc.mean(end_val)

    def return_max(self) -> float:
        return self._ret_acc.max_value

    def overflow_integral(self, t_end: float | None = None) -> float:
        end_val = self._resolve_now(t_end)
        return self._ovf_acc.integral(end_val)

    def overflow_mean(self, t_end: float | None = None) -> float:
        end_val = self._resolve_now(t_end)
        return self._ovf_acc.mean(end_val)

    def overflow_max(self) -> float:
        return self._ovf_acc.max_value

    def little_dock_diff(self, t_end: float | None = None) -> float:
        """Return ``|integral_dock - sum_dwell_dock|`` over ``[effective_start, t_end]``."""
        end_val = self._resolve_now(t_end)
        integral_val = self._dock_acc.integral(end_val)
        sum_dwell = self._sum_intervals(
            self._closed_dock_intervals,
            self._active_dock_enter,
            self._dock_acc.effective_start,
            end_val,
        )
        return float(abs(integral_val - sum_dwell))

    def little_shelf_diff(self, t_end: float | None = None) -> float:
        """Return ``|integral_shelf - sum_dwell_shelf|`` over ``[effective_start, t_end]``."""
        end_val = self._resolve_now(t_end)
        integral_val = self._shelf_acc.integral(end_val)
        sum_dwell = self._sum_intervals(
            self._closed_shelf_intervals,
            self._active_shelf_enter,
            self._shelf_acc.effective_start,
            end_val,
        )
        return float(abs(integral_val - sum_dwell))

    def little_dock_diff_full(self, t_end: float | None = None) -> float:
        """Return ``|integral_dock - sum_dwell_dock|`` over ``[t_start, t_end]``."""
        end_val = self._resolve_now(t_end)
        integral_val = self._dock_acc_full.integral(end_val)
        sum_dwell = self._sum_intervals(
            self._closed_dock_intervals,
            self._active_dock_enter,
            self.t_start,
            end_val,
        )
        return float(abs(integral_val - sum_dwell))

    def little_shelf_diff_full(self, t_end: float | None = None) -> float:
        """Return ``|integral_shelf - sum_dwell_shelf|`` over ``[t_start, t_end]``."""
        end_val = self._resolve_now(t_end)
        integral_val = self._shelf_acc_full.integral(end_val)
        sum_dwell = self._sum_intervals(
            self._closed_shelf_intervals,
            self._active_shelf_enter,
            self.t_start,
            end_val,
        )
        return float(abs(integral_val - sum_dwell))

    def state_counts(self) -> dict[str, int]:
        """Count tracked parcel slots across mutually exclusive FSM states."""
        counts: dict[str, int] = {}
        for unit in self._active_tracked_units():
            counts[unit.state] = counts.get(unit.state, 0) + _item_slots(unit)
        return counts

    def get_stats(self, t_end: float | None = None) -> dict[str, Any]:
        """Return aggregated storage KPIs, integrals, and Little's Law residuals."""
        end_val = self._resolve_now(t_end)
        s_mean = self.shelf_mean(end_val)
        return {
            "t_end": end_val,
            "warmup_end": self.warmup_end,
            "shelf_count": self._shelf_slots,
            "shelf_occupied": self.shelf_occupied,
            "dock_count": self._dock_slots,
            "overflow_count": self._overflow_slots,
            "return_count": self._return_slots,
            "reserved_count": self._reserved_slots,
            "shelf_mean": s_mean,
            "shelf_max": self.shelf_max(),
            "shelf_integral": self.shelf_integral(end_val),
            "shelf_utilization": (s_mean / float(self.K_s)) if self.K_s > 0 else 0.0,
            "dock_mean": self.dock_mean(end_val),
            "dock_max": self.dock_max(),
            "dock_integral": self.dock_integral(end_val),
            "return_mean": self.return_mean(end_val),
            "return_max": self.return_max(),
            "return_integral": self.return_integral(end_val),
            "overflow_mean": self.overflow_mean(end_val),
            "overflow_max": self.overflow_max(),
            "overflow_integral": self.overflow_integral(end_val),
            "overflow_events_count": self.overflow_events_count,
            "partial_return_count": self.partial_return_count,
            "expired_count": self.expired_count,
            "handover_count": self.handover_count,
            "refusal_count": self.refusal_count,
            "return_dispatched_count": self.return_dispatched_count,
            "little_dock_diff": self.little_dock_diff(end_val),
            "little_shelf_diff": self.little_shelf_diff(end_val),
            "little_dock_diff_full": self.little_dock_diff_full(end_val),
            "little_shelf_diff_full": self.little_shelf_diff_full(end_val),
            "state_counts": self.state_counts(),
        }


__all__ = [
    "Storage",
    "StorageItem",
    "VALID_INITIAL_STOCK_MODES",
    "VALID_OVERFLOW_POLICIES",
    "estimate_little_initial_stock",
]
