"""Named scenario builders, stress tests, and constrained staffing schedule optimization.

Implements Stage 10 scenario library and constrained staff-hours minimization
(SMO.md 0.4, 6.2, 7.4; ROADMAP.md Stage 10; decisions.md 1-2).
"""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from pvzsim.experiments.runner import ScenarioResult, run_replications
from pvzsim.model.config import (
    SECONDS_PER_DAY,
    SECONDS_PER_HOUR,
    DistConfig,
    EmployeeConfig,
    FlightSchedule,
    ScenarioConfig,
    ShiftInterval,
)

VALID_NOTIFY_AT: frozenset[str] = frozenset({"scan", "shelve"})
VALID_DISPATCH_POLICIES: frozenset[str] = frozenset(
    {"non_preemptive_steps", "aging", "preemptive_resume"}
)
VALID_OVERFLOW_POLICIES: frozenset[str] = frozenset({"BLOCK", "PARTIAL", "OVERFLOW_ZONE"})


def _base_ozon_copy(name: str) -> ScenarioConfig:
    cfg = copy.deepcopy(ScenarioConfig.default_ozon())
    cfg.name = name
    return cfg


def scenario_baseline() -> ScenarioConfig:
    """Return the baseline Ozon PVZ scenario (1+1 evening, flights 10:00/17:30, shelve, NP)."""
    return _base_ozon_copy("baseline")


def scenario_single_staff() -> ScenarioConfig:
    """Single employee covering the entire operating day (c=1, 09:00-21:00)."""
    cfg = _base_ozon_copy("single_staff")
    cfg.staff.employees = [
        EmployeeConfig(
            emp_id="E1",
            name="Оператор 1",
            shifts=[
                ShiftInterval(
                    start_sec=cfg.general.open_sec,
                    end_sec=cfg.general.close_sec,
                )
            ],
        )
    ]
    return cfg


def scenario_two_staff_full_day() -> ScenarioConfig:
    """Two employees covering the entire operating day (c=2, 09:00-21:00)."""
    cfg = _base_ozon_copy("two_staff_full_day")
    cfg.staff.employees = [
        EmployeeConfig(
            emp_id="E1",
            name="Оператор 1",
            shifts=[
                ShiftInterval(
                    start_sec=cfg.general.open_sec,
                    end_sec=cfg.general.close_sec,
                )
            ],
        ),
        EmployeeConfig(
            emp_id="E2",
            name="Оператор 2",
            shifts=[
                ShiftInterval(
                    start_sec=cfg.general.open_sec,
                    end_sec=cfg.general.close_sec,
                )
            ],
        ),
    ]
    return cfg


def scenario_morning_flight() -> ScenarioConfig:
    """Single inbound morning delivery flight at 10:00 (cut-off 08:00)."""
    cfg = _base_ozon_copy("morning_flight")
    cfg.logistics.flights = [
        FlightSchedule(
            flight_id="F1",
            cutoff_sec=8.0 * SECONDS_PER_HOUR,
            arrival_sec=10.0 * SECONDS_PER_HOUR,
            is_outbound=False,
        )
    ]
    return cfg


def scenario_evening_flight_18() -> ScenarioConfig:
    """Single inbound evening delivery flight at 18:00 (cut-off 16:00)."""
    cfg = _base_ozon_copy("evening_flight_18")
    cfg.logistics.flights = [
        FlightSchedule(
            flight_id="F1",
            cutoff_sec=16.0 * SECONDS_PER_HOUR,
            arrival_sec=18.0 * SECONDS_PER_HOUR,
            is_outbound=False,
        )
    ]
    return cfg


def scenario_notify_at(notify_at: str = "scan") -> ScenarioConfig:
    """Configure customer readiness notification rule (``"scan"`` or ``"shelve"``)."""
    mode = str(notify_at).strip()
    if mode not in VALID_NOTIFY_AT:
        raise ValueError(f"notify_at must be one of {sorted(VALID_NOTIFY_AT)}, got {notify_at!r}")
    cfg = _base_ozon_copy(f"notify_at_{mode}")
    cfg.logistics.notify_at = mode
    return cfg


def scenario_dispatch_policy(
    policy: str = "non_preemptive_steps",
    aging_alpha: float = 0.002,
) -> ScenarioConfig:
    """Configure staff task dispatching policy (``non_preemptive_steps``, ``aging``, ``preemptive_resume``)."""
    pol = str(policy).strip()
    if pol not in VALID_DISPATCH_POLICIES:
        raise ValueError(
            f"policy must be one of {sorted(VALID_DISPATCH_POLICIES)}, got {policy!r}"
        )
    alpha_val = float(aging_alpha)
    if not math.isfinite(alpha_val) or alpha_val < 0.0:
        raise ValueError(f"aging_alpha must be finite and >= 0, got {aging_alpha!r}")
    cfg = _base_ozon_copy(f"dispatch_{pol}")
    cfg.staff.dispatch_policy = pol
    cfg.staff.aging_alpha = alpha_val if pol == "aging" else 0.0
    return cfg


def scenario_black_friday(multiplier: float = 2.5) -> ScenarioConfig:
    """Stress scenario: Black Friday surge scaling both visit and order arrival rates."""
    mult = float(multiplier)
    if not math.isfinite(mult) or mult <= 0.0:
        raise ValueError(f"multiplier must be finite and > 0, got {multiplier!r}")
    cfg = _base_ozon_copy(f"black_friday_x{mult:g}")
    cfg.arrivals.rates_visit_per_sec = [r * mult for r in cfg.arrivals.rates_visit_per_sec]
    cfg.arrivals.rates_order_per_sec = [r * mult for r in cfg.arrivals.rates_order_per_sec]
    return cfg


def scenario_flight_delay_3h(delay_sec: float = 10800.0) -> ScenarioConfig:
    """Stress scenario: deterministic +3 hour delivery flight delay."""
    delay = float(delay_sec)
    if not math.isfinite(delay) or delay < 0.0:
        raise ValueError(f"delay_sec must be finite and >= 0, got {delay_sec!r}")
    cfg = _base_ozon_copy("flight_delay_3h")
    cfg.logistics.delay_dist = DistConfig(family="det", mean=delay, scv=0.0)
    return cfg


def scenario_staff_absence() -> ScenarioConfig:
    """Stress scenario: evening reinforcement employee E2 is absent, only E1 works."""
    cfg = _base_ozon_copy("staff_absence")
    remaining = [emp for emp in cfg.staff.employees if emp.emp_id != "E2"]
    if not remaining:
        remaining = [
            EmployeeConfig(
                emp_id="E1",
                name="Оператор 1",
                shifts=[
                    ShiftInterval(
                        start_sec=cfg.general.open_sec,
                        end_sec=cfg.general.close_sec,
                    )
                ],
            )
        ]
    cfg.staff.employees = remaining
    return cfg


def scenario_warehouse_overflow(
    K_s: int = 150,
    overflow_policy: str = "BLOCK",
) -> ScenarioConfig:
    """Stress scenario: tight shelf capacity ``K_s`` triggering warehouse overflow."""
    if isinstance(K_s, bool) or int(K_s) < 1:
        raise ValueError(f"K_s must be an integer >= 1, got {K_s!r}")
    pol = str(overflow_policy).strip()
    if pol not in VALID_OVERFLOW_POLICIES:
        raise ValueError(
            f"overflow_policy must be one of {sorted(VALID_OVERFLOW_POLICIES)}, got {overflow_policy!r}"
        )
    cfg = _base_ozon_copy(f"warehouse_overflow_{pol.lower()}_ks{int(K_s)}")
    cfg.logistics.K_s = int(K_s)
    cfg.logistics.overflow_policy = pol
    return cfg


SCENARIO_BUILDERS: dict[str, Callable[..., ScenarioConfig]] = {
    "baseline": scenario_baseline,
    "single_staff": scenario_single_staff,
    "two_staff_full_day": scenario_two_staff_full_day,
    "morning_flight": scenario_morning_flight,
    "evening_flight_18": scenario_evening_flight_18,
    "notify_at": scenario_notify_at,
    "dispatch_policy": scenario_dispatch_policy,
    "black_friday": scenario_black_friday,
    "flight_delay_3h": scenario_flight_delay_3h,
    "staff_absence": scenario_staff_absence,
    "warehouse_overflow": scenario_warehouse_overflow,
}


def list_scenarios() -> list[str]:
    """Return sorted list of registered scenario builder names."""
    return list(SCENARIO_BUILDERS.keys())


def build_scenario(name: str, **kwargs: Any) -> ScenarioConfig:
    """Construct a named scenario from :data:`SCENARIO_BUILDERS`."""
    key = str(name).strip()
    if key not in SCENARIO_BUILDERS:
        raise ValueError(
            f"Unknown scenario {name!r}; available scenarios: {list(SCENARIO_BUILDERS.keys())}"
        )
    return SCENARIO_BUILDERS[key](**kwargs)


# ---------------------------------------------------------------------------
# Constrained staffing schedule optimization (SMO.md 0.4, 6.2; decisions.md 2)
# ---------------------------------------------------------------------------


def _merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda pair: (pair[0], pair[1]))
    merged: list[tuple[float, float]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def _subtract_interval(
    base: tuple[float, float],
    cut: tuple[float, float],
) -> list[tuple[float, float]]:
    s0, s1 = base
    b0, b1 = cut
    if b1 <= s0 or b0 >= s1:
        return [(s0, s1)]
    parts: list[tuple[float, float]] = []
    if s0 < b0:
        parts.append((s0, min(s1, b0)))
    if b1 < s1:
        parts.append((max(s0, b1), s1))
    return parts


def compute_daily_staff_hours(config: ScenarioConfig) -> float:
    """Compute exact expected daily staff-hours from employee shift intervals and weekdays."""
    if not isinstance(config, ScenarioConfig):
        raise TypeError(f"config must be ScenarioConfig, got {type(config).__name__}")

    if config.general.round_the_clock:
        return 24.0 * float(len(config.staff.employees))

    total_sec = 0.0
    break_policy = config.staff.break_policy
    for emp in config.staff.employees:
        if emp.weekdays is None:
            weight = 1.0
        else:
            valid_days = {int(d) for d in emp.weekdays if 0 <= int(d) <= 6}
            weight = float(len(valid_days)) / 7.0
        if weight <= 0.0:
            continue

        active_intervals: list[tuple[float, float]] = []
        for sh in emp.shifts:
            s0 = max(0.0, float(sh.start_sec))
            s1 = min(SECONDS_PER_DAY, float(sh.end_sec))
            if s1 <= s0:
                continue
            pieces = [(s0, s1)]
            if (
                break_policy == "zero_cap"
                and sh.break_start_sec is not None
                and sh.break_end_sec is not None
            ):
                b0 = float(sh.break_start_sec)
                b1 = float(sh.break_end_sec)
                if b1 > b0:
                    next_pieces: list[tuple[float, float]] = []
                    for piece in pieces:
                        next_pieces.extend(_subtract_interval(piece, (b0, b1)))
                    pieces = next_pieces
            active_intervals.extend(pieces)

        merged = _merge_intervals(active_intervals)
        emp_sec = sum(end - start for start, end in merged)
        total_sec += weight * emp_sec

    return float(total_sec / SECONDS_PER_HOUR)


def generate_candidate_shift_configs(
    base_config: ScenarioConfig | None = None,
) -> list[ScenarioConfig]:
    """Generate a progression of staffing shift schemes from ``c=1`` to ``c=2`` full day."""
    base = ScenarioConfig.default_ozon() if base_config is None else base_config
    open_sec = float(base.general.open_sec)
    close_sec = float(base.general.close_sec)

    def _make_cfg(name: str, employees: list[EmployeeConfig]) -> ScenarioConfig:
        cfg = copy.deepcopy(base)
        cfg.name = name
        cfg.staff.employees = employees
        return cfg

    def _full_day_emp(emp_id: str, label: str) -> EmployeeConfig:
        return EmployeeConfig(
            emp_id=emp_id,
            name=label,
            shifts=[ShiftInterval(start_sec=open_sec, end_sec=close_sec)],
        )

    def _evening_interval(hours: float) -> ShiftInterval:
        dur = hours * SECONDS_PER_HOUR
        start = max(open_sec, close_sec - dur)
        return ShiftInterval(start_sec=start, end_sec=close_sec)

    candidates: list[ScenarioConfig] = [
        _make_cfg("shift_c1_full_day", [_full_day_emp("E1", "Оператор 1")]),
        _make_cfg(
            "shift_1_plus_evening_4h",
            [
                _full_day_emp("E1", "Оператор 1"),
                EmployeeConfig(emp_id="E2", name="Оператор 2", shifts=[_evening_interval(4.0)]),
            ],
        ),
        _make_cfg(
            "shift_1_plus_evening_5h",
            [
                _full_day_emp("E1", "Оператор 1"),
                EmployeeConfig(emp_id="E2", name="Оператор 2", shifts=[_evening_interval(5.0)]),
            ],
        ),
        _make_cfg(
            "shift_1_plus_evening_6h",
            [
                _full_day_emp("E1", "Оператор 1"),
                EmployeeConfig(emp_id="E2", name="Оператор 2", shifts=[_evening_interval(6.0)]),
            ],
        ),
    ]

    # Split reinforcement: morning/day flight + evening peak (e.g. 10:00-13:00 and 16:00-21:00)
    morning_start = min(close_sec, max(open_sec, 10.0 * SECONDS_PER_HOUR))
    morning_end = min(close_sec, max(morning_start, 13.0 * SECONDS_PER_HOUR))
    eve_start = max(open_sec, close_sec - 5.0 * SECONDS_PER_HOUR)
    split_shifts: list[ShiftInterval] = []
    if morning_end > morning_start and morning_end <= eve_start:
        split_shifts.append(ShiftInterval(start_sec=morning_start, end_sec=morning_end))
    if close_sec > eve_start:
        split_shifts.append(ShiftInterval(start_sec=eve_start, end_sec=close_sec))
    if split_shifts:
        candidates.append(
            _make_cfg(
                "shift_1_plus_day_and_evening",
                [
                    _full_day_emp("E1", "Оператор 1"),
                    EmployeeConfig(emp_id="E2", name="Оператор 2", shifts=split_shifts),
                ],
            )
        )

    candidates.append(
        _make_cfg(
            "shift_c2_full_day",
            [
                _full_day_emp("E1", "Оператор 1"),
                _full_day_emp("E2", "Оператор 2"),
            ],
        )
    )
    return candidates


@dataclass(frozen=True)
class StaffingCandidateEvaluation:
    """Simulation evaluation of one candidate staffing schedule."""

    name: str
    config: ScenarioConfig
    staff_hours_per_day: float
    feasible: bool
    sl_mean: float
    sl_ci_low: float
    sl_ci_high: float
    p_lost_mean: float
    p_lost_ci_low: float
    p_lost_ci_high: float
    wq1_mean: float
    lq_mean: float
    staff_utilization: float
    economic_cost_c: float
    scenario_result: ScenarioResult

    def to_dict(self) -> dict[str, Any]:
        """Serialize candidate evaluation metrics to a flat dictionary."""
        return {
            "name": self.name,
            "staff_hours_per_day": self.staff_hours_per_day,
            "feasible": self.feasible,
            "sl_mean": self.sl_mean,
            "sl_ci_low": self.sl_ci_low,
            "sl_ci_high": self.sl_ci_high,
            "p_lost_mean": self.p_lost_mean,
            "p_lost_ci_low": self.p_lost_ci_low,
            "p_lost_ci_high": self.p_lost_ci_high,
            "wq1_mean": self.wq1_mean,
            "lq_mean": self.lq_mean,
            "staff_utilization": self.staff_utilization,
            "economic_cost_c": self.economic_cost_c,
        }


@dataclass(frozen=True)
class StaffingOptimizationResult:
    """Result of constrained staff-hours minimization over candidate shift schedules."""

    sl_min: float
    sl_tau: float
    p_lost_max: float
    n_reps: int
    seed: int
    evaluations: list[StaffingCandidateEvaluation]
    best_evaluation: StaffingCandidateEvaluation | None
    best_config: ScenarioConfig | None
    elapsed_sec: float = 0.0

    @property
    def feasible_found(self) -> bool:
        """Return True iff at least one candidate satisfied all SL and P_lost constraints."""
        return self.best_evaluation is not None

    @property
    def feasible_evaluations(self) -> list[StaffingCandidateEvaluation]:
        """Return all feasible candidate evaluations."""
        return [ev for ev in self.evaluations if ev.feasible]

    def summary_table(self) -> list[dict[str, Any]]:
        """Return flat summary rows for all evaluated candidates."""
        return [ev.to_dict() for ev in self.evaluations]


def optimize_staffing_schedule(
    candidates: Sequence[ScenarioConfig] | None = None,
    *,
    sl_min: float = 0.80,
    sl_tau: float = 300.0,
    p_lost_max: float = 0.10,
    n_reps: int = 10,
    seed: int = 42,
    n_workers: int | None = None,
) -> StaffingOptimizationResult:
    """Minimize ``staff_hours_per_day`` subject to ``SL(sl_tau) >= sl_min`` and ``p_lost <= p_lost_max``."""
    t0 = time.perf_counter()
    sl_min_val = float(sl_min)
    sl_tau_val = float(sl_tau)
    p_lost_max_val = float(p_lost_max)
    if not (0.0 <= sl_min_val <= 1.0):
        raise ValueError(f"sl_min must be in [0, 1], got {sl_min!r}")
    if sl_tau_val < 0.0 or not math.isfinite(sl_tau_val):
        raise ValueError(f"sl_tau must be finite and >= 0, got {sl_tau!r}")
    if not (0.0 <= p_lost_max_val <= 1.0):
        raise ValueError(f"p_lost_max must be in [0, 1], got {p_lost_max!r}")

    cand_list = (
        generate_candidate_shift_configs() if candidates is None else list(candidates)
    )
    if not cand_list:
        raise ValueError("candidates must not be empty")

    evaluations: list[StaffingCandidateEvaluation] = []
    for cfg in cand_list:
        staff_hours = compute_daily_staff_hours(cfg)
        sim_res = run_replications(
            cfg,
            seed=seed,
            n_reps=n_reps,
            n_workers=n_workers,
            trace_level="off",
            sl_threshold_sec=sl_tau_val,
        )
        metrics = sim_res.summary.metrics
        sl_ci = metrics["sl"]
        p_lost_ci = metrics["p_lost"]
        feasible = (
            sl_ci.mean >= sl_min_val - 1e-12
            and p_lost_ci.mean <= p_lost_max_val + 1e-12
        )
        evaluations.append(
            StaffingCandidateEvaluation(
                name=cfg.name,
                config=cfg,
                staff_hours_per_day=staff_hours,
                feasible=feasible,
                sl_mean=sl_ci.mean,
                sl_ci_low=sl_ci.ci_low,
                sl_ci_high=sl_ci.ci_high,
                p_lost_mean=p_lost_ci.mean,
                p_lost_ci_low=p_lost_ci.ci_low,
                p_lost_ci_high=p_lost_ci.ci_high,
                wq1_mean=metrics["wq1_mean"].mean,
                lq_mean=metrics["lq_mean"].mean,
                staff_utilization=metrics["staff_utilization"].mean,
                economic_cost_c=metrics["economic_cost_C"].mean,
                scenario_result=sim_res,
            )
        )

    feasible_list = [ev for ev in evaluations if ev.feasible]
    if feasible_list:
        best_ev = min(
            feasible_list,
            key=lambda ev: (
                round(ev.staff_hours_per_day, 9),
                -ev.sl_mean,
                ev.p_lost_mean,
                ev.economic_cost_c,
            ),
        )
        best_cfg: ScenarioConfig | None = best_ev.config
    else:
        best_ev = None
        best_cfg = None

    return StaffingOptimizationResult(
        sl_min=sl_min_val,
        sl_tau=sl_tau_val,
        p_lost_max=p_lost_max_val,
        n_reps=n_reps,
        seed=seed,
        evaluations=evaluations,
        best_evaluation=best_ev,
        best_config=best_cfg,
        elapsed_sec=time.perf_counter() - t0,
    )


__all__ = [
    "SCENARIO_BUILDERS",
    "StaffingCandidateEvaluation",
    "StaffingOptimizationResult",
    "VALID_DISPATCH_POLICIES",
    "VALID_NOTIFY_AT",
    "VALID_OVERFLOW_POLICIES",
    "build_scenario",
    "compute_daily_staff_hours",
    "generate_candidate_shift_configs",
    "list_scenarios",
    "optimize_staffing_schedule",
    "scenario_baseline",
    "scenario_black_friday",
    "scenario_dispatch_policy",
    "scenario_evening_flight_18",
    "scenario_flight_delay_3h",
    "scenario_morning_flight",
    "scenario_notify_at",
    "scenario_single_staff",
    "scenario_staff_absence",
    "scenario_two_staff_full_day",
    "scenario_warehouse_overflow",
]
