"""Simulation execution runtime entrypoint (`engine.run`)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import simpy

from pvzsim.core.stats import RunResult
from pvzsim.model.config import SECONDS_PER_DAY, DistConfig, ScenarioConfig
from pvzsim.model.simulation import ModeASimulation, ModeBSimulation
from pvzsim.model.validator import validate_config
from pvzsim.runtime.trace import VALID_LEVELS, TraceLogger

VALID_MODES: frozenset[str] = frozenset({"exogenous_A", "endogenous_B"})
VALID_CLOSE_POLICIES: frozenset[str] = frozenset({"serve_queued", "hard_close"})


def _validate_dist_basic(name: str, dist: DistConfig) -> None:
    if not math.isfinite(dist.mean) or dist.mean < 0.0:
        raise ValueError(f"Operation {name!r} mean must be finite and >= 0, got {dist.mean!r}")
    if not math.isfinite(dist.scv) or dist.scv < 0.0:
        raise ValueError(f"Operation {name!r} scv must be finite and >= 0, got {dist.scv!r}")
    if not math.isfinite(dist.shift) or dist.shift < 0.0:
        raise ValueError(f"Operation {name!r} shift must be finite and >= 0, got {dist.shift!r}")
    if (
        dist.trunc_min is not None
        and dist.trunc_max is not None
        and dist.trunc_min > dist.trunc_max
    ):
        raise ValueError(
            f"Operation {name!r} has trunc_min ({dist.trunc_min}) > trunc_max ({dist.trunc_max})"
        )


def validate_config_basic(config: ScenarioConfig) -> None:
    """Perform baseline structural and range validation on `ScenarioConfig`."""
    if not isinstance(config, ScenarioConfig):
        raise TypeError(f"config must be ScenarioConfig, got {type(config).__name__}")

    gen = config.general
    if gen.mode not in VALID_MODES:
        raise ValueError(f"Invalid general.mode {gen.mode!r}; expected one of {sorted(VALID_MODES)}")
    if gen.close_policy not in VALID_CLOSE_POLICIES:
        raise ValueError(
            f"Invalid general.close_policy {gen.close_policy!r}; "
            f"expected one of {sorted(VALID_CLOSE_POLICIES)}"
        )
    if not math.isfinite(gen.horizon_days) or gen.horizon_days <= 0.0:
        raise ValueError(f"general.horizon_days must be > 0, got {gen.horizon_days!r}")
    if not math.isfinite(gen.warmup_days) or gen.warmup_days < 0.0:
        raise ValueError(f"general.warmup_days must be >= 0, got {gen.warmup_days!r}")
    if gen.warmup_days > gen.horizon_days:
        raise ValueError(
            f"general.warmup_days ({gen.warmup_days}) cannot exceed horizon_days ({gen.horizon_days})"
        )
    if not gen.round_the_clock and gen.open_sec >= gen.close_sec:
        raise ValueError(
            f"general.open_sec ({gen.open_sec}) must be < close_sec ({gen.close_sec}) "
            "when round_the_clock is False"
        )

    arr = config.arrivals
    if len(arr.breaks_sec) != len(arr.rates_visit_per_sec) + 1:
        raise ValueError(
            f"arrivals.breaks_sec length ({len(arr.breaks_sec)}) must equal "
            f"len(rates_visit_per_sec) + 1 ({len(arr.rates_visit_per_sec) + 1})"
        )
    if any(r < 0.0 or not math.isfinite(r) for r in arr.rates_visit_per_sec):
        raise ValueError("arrivals.rates_visit_per_sec must contain finite non-negative rates")
    if arr.cox_cv < 0.0 or not math.isfinite(arr.cox_cv):
        raise ValueError(f"arrivals.cox_cv must be >= 0, got {arr.cox_cv!r}")

    cust = config.customer
    if cust.K_q < 0:
        raise ValueError(f"customer.K_q must be >= 0, got {cust.K_q!r}")
    if cust.balk_gamma < 0.0 or math.isnan(cust.balk_gamma):
        raise ValueError(f"customer.balk_gamma must be >= 0, got {cust.balk_gamma!r}")
    if not 0.0 <= float(cust.p_fitting) <= 1.0:
        raise ValueError(f"customer.p_fitting must be in [0, 1], got {cust.p_fitting!r}")
    staff = config.staff
    if staff.dispatch_policy not in {"non_preemptive_steps", "aging", "preemptive_resume"}:
        raise ValueError(f"Invalid staff.dispatch_policy {staff.dispatch_policy!r}")
    if staff.c_fitting < 0:
        raise ValueError(f"staff.c_fitting must be >= 0, got {staff.c_fitting!r}")
    if cust.p_fitting > 0.0 and staff.c_fitting == 0:
        raise ValueError("staff.c_fitting must be positive when customer.p_fitting > 0")
    if not math.isfinite(float(staff.aging_alpha)) or staff.aging_alpha < 0.0:
        raise ValueError(f"staff.aging_alpha must be finite and >= 0, got {staff.aging_alpha!r}")
    if set(staff.class_priorities) - set(range(6)):
        raise ValueError("staff.class_priorities keys must be task classes 0..5")
    if any(isinstance(v, bool) or not math.isfinite(float(v)) for v in staff.class_priorities.values()):
        raise ValueError("staff.class_priorities values must be finite integers")

    ops = config.operations
    for field_name in ops._FIELD_NAMES:
        _validate_dist_basic(field_name, getattr(ops, field_name))
    _validate_dist_basic("queue_patience", cust.queue_patience)
    _validate_dist_basic("delivery_patience", cust.delivery_patience)


def run(
    config: ScenarioConfig,
    seed: int = 42,
    rep: int = 0,
    trace_level: str = "off",
    *,
    sl_threshold_sec: float = 300.0,
    arrival_times: Sequence[float] | None = None,
    deterministic_rate_per_sec: float | None = None,
    order_times: Sequence[float] | None = None,
    return_visit_times: Sequence[float] | None = None,
    seed_initial_stock: bool = True,
    little_law_tol: float = 1e-6,
) -> RunResult:
    """Execute a single deterministic replication of `config` in SimPy.

    Supports both `general.mode == "exogenous_A"` (`ModeASimulation`) and
    `general.mode == "endogenous_B"` (`ModeBSimulation`), checking config
    validity, order conservation, and finite-horizon Little's Law invariants.
    """
    if trace_level not in VALID_LEVELS:
        raise ValueError(
            f"Invalid trace_level {trace_level!r}; expected one of {sorted(VALID_LEVELS)}"
        )
    if sl_threshold_sec < 0.0 or not math.isfinite(sl_threshold_sec):
        raise ValueError(f"sl_threshold_sec must be finite and >= 0, got {sl_threshold_sec!r}")

    val_res = validate_config(config)
    raw_gamma = config.customer.balk_gamma
    allow_inf_gamma = (
        not isinstance(raw_gamma, bool)
        and isinstance(raw_gamma, (int, float))
        and math.isinf(float(raw_gamma))
        and float(raw_gamma) > 0.0
    )
    blocking_errors = [
        err
        for err in val_res.errors
        if not (allow_inf_gamma and err.code == "CUSTOMER_INVALID_BALK_GAMMA")
    ]
    if blocking_errors:
        raise ValueError("; ".join(err.message for err in blocking_errors))

    validate_config_basic(config)

    env = simpy.Environment()
    trace_logger = TraceLogger(level=trace_level)
    if config.general.mode == "exogenous_A":
        sim: ModeASimulation | ModeBSimulation = ModeASimulation(
            env=env,
            config=config,
            seed=seed,
            rep=rep,
            trace_logger=trace_logger,
            sl_threshold_sec=sl_threshold_sec,
            arrival_times=arrival_times,
            deterministic_rate_per_sec=deterministic_rate_per_sec,
        )
    elif config.general.mode == "endogenous_B":
        sim = ModeBSimulation(
            env=env,
            config=config,
            seed=seed,
            rep=rep,
            trace_logger=trace_logger,
            sl_threshold_sec=sl_threshold_sec,
            order_times=order_times,
            return_visit_times=return_visit_times,
            seed_initial_stock=seed_initial_stock,
        )
    else:
        raise ValueError(
            f"Invalid simulation mode {config.general.mode!r}; expected one of {sorted(VALID_MODES)}"
        )

    horizon_sec = float(config.general.horizon_days) * SECONDS_PER_DAY
    env.run(until=horizon_sec)
    result = sim.finalize()

    if not result.order_conservation_ok:
        raise RuntimeError(
            "Order conservation invariant violated: "
            f"expected={result.order_conservation_expected}, "
            f"observed={result.order_conservation_observed}"
        )

    little_checks = (
        ("queue_window", result.little_queue_diff),
        ("queue_full", result.little_queue_diff_full),
        ("dock_window", result.little_dock_diff),
        ("dock_full", result.little_dock_diff_full),
        ("shelf_window", result.little_shelf_diff),
        ("shelf_full", result.little_shelf_diff_full),
    )
    violated = [(name, diff) for name, diff in little_checks if diff > little_law_tol]
    if violated:
        detail = ", ".join(f"{name}={diff:.3e}" for name, diff in violated)
        raise RuntimeError(
            f"Finite-horizon Little's Law invariant violated ({detail} > tol={little_law_tol:.3e})"
        )

    return result


__all__ = ["run", "validate_config_basic"]
