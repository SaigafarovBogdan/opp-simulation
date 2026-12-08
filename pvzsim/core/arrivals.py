"""Nonhomogeneous Poisson Process (NHPP) and Cox arrival stream generators.

Provides piecewise-constant NHPP generation by cumulative-intensity inversion
(primary algorithm preserving CRN monotonicity) and Lewis-Shedler thinning
(for cross-validation and arbitrary rate functions), plus daily modifiers
(weekday, promo, and Gamma Cox multiplier) bound to deterministic ``make_rng``
streams. All time values are in seconds and rates are in ``1/sec``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from pvzsim.core.rng import make_rng
from pvzsim.model.config import SECONDS_PER_DAY, ArrivalsConfig

ArrivalKind = Literal["visit", "order"]
NHPPMethod = Literal["inversion", "thinning"]

_VALID_KINDS = frozenset({"visit", "order"})
_VALID_METHODS = frozenset({"inversion", "thinning"})


def _validate_profile(
    breaks_sec: ArrayLike,
    rates_per_sec: ArrayLike,
) -> tuple[np.ndarray, np.ndarray]:
    """Validate and convert piecewise-constant intensity profile arrays."""
    breaks = np.asarray(breaks_sec, dtype=float)
    rates = np.asarray(rates_per_sec, dtype=float)

    if breaks.ndim != 1 or rates.ndim != 1:
        raise ValueError(
            f"breaks_sec and rates_per_sec must be 1D, got shapes {breaks.shape} and {rates.shape}"
        )

    if breaks.size == 0 and rates.size == 0:
        return breaks, rates
    if breaks.size == 1 and rates.size == 0:
        if not np.isfinite(breaks[0]):
            raise ValueError("breaks_sec must contain only finite values")
        return breaks, rates
    if breaks.size != rates.size + 1:
        raise ValueError(
            f"len(breaks_sec) must equal len(rates_per_sec) + 1, got {breaks.size} and {rates.size}"
        )

    if not np.all(np.isfinite(breaks)):
        raise ValueError("breaks_sec must contain only finite values")
    if not np.all(np.isfinite(rates)):
        raise ValueError("rates_per_sec must contain only finite values")
    if np.any(np.diff(breaks) < 0.0):
        raise ValueError("breaks_sec must be monotonically non-decreasing")
    if np.any(rates < 0.0):
        raise ValueError("rates_per_sec must be non-negative")

    return breaks, rates


def cumulative_intensity(
    breaks_sec: ArrayLike,
    rates_per_sec: ArrayLike,
    times: ArrayLike,
) -> np.ndarray:
    """Evaluate cumulative intensity Lambda(t) = integral_{t0}^{t} lambda(u) du.

    Points ``t <= breaks_sec[0]`` evaluate to ``0.0`` and points
    ``t >= breaks_sec[-1]`` evaluate to ``Lambda(breaks_sec[-1])``.
    """
    breaks, rates = _validate_profile(breaks_sec, rates_per_sec)
    t_arr = np.asarray(times, dtype=float)
    if rates.size == 0:
        return np.zeros_like(t_arr, dtype=float)

    dt = np.diff(breaks)
    cum = np.concatenate(([0.0], np.cumsum(rates * dt)))

    scalar_input = t_arr.ndim == 0
    t_1d = np.atleast_1d(t_arr)
    out = np.empty_like(t_1d, dtype=float)

    t0 = breaks[0]
    t_end = breaks[-1]
    left_mask = t_1d <= t0
    right_mask = t_1d >= t_end
    mid_mask = ~(left_mask | right_mask)

    out[left_mask] = 0.0
    out[right_mask] = cum[-1]

    if np.any(mid_mask):
        t_mid = t_1d[mid_mask]
        idx = np.searchsorted(breaks, t_mid, side="right") - 1
        idx = np.clip(idx, 0, rates.size - 1)
        out[mid_mask] = cum[idx] + rates[idx] * (t_mid - breaks[idx])

    return out[0] if scalar_input else out


def nhpp_by_inversion(
    breaks_sec: ArrayLike,
    rates_per_sec: ArrayLike,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate NHPP event times by inverting piecewise-linear Lambda(t).

    Implements the ``np.searchsorted`` inversion algorithm from SMO.md section 1.3.
    Zero-intensity intervals and empty/zero profiles are handled safely without
    division by zero. Scalar ``rng.exponential(1.0)`` draws are consumed in
    strict order so scaling ``rates_per_sec`` up with the same ``rng`` preserves
    CRN monotonicity of event counts and arrival times.
    """
    breaks, rates = _validate_profile(breaks_sec, rates_per_sec)
    if rates.size == 0:
        return np.empty(0, dtype=float)

    dt = np.diff(breaks)
    cum = np.concatenate(([0.0], np.cumsum(rates * dt)))
    total_lambda = float(cum[-1])
    if total_lambda <= 0.0:
        return np.empty(0, dtype=float)

    s_vals: list[float] = []
    s = 0.0
    while True:
        s += float(rng.exponential(1.0))
        if s >= total_lambda:
            break
        s_vals.append(s)

    if not s_vals:
        return np.empty(0, dtype=float)

    s_arr = np.asarray(s_vals, dtype=float)
    # side="right" skips flat segments (zero-rate or zero-width intervals):
    # cum[idx] <= s < cum[idx + 1] guarantees rates[idx] > 0 and dt[idx] > 0.
    idx = np.searchsorted(cum, s_arr, side="right") - 1
    idx = np.clip(idx, 0, rates.size - 1)

    positive = rates[idx] > 0.0
    if not np.all(positive):
        # Defensive guard against extreme floating-point underflow.
        idx = idx[positive]
        s_arr = s_arr[positive]
        if idx.size == 0:
            return np.empty(0, dtype=float)

    times = breaks[idx] + (s_arr - cum[idx]) / rates[idx]
    # Clamp within each interval to guard against 1-ULP cumsum rounding overflow.
    times = np.clip(times, breaks[idx], breaks[idx + 1])
    return np.asarray(times, dtype=float)


def nhpp_by_thinning(
    breaks_sec: ArrayLike,
    rates_per_sec: ArrayLike,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate NHPP event times using Lewis-Shedler piecewise thinning."""
    breaks, rates = _validate_profile(breaks_sec, rates_per_sec)
    if rates.size == 0:
        return np.empty(0, dtype=float)

    active_mask = np.diff(breaks) > 0.0
    if not np.any(active_mask):
        return np.empty(0, dtype=float)

    max_rate = float(np.max(rates[active_mask]))
    if max_rate <= 0.0:
        return np.empty(0, dtype=float)

    t = float(breaks[0])
    t_end = float(breaks[-1])
    inv_max = 1.0 / max_rate
    out: list[float] = []

    while True:
        t += float(rng.exponential(inv_max))
        if t >= t_end:
            break
        j = int(np.searchsorted(breaks, t, side="right")) - 1
        if j < 0:
            j = 0
        elif j >= rates.size:
            j = rates.size - 1
        r = float(rates[j])
        if r > 0.0 and (r >= max_rate or float(rng.random()) < r * inv_max):
            out.append(t)

    return np.asarray(out, dtype=float)


def nhpp_by_thinning_fn(
    t_start: float,
    t_end: float,
    max_rate: float,
    rate_fn: Callable[[float], float],
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate NHPP event times on [t_start, t_end) via Lewis-Shedler thinning.

    Args:
        t_start: Start of horizon in seconds.
        t_end: End of horizon in seconds (``t_end >= t_start``).
        max_rate: Upper bound on ``rate_fn(t)`` over ``[t_start, t_end)`` (in ``1/sec``).
        rate_fn: Non-negative intensity function ``rate_fn(t) -> float``.
        rng: NumPy random generator.
    """
    start = float(t_start)
    end = float(t_end)
    bound = float(max_rate)

    if not (math.isfinite(start) and math.isfinite(end)):
        raise ValueError(f"t_start and t_end must be finite, got {t_start!r}, {t_end!r}")
    if end < start:
        raise ValueError(f"t_end ({end}) must be >= t_start ({start})")
    if not math.isfinite(bound) or bound < 0.0:
        raise ValueError(f"max_rate must be finite and >= 0, got {max_rate!r}")
    if end == start or bound == 0.0:
        return np.empty(0, dtype=float)

    inv_max = 1.0 / bound
    tol = bound * 1e-12 + 1e-15
    t = start
    out: list[float] = []

    while True:
        t += float(rng.exponential(inv_max))
        if t >= end:
            break
        r = float(rate_fn(t))
        if not math.isfinite(r) or r < 0.0:
            raise ValueError(f"rate_fn({t}) returned invalid rate {r!r}")
        if r > bound + tol:
            raise ValueError(f"rate_fn({t})={r} exceeds max_rate={bound}")
        if r > 0.0 and (r >= bound or float(rng.random()) < r * inv_max):
            out.append(t)

    return np.asarray(out, dtype=float)


def sample_cox_multiplier(cox_cv: float, rng: np.random.Generator) -> float:
    """Sample daily Cox multiplier Z_d with E[Z_d] = 1 and CV(Z_d) = cox_cv.

    Returns ``1.0`` when ``cox_cv == 0``; otherwise samples
    ``Gamma(shape=1/cox_cv**2, scale=cox_cv**2)``.
    """
    cv = float(cox_cv)
    if not math.isfinite(cv) or cv < 0.0:
        raise ValueError(f"cox_cv must be finite and >= 0, got {cox_cv!r}")
    if cv == 0.0:
        return 1.0
    shape = 1.0 / (cv * cv)
    scale = cv * cv
    return float(rng.gamma(shape=shape, scale=scale))


def daily_rates(
    arrivals_cfg: ArrivalsConfig,
    day_index: int,
    *,
    kind: ArrivalKind = "visit",
    rng_cox: np.random.Generator | None = None,
    weekday_index: int | None = None,
) -> tuple[np.ndarray, float]:
    """Compute effective piecewise-constant rates lambda(t, d) and Z_d for a day.

    Computes ``lambda(t, d) = lambda_base(t) * m_weekday(d) * m_promo(d) * Z_d``
    for ``kind in {"visit", "order"}``.
    """
    if isinstance(day_index, bool) or not isinstance(day_index, (int, np.integer)) or day_index < 0:
        raise ValueError(f"day_index must be a non-negative integer, got {day_index!r}")
    if kind not in _VALID_KINDS:
        raise ValueError(f"kind must be one of {sorted(_VALID_KINDS)}, got {kind!r}")

    if not arrivals_cfg.weekday_mults:
        raise ValueError("arrivals_cfg.weekday_mults must not be empty")
    if not arrivals_cfg.promo_mults:
        raise ValueError("arrivals_cfg.promo_mults must not be empty")

    if weekday_index is None:
        wd_idx = int(day_index) % len(arrivals_cfg.weekday_mults)
    else:
        if (
            isinstance(weekday_index, bool)
            or not isinstance(weekday_index, (int, np.integer))
            or weekday_index < 0
        ):
            raise ValueError(
                f"weekday_index must be a non-negative integer, got {weekday_index!r}"
            )
        wd_idx = int(weekday_index) % len(arrivals_cfg.weekday_mults)

    m_weekday = float(arrivals_cfg.weekday_mults[wd_idx])
    m_promo = float(arrivals_cfg.promo_mults[int(day_index) % len(arrivals_cfg.promo_mults)])
    if not math.isfinite(m_weekday) or m_weekday < 0.0:
        raise ValueError(f"weekday multiplier must be finite and >= 0, got {m_weekday!r}")
    if not math.isfinite(m_promo) or m_promo < 0.0:
        raise ValueError(f"promo multiplier must be finite and >= 0, got {m_promo!r}")

    raw_rates = (
        arrivals_cfg.rates_visit_per_sec
        if kind == "visit"
        else arrivals_cfg.rates_order_per_sec
    )
    base_rates = np.asarray(raw_rates, dtype=float)
    if base_rates.ndim != 1 or not np.all(np.isfinite(base_rates)) or np.any(base_rates < 0.0):
        raise ValueError("base arrival rates must be a finite 1D non-negative sequence")

    if arrivals_cfg.cox_cv == 0.0:
        z_d = 1.0
    else:
        if rng_cox is None:
            raise ValueError("rng_cox is required when arrivals_cfg.cox_cv > 0")
        z_d = sample_cox_multiplier(arrivals_cfg.cox_cv, rng_cox)

    effective_rates = base_rates * (m_weekday * m_promo * z_d)
    return effective_rates, float(z_d)


def generate_day_arrivals(
    arrivals_cfg: ArrivalsConfig,
    day_index: int,
    *,
    seed: int = 0,
    rep: int = 0,
    kind: ArrivalKind = "visit",
    method: NHPPMethod = "inversion",
    weekday_index: int | None = None,
    day_offset_sec: float | None = None,
    rng_arrivals: np.random.Generator | None = None,
    rng_cox: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate arrival timestamps (in simulation seconds) for a single day.

    Uses deterministic ``make_rng(seed, rep, f"arrivals_{kind}", day_index)``
    and ``make_rng(seed, rep, f"cox_{kind}", day_index)`` unless custom RNGs
    are explicitly supplied.
    """
    if method not in _VALID_METHODS:
        raise ValueError(f"method must be one of {sorted(_VALID_METHODS)}, got {method!r}")

    if rng_arrivals is None:
        rng_arrivals = make_rng(seed, rep, f"arrivals_{kind}", int(day_index))
    if rng_cox is None and arrivals_cfg.cox_cv > 0.0:
        rng_cox = make_rng(seed, rep, f"cox_{kind}", int(day_index))

    rates, _ = daily_rates(
        arrivals_cfg,
        day_index,
        kind=kind,
        rng_cox=rng_cox,
        weekday_index=weekday_index,
    )

    if method == "inversion":
        local_times = nhpp_by_inversion(arrivals_cfg.breaks_sec, rates, rng_arrivals)
    else:
        local_times = nhpp_by_thinning(arrivals_cfg.breaks_sec, rates, rng_arrivals)

    offset = float(day_index) * SECONDS_PER_DAY if day_offset_sec is None else float(day_offset_sec)
    if not math.isfinite(offset):
        raise ValueError(f"day_offset_sec must be finite, got {day_offset_sec!r}")
    return local_times + offset


def generate_horizon_arrivals(
    arrivals_cfg: ArrivalsConfig,
    horizon_days: int | float,
    *,
    seed: int = 0,
    rep: int = 0,
    kind: ArrivalKind = "visit",
    method: NHPPMethod = "inversion",
    start_weekday: int = 0,
) -> np.ndarray:
    """Generate sorted arrival timestamps across ``horizon_days`` using ``make_rng``."""
    horizon = float(horizon_days)
    if not math.isfinite(horizon) or horizon < 0.0:
        raise ValueError(f"horizon_days must be finite and >= 0, got {horizon_days!r}")
    if isinstance(start_weekday, bool) or not isinstance(start_weekday, (int, np.integer)) or start_weekday < 0:
        raise ValueError(f"start_weekday must be a non-negative integer, got {start_weekday!r}")
    if horizon == 0.0:
        return np.empty(0, dtype=float)

    n_days = int(math.ceil(horizon))
    n_weekdays = len(arrivals_cfg.weekday_mults)
    if n_weekdays == 0:
        raise ValueError("arrivals_cfg.weekday_mults must not be empty")

    chunks: list[np.ndarray] = []
    for day_idx in range(n_days):
        wd = (int(start_weekday) + day_idx) % n_weekdays
        day_times = generate_day_arrivals(
            arrivals_cfg,
            day_idx,
            seed=seed,
            rep=rep,
            kind=kind,
            method=method,
            weekday_index=wd,
        )
        if day_times.size > 0:
            chunks.append(day_times)

    if not chunks:
        return np.empty(0, dtype=float)

    all_times = np.concatenate(chunks)
    horizon_end_sec = horizon * SECONDS_PER_DAY
    if horizon < float(n_days):
        all_times = all_times[all_times < horizon_end_sec]
    return np.asarray(all_times, dtype=float)


__all__ = [
    "cumulative_intensity",
    "daily_rates",
    "generate_day_arrivals",
    "generate_horizon_arrivals",
    "nhpp_by_inversion",
    "nhpp_by_thinning",
    "nhpp_by_thinning_fn",
    "sample_cox_multiplier",
]
