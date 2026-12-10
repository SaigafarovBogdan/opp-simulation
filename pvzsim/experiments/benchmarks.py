"""Analytical queueing benchmarks, Kolmogorov ODE solver, and SimPy Resource cross-check.

All time quantities are strictly in **seconds** and all arrival/service/abandonment
rates are in **1/sec**, matching the core conventions of ``pvzsim``.

Provides:
- Analytical steady-state formulas:
  - :func:`solve_mm1` ($M/M/1$)
  - :func:`solve_mmc` ($M/M/c$, Erlang C)
  - :func:`solve_mmck` ($M/M/c/K$, finite system capacity $K_{\\text{sys}} = K_q + c$)
  - :func:`solve_mg1` ($M/G/1$ Pollaczek-Khinchine via :func:`effective_moments`)
  - :func:`solve_erlang_a` ($M/M/c + \\mathrm{Exp}(\\theta)$ Erlang-A / Palm)
- Non-stationary numerical Kolmogorov forward ODE solver:
  - :func:`solve_kolmogorov_ode` for $M_t/M/c(t)/K$ with piecewise integration
    across discontinuities of $\\lambda(t)$ and $c(t)$, supporting both
    fixed-$K_q$ (matching ``ModeASimulation``) and fixed-$K_{\\text{sys}}$ modes
    with optional state-dependent balking $\\gamma$.
- Independent reference simulator on plain ``simpy.Resource`` (without ``StaffPool``):
  - :func:`run_simple_simpy_resource` for CRN cross-checking against ``StaffPool``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import simpy
from scipy import integrate, stats

from pvzsim.core.arrivals import daily_rates, nhpp_by_inversion
from pvzsim.core.distributions import (
    DistributionSampler,
    effective_moments,
    make_sampler,
)
from pvzsim.core.rng import make_rng
from pvzsim.core.stats import RunResult, StatsCollector, TimeWeightedAccumulator
from pvzsim.model.config import (
    SECONDS_PER_DAY,
    ArrivalsConfig,
    DistConfig,
    ScenarioConfig,
    StaffConfig,
)

if TYPE_CHECKING:
    from pvzsim.runtime.trace import TraceEvent


# ---------------------------------------------------------------------------
# Helpers and statistical summary
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConfidenceInterval:
    """Two-sided Student-t confidence interval over independent replications."""

    mean: float
    std: float
    n: int
    half_width: float
    low: float
    high: float
    confidence: float = 0.95

    def contains(self, target: float, *, tol: float = 0.0) -> bool:
        """Return True iff ``target`` lies within ``[low - tol, high + tol]``."""
        return (self.low - tol) <= float(target) <= (self.high + tol)


def student_t_ci(
    values: Sequence[float],
    confidence: float = 0.95,
) -> ConfidenceInterval:
    """Compute a two-sided Student-t confidence interval (SMO.md section 6.3)."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1 or arr.size < 2:
        raise ValueError(f"student_t_ci requires at least 2 scalar observations, got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("All observations in student_t_ci must be finite")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")

    n = int(arr.size)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1))
    alpha = 1.0 - float(confidence)
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=n - 1))
    half_width = t_crit * std / math.sqrt(n)
    return ConfidenceInterval(
        mean=mean,
        std=std,
        n=n,
        half_width=half_width,
        low=mean - half_width,
        high=mean + half_width,
        confidence=float(confidence),
    )


def _validate_positive(name: str, val: float) -> float:
    x = float(val)
    if not math.isfinite(x) or x <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {val!r}")
    return x


def _validate_non_negative(name: str, val: float) -> float:
    x = float(val)
    if not math.isfinite(x) or x < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
    return x


def _validate_int_min(name: str, val: int, min_val: int) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(val).__name__}")
    iv = int(val)
    if iv < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {iv}")
    return iv


def _balk_probability(queue_len: int, k_q: int, balk_gamma: float) -> float:
    """Entry balking probability matching ``ModeASimulation._compute_balk_prob``."""
    if k_q <= 0 or queue_len >= k_q:
        return 1.0
    if queue_len <= 0:
        return 0.0
    if math.isinf(balk_gamma):
        return 0.0
    if balk_gamma == 0.0:
        return 1.0
    ratio = float(queue_len) / float(k_q)
    try:
        val = ratio ** float(balk_gamma)
    except OverflowError:
        return 0.0
    return float(min(1.0, max(0.0, val)))


# ---------------------------------------------------------------------------
# Analytical steady-state benchmarks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QueueBenchmarkMetrics:
    """Steady-state analytical metrics for classical queueing models (seconds)."""

    model: str
    lam: float
    mu: float
    c: int
    rho: float
    lam_eff: float
    p_wait: float
    lq: float
    ls: float
    wq: float
    ws: float
    utilization: float
    p_balk: float = 0.0
    p_renege: float = 0.0
    wq_served: float | None = None
    scv: float = 1.0
    second_moment: float | None = None
    k_sys: int | None = None
    theta: float | None = None
    state_probs: tuple[float, ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert metrics dataclass into a plain dictionary."""
        return asdict(self)


def solve_mm1(lam: float, mu: float) -> QueueBenchmarkMetrics:
    """Exact steady-state solution for the $M/M/1$ queue.

    Parameters
    ----------
    lam:
        Poisson arrival rate $\\lambda \\ge 0$ (1/sec).
    mu:
        Exponential service rate $\\mu > 0$ (1/sec).
    """
    lam_f = _validate_non_negative("lam", lam)
    mu_f = _validate_positive("mu", mu)
    rho = lam_f / mu_f
    if rho >= 1.0:
        raise ValueError(f"M/M/1 requires rho = lam/mu < 1 for stability, got rho={rho:.6g}")

    m2 = 2.0 / (mu_f * mu_f)
    if lam_f == 0.0:
        return QueueBenchmarkMetrics(
            model="M/M/1",
            lam=0.0,
            mu=mu_f,
            c=1,
            rho=0.0,
            lam_eff=0.0,
            p_wait=0.0,
            lq=0.0,
            ls=0.0,
            wq=0.0,
            ws=1.0 / mu_f,
            utilization=0.0,
            wq_served=0.0,
            scv=1.0,
            second_moment=m2,
        )

    p_wait = rho
    lq = (rho * rho) / (1.0 - rho)
    ls = rho / (1.0 - rho)
    wq = lq / lam_f
    ws = ls / lam_f
    return QueueBenchmarkMetrics(
        model="M/M/1",
        lam=lam_f,
        mu=mu_f,
        c=1,
        rho=rho,
        lam_eff=lam_f,
        p_wait=p_wait,
        lq=lq,
        ls=ls,
        wq=wq,
        ws=ws,
        utilization=rho,
        wq_served=wq,
        scv=1.0,
        second_moment=m2,
    )


def solve_mmc(lam: float, mu: float, c: int) -> QueueBenchmarkMetrics:
    """Exact steady-state Erlang-C solution for the $M/M/c$ queue.

    Uses log-domain normalization to avoid factorial overflow for large ``c``.
    """
    lam_f = _validate_non_negative("lam", lam)
    mu_f = _validate_positive("mu", mu)
    c_i = _validate_int_min("c", c, 1)

    a = lam_f / mu_f
    rho = a / float(c_i)
    if rho >= 1.0:
        raise ValueError(
            f"M/M/c requires rho = lam/(c*mu) < 1 for stability, got rho={rho:.6g}"
        )

    m2 = 2.0 / (mu_f * mu_f)
    if lam_f == 0.0:
        return QueueBenchmarkMetrics(
            model=f"M/M/{c_i}",
            lam=0.0,
            mu=mu_f,
            c=c_i,
            rho=0.0,
            lam_eff=0.0,
            p_wait=0.0,
            lq=0.0,
            ls=0.0,
            wq=0.0,
            ws=1.0 / mu_f,
            utilization=0.0,
            wq_served=0.0,
            scv=1.0,
            second_moment=m2,
        )

    log_a = math.log(a)
    log_terms = np.empty(c_i + 1, dtype=float)
    for n in range(c_i):
        log_terms[n] = n * log_a - math.lgamma(n + 1)
    log_terms[c_i] = c_i * log_a - math.lgamma(c_i + 1) - math.log1p(-rho)

    max_log = float(np.max(log_terms))
    weights = np.exp(log_terms - max_log)
    p_wait = float(weights[c_i] / np.sum(weights))

    lq = p_wait * rho / (1.0 - rho)
    ls = lq + a
    wq = lq / lam_f
    ws = wq + 1.0 / mu_f
    return QueueBenchmarkMetrics(
        model=f"M/M/{c_i}",
        lam=lam_f,
        mu=mu_f,
        c=c_i,
        rho=rho,
        lam_eff=lam_f,
        p_wait=p_wait,
        lq=lq,
        ls=ls,
        wq=wq,
        ws=ws,
        utilization=rho,
        wq_served=wq,
        scv=1.0,
        second_moment=m2,
    )


def solve_mmck(lam: float, mu: float, c: int, k_sys: int) -> QueueBenchmarkMetrics:
    """Exact steady-state solution for the finite-capacity $M/M/c/K$ queue.

    Parameters
    ----------
    lam:
        Arrival rate $\\lambda \\ge 0$ (1/sec).
    mu:
        Service rate $\\mu > 0$ (1/sec).
    c:
        Number of servers $c \\ge 1$.
    k_sys:
        Total system capacity $K_{\\text{sys}} = K_q + c \\ge c$ (including servers).

    Notes
    -----
    ``p_wait`` is reported as the conditional probability that an **admitted**
    customer waits in queue: $\\sum_{n=c}^{K_{\\text{sys}}-1} p_n / (1 - p_{K_{\\text{sys}}})$.
    When $K_{\\text{sys}} = c$ ($K_q = 0$, Erlang-B loss system), ``p_wait = 0.0``
    and ``p_balk`` equals the Erlang-B blocking probability.
    """
    lam_f = _validate_non_negative("lam", lam)
    mu_f = _validate_positive("mu", mu)
    c_i = _validate_int_min("c", c, 1)
    k_i = _validate_int_min("k_sys", k_sys, c_i)

    a = lam_f / mu_f
    rho = a / float(c_i)
    m2 = 2.0 / (mu_f * mu_f)

    if lam_f == 0.0:
        probs = np.zeros(k_i + 1, dtype=float)
        probs[0] = 1.0
        return QueueBenchmarkMetrics(
            model=f"M/M/{c_i}/{k_i}",
            lam=0.0,
            mu=mu_f,
            c=c_i,
            rho=0.0,
            lam_eff=0.0,
            p_wait=0.0,
            lq=0.0,
            ls=0.0,
            wq=0.0,
            ws=1.0 / mu_f,
            utilization=0.0,
            p_balk=0.0,
            wq_served=0.0,
            scv=1.0,
            second_moment=m2,
            k_sys=k_i,
            state_probs=tuple(float(x) for x in probs),
        )

    log_a = math.log(a)
    log_c = math.log(c_i)
    lgamma_c1 = math.lgamma(c_i + 1)
    n_arr = np.arange(k_i + 1, dtype=float)
    log_w = np.empty(k_i + 1, dtype=float)
    for n in range(k_i + 1):
        if n <= c_i:
            log_w[n] = n * log_a - math.lgamma(n + 1)
        else:
            log_w[n] = n * log_a - lgamma_c1 - (n - c_i) * log_c

    max_log = float(np.max(log_w))
    w = np.exp(log_w - max_log)
    probs = w / np.sum(w)

    p_balk = float(probs[k_i])
    lam_eff = lam_f * (1.0 - p_balk)
    ls = float(np.dot(n_arr, probs))
    q_arr = np.maximum(0.0, n_arr - float(c_i))
    lq = float(np.dot(q_arr, probs))
    busy_arr = np.minimum(n_arr, float(c_i))
    utilization = float(np.dot(busy_arr, probs) / float(c_i))

    if lam_eff > 0.0:
        wq = lq / lam_eff
        ws = ls / lam_eff
        p_wait = float(np.sum(probs[c_i:k_i]) / (1.0 - p_balk))
    else:
        wq = 0.0
        ws = 1.0 / mu_f
        p_wait = 0.0

    return QueueBenchmarkMetrics(
        model=f"M/M/{c_i}/{k_i}",
        lam=lam_f,
        mu=mu_f,
        c=c_i,
        rho=rho,
        lam_eff=lam_eff,
        p_wait=p_wait,
        lq=lq,
        ls=ls,
        wq=wq,
        ws=ws,
        utilization=utilization,
        p_balk=p_balk,
        wq_served=wq,
        scv=1.0,
        second_moment=m2,
        k_sys=k_i,
        state_probs=tuple(float(x) for x in probs),
    )


def _resolve_mg1_moments(
    dist_cfg_or_moments: DistConfig | DistributionSampler | Sequence[float] | Mapping[str, float],
) -> tuple[float, float, float]:
    """Extract effective ``(mean, scv, second_moment)`` from DistConfig or moment specs."""
    if isinstance(dist_cfg_or_moments, DistConfig):
        return effective_moments(dist_cfg_or_moments)
    if isinstance(dist_cfg_or_moments, DistributionSampler):
        return dist_cfg_or_moments.effective_moments()
    if isinstance(dist_cfg_or_moments, Mapping):
        if "mean" not in dist_cfg_or_moments:
            raise ValueError("Mapping moments spec must contain 'mean'")
        mean = _validate_positive("mean", dist_cfg_or_moments["mean"])
        if "second_moment" in dist_cfg_or_moments and dist_cfg_or_moments["second_moment"] is not None:
            m2 = _validate_positive("second_moment", dist_cfg_or_moments["second_moment"])
            if m2 < mean * mean - 1e-12:
                raise ValueError(f"second_moment ({m2}) cannot be < mean^2 ({mean * mean})")
            m2 = max(m2, mean * mean)
            scv = (m2 - mean * mean) / (mean * mean)
            return mean, scv, m2
        scv = _validate_non_negative("scv", dist_cfg_or_moments.get("scv", 1.0))
        m2 = mean * mean * (1.0 + scv)
        return mean, scv, m2
    if isinstance(dist_cfg_or_moments, Sequence) and not isinstance(dist_cfg_or_moments, (str, bytes)):
        vals = [float(x) for x in dist_cfg_or_moments]
        if len(vals) == 2:
            mean = _validate_positive("mean", vals[0])
            scv = _validate_non_negative("scv", vals[1])
            m2 = mean * mean * (1.0 + scv)
            return mean, scv, m2
        if len(vals) == 3:
            mean = _validate_positive("mean", vals[0])
            scv = _validate_non_negative("scv", vals[1])
            m2 = _validate_positive("second_moment", vals[2])
            if m2 < mean * mean - 1e-12:
                raise ValueError(f"second_moment ({m2}) cannot be < mean^2 ({mean * mean})")
            return mean, scv, max(m2, mean * mean)
        raise ValueError(
            f"Sequence moments spec must have 2 (mean, scv) or 3 (mean, scv, m2) elements, got {len(vals)}"
        )
    raise TypeError(
        "dist_cfg_or_moments must be DistConfig, DistributionSampler, tuple(mean, scv[, m2]), "
        f"or Mapping, got {type(dist_cfg_or_moments).__name__}"
    )


def solve_mg1(
    lam: float,
    dist_cfg_or_moments: DistConfig | DistributionSampler | Sequence[float] | Mapping[str, float],
) -> QueueBenchmarkMetrics:
    """Exact Pollaczek-Khinchine steady-state formula for the $M/G/1$ queue.

    Automatically invokes :func:`pvzsim.core.distributions.effective_moments` when
    ``dist_cfg_or_moments`` is a :class:`DistConfig`, accounting for ``shift``,
    ``trunc_min``/``trunc_max``, and ``mix_components``.
    """
    lam_f = _validate_non_negative("lam", lam)
    mean, scv, m2 = _resolve_mg1_moments(dist_cfg_or_moments)
    if mean <= 0.0 or not math.isfinite(mean):
        raise ValueError(f"M/G/1 requires effective service mean > 0, got {mean}")

    mu_f = 1.0 / mean
    rho = lam_f * mean
    if rho >= 1.0:
        raise ValueError(f"M/G/1 requires rho = lam*E[S] < 1 for stability, got rho={rho:.6g}")

    if lam_f == 0.0:
        return QueueBenchmarkMetrics(
            model="M/G/1",
            lam=0.0,
            mu=mu_f,
            c=1,
            rho=0.0,
            lam_eff=0.0,
            p_wait=0.0,
            lq=0.0,
            ls=0.0,
            wq=0.0,
            ws=mean,
            utilization=0.0,
            wq_served=0.0,
            scv=scv,
            second_moment=m2,
        )

    wq = (lam_f * m2) / (2.0 * (1.0 - rho))
    lq = lam_f * wq
    ws = wq + mean
    ls = lq + rho
    return QueueBenchmarkMetrics(
        model="M/G/1",
        lam=lam_f,
        mu=mu_f,
        c=1,
        rho=rho,
        lam_eff=lam_f,
        p_wait=rho,
        lq=lq,
        ls=ls,
        wq=wq,
        ws=ws,
        utilization=rho,
        wq_served=wq,
        scv=scv,
        second_moment=m2,
    )


def solve_erlang_a(
    lam: float,
    mu: float,
    theta: float,
    c: int,
    *,
    max_states: int = 200_000,
) -> QueueBenchmarkMetrics:
    """Exact birth-death steady-state solution for Erlang-A ($M/M/c + \\mathrm{Exp}(\\theta)$).

    When $n > c$ customers are in the system, the total queue abandonment rate is
    $(n - c)\\theta$, where $\\theta = 1 / E[\\tau_q]$ is the individual patience
    hazard rate (1/sec). If ``theta == 0``, falls back to :func:`solve_mmc`.

    Computes both the unconditional mean queue wait across all arrivals
    ($W_q = L_q / \\lambda$) and the conditional mean queue wait of served
    customers ($W_{q,\\text{served}} = E[W_q \\mid \\text{served}]$), which matches
    ``RunResult.wq1_mean`` in ``ModeASimulation``.
    """
    lam_f = _validate_non_negative("lam", lam)
    mu_f = _validate_positive("mu", mu)
    theta_f = _validate_non_negative("theta", theta)
    c_i = _validate_int_min("c", c, 1)

    if theta_f == 0.0:
        res = solve_mmc(lam_f, mu_f, c_i)
        return QueueBenchmarkMetrics(
            **{**res.to_dict(), "model": f"M/M/{c_i}+Exp", "theta": 0.0}
        )

    rho = lam_f / (float(c_i) * mu_f)
    m2 = 2.0 / (mu_f * mu_f)
    if lam_f == 0.0:
        return QueueBenchmarkMetrics(
            model=f"M/M/{c_i}+Exp",
            lam=0.0,
            mu=mu_f,
            c=c_i,
            rho=0.0,
            lam_eff=0.0,
            p_wait=0.0,
            lq=0.0,
            ls=0.0,
            wq=0.0,
            ws=1.0 / mu_f,
            utilization=0.0,
            p_renege=0.0,
            wq_served=0.0,
            scv=1.0,
            second_moment=m2,
            theta=theta_f,
            state_probs=(1.0,),
        )

    log_w: list[float] = [0.0]
    max_lw = 0.0
    n = 0
    while n < max_states:
        n += 1
        rate_down = float(n) * mu_f if n <= c_i else float(c_i) * mu_f + float(n - c_i) * theta_f
        ratio = lam_f / rate_down
        lw = log_w[-1] + math.log(ratio)
        log_w.append(lw)
        if lw > max_lw:
            max_lw = lw
        if n > c_i and ratio < 0.5 and lw < max_lw - 45.0:
            break

    lw_arr = np.asarray(log_w, dtype=float)
    w = np.exp(lw_arr - max_lw)
    probs = w / float(np.sum(w))

    n_arr = np.arange(probs.size, dtype=float)
    q_arr = np.maximum(0.0, n_arr - float(c_i))
    busy_arr = np.minimum(n_arr, float(c_i))

    lq = float(np.dot(q_arr, probs))
    ls = float(np.dot(n_arr, probs))
    utilization = float(np.dot(busy_arr, probs) / float(c_i))
    p_wait = float(np.sum(probs[c_i:]))

    p_renege = (theta_f * lq) / lam_f
    p_renege = min(1.0, max(0.0, p_renege))
    lam_eff = lam_f * (1.0 - p_renege)
    wq = lq / lam_f
    ws = ls / lam_f

    # Conditional wait of served customers:
    # From queue position j = n - c >= 0, P(served | j) = (c*mu) / (c*mu + (j+1)*theta),
    # and E[W_q | served, j] = sum_{i=1}^{j+1} 1 / (c*mu + i*theta).
    c_mu = float(c_i) * mu_f
    j_arr = np.arange(max(0, probs.size - c_i), dtype=float)
    if j_arr.size > 0:
        rates_step = c_mu + (j_arr + 1.0) * theta_f
        q_served_j = c_mu / rates_step
        w_served_j = np.cumsum(1.0 / rates_step)
        p_tail = probs[c_i:]
        p_served_cond = float(np.sum(probs[:c_i]) + np.dot(p_tail, q_served_j))
        ew_served_num = float(np.dot(p_tail, q_served_j * w_served_j))
        wq_served = (ew_served_num / p_served_cond) if p_served_cond > 0.0 else 0.0
    else:
        wq_served = 0.0

    return QueueBenchmarkMetrics(
        model=f"M/M/{c_i}+Exp",
        lam=lam_f,
        mu=mu_f,
        c=c_i,
        rho=rho,
        lam_eff=lam_eff,
        p_wait=p_wait,
        lq=lq,
        ls=ls,
        wq=wq,
        ws=ws,
        utilization=utilization,
        p_renege=p_renege,
        wq_served=wq_served,
        scv=1.0,
        second_moment=m2,
        theta=theta_f,
        state_probs=tuple(float(x) for x in probs),
    )


# ---------------------------------------------------------------------------
# Schedule conversion helpers & Kolmogorov ODE for M_t/M/c(t)/K
# ---------------------------------------------------------------------------


def staff_schedule_to_breaks(
    staff_cfg: StaffConfig,
    horizon_sec: float,
    *,
    round_the_clock: bool = False,
) -> tuple[list[float], list[int]]:
    """Convert ``StaffConfig`` shift schedule on ``[0, horizon_sec]`` into ``(breaks_sec, c_values)``."""
    h = _validate_positive("horizon_sec", horizon_sec)
    if round_the_clock:
        return [0.0, h], [len(staff_cfg.employees)]

    n_days = max(1, math.ceil(h / SECONDS_PER_DAY))
    emp_intervals: list[list[tuple[float, float]]] = []
    pts: set[float] = {0.0, h}

    for emp in staff_cfg.employees:
        intervals: list[tuple[float, float]] = []
        for day in range(n_days):
            if emp.weekdays is not None and (day % 7) not in emp.weekdays:
                continue
            day_base = float(day) * SECONDS_PER_DAY
            for sh in emp.shifts:
                s = max(0.0, day_base + float(sh.start_sec))
                e = min(h, day_base + float(sh.end_sec))
                if e > s:
                    intervals.append((s, e))
                    pts.add(s)
                    pts.add(e)
        emp_intervals.append(intervals)

    sorted_pts = sorted(pts)
    clean_pts: list[float] = [sorted_pts[0]]
    for p in sorted_pts[1:]:
        if p - clean_pts[-1] > 1e-12:
            clean_pts.append(p)
        else:
            clean_pts[-1] = p

    if len(clean_pts) < 2:
        return [0.0, h], [0]

    c_vals: list[int] = []
    for i in range(len(clean_pts) - 1):
        mid = 0.5 * (clean_pts[i] + clean_pts[i + 1])
        cnt = 0
        for intervals in emp_intervals:
            if any(s <= mid < e for s, e in intervals):
                cnt += 1
        c_vals.append(cnt)

    return clean_pts, c_vals


def arrivals_to_breaks(
    arr_cfg: ArrivalsConfig,
    horizon_sec: float,
    *,
    open_sec: float = 0.0,
    close_sec: float = SECONDS_PER_DAY,
    round_the_clock: bool = False,
    kind: Literal["visit", "order"] = "visit",
) -> tuple[list[float], list[float]]:
    """Expand ``ArrivalsConfig`` over ``[0, horizon_sec]`` into ``(breaks_sec, rates_per_sec)``."""
    h = _validate_positive("horizon_sec", horizon_sec)
    n_days = max(1, math.ceil(h / SECONDS_PER_DAY))
    n_weekdays = len(arr_cfg.weekday_mults)

    breaks_out: list[float] = [0.0]
    rates_out: list[float] = []

    for day_idx in range(n_days):
        day_base = float(day_idx) * SECONDS_PER_DAY
        if day_base >= h:
            break
        wd_idx = (day_idx % n_weekdays) if n_weekdays > 0 else 0
        rates, _ = daily_rates(arr_cfg, day_idx, kind=kind, rng_cox=None, weekday_index=wd_idx)

        day_pts: set[float] = {day_base, min(h, day_base + SECONDS_PER_DAY)}
        for b in arr_cfg.breaks_sec:
            t_abs = day_base + float(b)
            if day_base <= t_abs <= min(h, day_base + SECONDS_PER_DAY):
                day_pts.add(t_abs)
        if not round_the_clock:
            for bound in (day_base + float(open_sec), day_base + float(close_sec)):
                if day_base <= bound <= min(h, day_base + SECONDS_PER_DAY):
                    day_pts.add(bound)

        sorted_day = sorted(day_pts)
        for i in range(len(sorted_day) - 1):
            a, b_end = sorted_day[i], sorted_day[i + 1]
            if b_end - a <= 1e-12:
                continue
            mid_local = 0.5 * (a + b_end) - day_base
            if not round_the_clock and not (float(open_sec) <= mid_local < float(close_sec)):
                rate = 0.0
            else:
                b_arr = np.asarray(arr_cfg.breaks_sec, dtype=float)
                if b_arr.size < 2 or mid_local < b_arr[0] or mid_local >= b_arr[-1]:
                    rate = 0.0
                else:
                    idx = int(np.searchsorted(b_arr, mid_local, side="right")) - 1
                    idx = max(0, min(idx, len(rates) - 1))
                    rate = float(rates[idx])

            if abs(a - breaks_out[-1]) <= 1e-12:
                breaks_out.append(b_end)
                rates_out.append(rate)
            else:
                breaks_out.append(a)
                rates_out.append(0.0)
                breaks_out.append(b_end)
                rates_out.append(rate)

    if not rates_out:
        return [0.0, h], [0.0]
    return breaks_out, rates_out


def _parse_lam_input(
    lam_fn_or_breaks: float | int | tuple[Sequence[float], Sequence[float]] | Callable[[float], float],
) -> tuple[Callable[[float], float], list[float], bool]:
    """Return ``(lam_eval_fn, interior_breaks, is_piecewise_const)``."""
    if isinstance(lam_fn_or_breaks, (int, float, np.number)) and not isinstance(lam_fn_or_breaks, bool):
        val = _validate_non_negative("lam", float(lam_fn_or_breaks))
        return (lambda _t, v=val: v), [], True

    if isinstance(lam_fn_or_breaks, tuple) and len(lam_fn_or_breaks) == 2:
        raw_b, raw_r = lam_fn_or_breaks
        breaks = np.asarray(raw_b, dtype=float)
        rates = np.asarray(raw_r, dtype=float)
        if breaks.ndim != 1 or rates.ndim != 1 or breaks.size != rates.size + 1:
            raise ValueError(
                "Piecewise lambda tuple must be (breaks_sec, rates_per_sec) with len(breaks) == len(rates) + 1"
            )
        if not np.all(np.isfinite(breaks)) or np.any(np.diff(breaks) < 0.0):
            raise ValueError("lambda breaks_sec must be finite and monotonically non-decreasing")
        if not np.all(np.isfinite(rates)) or np.any(rates < 0.0):
            raise ValueError("lambda rates_per_sec must be finite and non-negative")

        def _pw_lam(t: float, b: np.ndarray = breaks, r: np.ndarray = rates) -> float:
            if r.size == 0 or t < b[0] or t > b[-1]:
                return 0.0
            if t == b[-1]:
                return float(r[-1])
            idx = int(np.searchsorted(b, t, side="right")) - 1
            idx = max(0, min(idx, r.size - 1))
            return float(r[idx])

        return _pw_lam, [float(x) for x in breaks], True

    if callable(lam_fn_or_breaks):
        def _fn_lam(t: float) -> float:
            v = float(lam_fn_or_breaks(float(t)))
            if not math.isfinite(v) or v < 0.0:
                raise ValueError(f"lam_fn({t}) must be finite and >= 0, got {v}")
            return v

        return _fn_lam, [], False

    raise TypeError(
        "lam_fn_or_breaks must be scalar float, (breaks_sec, rates_per_sec), or Callable[[float], float]"
    )


def _parse_c_input(
    c_fn_or_breaks: (
        int
        | tuple[Sequence[float], Sequence[int]]
        | StaffConfig
        | Callable[[float], int | float]
    ),
    t_end: float,
) -> tuple[Callable[[float], int], list[float], bool]:
    """Return ``(c_eval_fn, interior_breaks, is_piecewise_const)``."""
    if isinstance(c_fn_or_breaks, StaffConfig):
        b_c, v_c = staff_schedule_to_breaks(c_fn_or_breaks, t_end, round_the_clock=False)
        c_fn_or_breaks = (b_c, v_c)

    if isinstance(c_fn_or_breaks, (int, np.integer)) and not isinstance(c_fn_or_breaks, bool):
        c_val = _validate_int_min("c", int(c_fn_or_breaks), 0)
        return (lambda _t, v=c_val: v), [], True

    if isinstance(c_fn_or_breaks, tuple) and len(c_fn_or_breaks) == 2:
        raw_b, raw_c = c_fn_or_breaks
        breaks = np.asarray(raw_b, dtype=float)
        c_arr = np.asarray([_validate_int_min("c", int(x), 0) for x in raw_c], dtype=int)
        if breaks.ndim != 1 or c_arr.ndim != 1 or breaks.size != c_arr.size + 1:
            raise ValueError(
                "Piecewise c tuple must be (breaks_sec, c_values) with len(breaks) == len(c_values) + 1"
            )
        if not np.all(np.isfinite(breaks)) or np.any(np.diff(breaks) < 0.0):
            raise ValueError("c breaks_sec must be finite and monotonically non-decreasing")

        def _pw_c(t: float, b: np.ndarray = breaks, vals: np.ndarray = c_arr) -> int:
            if vals.size == 0 or t < b[0] or t > b[-1]:
                return 0
            if t == b[-1]:
                return int(vals[-1])
            idx = int(np.searchsorted(b, t, side="right")) - 1
            idx = max(0, min(idx, vals.size - 1))
            return int(vals[idx])

        return _pw_c, [float(x) for x in breaks], True

    if callable(c_fn_or_breaks):
        def _fn_c(t: float) -> int:
            raw = c_fn_or_breaks(float(t))
            val = int(round(float(raw)))
            if val < 0:
                raise ValueError(f"c_fn({t}) must be >= 0, got {raw}")
            return val

        return _fn_c, [], False

    raise TypeError(
        "c_fn_or_breaks must be int, StaffConfig, (breaks_sec, c_values), or Callable[[float], int]"
    )


def _parse_capacity_spec(
    k_q_or_k_sys: int | tuple[str, int] | Mapping[str, int],
    capacity_mode: Literal["k_q", "k_sys"],
) -> tuple[Literal["k_q", "k_sys"], int]:
    mode = capacity_mode
    val_raw: int
    if isinstance(k_q_or_k_sys, tuple) and len(k_q_or_k_sys) == 2:
        mode_raw = str(k_q_or_k_sys[0]).lower()
        if mode_raw not in ("k_q", "k_sys"):
            raise ValueError(f"Capacity kind must be 'k_q' or 'k_sys', got {k_q_or_k_sys[0]!r}")
        mode = mode_raw  # type: ignore[assignment]
        val_raw = k_q_or_k_sys[1]
    elif isinstance(k_q_or_k_sys, Mapping):
        if "k_q" in k_q_or_k_sys and "k_sys" in k_q_or_k_sys:
            raise ValueError("Capacity mapping must specify only one of 'k_q' or 'k_sys'")
        if "k_q" in k_q_or_k_sys:
            mode = "k_q"
            val_raw = k_q_or_k_sys["k_q"]
        elif "k_sys" in k_q_or_k_sys:
            mode = "k_sys"
            val_raw = k_q_or_k_sys["k_sys"]
        else:
            raise ValueError("Capacity mapping must contain 'k_q' or 'k_sys'")
    else:
        if mode not in ("k_q", "k_sys"):
            raise ValueError(f"capacity_mode must be 'k_q' or 'k_sys', got {mode!r}")
        val_raw = k_q_or_k_sys  # type: ignore[assignment]

    val = _validate_int_min(mode, int(val_raw), 0)
    return mode, val


@dataclass(frozen=True)
class KolmogorovODEResult:
    """Output of the piecewise Kolmogorov forward ODE solver for $M_t/M/c(t)/K$."""

    t_grid: np.ndarray
    probs: np.ndarray
    lam_t: np.ndarray
    c_t: np.ndarray
    k_q_t: np.ndarray
    lq_t: np.ndarray
    ls_t: np.ndarray
    p_balk_t: np.ndarray
    utilization_t: np.ndarray
    cum_arrivals_t: np.ndarray
    cum_balks_t: np.ndarray
    cum_lq_t: np.ndarray
    cum_ls_t: np.ndarray
    expected_arrivals: float
    expected_balks: float
    expected_admitted: float
    p_balk: float
    lq_integral: float
    ls_integral: float
    lq_mean: float
    ls_mean: float
    wq_integral: float
    ws_integral: float
    max_prob_sum_error: float
    min_prob_value: float
    breakpoints: tuple[float, ...]
    capacity_mode: str

    def bin_metrics(self, bin_edges: Sequence[float] | None = None) -> list[dict[str, float]]:
        """Compute exact interval-averaged ODE metrics over consecutive bins.

        If ``bin_edges`` is omitted, uses consecutive intervals of ``self.t_grid``.
        If ``bin_edges`` is given, every edge must match a point in ``self.t_grid``
        (or lie within ``[t_grid[0], t_grid[-1]]``, interpolated linearly on the
        cumulative integrals).
        """
        edges = self.t_grid if bin_edges is None else np.asarray(bin_edges, dtype=float)
        if edges.ndim != 1 or edges.size < 2 or np.any(np.diff(edges) <= 0.0):
            raise ValueError("bin_edges must be strictly increasing 1D array of length >= 2")
        if edges[0] < self.t_grid[0] - 1e-12 or edges[-1] > self.t_grid[-1] + 1e-12:
            raise ValueError("bin_edges must lie inside [t_grid[0], t_grid[-1]]")

        cum_arr = np.interp(edges, self.t_grid, self.cum_arrivals_t)
        cum_blk = np.interp(edges, self.t_grid, self.cum_balks_t)
        cum_lq = np.interp(edges, self.t_grid, self.cum_lq_t)
        cum_ls = np.interp(edges, self.t_grid, self.cum_ls_t)

        out: list[dict[str, float]] = []
        for i in range(edges.size - 1):
            t0, t1 = float(edges[i]), float(edges[i + 1])
            dt = t1 - t0
            arr = float(cum_arr[i + 1] - cum_arr[i])
            blk = float(cum_blk[i + 1] - cum_blk[i])
            adm = max(0.0, arr - blk)
            lq_m = float((cum_lq[i + 1] - cum_lq[i]) / dt)
            ls_m = float((cum_ls[i + 1] - cum_ls[i]) / dt)
            p_b = (blk / arr) if arr > 0.0 else 0.0
            wq_b = float((cum_lq[i + 1] - cum_lq[i]) / adm) if adm > 0.0 else 0.0
            out.append(
                {
                    "t_start": t0,
                    "t_end": t1,
                    "expected_arrivals": arr,
                    "expected_balks": blk,
                    "expected_admitted": adm,
                    "p_balk": p_b,
                    "lq_mean": lq_m,
                    "ls_mean": ls_m,
                    "wq_integral": wq_b,
                }
            )
        return out


def solve_kolmogorov_ode(
    t_grid: Sequence[float] | np.ndarray,
    lam_fn_or_breaks: float | int | tuple[Sequence[float], Sequence[float]] | Callable[[float], float],
    mu: float,
    c_fn_or_breaks: (
        int
        | tuple[Sequence[float], Sequence[int]]
        | StaffConfig
        | Callable[[float], int | float]
    ),
    k_q_or_k_sys: int | tuple[str, int] | Mapping[str, int],
    *,
    balk_gamma: float = math.inf,
    p0: Sequence[float] | np.ndarray | None = None,
    method: str = "RK45",
    rtol: float = 1e-7,
    atol: float = 1e-9,
    capacity_mode: Literal["k_q", "k_sys"] = "k_q",
    breaks: Sequence[float] | None = None,
) -> KolmogorovODEResult:
    """Solve the forward Kolmogorov ODEs $\\mathbf{p}'(t) = \\mathbf{p}(t)\\mathbf{Q}(t)$ for $M_t/M/c(t)/K$.

    Integrates piecewise across every discontinuity of $\\lambda(t)$ and $c(t)$
    via ``scipy.integrate.solve_ivp`` and simultaneously integrates exact
    cumulative arrivals, balks, $\\int L_q(t)\\,dt$, and $\\int L_{\\text{sys}}(t)\\,dt$.

    Capacity conventions
    --------------------
    - ``capacity_mode="k_q"`` (default, matching ``ModeASimulation``):
      ``k_q_or_k_sys`` specifies queue waiting-room capacity $K_q$, so the active
      system capacity at time $t$ is $K_{\\text{sys}}(t) = K_q + c(t)$ and the
      ODE tracks states $0 \\dots K_{\\max}$ with $K_{\\max} = K_q + \\max_t c(t)$.
      When $n - c(t) \\ge K_q$, arrivals balk with probability 1 (and for finite
      ``balk_gamma``, $p_{\\text{balk}} = \\min(1, (L_q / K_q)^\\gamma)$).
    - ``capacity_mode="k_sys"``:
      ``k_q_or_k_sys`` specifies fixed total system capacity $K_{\\text{sys}}$,
      so $K_{\\max} = K_{\\text{sys}}$ and effective queue limit at time $t$ is
      $K_q(t) = \\max(0, K_{\\text{sys}} - c(t))$.

    You may also pass ``("k_q", K_q)`` or ``("k_sys", K_sys)`` directly as
    ``k_q_or_k_sys``.
    """
    t_arr = np.asarray(t_grid, dtype=float)
    if t_arr.ndim != 1 or t_arr.size < 2 or not np.all(np.isfinite(t_arr)):
        raise ValueError("t_grid must be a finite 1D sequence with length >= 2")
    if np.any(np.diff(t_arr) <= 0.0):
        raise ValueError("t_grid must be strictly increasing")

    mu_f = _validate_positive("mu", mu)
    if math.isnan(balk_gamma) or balk_gamma < 0.0:
        raise ValueError(f"balk_gamma must be >= 0 (or inf), got {balk_gamma!r}")

    t_start = float(t_arr[0])
    t_end = float(t_arr[-1])

    lam_fn, lam_breaks, lam_pw = _parse_lam_input(lam_fn_or_breaks)
    c_fn, c_breaks, c_pw = _parse_c_input(c_fn_or_breaks, t_end)
    cap_mode, cap_val = _parse_capacity_spec(k_q_or_k_sys, capacity_mode)

    # Collect all discontinuities strictly inside (t_start, t_end)
    raw_bp: list[float] = [t_start, t_end]
    for b in lam_breaks + c_breaks + (list(breaks) if breaks is not None else []):
        bf = float(b)
        if t_start < bf < t_end:
            raw_bp.append(bf)
    raw_bp.sort()
    bp_list: list[float] = [raw_bp[0]]
    for bf in raw_bp[1:]:
        if bf - bp_list[-1] > 1e-12:
            bp_list.append(bf)
    if abs(bp_list[-1] - t_end) > 1e-12:
        bp_list.append(t_end)
    else:
        bp_list[-1] = t_end

    # Determine K_max across all subintervals and t_grid
    if cap_mode == "k_sys":
        k_max = cap_val
    else:
        c_samples = [c_fn(0.5 * (bp_list[i] + bp_list[i + 1])) for i in range(len(bp_list) - 1)]
        c_samples.extend(c_fn(float(t)) for t in t_arr)
        max_c = max(c_samples) if c_samples else 0
        k_max = cap_val + max_c

    n_states = k_max + 1
    n_idx = np.arange(n_states, dtype=float)

    # Initial probability vector
    p_init = np.zeros(n_states, dtype=float)
    if p0 is None:
        p_init[0] = 1.0
    else:
        p0_arr = np.asarray(p0, dtype=float)
        if p0_arr.ndim != 1 or p0_arr.size == 0 or p0_arr.size > n_states:
            raise ValueError(f"p0 must be 1D with length in [1, {n_states}], got {p0_arr.shape}")
        if not np.all(np.isfinite(p0_arr)) or np.any(p0_arr < 0.0):
            raise ValueError("p0 probabilities must be finite and non-negative")
        s0 = float(np.sum(p0_arr))
        if abs(s0 - 1.0) > 1e-6:
            raise ValueError(f"p0 must sum to 1.0, got {s0}")
        p_init[: p0_arr.size] = p0_arr / s0

    # Output storage on t_grid
    m_pts = t_arr.size
    probs_out = np.empty((m_pts, n_states), dtype=float)
    cum_arr_out = np.empty(m_pts, dtype=float)
    cum_blk_out = np.empty(m_pts, dtype=float)
    cum_lq_out = np.empty(m_pts, dtype=float)
    cum_ls_out = np.empty(m_pts, dtype=float)

    lam_grid = np.empty(m_pts, dtype=float)
    c_grid = np.empty(m_pts, dtype=int)
    kq_grid = np.empty(m_pts, dtype=int)
    lq_grid = np.empty(m_pts, dtype=float)
    ls_grid = np.empty(m_pts, dtype=float)
    pbalk_grid = np.empty(m_pts, dtype=float)
    util_grid = np.empty(m_pts, dtype=float)

    # Evaluate grid parameters: at t_end use left-limit (active regime just before t_end)
    for j, tj in enumerate(t_arr):
        t_eval_param = float(tj)
        if j == m_pts - 1 and lam_pw:
            t_eval_param = max(t_start, t_end - 1e-9 * max(1.0, t_end - t_start))
        lam_grid[j] = lam_fn(t_eval_param)
        if j == m_pts - 1 and c_pw:
            t_c_param = max(t_start, t_end - 1e-9 * max(1.0, t_end - t_start))
            c_grid[j] = c_fn(t_c_param)
        else:
            c_grid[j] = c_fn(float(tj))
        kq_grid[j] = cap_val if cap_mode == "k_q" else max(0, cap_val - int(c_grid[j]))

    def _build_vectors(lam_v: float, c_v: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        kq_v = cap_val if cap_mode == "k_q" else max(0, cap_val - c_v)
        q_vec = np.maximum(0, np.arange(n_states, dtype=int) - c_v)
        pb_vec = np.array(
            [_balk_probability(int(q_vec[n]), kq_v, balk_gamma) for n in range(n_states)],
            dtype=float,
        )
        lam_up = lam_v * (1.0 - pb_vec[:-1]) if n_states > 1 else np.empty(0, dtype=float)
        mu_dn = np.minimum(np.arange(1, n_states, dtype=float), float(c_v)) * mu_f if n_states > 1 else np.empty(0, dtype=float)
        lq_vec = q_vec.astype(float)
        return lam_up, mu_dn, pb_vec, lq_vec

    # Initial point t_grid[0]
    y_cur = np.concatenate([p_init, np.zeros(4, dtype=float)])
    probs_out[0] = y_cur[:n_states]
    cum_arr_out[0] = 0.0
    cum_blk_out[0] = 0.0
    cum_lq_out[0] = 0.0
    cum_ls_out[0] = 0.0

    max_sum_err = abs(float(np.sum(p_init)) - 1.0)
    min_prob = float(np.min(p_init))

    is_const_sub = lam_pw and c_pw

    for k in range(len(bp_list) - 1):
        b0, b1 = bp_list[k], bp_list[k + 1]
        # Grid points strictly inside (b0, b1]
        mask = (t_arr > b0 + 1e-12) & (t_arr <= b1 + 1e-12)
        grid_indices = np.nonzero(mask)[0]
        eval_times = [float(t_arr[idx]) for idx in grid_indices]
        need_end = not eval_times or abs(eval_times[-1] - b1) > 1e-12
        if need_end:
            eval_times.append(b1)

        if is_const_sub:
            mid = 0.5 * (b0 + b1)
            lam_k = lam_fn(mid)
            c_k = c_fn(mid)
            lam_up, mu_dn, pb_vec, lq_vec = _build_vectors(lam_k, c_k)

            def _rhs_const(
                _t: float,
                y: np.ndarray,
                lu: np.ndarray = lam_up,
                md: np.ndarray = mu_dn,
                pb: np.ndarray = pb_vec,
                lqv: np.ndarray = lq_vec,
                lv: float = lam_k,
            ) -> np.ndarray:
                p = y[:n_states]
                dy = np.zeros_like(y)
                if n_states > 1:
                    flow_up = lu * p[:-1]
                    flow_dn = md * p[1:]
                    dp = dy[:n_states]
                    dp[:-1] -= flow_up
                    dp[1:] += flow_up
                    dp[1:] -= flow_dn
                    dp[:-1] += flow_dn
                dy[n_states] = lv
                dy[n_states + 1] = lv * float(np.dot(pb, p))
                dy[n_states + 2] = float(np.dot(lqv, p))
                dy[n_states + 3] = float(np.dot(n_idx, p))
                return dy

            rhs_fn = _rhs_const
        else:
            def _rhs_var(t: float, y: np.ndarray) -> np.ndarray:
                t_clamped = min(max(float(t), b0), b1)
                if c_pw and abs(t_clamped - b1) <= 1e-12:
                    t_c = 0.5 * (b0 + b1)
                else:
                    t_c = t_clamped
                if lam_pw and abs(t_clamped - b1) <= 1e-12:
                    t_l = 0.5 * (b0 + b1)
                else:
                    t_l = t_clamped
                lam_t_v = lam_fn(t_l)
                c_t_v = c_fn(t_c)
                lu, md, pb, lqv = _build_vectors(lam_t_v, c_t_v)
                p = y[:n_states]
                dy = np.zeros_like(y)
                if n_states > 1:
                    flow_up = lu * p[:-1]
                    flow_dn = md * p[1:]
                    dp = dy[:n_states]
                    dp[:-1] -= flow_up
                    dp[1:] += flow_up
                    dp[1:] -= flow_dn
                    dp[:-1] += flow_dn
                dy[n_states] = lam_t_v
                dy[n_states + 1] = lam_t_v * float(np.dot(pb, p))
                dy[n_states + 2] = float(np.dot(lqv, p))
                dy[n_states + 3] = float(np.dot(n_idx, p))
                return dy

            rhs_fn = _rhs_var

        sol = integrate.solve_ivp(
            rhs_fn,
            (b0, b1),
            y_cur,
            method=method,
            t_eval=eval_times,
            rtol=rtol,
            atol=atol,
        )
        if not sol.success:
            raise RuntimeError(f"Kolmogorov ODE integration failed on [{b0}, {b1}]: {sol.message}")

        n_grid_here = grid_indices.size
        for pos, idx in enumerate(grid_indices):
            y_val = sol.y[:, pos]
            p_val = y_val[:n_states]
            max_sum_err = max(max_sum_err, abs(float(np.sum(p_val)) - 1.0))
            min_prob = min(min_prob, float(np.min(p_val)))
            probs_out[idx] = p_val
            cum_arr_out[idx] = float(y_val[n_states])
            cum_blk_out[idx] = float(y_val[n_states + 1])
            cum_lq_out[idx] = float(y_val[n_states + 2])
            cum_ls_out[idx] = float(y_val[n_states + 3])

        y_cur = sol.y[:, -1].copy()
        if need_end:
            p_end = y_cur[:n_states]
            max_sum_err = max(max_sum_err, abs(float(np.sum(p_end)) - 1.0))
            min_prob = min(min_prob, float(np.min(p_end)))

    # Compute derived state curves on t_grid
    for j in range(m_pts):
        p_j = probs_out[j]
        c_j = int(c_grid[j])
        kq_j = int(kq_grid[j])
        q_vec = np.maximum(0.0, n_idx - float(c_j))
        lq_grid[j] = float(np.dot(q_vec, p_j))
        ls_grid[j] = float(np.dot(n_idx, p_j))
        pb_vec = np.array(
            [_balk_probability(int(q_vec[n]), kq_j, balk_gamma) for n in range(n_states)],
            dtype=float,
        )
        pbalk_grid[j] = float(np.dot(pb_vec, p_j))
        if c_j > 0:
            busy_vec = np.minimum(n_idx, float(c_j))
            util_grid[j] = float(np.dot(busy_vec, p_j) / float(c_j))
        else:
            util_grid[j] = 0.0

    exp_arr = float(cum_arr_out[-1])
    exp_blk = float(cum_blk_out[-1])
    exp_adm = max(0.0, exp_arr - exp_blk)
    p_balk_tot = (exp_blk / exp_arr) if exp_arr > 0.0 else 0.0
    lq_int = float(cum_lq_out[-1])
    ls_int = float(cum_ls_out[-1])
    dur = t_end - t_start
    lq_m = lq_int / dur
    ls_m = ls_int / dur
    wq_int = (lq_int / exp_adm) if exp_adm > 0.0 else 0.0
    ws_int = (ls_int / exp_adm) if exp_adm > 0.0 else 0.0

    return KolmogorovODEResult(
        t_grid=t_arr,
        probs=probs_out,
        lam_t=lam_grid,
        c_t=c_grid,
        k_q_t=kq_grid,
        lq_t=lq_grid,
        ls_t=ls_grid,
        p_balk_t=pbalk_grid,
        utilization_t=util_grid,
        cum_arrivals_t=cum_arr_out,
        cum_balks_t=cum_blk_out,
        cum_lq_t=cum_lq_out,
        cum_ls_t=cum_ls_out,
        expected_arrivals=exp_arr,
        expected_balks=exp_blk,
        expected_admitted=exp_adm,
        p_balk=p_balk_tot,
        lq_integral=lq_int,
        ls_integral=ls_int,
        lq_mean=lq_m,
        ls_mean=ls_m,
        wq_integral=wq_int,
        ws_integral=ws_int,
        max_prob_sum_error=max_sum_err,
        min_prob_value=min_prob,
        breakpoints=tuple(bp_list),
        capacity_mode=cap_mode,
    )


def compute_trace_bucket_metrics(
    trace_events: Sequence[TraceEvent],
    bin_edges: Sequence[float],
) -> list[dict[str, float]]:
    """Compute exact time-bucketed ``lq_mean``, ``arrivals``, ``balks``, and ``p_balk`` from trace events.

    Uses ``queue_enq`` / ``queue_deq`` events (and their ``queue_len`` snapshots)
    together with ``spawn`` and ``end`` (``BALKED``) events recorded at
    ``trace_level="full"``.
    """
    edges = np.asarray(bin_edges, dtype=float)
    if edges.ndim != 1 or edges.size < 2 or np.any(np.diff(edges) <= 0.0):
        raise ValueError("bin_edges must be strictly increasing 1D array of length >= 2")

    n_bins = edges.size - 1
    lq_int = np.zeros(n_bins, dtype=float)
    arr_cnt = np.zeros(n_bins, dtype=int)
    balk_cnt = np.zeros(n_bins, dtype=int)

    t_start = float(edges[0])
    t_end = float(edges[-1])
    t_cur = t_start
    q_cur = 0.0
    b_idx = 0

    def _advance_to(target_t: float) -> None:
        nonlocal t_cur, b_idx
        t_tgt = min(max(target_t, t_cur), t_end)
        while b_idx < n_bins and t_tgt > float(edges[b_idx + 1]):
            edge_r = float(edges[b_idx + 1])
            if edge_r > t_cur:
                lq_int[b_idx] += q_cur * (edge_r - t_cur)
                t_cur = edge_r
            b_idx += 1
        if b_idx < n_bins and t_tgt > t_cur:
            lq_int[b_idx] += q_cur * (t_tgt - t_cur)
            t_cur = t_tgt

    for ev in trace_events:
        ev_t = float(ev.t)
        if ev.kind in ("queue_enq", "queue_deq"):
            if ev_t <= t_start:
                q_cur = float(ev.data.get("queue_len", q_cur))
            elif ev_t < t_end:
                _advance_to(ev_t)
                q_cur = float(ev.data.get("queue_len", q_cur))
            else:
                _advance_to(t_end)
        if t_start <= ev_t < t_end:
            idx = int(np.searchsorted(edges, ev_t, side="right")) - 1
            idx = max(0, min(idx, n_bins - 1))
            if ev.kind == "spawn":
                arr_cnt[idx] += 1
            elif ev.kind == "end" and ev.data.get("outcome") == "BALKED":
                balk_cnt[idx] += 1

    _advance_to(t_end)

    out: list[dict[str, float]] = []
    for i in range(n_bins):
        dt = float(edges[i + 1] - edges[i])
        arr = int(arr_cnt[i])
        blk = int(balk_cnt[i])
        out.append(
            {
                "t_start": float(edges[i]),
                "t_end": float(edges[i + 1]),
                "arrivals": float(arr),
                "balks": float(blk),
                "p_balk": float(blk / arr) if arr > 0 else 0.0,
                "lq_integral": float(lq_int[i]),
                "lq_mean": float(lq_int[i] / dt),
            }
        )
    return out


# ---------------------------------------------------------------------------
# Independent plain simpy.Resource reference model (without StaffPool)
# ---------------------------------------------------------------------------


def _sample_discrete_pmf(pmf: Mapping[int, float], rng: np.random.Generator) -> int:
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


def run_simple_simpy_resource(
    config: ScenarioConfig,
    seed: int = 42,
    rep: int = 0,
    *,
    capacity: int | None = None,
    sl_threshold_sec: float = 300.0,
    arrival_times: Sequence[float] | None = None,
) -> RunResult:
    """Independent minimal Mode-A reference model built directly on ``simpy.Resource``.

    Does not use ``StaffPool``, ``StaffAgent``, or ``TaskQueue``. Shares the exact
    same deterministic ``make_rng`` streams (``"arrivals"``, ``"cox"``, ``"customer"``)
    as ``ModeASimulation`` so that CRN cross-checks against ``StaffPool`` can be
    executed with zero stream divergence.
    """
    horizon_sec = float(config.general.horizon_days) * SECONDS_PER_DAY
    warmup_end = min(horizon_sec, max(0.0, float(config.general.warmup_days) * SECONDS_PER_DAY))
    c_val = len(config.staff.employees) if capacity is None else _validate_int_min("capacity", capacity, 1)
    if c_val < 1:
        raise ValueError("run_simple_simpy_resource requires at least 1 server")

    env = simpy.Environment()
    resource = simpy.Resource(env, capacity=c_val)
    stats_col = StatsCollector(t_start=0.0, warmup_end=warmup_end)
    busy_acc = TimeWeightedAccumulator(t_start=0.0, initial_value=0.0, warmup_end=warmup_end)

    ops = config.operations
    sam_identify = make_sampler(ops.identify)
    sam_search = make_sampler(ops.search)
    sam_handover = make_sampler(ops.handover)
    sam_fitting = make_sampler(ops.fitting)
    sam_return = make_sampler(ops.return_process)
    sam_q_patience = make_sampler(config.customer.queue_patience)
    sam_d_patience = make_sampler(config.customer.delivery_patience)

    arr_cfg = config.arrivals
    cust_cfg = config.customer
    round_the_clock = bool(config.general.round_the_clock)

    if arrival_times is not None:
        schedule = sorted(float(t) for t in arrival_times if 0.0 <= float(t) < horizon_sec)
    else:
        n_days = max(1, math.ceil(config.general.horizon_days))
        n_weekdays = len(arr_cfg.weekday_mults)
        chunks: list[np.ndarray] = []
        for day_idx in range(n_days):
            rng_arr = make_rng(seed, rep, "arrivals", day_idx)
            rng_cox = make_rng(seed, rep, "cox", day_idx) if arr_cfg.cox_cv > 0.0 else None
            wd_idx = (day_idx % n_weekdays) if n_weekdays > 0 else 0
            rates, _ = daily_rates(arr_cfg, day_idx, kind="visit", rng_cox=rng_cox, weekday_index=wd_idx)
            local_t = nhpp_by_inversion(arr_cfg.breaks_sec, rates, rng_arr)
            if local_t.size == 0:
                continue
            day_t = local_t + float(day_idx) * SECONDS_PER_DAY
            if not round_the_clock:
                open_t = float(day_idx) * SECONDS_PER_DAY + float(config.general.open_sec)
                close_t = float(day_idx) * SECONDS_PER_DAY + float(config.general.close_sec)
                day_t = day_t[(day_t >= open_t) & (day_t < close_t)]
            if day_t.size > 0:
                chunks.append(day_t)
        if chunks:
            merged = np.concatenate(chunks)
            merged = merged[(merged >= 0.0) & (merged < horizon_sec)]
            merged.sort()
            schedule = [float(t) for t in merged]
        else:
            schedule = []

    def _customer_proc(idx: int, t_arr: float, srv_dur: float, patience_q: float, is_not_ready: bool) -> Any:
        cust_id = f"C:{idx + 1}"
        task_id = f"T:{idx + 1}:1"
        stats_col.record_queue_enq(t_arr, task_id)

        with resource.request() as req:
            if math.isfinite(patience_q):
                outcome = yield req | env.timeout(patience_q)
            else:
                yield req
                outcome = {req: None}

            now = float(env.now)
            stats_col.record_queue_deq(now, task_id)

            if req not in outcome:
                stats_col.record_renege(now, cust_id)
                return

            busy_acc.update(now, float(resource.count))
            wq1 = stats_col.record_start_service_1(now, cust_id, t_arr)
            yield env.timeout(srv_dur)
            done_t = float(env.now)
            if is_not_ready:
                stats_col.record_not_ready_encounter(done_t, cust_id)
                stats_col.record_left_not_ready(done_t, cust_id, will_retry=False)
            else:
                stats_col.record_served(
                    done_t,
                    cust_id,
                    t_arr=t_arr,
                    wq1=wq1,
                    service_total=srv_dur,
                )

        # Update busy count immediately after releasing resource
        busy_acc.update(float(env.now), float(resource.count))

    def _arrivals_proc() -> Any:
        for idx, t_arr in enumerate(schedule):
            now = float(env.now)
            if t_arr > now:
                yield env.timeout(t_arr - now)
            now = float(env.now)

            rng_cust = make_rng(seed, rep, "customer", idx)
            _ = _sample_discrete_pmf(arr_cfg.parcels_per_order_pmf, rng_cust)
            is_return_only = bool(float(rng_cust.random()) < arr_cfg.return_only_share)
            d_identify = float(sam_identify.sample(rng_cust))
            d_search = float(sam_search.sample(rng_cust))
            d_handover = float(sam_handover.sample(rng_cust))
            _ = float(sam_fitting.sample(rng_cust))
            d_return = float(sam_return.sample(rng_cust))
            patience_q = float(sam_q_patience.sample(rng_cust))
            _ = float(sam_d_patience.sample(rng_cust))
            _ = bool(float(rng_cust.random()) < cust_cfg.p_fitting)
            will_refuse = (not is_return_only) and bool(float(rng_cust.random()) < cust_cfg.p_refusal)
            _ = bool(float(rng_cust.random()) < cust_cfg.p_retry)
            is_not_ready = (not is_return_only) and bool(float(rng_cust.random()) < arr_cfg.p_notready)
            u_balk = float(rng_cust.random())

            cust_id = f"C:{idx + 1}"
            stats_col.record_arrival(now, cust_id)

            q_len = len(resource.queue)
            p_balk = _balk_probability(q_len, int(cust_cfg.K_q), float(cust_cfg.balk_gamma))
            if u_balk < p_balk:
                stats_col.record_balk(now, cust_id)
                continue

            if is_return_only:
                srv_dur = d_identify + d_return
            elif is_not_ready:
                srv_dur = d_identify
            else:
                srv_dur = d_identify + d_search + (d_return if will_refuse else d_handover)

            env.process(_customer_proc(idx, now, srv_dur, patience_q, is_not_ready and not is_return_only))

    env.process(_arrivals_proc())
    env.run(until=horizon_sec)

    busy_total = busy_acc.integral(horizon_sec)
    if round_the_clock:
        on_shift_total = float(c_val) * max(0.0, horizon_sec - warmup_end)
    else:
        open_dur = max(0.0, float(config.general.close_sec) - float(config.general.open_sec))
        n_days = max(1, math.ceil(config.general.horizon_days))
        on_shift_total = float(c_val) * open_dur * float(n_days)
    idle_total = max(0.0, on_shift_total - busy_total)
    staff_time_by_state = {
        "SERVING_SESSION": busy_total,
        "IDLE": idle_total,
    }

    return stats_col.finalize(
        t_end=horizon_sec,
        seed=seed,
        rep=rep,
        trace_logger=None,
        sl_threshold_sec=sl_threshold_sec,
        staff_time_by_state=staff_time_by_state,
    )


@dataclass(frozen=True)
class PriorityBenchmarkMetrics:
    """Steady-state M/G/1 priority metrics, with classes ordered 0 (highest) first."""

    model: str
    lambdas: tuple[float, ...]
    service_means: tuple[float, ...]
    service_second_moments: tuple[float, ...]
    rho: tuple[float, ...]
    cumulative_rho: tuple[float, ...]
    queue_wait: tuple[float, ...]
    response_time: tuple[float, ...]
    effective_service: tuple[float, ...]
    residual_work: tuple[float, ...]

    @property
    def wq(self) -> tuple[float, ...]:
        return self.queue_wait

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _priority_inputs(
    lambdas: Sequence[float],
    service_means: Sequence[float],
    service_second_moments: Sequence[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not (len(lambdas) == len(service_means) == len(service_second_moments)):
        raise ValueError("lambdas, service_means and service_second_moments must have equal lengths")
    if len(lambdas) == 0:
        raise ValueError("At least one priority class is required")
    lam = np.asarray(lambdas, dtype=float)
    means = np.asarray(service_means, dtype=float)
    m2 = np.asarray(service_second_moments, dtype=float)
    if not np.all(np.isfinite(np.concatenate((lam, means, m2)))):
        raise ValueError("Priority inputs must be finite")
    if np.any(lam < 0) or np.any(means <= 0) or np.any(m2 < means * means):
        raise ValueError("Require lambda >= 0, service means > 0, and m2 >= mean^2")
    rho = lam * means
    sigma = np.cumsum(rho)
    if float(sigma[-1]) >= 1.0:
        raise ValueError(f"Priority system requires sum(rho) < 1, got {sigma[-1]:.6g}")
    return lam, means, m2, rho, sigma


def solve_cobham(
    lambdas: Sequence[float],
    service_means: Sequence[float],
    service_second_moments: Sequence[float],
) -> PriorityBenchmarkMetrics:
    """Cobham's M/G/1 non-preemptive strict-priority formula."""
    lam, means, m2, rho, sigma = _priority_inputs(lambdas, service_means, service_second_moments)
    w0 = float(np.dot(lam, m2) / 2.0)
    prev = np.concatenate(([0.0], sigma[:-1]))
    waits = w0 / ((1.0 - prev) * (1.0 - sigma))
    residual = np.full(len(lam), w0)
    return PriorityBenchmarkMetrics(
        "M/G/1-Cobham", tuple(lam), tuple(means), tuple(m2), tuple(rho), tuple(sigma),
        tuple(waits), tuple(waits + means), tuple(means), tuple(residual),
    )


def solve_preemptive_resume(
    lambdas: Sequence[float],
    service_means: Sequence[float],
    service_second_moments: Sequence[float],
) -> PriorityBenchmarkMetrics:
    """M/G/1 preemptive-resume priority benchmark.

    ``effective_service`` is the completion time of a class-k job while all
    higher classes retain priority; ``queue_wait`` is the residual-work term.
    """
    lam, means, m2, rho, sigma = _priority_inputs(lambdas, service_means, service_second_moments)
    prev = np.concatenate(([0.0], sigma[:-1]))
    residual_prefix = np.cumsum(lam * m2 / 2.0)
    effective = means / (1.0 - prev)
    waits = residual_prefix / ((1.0 - prev) * (1.0 - sigma))
    response = waits + effective
    return PriorityBenchmarkMetrics(
        "M/G/1-preemptive-resume", tuple(lam), tuple(means), tuple(m2), tuple(rho), tuple(sigma),
        tuple(waits), tuple(response), tuple(effective), tuple(residual_prefix),
    )


def solve_kleinrock_aging(
    lambdas: Sequence[float],
    service_means: Sequence[float],
    service_second_moments: Sequence[float],
    alpha: float,
) -> PriorityBenchmarkMetrics:
    """Linear delay-dependent priority benchmark.

    ``alpha`` has units 1/sec in ``p_eff = p_base - alpha * delay``.  At
    ``alpha == 0`` this is exactly the static-priority Cobham result.  For
    positive alpha, the Kleinrock approximation is evaluated by repeatedly
    updating the class order at the mean delay, with FIFO tie-breaking.
    """
    if not math.isfinite(float(alpha)) or float(alpha) < 0.0:
        raise ValueError("alpha must be finite and >= 0")
    base = solve_cobham(lambdas, service_means, service_second_moments)
    if float(alpha) == 0.0:
        return PriorityBenchmarkMetrics(
            "M/G/1-aging", base.lambdas, base.service_means, base.service_second_moments,
            base.rho, base.cumulative_rho, base.queue_wait, base.response_time,
            base.effective_service, base.residual_work,
        )
    lam = np.asarray(base.lambdas); means = np.asarray(base.service_means); m2 = np.asarray(base.service_second_moments)
    rho = np.asarray(base.rho)
    waits = np.asarray(base.queue_wait, dtype=float)
    # Fixed-point Kleinrock approximation: order by the effective priority at
    # the current mean delay, retaining original class order for ties.
    for _ in range(100):
        order = sorted(range(len(lam)), key=lambda k: (-float(alpha) * waits[k], k))
        ranked = solve_cobham(lam[order], means[order], m2[order])
        new_waits = np.empty_like(waits)
        for j, k in enumerate(order):
            new_waits[k] = ranked.queue_wait[j]
        if np.max(np.abs(new_waits - waits)) < 1e-10:
            waits = new_waits
            break
        waits = 0.5 * waits + 0.5 * new_waits
    return PriorityBenchmarkMetrics(
        "M/G/1-aging", tuple(lam), tuple(means), tuple(m2), tuple(rho),
        tuple(np.cumsum(rho)), tuple(waits), tuple(waits + means), tuple(means),
        tuple(np.full(len(lam), float(np.dot(lam, m2) / 2.0))),
    )


def solve_mt_g_infinity(
    breaks_sec: Sequence[float],
    rates_per_sec: Sequence[float],
    service: DistConfig | DistributionSampler,
    grid_sec: Sequence[float],
) -> dict[str, Any]:
    """Compute ``m(t)=integral lambda(u) P(S>t-u) du`` on a supplied grid."""
    breaks = np.asarray(breaks_sec, dtype=float)
    rates = np.asarray(rates_per_sec, dtype=float)
    grid = np.asarray(grid_sec, dtype=float)
    if breaks.ndim != 1 or rates.ndim != 1 or len(breaks) != len(rates) + 1:
        raise ValueError("breaks_sec must have exactly one more item than rates_per_sec")
    if len(grid) == 0 or np.any(~np.isfinite(grid)) or np.any(np.diff(grid) < 0):
        raise ValueError("grid_sec must be a non-empty sorted finite sequence")
    if np.any(~np.isfinite(breaks)) or np.any(np.diff(breaks) <= 0) or np.any(rates < 0):
        raise ValueError("Invalid arrival profile")
    sampler = make_sampler(service) if isinstance(service, DistConfig) else service
    values: list[float] = []
    for t in grid:
        total = 0.0
        for a, b, rate in zip(breaks[:-1], breaks[1:], rates):
            lo, hi = float(a), min(float(b), float(t))
            if hi <= lo or rate == 0.0:
                continue
            # scipy quadrature is deterministic and supports all sampler wrappers.
            total += float(rate * integrate.quad(lambda u: max(0.0, 1.0 - float(sampler.cdf(float(t) - u))), lo, hi, epsabs=1e-9, epsrel=1e-8)[0])
        values.append(total)
    _trap_fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return {
        "model": "M_t/G/infinity",
        "grid_sec": tuple(float(x) for x in grid),
        "mean_occupied": tuple(values),
        "integral": float(_trap_fn(np.asarray(values), grid)) if len(grid) > 1 else 0.0,
        "breakpoints": tuple(float(x) for x in breaks),
    }


__all__ = [
    "ConfidenceInterval",
    "KolmogorovODEResult",
    "PriorityBenchmarkMetrics",
    "QueueBenchmarkMetrics",
    "arrivals_to_breaks",
    "compute_trace_bucket_metrics",
    "run_simple_simpy_resource",
    "solve_cobham",
    "solve_erlang_a",
    "solve_kleinrock_aging",
    "solve_mt_g_infinity",
    "solve_preemptive_resume",
    "solve_kolmogorov_ode",
    "solve_mg1",
    "solve_mm1",
    "solve_mmc",
    "solve_mmck",
    "staff_schedule_to_breaks",
    "student_t_ci",
]
