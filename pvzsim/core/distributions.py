"""Non-exponential operation duration distributions, wrappers, and effective moments.

Implements all families from ``DIST_FAMILIES`` (``pvzsim.model.config``):
- ``det``: deterministic point mass ``mean``
- ``exp``: exponential with ``scale = mean``
- ``gamma`` / ``erlang``: Gamma(k=1/scv, scale=mean*scv) or Erlang(k=params["k"])
- ``lognormal``: Lognormal parameterized via (mean, scv)
- ``h2``: 2-phase Hyperexponential with balanced means (SMO.md 2.2, scv >= 1)
- ``weibull``: Weibull with shape k fitted via ``scipy.optimize.brentq`` or params["k"]
- ``pert`` / ``triangular``: three-point (a, m, b) or symmetric (mean, scv) fallback
- ``normal_pos``: positive part max(0, Normal(mu, sd^2)) (or truncated mode)
- ``mix``: weighted mixture of component ``DistConfig`` specifications

Supports additive ``shift`` (X = shift + Y) and interval truncation
``[trunc_min, trunc_max]`` via exact inverse-CDF / conditional mixture reweighting,
with exact analytical or high-precision quadrature recalculation of effective
``(mean, scv, second_moment)``.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from scipy import integrate, optimize, special, stats

from pvzsim.model.config import DIST_FAMILIES, DistConfig

_ARRAY_NORM_MAX_U = np.nextafter(1.0, 0.0)
_TINY_POS = 1e-300


def _validate_finite(name: str, value: float) -> float:
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return val


def _validate_non_negative(name: str, value: float) -> float:
    val = _validate_finite(name, value)
    if val < 0.0:
        raise ValueError(f"{name} must be non-negative, got {val}")
    return val


def _normalize_size(size: int | tuple[int, ...] | None) -> tuple[int, ...] | None:
    if size is None:
        return None
    if isinstance(size, bool):
        raise TypeError("size must not be bool")
    if isinstance(size, (int, np.integer)):
        n = int(size)
        if n < 0:
            raise ValueError(f"size must be non-negative, got {n}")
        return (n,)
    if isinstance(size, tuple):
        dims = []
        for d in size:
            if isinstance(d, bool) or not isinstance(d, (int, np.integer)):
                raise TypeError(f"size tuple elements must be ints, got {d!r}")
            di = int(d)
            if di < 0:
                raise ValueError(f"size dimensions must be non-negative, got {di}")
            dims.append(di)
        return tuple(dims)
    raise TypeError(f"size must be int, tuple of ints, or None, got {type(size).__name__}")


def _moments_from_raw(mean: float, second_moment: float) -> tuple[float, float, float]:
    var = max(0.0, second_moment - mean * mean)
    if mean == 0.0:
        scv = 0.0 if var == 0.0 else float("inf")
    else:
        scv = var / (mean * mean)
    return float(mean), float(scv), float(second_moment)


def _solve_weibull_shape(scv: float) -> float:
    """Find Weibull shape k > 0 matching SCV = Gamma(1+2/k)/Gamma(1+1/k)^2 - 1."""
    if abs(scv - 1.0) <= 1e-14:
        return 1.0
    target = math.log1p(scv)

    def objective(k: float) -> float:
        return float(
            special.gammaln(1.0 + 2.0 / k)
            - 2.0 * special.gammaln(1.0 + 1.0 / k)
            - target
        )

    k_lo = 1.0
    k_hi = 1.0
    if scv > 1.0:
        while objective(k_lo) < 0.0:
            k_lo *= 0.5
            if k_lo < 1e-4:
                raise ValueError(f"Unable to bracket Weibull shape for scv={scv}")
    else:
        while objective(k_hi) > 0.0:
            k_hi *= 2.0
            if k_hi > 1e6:
                raise ValueError(f"Unable to bracket Weibull shape for scv={scv}")

    return float(optimize.brentq(objective, k_lo, k_hi, xtol=1e-12, rtol=1e-12))


def _resolve_three_point(cfg: DistConfig, *, gamma_pert: float = 4.0) -> tuple[float, float, float]:
    """Extract (a, m, b) for pert/triangular from three_point, params, or symmetric fallback."""
    tp = cfg.three_point
    params = cfg.params or {}
    if tp is None:
        if all(k in params for k in ("a", "m", "b")):
            tp = (float(params["a"]), float(params["m"]), float(params["b"]))
        elif all(k in params for k in ("min", "mode", "max")):
            tp = (float(params["min"]), float(params["mode"]), float(params["max"]))
        elif all(k in params for k in ("low", "mode", "high")):
            tp = (float(params["low"]), float(params["mode"]), float(params["high"]))

    if tp is not None:
        if len(tp) != 3:
            raise ValueError(f"three_point must have length 3, got {tp!r}")
        a = _validate_finite("three_point[0]", tp[0])
        m = _validate_finite("three_point[1]", tp[1])
        b = _validate_finite("three_point[2]", tp[2])
        if not (a <= m <= b):
            raise ValueError(f"three_point must satisfy a <= m <= b, got {(a, m, b)}")
        return a, m, b

    mean = _validate_non_negative("mean", cfg.mean)
    scv = _validate_non_negative("scv", cfg.scv)
    if mean == 0.0 or scv == 0.0:
        return mean, mean, mean

    factor = 6.0 if cfg.family == "triangular" else (gamma_pert + 3.0)
    half_width = mean * math.sqrt(factor * scv)
    if half_width > mean + 1e-12:
        raise ValueError(
            f"{cfg.family} requires three_point=(a, m, b) when scv={scv} exceeds "
            f"symmetric non-negative limit {1.0 / factor:.4f}"
        )
    half_width = min(half_width, mean)
    return mean - half_width, mean, mean + half_width


def _parse_mix_component(entry: Any) -> tuple[float, DistConfig]:
    """Parse one element of DistConfig.mix_components into (weight, DistConfig)."""
    if isinstance(entry, DistConfig):
        return 1.0, entry
    if not isinstance(entry, Mapping):
        raise TypeError(
            f"mix_components elements must be dict or DistConfig, got {type(entry).__name__}"
        )
    if "weight" in entry:
        if entry["weight"] is None:
            raise ValueError("Mixture component weight must not be None")
        weight = _validate_non_negative("weight", float(entry["weight"]))
    else:
        weight = 1.0

    if "dist" in entry and entry["dist"] is not None:
        raw_dist = entry["dist"]
        if isinstance(raw_dist, DistConfig):
            return weight, raw_dist
        if isinstance(raw_dist, Mapping):
            return weight, DistConfig.from_dict(raw_dist)
        raise TypeError(f"Component 'dist' must be DistConfig or dict, got {type(raw_dist).__name__}")

    cfg_dict = {k: v for k, v in entry.items() if k != "weight"}
    return weight, DistConfig.from_dict(cfg_dict)


class _BaseDist(ABC):
    """Internal unshifted, untruncated distribution primitive."""

    @abstractmethod
    def support_bounds(self) -> tuple[float, float]:
        """Return mathematical support [lo, hi] of base variable Y."""

    @abstractmethod
    def cdf(self, y: float | np.ndarray) -> float | np.ndarray:
        """Cumulative distribution function P(Y <= y)."""

    @abstractmethod
    def sf(self, y: float | np.ndarray) -> float | np.ndarray:
        """Survival function P(Y > y)."""

    @abstractmethod
    def pdf(self, y: float | np.ndarray) -> float | np.ndarray:
        """Probability density function (0 on point masses)."""

    @abstractmethod
    def ppf(self, q: float | np.ndarray) -> float | np.ndarray:
        """Inverse CDF for q in [0, 1]."""

    @abstractmethod
    def moments_in_interval(self, lo: float, hi: float) -> tuple[float, float, float]:
        """Return (prob_mass, E[Y | Y in [lo, hi]], E[Y^2 | Y in [lo, hi]])."""

    @abstractmethod
    def sample_in_interval(
        self,
        rng: np.random.Generator,
        lo: float,
        hi: float,
        shape: tuple[int, ...] | None,
    ) -> float | np.ndarray:
        """Sample Y conditioned on Y in [lo, hi]."""

    @abstractmethod
    def quantile_range(self, q_lo: float, q_hi: float) -> tuple[float, float]:
        """Return (q_lo-quantile, q_hi-quantile) for plotting."""


class _DeterministicBase(_BaseDist):
    """Point mass at a single finite value."""

    def __init__(self, value: float) -> None:
        self.value = _validate_finite("value", value)

    def support_bounds(self) -> tuple[float, float]:
        return self.value, self.value

    def cdf(self, y: float | np.ndarray) -> float | np.ndarray:
        arr = np.asarray(y, dtype=float)
        res = np.where(arr >= self.value, 1.0, 0.0)
        return float(res) if np.ndim(y) == 0 else res

    def sf(self, y: float | np.ndarray) -> float | np.ndarray:
        arr = np.asarray(y, dtype=float)
        res = np.where(arr < self.value, 1.0, 0.0)
        return float(res) if np.ndim(y) == 0 else res

    def pdf(self, y: float | np.ndarray) -> float | np.ndarray:
        arr = np.asarray(y, dtype=float)
        res = np.zeros_like(arr, dtype=float)
        return float(res) if np.ndim(y) == 0 else res

    def ppf(self, q: float | np.ndarray) -> float | np.ndarray:
        arr = np.asarray(q, dtype=float)
        res = np.full_like(arr, self.value, dtype=float)
        return float(res) if np.ndim(q) == 0 else res

    def moments_in_interval(self, lo: float, hi: float) -> tuple[float, float, float]:
        if lo <= self.value <= hi:
            return 1.0, self.value, self.value * self.value
        return 0.0, 0.0, 0.0

    def sample_in_interval(
        self,
        rng: np.random.Generator,
        lo: float,
        hi: float,
        shape: tuple[int, ...] | None,
    ) -> float | np.ndarray:
        if not (lo <= self.value <= hi):
            raise ValueError(
                f"Deterministic value {self.value} is outside truncation interval [{lo}, {hi}]"
            )
        if shape is None:
            return float(self.value)
        return np.full(shape, self.value, dtype=float)

    def quantile_range(self, q_lo: float, q_hi: float) -> tuple[float, float]:
        return self.value, self.value


class _ScipyContinuousBase(_BaseDist):
    """Unified wrapper for continuous scipy.stats distributions with exact moments."""

    def __init__(
        self,
        rv: Any,
        *,
        raw_mean: float,
        raw_m2: float,
        support_min: float,
        support_max: float,
        untruncated_sampler: Any,
        trunc_moments_fn: Any = None,
        kink_points: tuple[float, ...] = (),
    ) -> None:
        self.rv = rv
        self.raw_mean = float(raw_mean)
        self.raw_m2 = float(raw_m2)
        self.s_min = float(support_min)
        self.s_max = float(support_max)
        self._untruncated_sampler = untruncated_sampler
        self._trunc_moments_fn = trunc_moments_fn
        self._kink_points = kink_points

    def support_bounds(self) -> tuple[float, float]:
        return self.s_min, self.s_max

    def cdf(self, y: float | np.ndarray) -> float | np.ndarray:
        res = self.rv.cdf(y)
        return float(res) if np.ndim(y) == 0 else np.asarray(res, dtype=float)

    def sf(self, y: float | np.ndarray) -> float | np.ndarray:
        res = self.rv.sf(y)
        return float(res) if np.ndim(y) == 0 else np.asarray(res, dtype=float)

    def pdf(self, y: float | np.ndarray) -> float | np.ndarray:
        res = self.rv.pdf(y)
        return float(res) if np.ndim(y) == 0 else np.asarray(res, dtype=float)

    def ppf(self, q: float | np.ndarray) -> float | np.ndarray:
        res = self.rv.ppf(q)
        return float(res) if np.ndim(q) == 0 else np.asarray(res, dtype=float)

    def _interval_probs(self, lo: float, hi: float) -> tuple[float, float, float, bool]:
        if lo >= hi or hi <= self.s_min or lo >= self.s_max:
            return 0.0, 0.0, 0.0, False
        eff_lo = max(lo, self.s_min)
        eff_hi = min(hi, self.s_max)
        if eff_lo >= eff_hi:
            return 0.0, 0.0, 0.0, False

        p_lo = 0.0 if eff_lo <= self.s_min else float(self.rv.cdf(eff_lo))
        if p_lo <= 0.5:
            p_hi = 1.0 if eff_hi >= self.s_max else float(self.rv.cdf(eff_hi))
            mass = p_hi - p_lo
            return max(0.0, mass), p_lo, p_hi, False

        # Upper-tail evaluation via survival function prevents catastrophic cancellation
        s_lo = float(self.rv.sf(eff_lo))
        s_hi = 0.0 if eff_hi >= self.s_max else float(self.rv.sf(eff_hi))
        mass = s_lo - s_hi
        return max(0.0, mass), s_lo, s_hi, True

    def moments_in_interval(self, lo: float, hi: float) -> tuple[float, float, float]:
        if lo <= self.s_min and hi >= self.s_max:
            return 1.0, self.raw_mean, self.raw_m2

        mass, t1, t2, use_sf = self._interval_probs(lo, hi)
        if mass <= 0.0:
            return 0.0, 0.0, 0.0

        eff_lo = max(lo, self.s_min)
        eff_hi = min(hi, self.s_max)

        if self._trunc_moments_fn is not None:
            res = self._trunc_moments_fn(eff_lo, eff_hi, mass, t1, t2, use_sf)
            if res is not None:
                return float(mass), float(res[0]), float(res[1])

        pts = [p for p in self._kink_points if eff_lo < p < eff_hi] or None
        m1_num, _ = integrate.quad(
            lambda y: y * float(self.rv.pdf(y)),
            eff_lo,
            eff_hi,
            points=pts,
            epsabs=1e-12,
            epsrel=1e-10,
            limit=100,
        )
        m2_num, _ = integrate.quad(
            lambda y: (y * y) * float(self.rv.pdf(y)),
            eff_lo,
            eff_hi,
            points=pts,
            epsabs=1e-12,
            epsrel=1e-10,
            limit=100,
        )
        return float(mass), float(m1_num / mass), float(m2_num / mass)

    def sample_in_interval(
        self,
        rng: np.random.Generator,
        lo: float,
        hi: float,
        shape: tuple[int, ...] | None,
    ) -> float | np.ndarray:
        if lo <= self.s_min and hi >= self.s_max:
            if shape is None:
                return float(self._untruncated_sampler(rng, None))
            return np.asarray(self._untruncated_sampler(rng, shape), dtype=float)

        mass, t1, t2, use_sf = self._interval_probs(lo, hi)
        if mass <= 0.0 or not math.isfinite(mass):
            raise ValueError(f"Truncation interval [{lo}, {hi}] has zero probability mass")

        u = rng.uniform(0.0, 1.0) if shape is None else rng.uniform(0.0, 1.0, size=shape)
        if not use_sf:
            q = t1 + u * (t2 - t1)
            q = np.clip(q, 0.0, _ARRAY_NORM_MAX_U) if t2 >= 1.0 else np.clip(q, t1, t2)
            vals = self.rv.ppf(q)
        else:
            q_sf = t2 + u * (t1 - t2)
            q_sf = np.clip(q_sf, _TINY_POS, 1.0) if t2 <= 0.0 else np.clip(q_sf, t2, t1)
            vals = self.rv.isf(q_sf)

        eff_lo = max(lo, self.s_min)
        eff_hi = min(hi, self.s_max)
        vals = np.clip(vals, eff_lo, eff_hi)
        return float(vals) if shape is None else np.asarray(vals, dtype=float)

    def quantile_range(self, q_lo: float, q_hi: float) -> tuple[float, float]:
        return float(self.rv.ppf(q_lo)), float(self.rv.ppf(q_hi))


class _NormalPosBase(_BaseDist):
    """Positive part of Normal distribution: Y = max(0, Normal(mu, sd^2))."""

    def __init__(self, mu: float, sd: float) -> None:
        self.mu = _validate_finite("mu", mu)
        self.sd = _validate_non_negative("sd", sd)
        self._alpha = -self.mu / self.sd
        self._p0 = float(stats.norm.cdf(self._alpha))
        self._norm = stats.norm(loc=self.mu, scale=self.sd)

    def support_bounds(self) -> tuple[float, float]:
        return 0.0, math.inf

    def cdf(self, y: float | np.ndarray) -> float | np.ndarray:
        arr = np.asarray(y, dtype=float)
        res = np.where(arr < 0.0, 0.0, self._norm.cdf(arr))
        return float(res) if np.ndim(y) == 0 else res

    def sf(self, y: float | np.ndarray) -> float | np.ndarray:
        arr = np.asarray(y, dtype=float)
        res = np.where(arr < 0.0, 1.0, self._norm.sf(arr))
        return float(res) if np.ndim(y) == 0 else res

    def pdf(self, y: float | np.ndarray) -> float | np.ndarray:
        arr = np.asarray(y, dtype=float)
        res = np.where(arr > 0.0, self._norm.pdf(arr), 0.0)
        return float(res) if np.ndim(y) == 0 else res

    def ppf(self, q: float | np.ndarray) -> float | np.ndarray:
        arr = np.asarray(q, dtype=float)
        # Avoid norm.ppf(q <= p0) producing negative values before clipping
        safe_q = np.where(arr <= self._p0, 0.5, arr)
        raw = np.maximum(0.0, self._norm.ppf(safe_q))
        res = np.where(arr <= self._p0, 0.0, raw)
        return float(res) if np.ndim(q) == 0 else res

    def _cont_interval(self, lo: float, hi: float) -> tuple[float, float, float]:
        """Return (p_point_mass_0, p_cont, (c_lo, c_hi)) for [lo, hi]."""
        p0_in = self._p0 if (lo <= 0.0 <= hi) else 0.0
        c_lo = max(0.0, lo)
        c_hi = hi
        if c_hi <= c_lo:
            return p0_in, 0.0, (c_lo, c_lo)
        za = (c_lo - self.mu) / self.sd
        zb = math.inf if math.isinf(c_hi) else (c_hi - self.mu) / self.sd
        if za <= 0.0:
            p_cont = float(stats.norm.cdf(zb) - stats.norm.cdf(za))
        else:
            sb = 0.0 if math.isinf(zb) else float(stats.norm.sf(zb))
            p_cont = float(stats.norm.sf(za) - sb)
        return p0_in, max(0.0, p_cont), (c_lo, c_hi)

    def moments_in_interval(self, lo: float, hi: float) -> tuple[float, float, float]:
        if hi < 0.0 or lo > hi:
            return 0.0, 0.0, 0.0

        # Exact untruncated analytical formulas for max(0, N(mu, sd^2))
        if lo <= 0.0 and math.isinf(hi):
            p_pos = float(stats.norm.sf(self._alpha))
            phi_a = float(stats.norm.pdf(self._alpha))
            m1 = self.mu * p_pos + self.sd * phi_a
            m2 = (self.mu * self.mu + self.sd * self.sd) * p_pos + self.mu * self.sd * phi_a
            return 1.0, float(m1), float(m2)

        p0_in, p_cont, (c_lo, c_hi) = self._cont_interval(lo, hi)
        p_tot = p0_in + p_cont
        if p_tot <= 0.0:
            return 0.0, 0.0, 0.0
        if p_cont <= 0.0:
            return float(p_tot), 0.0, 0.0

        za = (c_lo - self.mu) / self.sd
        zb = math.inf if math.isinf(c_hi) else (c_hi - self.mu) / self.sd
        m_c, var_c = stats.truncnorm.stats(za, zb, loc=self.mu, scale=self.sd, moments="mv")
        m_c_f = float(m_c)
        m2_c_f = float(var_c) + m_c_f * m_c_f
        w_cont = p_cont / p_tot
        return float(p_tot), float(w_cont * m_c_f), float(w_cont * m2_c_f)

    def sample_in_interval(
        self,
        rng: np.random.Generator,
        lo: float,
        hi: float,
        shape: tuple[int, ...] | None,
    ) -> float | np.ndarray:
        if lo <= 0.0 and math.isinf(hi):
            raw = rng.normal(loc=self.mu, scale=self.sd, size=shape)
            res = np.maximum(0.0, raw)
            return float(res) if shape is None else np.asarray(res, dtype=float)

        p0_in, p_cont, (c_lo, c_hi) = self._cont_interval(lo, hi)
        p_tot = p0_in + p_cont
        if p_tot <= 0.0:
            raise ValueError(f"Truncation interval [{lo}, {hi}] has zero probability mass")
        if p_cont <= 0.0:
            return 0.0 if shape is None else np.zeros(shape, dtype=float)

        u = rng.uniform(0.0, 1.0) if shape is None else rng.uniform(0.0, 1.0, size=shape)
        if p0_in > 0.0:
            p0_frac = p0_in / p_tot
            u_cont = (u - p0_frac) / (1.0 - p0_frac)
        else:
            u_cont = u

        za = (c_lo - self.mu) / self.sd
        zb = math.inf if math.isinf(c_hi) else (c_hi - self.mu) / self.sd
        if za <= 0.0:
            pa = float(stats.norm.cdf(za))
            pb = 1.0 if math.isinf(zb) else float(stats.norm.cdf(zb))
            q = pa + np.clip(u_cont, 0.0, 1.0) * (pb - pa)
            q = np.clip(q, 0.0, _ARRAY_NORM_MAX_U) if pb >= 1.0 else np.clip(q, pa, pb)
            cont_vals = self.mu + self.sd * stats.norm.ppf(q)
        else:
            sa = float(stats.norm.sf(za))
            sb = 0.0 if math.isinf(zb) else float(stats.norm.sf(zb))
            q_sf = sb + np.clip(u_cont, 0.0, 1.0) * (sa - sb)
            q_sf = np.clip(q_sf, _TINY_POS, 1.0) if sb <= 0.0 else np.clip(q_sf, sb, sa)
            cont_vals = self.mu + self.sd * stats.norm.isf(q_sf)

        cont_vals = np.clip(cont_vals, c_lo, c_hi)
        if p0_in > 0.0:
            vals = np.where(u <= p0_in / p_tot, 0.0, cont_vals)
        else:
            vals = cont_vals
        return float(vals) if shape is None else np.asarray(vals, dtype=float)

    def quantile_range(self, q_lo: float, q_hi: float) -> tuple[float, float]:
        return float(self.ppf(q_lo)), float(self.ppf(q_hi))


class _WrappedSampler:
    """Internal shifted and interval-truncated wrapper around any _BaseDist or _MixtureBase."""

    def __init__(
        self,
        base: _BaseDist | _MixtureBase,
        *,
        shift: float = 0.0,
        trunc_min: float | None = None,
        trunc_max: float | None = None,
    ) -> None:
        self.base = base
        self.shift = _validate_finite("shift", shift)
        self.trunc_min = None if trunc_min is None else _validate_finite("trunc_min", trunc_min)
        self.trunc_max = None if trunc_max is None else _validate_finite("trunc_max", trunc_max)

        if (
            self.trunc_min is not None
            and self.trunc_max is not None
            and self.trunc_min > self.trunc_max
        ):
            raise ValueError(
                f"trunc_min ({self.trunc_min}) must be <= trunc_max ({self.trunc_max})"
            )

        self._lo_y = -math.inf if self.trunc_min is None else (self.trunc_min - self.shift)
        self._hi_y = math.inf if self.trunc_max is None else (self.trunc_max - self.shift)

        mass, m1_y, m2_y = self.base.moments_in_interval(self._lo_y, self._hi_y)
        if mass <= 0.0 or not math.isfinite(mass):
            raise ValueError(
                f"Truncation interval [{self.trunc_min}, {self.trunc_max}] has zero probability mass"
            )
        self._trunc_mass = float(mass)
        s = self.shift
        eff_mean = s + m1_y
        eff_m2 = s * s + 2.0 * s * m1_y + m2_y
        self._eff_moments = _moments_from_raw(eff_mean, eff_m2)

    def effective_moments(self) -> tuple[float, float, float]:
        return self._eff_moments

    def support_bounds(self) -> tuple[float, float]:
        b_lo, b_hi = self.base.support_bounds()
        s_lo = b_lo + self.shift
        s_hi = b_hi + self.shift
        if self.trunc_min is not None:
            s_lo = max(s_lo, self.trunc_min)
        if self.trunc_max is not None:
            s_hi = min(s_hi, self.trunc_max)
        return s_lo, s_hi

    def cdf(self, x: float | np.ndarray) -> float | np.ndarray:
        arr = np.asarray(x, dtype=float)
        y = arr - self.shift
        if self.trunc_min is None and self.trunc_max is None:
            res = self.base.cdf(y)
            return float(res) if np.ndim(x) == 0 else np.asarray(res, dtype=float)

        base_lo_cdf = 0.0 if math.isinf(self._lo_y) else float(self.base.cdf(self._lo_y))
        # Ensure exact 0 at left of trunc_min (for continuous; for point mass at trunc_min handled below)
        if self.trunc_min is not None and isinstance(self.base, _DeterministicBase):
            res = np.where(arr >= self.base.value + self.shift, 1.0, 0.0)
            return float(res) if np.ndim(x) == 0 else res

        if self.trunc_min is not None and isinstance(self.base, _NormalPosBase):
            # Point mass at y=0 if 0 == _lo_y means cdf jumps at trunc_min
            if self._lo_y == 0.0:
                base_lo_cdf = 0.0
            elif self._lo_y < 0.0:
                base_lo_cdf = 0.0
            else:
                base_lo_cdf = float(self.base.cdf(self._lo_y))

        raw_cdf = np.asarray(self.base.cdf(y), dtype=float)
        cond_cdf = np.clip((raw_cdf - base_lo_cdf) / self._trunc_mass, 0.0, 1.0)
        if self.trunc_min is not None:
            cond_cdf = np.where(arr < self.trunc_min, 0.0, cond_cdf)
        if self.trunc_max is not None:
            cond_cdf = np.where(arr >= self.trunc_max, 1.0, cond_cdf)
        return float(cond_cdf) if np.ndim(x) == 0 else cond_cdf

    def pdf(self, x: float | np.ndarray) -> float | np.ndarray:
        arr = np.asarray(x, dtype=float)
        y = arr - self.shift
        raw_pdf = np.asarray(self.base.pdf(y), dtype=float) / self._trunc_mass
        if self.trunc_min is not None:
            raw_pdf = np.where(arr < self.trunc_min, 0.0, raw_pdf)
        if self.trunc_max is not None:
            raw_pdf = np.where(arr > self.trunc_max, 0.0, raw_pdf)
        return float(raw_pdf) if np.ndim(x) == 0 else raw_pdf

    def ppf(self, q: float | np.ndarray) -> float | np.ndarray:
        arr = np.asarray(q, dtype=float)
        if np.any((arr < 0.0) | (arr > 1.0)):
            raise ValueError("Quantile q must be in [0, 1]")
        if self.trunc_min is None and self.trunc_max is None:
            res = self.shift + np.asarray(self.base.ppf(arr), dtype=float)
            return float(res) if np.ndim(q) == 0 else res

        def _scalar_ppf(qi: float) -> float:
            if qi <= 0.0:
                return self.support_bounds()[0]
            if qi >= 1.0:
                return self.support_bounds()[1]
            lo_s, hi_s = self.support_bounds()
            if lo_s == hi_s:
                return lo_s
            if math.isinf(hi_s):
                # Expand upper bound via base ppf or doubling
                q_lo_y, q_hi_y = self.base.quantile_range(0.001, 0.999)
                hi_s = max(lo_s + 1.0, self.shift + q_hi_y)
                while float(self.cdf(hi_s)) < qi:
                    hi_s = lo_s + 2.0 * (hi_s - lo_s)
            if math.isinf(lo_s):
                lo_s = min(hi_s - 1.0, self.shift)
                while float(self.cdf(lo_s)) > qi:
                    lo_s = hi_s - 2.0 * (hi_s - lo_s)
            return float(optimize.brentq(lambda x: float(self.cdf(x)) - qi, lo_s, hi_s, xtol=1e-10))

        if np.ndim(q) == 0:
            return _scalar_ppf(float(q))
        flat = np.array([_scalar_ppf(float(v)) for v in arr.ravel()], dtype=float)
        return flat.reshape(arr.shape)

    def moments_in_interval(self, lo: float, hi: float) -> tuple[float, float, float]:
        """Moments of THIS wrapped variable X conditioned on X in [lo, hi]."""
        eff_lo_x = lo if self.trunc_min is None else max(lo, self.trunc_min)
        eff_hi_x = hi if self.trunc_max is None else min(hi, self.trunc_max)
        if eff_lo_x > eff_hi_x:
            return 0.0, 0.0, 0.0
        lo_y = eff_lo_x - self.shift
        hi_y = eff_hi_x - self.shift
        sub_mass, m1_y, m2_y = self.base.moments_in_interval(lo_y, hi_y)
        cond_prob = min(1.0, sub_mass / self._trunc_mass)
        if cond_prob <= 0.0:
            return 0.0, 0.0, 0.0
        s = self.shift
        m1_x = s + m1_y
        m2_x = s * s + 2.0 * s * m1_y + m2_y
        return float(cond_prob), float(m1_x), float(m2_x)

    def sample_in_interval(
        self,
        rng: np.random.Generator,
        lo: float,
        hi: float,
        shape: tuple[int, ...] | None,
    ) -> float | np.ndarray:
        eff_lo_x = lo if self.trunc_min is None else max(lo, self.trunc_min)
        eff_hi_x = hi if self.trunc_max is None else min(hi, self.trunc_max)
        lo_y = eff_lo_x - self.shift
        hi_y = eff_hi_x - self.shift
        y_vals = self.base.sample_in_interval(rng, lo_y, hi_y, shape)
        if shape is None:
            return float(self.shift + float(y_vals))
        return self.shift + np.asarray(y_vals, dtype=float)

    def sample(
        self,
        rng: np.random.Generator,
        size: int | tuple[int, ...] | None = None,
    ) -> float | np.ndarray:
        shape = _normalize_size(size)
        if shape is not None and math.prod(shape) == 0:
            return np.empty(shape, dtype=float)
        y_vals = self.base.sample_in_interval(rng, self._lo_y, self._hi_y, shape)
        if shape is None:
            return float(self.shift + float(y_vals))
        return self.shift + np.asarray(y_vals, dtype=float)

    def quantile_range(self, q_lo: float = 0.001, q_hi: float = 0.995) -> tuple[float, float]:
        if self.trunc_min is None and self.trunc_max is None:
            y_lo, y_hi = self.base.quantile_range(q_lo, q_hi)
            return self.shift + y_lo, self.shift + y_hi
        s_lo, s_hi = self.support_bounds()
        x_lo = s_lo if self.trunc_min is not None else self.ppf(q_lo)
        x_hi = s_hi if self.trunc_max is not None else self.ppf(q_hi)
        return float(x_lo), float(x_hi)


class _MixtureBase:
    """Weighted mixture of component _WrappedSampler instances (used for mix and H2)."""

    def __init__(
        self,
        weights: Sequence[float],
        components: Sequence[_WrappedSampler],
    ) -> None:
        if not components or len(weights) != len(components):
            raise ValueError("Mixture requires non-empty matching weights and components")
        w_arr = np.asarray(weights, dtype=float)
        if np.any(~np.isfinite(w_arr)) or np.any(w_arr < 0.0):
            raise ValueError("Mixture weights must be finite and non-negative")
        total = float(np.sum(w_arr))
        if total <= 0.0:
            raise ValueError("Sum of mixture weights must be positive")
        # Keep only strictly positive weight components
        active = [(float(w / total), c) for w, c in zip(w_arr, components) if w > 0.0]
        self.weights = tuple(w for w, _ in active)
        self.components = tuple(c for _, c in active)

    def support_bounds(self) -> tuple[float, float]:
        bounds = [c.support_bounds() for c in self.components]
        return min(b[0] for b in bounds), max(b[1] for b in bounds)

    def cdf(self, y: float | np.ndarray) -> float | np.ndarray:
        arr = np.asarray(y, dtype=float)
        acc = np.zeros_like(arr, dtype=float)
        for w, comp in zip(self.weights, self.components):
            acc = acc + w * np.asarray(comp.cdf(arr), dtype=float)
        return float(acc) if np.ndim(y) == 0 else acc

    def sf(self, y: float | np.ndarray) -> float | np.ndarray:
        return 1.0 - self.cdf(y)

    def pdf(self, y: float | np.ndarray) -> float | np.ndarray:
        arr = np.asarray(y, dtype=float)
        acc = np.zeros_like(arr, dtype=float)
        for w, comp in zip(self.weights, self.components):
            acc = acc + w * np.asarray(comp.pdf(arr), dtype=float)
        return float(acc) if np.ndim(y) == 0 else acc

    def ppf(self, q: float | np.ndarray) -> float | np.ndarray:
        arr = np.asarray(q, dtype=float)
        if np.any((arr < 0.0) | (arr > 1.0)):
            raise ValueError("Quantile q must be in [0, 1]")

        def _scalar_ppf(qi: float) -> float:
            s_lo, s_hi = self.support_bounds()
            if qi <= 0.0:
                return s_lo
            if qi >= 1.0:
                return s_hi
            if s_lo == s_hi:
                return s_lo
            q_lo_g, q_hi_g = self.quantile_range(0.001, 0.999)
            lo = s_lo if math.isfinite(s_lo) else min(q_lo_g, q_hi_g - 1.0)
            hi = s_hi if math.isfinite(s_hi) else max(q_hi_g, lo + 1.0)
            while float(self.cdf(lo)) > qi:
                lo = hi - 2.0 * (hi - lo)
            while float(self.cdf(hi)) < qi:
                hi = lo + 2.0 * (hi - lo)
            return float(optimize.brentq(lambda x: float(self.cdf(x)) - qi, lo, hi, xtol=1e-10))

        if np.ndim(q) == 0:
            return _scalar_ppf(float(q))
        flat = np.array([_scalar_ppf(float(v)) for v in arr.ravel()], dtype=float)
        return flat.reshape(arr.shape)

    def _conditional_weights(self, lo: float, hi: float) -> tuple[float, list[tuple[float, _WrappedSampler, float, float]]]:
        total_mass = 0.0
        entries: list[tuple[float, _WrappedSampler, float, float]] = []
        for w, comp in zip(self.weights, self.components):
            p_i, m1_i, m2_i = comp.moments_in_interval(lo, hi)
            if p_i > 0.0:
                wp = w * p_i
                total_mass += wp
                entries.append((wp, comp, m1_i, m2_i))
        return total_mass, entries

    def moments_in_interval(self, lo: float, hi: float) -> tuple[float, float, float]:
        total_mass, entries = self._conditional_weights(lo, hi)
        if total_mass <= 0.0:
            return 0.0, 0.0, 0.0
        m1 = sum((wp / total_mass) * m1_i for wp, _, m1_i, _ in entries)
        m2 = sum((wp / total_mass) * m2_i for wp, _, _, m2_i in entries)
        return float(total_mass), float(m1), float(m2)

    def sample_in_interval(
        self,
        rng: np.random.Generator,
        lo: float,
        hi: float,
        shape: tuple[int, ...] | None,
    ) -> float | np.ndarray:
        total_mass, entries = self._conditional_weights(lo, hi)
        if total_mass <= 0.0:
            raise ValueError(f"Truncation interval [{lo}, {hi}] has zero probability mass")

        probs = np.array([wp / total_mass for wp, _, _, _ in entries], dtype=float)
        probs /= float(np.sum(probs))
        comps = [comp for _, comp, _, _ in entries]

        if len(comps) == 1:
            return comps[0].sample_in_interval(rng, lo, hi, shape)

        if shape is None:
            idx = int(rng.choice(len(comps), p=probs))
            return float(comps[idx].sample_in_interval(rng, lo, hi, None))

        n_total = math.prod(shape)
        if n_total == 0:
            return np.empty(shape, dtype=float)
        chosen = rng.choice(len(comps), size=n_total, p=probs)
        out = np.empty(n_total, dtype=float)
        for i, comp in enumerate(comps):
            mask = chosen == i
            cnt = int(np.sum(mask))
            if cnt > 0:
                out[mask] = comp.sample_in_interval(rng, lo, hi, (cnt,))
        return out.reshape(shape)

    def quantile_range(self, q_lo: float, q_hi: float) -> tuple[float, float]:
        ranges = [c.quantile_range(q_lo, q_hi) for c in self.components]
        return min(r[0] for r in ranges), max(r[1] for r in ranges)


# ---------------------------------------------------------------------------
# Analytical truncated-moment helpers for continuous scipy families
# ---------------------------------------------------------------------------


def _exp_trunc_moments(
    scale: float,
    lo: float,
    hi: float,
    _mass: float,
    _t1: float,
    _t2: float,
    _use_sf: bool,
) -> tuple[float, float]:
    """Memoryless exact moments of Exp(scale) conditioned on [lo, hi]."""
    lam = 1.0 / scale
    if math.isinf(hi):
        e_z = scale
        e_z2 = 2.0 * scale * scale
    else:
        delta = hi - lo
        x = lam * delta
        if x < 1e-6:
            # Taylor expansion of truncated Exp on [0, delta] as x -> 0: uniform on [0, delta]
            e_z = 0.5 * delta * (1.0 - x / 6.0)
            e_z2 = (delta * delta / 3.0) * (1.0 - x / 4.0)
        else:
            p0 = -math.expm1(-x)
            ex = math.exp(-x)
            e_z = scale - delta * ex / p0
            e_z2 = 2.0 * scale * scale - (delta * delta + 2.0 * delta * scale) * ex / p0
    m1 = lo + e_z
    m2 = lo * lo + 2.0 * lo * e_z + e_z2
    return m1, m2


def _gamma_trunc_moments(
    k: float,
    scale: float,
    lo: float,
    hi: float,
    mass: float,
    _t1: float,
    _t2: float,
    use_sf: bool,
) -> tuple[float, float]:
    if not use_sf:
        p1_hi = 1.0 if math.isinf(hi) else float(stats.gamma.cdf(hi, a=k + 1.0, scale=scale))
        p1_lo = 0.0 if lo <= 0.0 else float(stats.gamma.cdf(lo, a=k + 1.0, scale=scale))
        p2_hi = 1.0 if math.isinf(hi) else float(stats.gamma.cdf(hi, a=k + 2.0, scale=scale))
        p2_lo = 0.0 if lo <= 0.0 else float(stats.gamma.cdf(lo, a=k + 2.0, scale=scale))
        d1 = p1_hi - p1_lo
        d2 = p2_hi - p2_lo
    else:
        s1_lo = float(stats.gamma.sf(lo, a=k + 1.0, scale=scale))
        s1_hi = 0.0 if math.isinf(hi) else float(stats.gamma.sf(hi, a=k + 1.0, scale=scale))
        s2_lo = float(stats.gamma.sf(lo, a=k + 2.0, scale=scale))
        s2_hi = 0.0 if math.isinf(hi) else float(stats.gamma.sf(hi, a=k + 2.0, scale=scale))
        d1 = s1_lo - s1_hi
        d2 = s2_lo - s2_hi

    m1 = k * scale * d1 / mass
    m2 = k * (k + 1.0) * scale * scale * d2 / mass
    return m1, m2


def _lognorm_trunc_moments(
    mu: float,
    sigma: float,
    lo: float,
    hi: float,
    mass: float,
    _t1: float,
    _t2: float,
    _use_sf: bool,
) -> tuple[float, float]:
    za = -math.inf if lo <= 0.0 else (math.log(lo) - mu) / sigma
    zb = math.inf if math.isinf(hi) else (math.log(hi) - mu) / sigma

    def _norm_diff(a_z: float, b_z: float) -> float:
        if a_z <= 0.0:
            pa = 0.0 if math.isinf(a_z) else float(stats.norm.cdf(a_z))
            pb = 1.0 if math.isinf(b_z) else float(stats.norm.cdf(b_z))
            return pb - pa
        sa = float(stats.norm.sf(a_z))
        sb = 0.0 if math.isinf(b_z) else float(stats.norm.sf(b_z))
        return sa - sb

    d1 = _norm_diff(za - sigma, zb - sigma)
    d2 = _norm_diff(za - 2.0 * sigma, zb - 2.0 * sigma)
    m1 = math.exp(mu + 0.5 * sigma * sigma) * d1 / mass
    m2 = math.exp(2.0 * mu + 2.0 * sigma * sigma) * d2 / mass
    return m1, m2


def _weibull_trunc_moments(
    k: float,
    scale: float,
    lo: float,
    hi: float,
    mass: float,
    _t1: float,
    _t2: float,
    use_sf: bool,
) -> tuple[float, float] | None:
    if 1.0 + 2.0 / k > 170.0:
        return None
    ta = 0.0 if lo <= 0.0 else (lo / scale) ** k
    tb = math.inf if math.isinf(hi) else (hi / scale) ** k

    def _gamma_inc_diff(s_param: float) -> float:
        if not use_sf:
            pa = 0.0 if ta == 0.0 else float(special.gammainc(s_param, ta))
            pb = 1.0 if math.isinf(tb) else float(special.gammainc(s_param, tb))
            return pb - pa
        sa = float(special.gammaincc(s_param, ta))
        sb = 0.0 if math.isinf(tb) else float(special.gammaincc(s_param, tb))
        return sa - sb

    d1 = _gamma_inc_diff(1.0 + 1.0 / k)
    d2 = _gamma_inc_diff(1.0 + 2.0 / k)
    m1 = scale * math.gamma(1.0 + 1.0 / k) * d1 / mass
    m2 = (scale * scale) * math.gamma(1.0 + 2.0 / k) * d2 / mass
    return m1, m2


def _pert_trunc_moments(
    a0: float,
    b0: float,
    alpha: float,
    beta: float,
    lo: float,
    hi: float,
    mass: float,
    _t1: float,
    _t2: float,
    _use_sf: bool,
) -> tuple[float, float]:
    width = b0 - a0
    ua = np.clip((lo - a0) / width, 0.0, 1.0)
    ub = np.clip((hi - a0) / width, 0.0, 1.0)
    ab = alpha + beta
    eb = (alpha / ab) * float(
        special.betainc(alpha + 1.0, beta, ub) - special.betainc(alpha + 1.0, beta, ua)
    ) / mass
    eb2 = (alpha * (alpha + 1.0) / (ab * (ab + 1.0))) * float(
        special.betainc(alpha + 2.0, beta, ub) - special.betainc(alpha + 2.0, beta, ua)
    ) / mass
    m1 = a0 + width * eb
    m2 = a0 * a0 + 2.0 * a0 * width * eb + width * width * eb2
    return m1, m2


def _build_base(cfg: DistConfig) -> _BaseDist | _MixtureBase:
    family = cfg.family
    if family not in DIST_FAMILIES:
        raise ValueError(f"Unknown distribution family {family!r}; expected one of {DIST_FAMILIES}")

    mean = _validate_non_negative("mean", cfg.mean)
    scv = _validate_non_negative("scv", cfg.scv)
    params = cfg.params or {}

    if family == "det":
        return _DeterministicBase(mean)

    if family == "exp":
        if mean == 0.0:
            return _DeterministicBase(0.0)
        rv = stats.expon(scale=mean)
        return _ScipyContinuousBase(
            rv,
            raw_mean=mean,
            raw_m2=2.0 * mean * mean,
            support_min=0.0,
            support_max=math.inf,
            untruncated_sampler=lambda rng, sz, m=mean: rng.exponential(scale=m, size=sz),
            trunc_moments_fn=lambda lo, hi, mass, t1, t2, sf, s=mean: _exp_trunc_moments(
                s, lo, hi, mass, t1, t2, sf
            ),
        )

    if family in ("gamma", "erlang"):
        if mean == 0.0:
            return _DeterministicBase(0.0)
        if family == "erlang" and "k" in params and params["k"] is not None:
            raw_k = params["k"]
            if isinstance(raw_k, bool) or not isinstance(raw_k, (int, float, np.number)):
                raise ValueError(f"erlang params['k'] must be a positive integer, got {raw_k!r}")
            k_float = float(raw_k)
            if not math.isfinite(k_float) or k_float < 1.0 or not float(k_float).is_integer():
                raise ValueError(f"erlang params['k'] must be a positive integer >= 1, got {raw_k!r}")
            k = float(int(k_float))
            eff_scv = 1.0 / k
            scale = mean / k
        else:
            if scv == 0.0:
                return _DeterministicBase(mean)
            k = 1.0 / scv
            scale = mean * scv
            eff_scv = scv
        rv = stats.gamma(a=k, scale=scale)
        raw_m2 = mean * mean * (1.0 + eff_scv)
        return _ScipyContinuousBase(
            rv,
            raw_mean=mean,
            raw_m2=raw_m2,
            support_min=0.0,
            support_max=math.inf,
            untruncated_sampler=lambda rng, sz, sh=k, sc=scale: rng.gamma(shape=sh, scale=sc, size=sz),
            trunc_moments_fn=lambda lo, hi, mass, t1, t2, sf, sh=k, sc=scale: _gamma_trunc_moments(
                sh, sc, lo, hi, mass, t1, t2, sf
            ),
        )

    if family == "lognormal":
        if mean == 0.0:
            return _DeterministicBase(0.0)
        if scv == 0.0:
            return _DeterministicBase(mean)
        sigma2 = math.log1p(scv)
        sigma = math.sqrt(sigma2)
        mu = math.log(mean) - 0.5 * sigma2
        rv = stats.lognorm(s=sigma, scale=math.exp(mu))
        raw_m2 = mean * mean * (1.0 + scv)
        return _ScipyContinuousBase(
            rv,
            raw_mean=mean,
            raw_m2=raw_m2,
            support_min=0.0,
            support_max=math.inf,
            untruncated_sampler=lambda rng, sz, m=mu, s=sigma: rng.lognormal(mean=m, sigma=s, size=sz),
            trunc_moments_fn=lambda lo, hi, mass, t1, t2, sf, m=mu, s=sigma: _lognorm_trunc_moments(
                m, s, lo, hi, mass, t1, t2, sf
            ),
        )

    if family == "h2":
        if scv < 1.0:
            raise ValueError(f"Hyperexponential h2 requires scv >= 1.0, got {scv}")
        if mean == 0.0:
            return _DeterministicBase(0.0)
        if scv == 1.0:
            return _build_base(DistConfig(family="exp", mean=mean, scv=1.0))
        p1 = 0.5 * (1.0 + math.sqrt((scv - 1.0) / (scv + 1.0)))
        p2 = 1.0 - p1
        scale1 = mean / (2.0 * p1)
        scale2 = mean / (2.0 * p2)
        c1 = _WrappedSampler(_build_base(DistConfig(family="exp", mean=scale1, scv=1.0)))
        c2 = _WrappedSampler(_build_base(DistConfig(family="exp", mean=scale2, scv=1.0)))
        return _MixtureBase((p1, p2), (c1, c2))

    if family == "weibull":
        if mean == 0.0:
            return _DeterministicBase(0.0)
        if "k" in params and params["k"] is not None:
            k = _validate_finite("weibull params['k']", float(params["k"]))
            if k <= 0.0:
                raise ValueError(f"weibull params['k'] must be > 0, got {k}")
        else:
            if scv == 0.0:
                return _DeterministicBase(mean)
            k = _solve_weibull_shape(scv)
        scale = mean / math.exp(float(special.gammaln(1.0 + 1.0 / k)))
        eff_scv = math.exp(
            float(special.gammaln(1.0 + 2.0 / k) - 2.0 * special.gammaln(1.0 + 1.0 / k))
        ) - 1.0
        rv = stats.weibull_min(c=k, scale=scale)
        raw_m2 = mean * mean * (1.0 + eff_scv)
        return _ScipyContinuousBase(
            rv,
            raw_mean=mean,
            raw_m2=raw_m2,
            support_min=0.0,
            support_max=math.inf,
            untruncated_sampler=lambda rng, sz, sh=k, sc=scale: sc * rng.weibull(sh, size=sz),
            trunc_moments_fn=lambda lo, hi, mass, t1, t2, sf, sh=k, sc=scale: _weibull_trunc_moments(
                sh, sc, lo, hi, mass, t1, t2, sf
            ),
        )

    if family == "triangular":
        a0, m0, b0 = _resolve_three_point(cfg)
        if a0 == b0:
            return _DeterministicBase(a0)
        c_shape = (m0 - a0) / (b0 - a0)
        rv = stats.triang(c=c_shape, loc=a0, scale=b0 - a0)
        raw_mean = (a0 + m0 + b0) / 3.0
        raw_var = (a0 * a0 + m0 * m0 + b0 * b0 - a0 * m0 - a0 * b0 - m0 * b0) / 18.0
        raw_m2 = raw_mean * raw_mean + raw_var
        return _ScipyContinuousBase(
            rv,
            raw_mean=raw_mean,
            raw_m2=raw_m2,
            support_min=a0,
            support_max=b0,
            untruncated_sampler=lambda rng, sz, a=a0, m=m0, b=b0: rng.triangular(
                left=a, mode=m, right=b, size=sz
            ),
            kink_points=(m0,),
        )

    if family == "pert":
        gamma_pert = float(params.get("gamma", params.get("shape", 4.0)))
        gamma_pert = _validate_finite("pert gamma", gamma_pert)
        if gamma_pert <= 0.0:
            raise ValueError(f"pert gamma shape must be > 0, got {gamma_pert}")
        a0, m0, b0 = _resolve_three_point(cfg, gamma_pert=gamma_pert)
        if a0 == b0:
            return _DeterministicBase(a0)
        width = b0 - a0
        alpha = 1.0 + gamma_pert * (m0 - a0) / width
        beta = 1.0 + gamma_pert * (b0 - m0) / width
        rv = stats.beta(a=alpha, b=beta, loc=a0, scale=width)
        raw_mean = (a0 + gamma_pert * m0 + b0) / (gamma_pert + 2.0)
        raw_var = (raw_mean - a0) * (b0 - raw_mean) / (gamma_pert + 3.0)
        raw_m2 = raw_mean * raw_mean + raw_var
        return _ScipyContinuousBase(
            rv,
            raw_mean=raw_mean,
            raw_m2=raw_m2,
            support_min=a0,
            support_max=b0,
            untruncated_sampler=lambda rng, sz, a=a0, w=width, al=alpha, be=beta: a
            + w * rng.beta(al, be, size=sz),
            trunc_moments_fn=lambda lo, hi, mass, t1, t2, sf, a=a0, b=b0, al=alpha, be=beta: _pert_trunc_moments(
                a, b, al, be, lo, hi, mass, t1, t2, sf
            ),
        )

    if family == "normal_pos":
        mu = _validate_finite("mu", float(params["mu"])) if params.get("mu") is not None else mean
        if params.get("sd") is not None:
            sd = _validate_non_negative("sd", float(params["sd"]))
        elif params.get("sigma") is not None:
            sd = _validate_non_negative("sigma", float(params["sigma"]))
        else:
            sd = mean * math.sqrt(scv)

        if sd == 0.0:
            return _DeterministicBase(max(0.0, mu))

        if params.get("mode") == "truncated":
            # Truncated Normal on [0, inf)
            norm_base = _ScipyContinuousBase(
                stats.norm(loc=mu, scale=sd),
                raw_mean=mu,
                raw_m2=mu * mu + sd * sd,
                support_min=-math.inf,
                support_max=math.inf,
                untruncated_sampler=lambda rng, sz, m=mu, s=sd: rng.normal(loc=m, scale=s, size=sz),
                trunc_moments_fn=lambda lo, hi, mass, _t1, _t2, _sf, m=mu, s=sd: (
                    lambda st: (float(st[0]), float(st[1]) + float(st[0]) ** 2)
                )(
                    stats.truncnorm.stats(
                        (lo - m) / s,
                        math.inf if math.isinf(hi) else (hi - m) / s,
                        loc=m,
                        scale=s,
                        moments="mv",
                    )
                ),
            )
            wrapped_tn = _WrappedSampler(norm_base, shift=0.0, trunc_min=0.0, trunc_max=None)
            return _MixtureBase((1.0,), (wrapped_tn,))

        return _NormalPosBase(mu=mu, sd=sd)

    if family == "mix":
        raw_comps = cfg.mix_components
        if not raw_comps:
            raise ValueError("mix distribution requires non-empty mix_components")
        weights: list[float] = []
        samplers: list[_WrappedSampler] = []
        for entry in raw_comps:
            w, comp_cfg = _parse_mix_component(entry)
            weights.append(w)
            samplers.append(_build_wrapped(comp_cfg))
        return _MixtureBase(weights, samplers)

    raise ValueError(f"Unsupported distribution family: {family!r}")


def _build_wrapped(cfg: DistConfig) -> _WrappedSampler:
    base = _build_base(cfg)
    return _WrappedSampler(
        base,
        shift=cfg.shift,
        trunc_min=cfg.trunc_min,
        trunc_max=cfg.trunc_max,
    )


class DistributionSampler:
    """Compiled sampler and moment calculator for a ``DistConfig`` specification."""

    def __init__(self, dist_cfg: DistConfig) -> None:
        if not isinstance(dist_cfg, DistConfig):
            raise TypeError(f"dist_cfg must be DistConfig, got {type(dist_cfg).__name__}")
        self.config = dist_cfg
        self._impl = _build_wrapped(dist_cfg)

    def sample(
        self,
        rng: np.random.Generator,
        size: int | tuple[int, ...] | None = None,
    ) -> float | np.ndarray:
        """Draw one float (when ``size is None``) or an ndarray of samples."""
        return self._impl.sample(rng, size=size)

    def effective_moments(self) -> tuple[float, float, float]:
        """Return ``(mean, scv, second_moment)`` after shift, truncation, and mixture."""
        return self._impl.effective_moments()

    def pdf(self, x: float | np.ndarray) -> float | np.ndarray:
        """Evaluate effective probability density function at ``x``."""
        return self._impl.pdf(x)

    def cdf(self, x: float | np.ndarray) -> float | np.ndarray:
        """Evaluate effective cumulative distribution function at ``x``."""
        return self._impl.cdf(x)

    def ppf(self, q: float | np.ndarray) -> float | np.ndarray:
        """Evaluate effective inverse CDF (quantile function) at ``q`` in [0, 1]."""
        return self._impl.ppf(q)

    def support_bounds(self) -> tuple[float, float]:
        """Return effective support bounds ``(min_x, max_x)``."""
        return self._impl.support_bounds()

    def pdf_grid(self, n_points: int = 200) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(x_grid, pdf_values)`` over an informative quantile/support range."""
        if isinstance(n_points, bool) or not isinstance(n_points, (int, np.integer)):
            raise TypeError(f"n_points must be int, got {type(n_points).__name__}")
        n = int(n_points)
        if n < 2:
            raise ValueError(f"n_points must be >= 2, got {n}")

        eff_mean, eff_scv, _ = self.effective_moments()
        if eff_scv == 0.0:
            span = max(1.0, 0.1 * abs(eff_mean))
            x_grid = np.linspace(eff_mean - span, eff_mean + span, n, dtype=float)
            y_grid = np.zeros(n, dtype=float)
            dx = float(x_grid[1] - x_grid[0])
            idx = int(np.argmin(np.abs(x_grid - eff_mean)))
            y_grid[idx] = 1.0 / dx
            return x_grid, y_grid

        x_lo, x_hi = self._impl.quantile_range(0.001, 0.995)
        if not math.isfinite(x_lo):
            x_lo = eff_mean - 3.0 * eff_mean * math.sqrt(eff_scv)
        if not math.isfinite(x_hi) or x_hi <= x_lo:
            x_hi = x_lo + max(1.0, abs(eff_mean))
        x_grid = np.linspace(x_lo, x_hi, n, dtype=float)
        y_grid = np.asarray(self.pdf(x_grid), dtype=float)
        return x_grid, y_grid


def make_sampler(dist_cfg: DistConfig) -> DistributionSampler:
    """Construct a validated ``DistributionSampler`` from ``dist_cfg``."""
    return DistributionSampler(dist_cfg)


def sample_dist(
    dist_cfg: DistConfig,
    rng: np.random.Generator,
    size: int | tuple[int, ...] | None = None,
) -> float | np.ndarray:
    """Sample from ``dist_cfg`` using ``rng``."""
    return make_sampler(dist_cfg).sample(rng, size=size)


def effective_moments(dist_cfg: DistConfig) -> tuple[float, float, float]:
    """Compute effective ``(mean, scv, second_moment)`` after shift, trunc, and mix."""
    return make_sampler(dist_cfg).effective_moments()


def pdf_grid(dist_cfg: DistConfig, n_points: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """Generate ``(x_grid, pdf_values)`` preview grid for GUI/plotting."""
    return make_sampler(dist_cfg).pdf_grid(n_points=n_points)


__all__ = [
    "DistributionSampler",
    "effective_moments",
    "make_sampler",
    "pdf_grid",
    "sample_dist",
]
