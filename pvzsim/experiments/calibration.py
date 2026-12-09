"""Empirical chronometry calibration, goodness-of-fit tests (K-S, AD), and CSV I/O.

Implements Stage 10 empirical calibration (SMO.md 7.3, decisions.md 3):
- Loading chronometry duration samples from multi-column (``operation,duration_sec``)
  or single-column CSV files;
- Computing sample moments and quantiles (:class:`SampleMoments`);
- Fitting candidate families (``"gamma"``, ``"lognormal"``, ``"weibull"``, ``"exp"``,
  and ``"det"`` for zero-variance samples) to :class:`DistConfig`;
- Evaluating Kolmogorov-Smirnov (``scipy.stats.kstest``) and Anderson-Darling
  (:math:`A^2` with deterministic parametric bootstrap p-value);
- Generating realistic synthetic Ozon PVZ chronometry templates.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy import special, stats

from pvzsim.core.distributions import make_sampler
from pvzsim.core.rng import make_rng
from pvzsim.model.config import DistConfig, ScenarioConfig

CALIBRATION_FAMILIES: tuple[str, ...] = ("gamma", "lognormal", "weibull", "exp")
ALL_CALIBRATION_FAMILIES: tuple[str, ...] = ("gamma", "lognormal", "weibull", "exp", "det")
DEFAULT_CHRONOMETRY_OPERATIONS: tuple[str, ...] = (
    "identify",
    "search",
    "fitting",
    "handover",
    "return_process",
    "scan",
    "shelve",
)

_AD_EPS: float = 1e-12
_ZERO_VAR_REL_TOL: float = 1e-14


@dataclass(frozen=True)
class SampleMoments:
    """Empirical sample moments and order statistics for a duration vector."""

    n: int
    mean: float
    variance: float
    std: float
    scv: float
    median: float
    min_val: float
    max_val: float
    q90: float
    q95: float

    def to_dict(self) -> dict[str, float | int]:
        """Convert sample moments to a JSON/CSV-friendly dictionary."""
        return {
            "n": self.n,
            "mean": self.mean,
            "variance": self.variance,
            "std": self.std,
            "scv": self.scv,
            "median": self.median,
            "min_val": self.min_val,
            "max_val": self.max_val,
            "q90": self.q90,
            "q95": self.q95,
        }


@dataclass(frozen=True)
class FitResult:
    """Result of fitting one parametric distribution family with K-S and AD diagnostics."""

    family: str
    dist_config: DistConfig
    mean: float
    scv: float
    params: dict[str, float]
    ks_stat: float
    ks_pvalue: float
    ad_stat: float
    ad_pvalue: float
    log_likelihood: float = 0.0
    aic: float = 0.0
    n: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Convert fit diagnostics to a plain dictionary."""
        return {
            "family": self.family,
            "mean": self.mean,
            "scv": self.scv,
            "params": dict(self.params),
            "ks_stat": self.ks_stat,
            "ks_pvalue": self.ks_pvalue,
            "ad_stat": self.ad_stat,
            "ad_pvalue": self.ad_pvalue,
            "log_likelihood": self.log_likelihood,
            "aic": self.aic,
            "n": self.n,
            "dist_config": self.dist_config.to_dict(),
        }


@dataclass(frozen=True)
class CalibrationReport:
    """Complete calibration output for one operation across candidate distribution families."""

    best_fit: FitResult
    all_fits: dict[str, FitResult]
    moments: SampleMoments
    operation: str = ""
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_dist_config(self) -> DistConfig:
        """Return a fresh ``DistConfig`` corresponding to ``best_fit``."""
        return DistConfig.from_dict(self.best_fit.dist_config.to_dict())

    def to_dict(self) -> dict[str, Any]:
        """Serialize calibration report to a plain dictionary."""
        return {
            "operation": self.operation,
            "best_family": self.best_fit.family,
            "moments": self.moments.to_dict(),
            "best_fit": self.best_fit.to_dict(),
            "all_fits": {k: v.to_dict() for k, v in self.all_fits.items()},
            "warnings": list(self.warnings),
        }


def _validate_samples(
    samples: Sequence[float],
    *,
    require_positive: bool = False,
    min_n: int = 1,
) -> np.ndarray:
    arr = np.asarray(samples, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"samples must be a 1D sequence, got shape {arr.shape}")
    if arr.size < min_n:
        raise ValueError(f"samples must contain at least {min_n} observation(s), got {arr.size}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("samples must contain only finite numbers")
    if require_positive:
        if np.any(arr <= 0.0):
            raise ValueError("samples must be strictly positive (> 0) for continuous positive families")
    elif np.any(arr < 0.0):
        raise ValueError("samples must be non-negative (>= 0)")
    return arr


def _is_zero_variance(mean: float, variance: float) -> bool:
    scale = max(1.0, mean * mean)
    return variance <= _ZERO_VAR_REL_TOL * scale


def estimate_sample_moments(samples: Sequence[float]) -> SampleMoments:
    """Compute sample size, moments, SCV, min/max, median, and P90/P95 quantiles."""
    arr = _validate_samples(samples, require_positive=False, min_n=1)
    n = int(arr.size)
    mean = float(np.mean(arr))
    if n >= 2 and not bool(np.all(arr == arr[0])):
        variance = float(np.var(arr, ddof=1))
    else:
        variance = 0.0
    std = math.sqrt(max(0.0, variance))
    if mean > 0.0:
        scv = variance / (mean * mean)
    elif variance == 0.0:
        scv = 0.0
    else:
        scv = math.inf

    return SampleMoments(
        n=n,
        mean=mean,
        variance=variance,
        std=std,
        scv=float(scv),
        median=float(np.median(arr)),
        min_val=float(np.min(arr)),
        max_val=float(np.max(arr)),
        q90=float(np.quantile(arr, 0.90)),
        q95=float(np.quantile(arr, 0.95)),
    )


def _anderson_darling_from_cdf(u_values: np.ndarray) -> float:
    """Compute A^2 = -n - (1/n) * sum_{i=1}^n (2i-1) * [ln(u_i) + ln(1 - u_{n+1-i})]."""
    u_sorted = np.sort(np.asarray(u_values, dtype=float))
    u_clipped = np.clip(u_sorted, _AD_EPS, 1.0 - _AD_EPS)
    n = int(u_clipped.size)
    if n == 0:
        return 0.0
    idx = np.arange(1, n + 1, dtype=float)
    terms = (2.0 * idx - 1.0) * (np.log(u_clipped) + np.log1p(-u_clipped[::-1]))
    a2 = -float(n) - float(np.sum(terms)) / float(n)
    return max(0.0, a2)


def _fit_gamma_mle(arr: np.ndarray) -> tuple[float, float]:
    """Fast MLE for Gamma(k, scale) with loc=0 using Newton-Raphson on digamma."""
    mean_x = float(np.mean(arr))
    log_x = np.log(arr)
    s = math.log(mean_x) - float(np.mean(log_x))
    if s <= 1e-14:
        k = 1e8
        return k, mean_x / k

    k = (3.0 - s + math.sqrt((s - 3.0) ** 2 + 24.0 * s)) / (12.0 * s)
    k = max(1e-6, k)
    for _ in range(12):
        num = math.log(k) - float(special.digamma(k)) - s
        den = 1.0 / k - float(special.polygamma(1, k))
        if abs(den) <= 1e-18:
            break
        step = num / den
        k_next = k - step
        if k_next <= 0.0:
            k_next = 0.5 * k
        if abs(k_next - k) <= 1e-12 * max(1.0, k):
            k = k_next
            break
        k = k_next
    scale = mean_x / k
    return float(k), float(scale)


def _fit_lognormal_mle(arr: np.ndarray) -> tuple[float, float]:
    """Closed-form MLE for Lognormal(mu, sigma) with loc=0."""
    log_x = np.log(arr)
    mu = float(np.mean(log_x))
    sigma = float(np.std(log_x, ddof=0))
    sigma = max(sigma, 1e-12)
    return mu, sigma


def _fit_exp_mle(arr: np.ndarray) -> float:
    """Closed-form MLE for Exponential(scale) with loc=0."""
    return float(np.mean(arr))


def _fit_weibull_mle(arr: np.ndarray) -> tuple[float, float]:
    """Fast MLE for Weibull(k, scale) with loc=0 using stabilized log-sum-exp Newton."""
    log_x = np.log(arr)
    mean_log_x = float(np.mean(log_x))
    s_log = float(np.std(log_x, ddof=1)) if arr.size >= 2 else 0.0
    if s_log <= 1e-12:
        k = 1e6
        return k, float(np.mean(arr))

    k = min(max(math.pi / (math.sqrt(6.0) * s_log), 1e-3), 1e4)
    max_log_x = float(np.max(log_x))
    for _ in range(30):
        u = k * (log_x - max_log_x)
        w = np.exp(u)
        s0 = float(np.sum(w))
        if s0 <= 0.0 or not math.isfinite(s0):
            break
        s1 = float(np.sum(w * log_x))
        s2 = float(np.sum(w * log_x * log_x))
        r1 = s1 / s0
        r2 = s2 / s0
        g = 1.0 / k + mean_log_x - r1
        gp = -1.0 / (k * k) - max(0.0, r2 - r1 * r1)
        if abs(gp) <= 1e-18:
            break
        k_next = k - g / gp
        if k_next <= 0.0 or not math.isfinite(k_next):
            k_next = 0.5 * k
        if abs(k_next - k) <= 1e-11 * max(1.0, k):
            k = k_next
            break
        k = k_next

    if not math.isfinite(k) or k <= 0.0:
        k_sp, _, sc_sp = stats.weibull_min.fit(arr, floc=0.0)
        return float(k_sp), float(sc_sp)

    # Compute scale = (mean(x^k))^(1/k) without overflow via max_log_x shift
    log_mean_xk = math.log(float(np.mean(np.exp(k * (log_x - max_log_x))))) + k * max_log_x
    scale = math.exp(log_mean_xk / k)
    return float(k), float(scale)


def _fit_family_core(arr: np.ndarray, family: str) -> tuple[Any, DistConfig, dict[str, float], float, float, int]:
    """Fit ``family`` to 1D positive array ``arr`` and return scipy rv, DistConfig, params, mean, scv, k_params."""
    if family == "gamma":
        k, scale = _fit_gamma_mle(arr)
        mean = k * scale
        scv = 1.0 / k
        rv = stats.gamma(a=k, scale=scale)
        dist_cfg = DistConfig(
            family="gamma",
            mean=float(mean),
            scv=float(scv),
            params={"k": float(k), "scale": float(scale)},
        )
        return rv, dist_cfg, {"k": float(k), "scale": float(scale)}, float(mean), float(scv), 2

    if family == "lognormal":
        mu, sigma = _fit_lognormal_mle(arr)
        sigma2 = sigma * sigma
        mean = math.exp(mu + 0.5 * sigma2)
        scv = math.expm1(sigma2)
        rv = stats.lognorm(s=sigma, scale=math.exp(mu))
        dist_cfg = DistConfig(
            family="lognormal",
            mean=float(mean),
            scv=float(scv),
            params={"mu": float(mu), "sigma": float(sigma)},
        )
        return rv, dist_cfg, {"mu": float(mu), "sigma": float(sigma)}, float(mean), float(scv), 2

    if family == "exp":
        scale = _fit_exp_mle(arr)
        mean = scale
        scv = 1.0
        rv = stats.expon(scale=scale)
        dist_cfg = DistConfig(
            family="exp",
            mean=float(mean),
            scv=1.0,
            params={"scale": float(scale)},
        )
        return rv, dist_cfg, {"scale": float(scale)}, float(mean), float(scv), 1

    if family == "weibull":
        k, scale = _fit_weibull_mle(arr)
        mean = scale * math.exp(float(special.gammaln(1.0 + 1.0 / k)))
        scv = math.exp(
            float(special.gammaln(1.0 + 2.0 / k) - 2.0 * special.gammaln(1.0 + 1.0 / k))
        ) - 1.0
        rv = stats.weibull_min(c=k, scale=scale)
        dist_cfg = DistConfig(
            family="weibull",
            mean=float(mean),
            scv=float(max(0.0, scv)),
            params={"k": float(k), "scale": float(scale)},
        )
        return rv, dist_cfg, {"k": float(k), "scale": float(scale)}, float(mean), float(max(0.0, scv)), 2

    raise ValueError(f"Unsupported distribution family {family!r}")


def _sample_bootstrap_matrix(
    rng: np.random.Generator,
    family: str,
    params: Mapping[str, float],
    n_boot: int,
    n: int,
) -> np.ndarray:
    """Draw ``(n_boot, n)`` bootstrap samples from the fitted distribution."""
    size = (n_boot, n)
    if family == "gamma":
        return rng.gamma(shape=params["k"], scale=params["scale"], size=size)
    if family == "lognormal":
        return rng.lognormal(mean=params["mu"], sigma=params["sigma"], size=size)
    if family == "exp":
        return rng.exponential(scale=params["scale"], size=size)
    if family == "weibull":
        return params["scale"] * rng.weibull(params["k"], size=size)
    raise ValueError(f"Unsupported family for bootstrap: {family!r}")


def _ad_parametric_bootstrap_pvalue(
    ad_obs: float,
    family: str,
    params: Mapping[str, float],
    n: int,
    *,
    n_boot: int,
    seed: int,
) -> float:
    """Estimate Anderson-Darling p-value via deterministic parametric bootstrap."""
    if n < 2 or n_boot <= 0:
        return 1.0

    rng = np.random.default_rng(int(seed))
    boot_mat = _sample_bootstrap_matrix(rng, family, params, n_boot, n)
    # Guard against numerical underflow to 0 in extreme tails
    boot_mat = np.maximum(boot_mat, 1e-15)

    exceed_count = 0
    for row in boot_mat:
        rv_b, _, _, _, _, _ = _fit_family_core(row, family)
        u_b = rv_b.cdf(row)
        ad_b = _anderson_darling_from_cdf(u_b)
        if ad_b >= ad_obs - 1e-12:
            exceed_count += 1
    return float((exceed_count + 1) / (n_boot + 1))


def fit_distribution(
    samples: Sequence[float],
    family: str,
    *,
    seed: int = 42,
    bootstrap_samples: int = 250,
) -> FitResult:
    """Fit ``family`` to ``samples`` and evaluate K-S and Anderson-Darling goodness-of-fit.

    Supported families: ``"gamma"``, ``"lognormal"``, ``"weibull"``, ``"exp"``, ``"det"``.
    For ``"det"`` or zero-variance samples, returns a deterministic :class:`DistConfig`.
    """
    fam = str(family).lower().strip()
    if fam not in ALL_CALIBRATION_FAMILIES:
        raise ValueError(
            f"Unsupported family {family!r}; expected one of {ALL_CALIBRATION_FAMILIES}"
        )
    if isinstance(bootstrap_samples, bool) or int(bootstrap_samples) < 1:
        raise ValueError(f"bootstrap_samples must be >= 1, got {bootstrap_samples!r}")

    arr = _validate_samples(samples, require_positive=(fam != "det"), min_n=1)
    n = int(arr.size)
    moments = estimate_sample_moments(arr)

    if fam == "det" or _is_zero_variance(moments.mean, moments.variance):
        mean_val = moments.mean
        if _is_zero_variance(moments.mean, moments.variance):
            ks_stat, ks_pval = 0.0, 1.0
            ad_stat, ad_pval = 0.0, 1.0
        else:
            # Non-zero variance evaluated against a point mass
            emp_cdf_le = np.mean(arr <= mean_val)
            ks_stat = float(max(abs(1.0 - emp_cdf_le), emp_cdf_le))
            ks_pval = 0.0
            ad_stat = math.inf
            ad_pval = 0.0
        dist_cfg = DistConfig(family="det", mean=mean_val, scv=0.0)
        return FitResult(
            family="det" if fam == "det" else fam,
            dist_config=dist_cfg,
            mean=mean_val,
            scv=0.0,
            params={"value": mean_val},
            ks_stat=ks_stat,
            ks_pvalue=ks_pval,
            ad_stat=ad_stat,
            ad_pvalue=ad_pval,
            log_likelihood=0.0,
            aic=0.0,
            n=n,
        )

    if n < 2:
        raise ValueError(f"Fitting continuous family {fam!r} requires at least 2 observations")

    rv, dist_cfg, params, mean_hat, scv_hat, n_params = _fit_family_core(arr, fam)

    # Kolmogorov-Smirnov test
    ks_res = stats.kstest(arr, rv.cdf)
    ks_stat = float(ks_res.statistic)
    ks_pvalue = float(ks_res.pvalue)

    # Anderson-Darling test with parametric bootstrap p-value
    u_obs = rv.cdf(arr)
    ad_stat = _anderson_darling_from_cdf(u_obs)
    ad_pvalue = _ad_parametric_bootstrap_pvalue(
        ad_stat,
        fam,
        params,
        n,
        n_boot=int(bootstrap_samples),
        seed=seed,
    )

    log_pdfs = rv.logpdf(arr)
    log_lik = float(np.sum(np.where(np.isfinite(log_pdfs), log_pdfs, -1e6)))
    aic = 2.0 * float(n_params) - 2.0 * log_lik

    return FitResult(
        family=fam,
        dist_config=dist_cfg,
        mean=mean_hat,
        scv=scv_hat,
        params=params,
        ks_stat=ks_stat,
        ks_pvalue=ks_pvalue,
        ad_stat=ad_stat,
        ad_pvalue=ad_pvalue,
        log_likelihood=log_lik,
        aic=aic,
        n=n,
    )


def calibrate_operation(
    samples: Sequence[float],
    *,
    families: Sequence[str] = CALIBRATION_FAMILIES,
    seed: int = 42,
    bootstrap_samples: int = 250,
    operation: str = "",
) -> CalibrationReport:
    """Evaluate candidate families on ``samples`` and pick the best-fitting distribution.

    Selection maximizes ``ad_pvalue``, breaking ties by minimizing ``ad_stat``,
    then maximizing ``ks_pvalue`` and minimizing ``aic``.
    """
    if not families:
        raise ValueError("families must not be empty")

    arr = _validate_samples(samples, require_positive=False, min_n=1)
    moments = estimate_sample_moments(arr)
    warnings_list: list[str] = []

    if moments.n < 30:
        warnings_list.append(
            f"Малый объём выборки (n={moments.n} < 30): рекомендуется 30–50+ замеров хронометража."
        )

    if _is_zero_variance(moments.mean, moments.variance):
        det_fit = fit_distribution(arr, "det", seed=seed, bootstrap_samples=bootstrap_samples)
        return CalibrationReport(
            best_fit=det_fit,
            all_fits={"det": det_fit},
            moments=moments,
            operation=operation,
            warnings=tuple(warnings_list),
        )

    if np.any(arr <= 0.0):
        raise ValueError("Non-deterministic operation durations must be strictly positive (> 0)")

    all_fits: dict[str, FitResult] = {}
    for idx, fam in enumerate(families):
        fam_key = str(fam).lower().strip()
        fit_res = fit_distribution(
            arr,
            fam_key,
            seed=int(seed) + idx * 1009,
            bootstrap_samples=bootstrap_samples,
        )
        all_fits[fam_key] = fit_res

    best_fit = max(
        all_fits.values(),
        key=lambda r: (
            round(r.ad_pvalue, 6),
            -r.ad_stat,
            r.ks_pvalue,
            -r.aic,
        ),
    )

    if best_fit.ad_pvalue < 0.05 and best_fit.ks_pvalue < 0.05:
        warnings_list.append(
            f"Лучшее семейство {best_fit.family!r} имеет низкое согласие "
            f"(AD p={best_fit.ad_pvalue:.4f}, KS p={best_fit.ks_pvalue:.4f})."
        )

    return CalibrationReport(
        best_fit=best_fit,
        all_fits=all_fits,
        moments=moments,
        operation=operation,
        warnings=tuple(warnings_list),
    )


def load_chronometry_csv(
    path: str | Path,
    *,
    operation_col: str = "operation",
    duration_col: str = "duration_sec",
    default_operation: str = "default",
) -> dict[str, list[float]]:
    """Load chronometry observations from a multi-column or single-column CSV file.

    Supported formats:
    1. Multi-column CSV containing ``operation_col`` and ``duration_col`` headers.
    2. Single-column CSV of durations in seconds (with optional header such as
       ``duration_sec`` or headerless numeric lines), mapped to ``default_operation``.
    """
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Chronometry CSV file not found: {src}")

    raw_text = src.read_text(encoding="utf-8-sig")
    non_empty_lines = [line for line in raw_text.splitlines() if line.strip()]
    if not non_empty_lines:
        raise ValueError(f"Chronometry CSV file is empty: {src}")

    sample_text = "\n".join(non_empty_lines[:10])
    try:
        dialect = csv.Sniffer().sniff(sample_text, delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel

    rows = list(csv.reader(non_empty_lines, dialect=dialect))
    rows = [[cell.strip() for cell in row] for row in rows if any(cell.strip() for cell in row)]
    if not rows:
        raise ValueError(f"Chronometry CSV file has no data rows: {src}")

    first_row = rows[0]
    if len(first_row) == 1:
        # Single-column CSV: check whether row 0 is numeric or a header
        start_idx = 0
        op_name = default_operation
        try:
            float(first_row[0].replace(",", "."))
        except ValueError:
            start_idx = 1
            header_val = first_row[0]
            if header_val and header_val.lower() not in {
                duration_col.lower(),
                "duration",
                "duration_sec",
                "sec",
                "seconds",
                "value",
                "time",
            }:
                op_name = header_val

        durations: list[float] = []
        for line_no, row in enumerate(rows[start_idx:], start=start_idx + 1):
            if len(row) != 1:
                raise ValueError(f"Inconsistent column count at row {line_no} in {src}")
            val = float(row[0].replace(",", "."))
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"Invalid duration {row[0]!r} at row {line_no} in {src}")
            durations.append(val)
        if not durations:
            raise ValueError(f"No duration observations found in {src}")
        return {op_name: durations}

    # Multi-column CSV
    header = first_row
    if operation_col not in header or duration_col not in header:
        raise ValueError(
            f"Multi-column CSV {src} must contain headers {operation_col!r} and {duration_col!r}, "
            f"got {header!r}"
        )
    op_idx = header.index(operation_col)
    dur_idx = header.index(duration_col)

    grouped: dict[str, list[float]] = {}
    for line_no, row in enumerate(rows[1:], start=2):
        if max(op_idx, dur_idx) >= len(row):
            raise ValueError(f"Row {line_no} in {src} has too few columns: {row!r}")
        op = row[op_idx].strip()
        if not op:
            raise ValueError(f"Empty operation name at row {line_no} in {src}")
        val = float(row[dur_idx].replace(",", "."))
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"Invalid duration {row[dur_idx]!r} at row {line_no} in {src}")
        grouped.setdefault(op, []).append(val)

    if not grouped:
        raise ValueError(f"No duration observations found in {src}")
    return grouped


def write_chronometry_csv(
    data: Mapping[str, Sequence[float]],
    path: str | Path,
    *,
    operation_col: str = "operation",
    duration_col: str = "duration_sec",
    decimals: int = 3,
) -> Path:
    """Write ``{operation: durations}`` mapping to a tidy multi-column CSV file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow([operation_col, duration_col])
        for op, values in data.items():
            for v in values:
                val = round(float(v), decimals) if decimals >= 0 else float(v)
                writer.writerow([op, f"{val:.{decimals}f}" if decimals >= 0 else str(val)])
    return target


def calibrate_operations_from_csv(
    path: str | Path,
    *,
    operation_col: str = "operation",
    duration_col: str = "duration_sec",
    default_operation: str = "default",
    families: Sequence[str] = CALIBRATION_FAMILIES,
    seed: int = 42,
    bootstrap_samples: int = 250,
) -> dict[str, CalibrationReport]:
    """Load chronometry CSV and calibrate each operation independently."""
    grouped = load_chronometry_csv(
        path,
        operation_col=operation_col,
        duration_col=duration_col,
        default_operation=default_operation,
    )
    reports: dict[str, CalibrationReport] = {}
    for idx, (op, samples) in enumerate(grouped.items()):
        reports[op] = calibrate_operation(
            samples,
            families=families,
            seed=int(seed) + idx * 10007,
            bootstrap_samples=bootstrap_samples,
            operation=op,
        )
    return reports


def generate_synthetic_chronometry(
    config: ScenarioConfig | None = None,
    *,
    n_per_op: int = 40,
    seed: int = 42,
    operations: Sequence[str] = DEFAULT_CHRONOMETRY_OPERATIONS,
    decimals: int = 3,
) -> dict[str, list[float]]:
    """Generate realistic synthetic chronometry samples from ``ScenarioConfig.operations``."""
    if isinstance(n_per_op, bool) or int(n_per_op) < 1:
        raise ValueError(f"n_per_op must be >= 1, got {n_per_op!r}")
    cfg = ScenarioConfig.default_ozon() if config is None else config
    n = int(n_per_op)

    result: dict[str, list[float]] = {}
    for op in operations:
        if not hasattr(cfg.operations, op):
            raise ValueError(f"Unknown operation {op!r} in OperationsConfig")
        dist_cfg = getattr(cfg.operations, op)
        sampler = make_sampler(dist_cfg)
        rng = make_rng(seed, 0, f"chronometry_{op}", 0)
        raw = np.asarray(sampler.sample(rng, size=n), dtype=float)
        if decimals >= 0:
            rounded = [max(0.01, round(float(x), decimals)) for x in raw]
        else:
            rounded = [float(x) for x in raw]
        result[op] = rounded
    return result


__all__ = [
    "ALL_CALIBRATION_FAMILIES",
    "CALIBRATION_FAMILIES",
    "CalibrationReport",
    "DEFAULT_CHRONOMETRY_OPERATIONS",
    "FitResult",
    "SampleMoments",
    "calibrate_operation",
    "calibrate_operations_from_csv",
    "estimate_sample_moments",
    "fit_distribution",
    "generate_synthetic_chronometry",
    "load_chronometry_csv",
    "write_chronometry_csv",
]
