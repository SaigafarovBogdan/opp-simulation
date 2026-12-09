"""Experimental design and sensitivity analysis for ``pvzsim``.

Implements Stage 10 analysis methods (Section 7.4 of ``SMO.md`` and Section 4 of
``decisions.md``):
- Declarative parameter specification (:class:`FactorSpec`) and immutable config
  mutation (:func:`set_config_param`);
- One-at-a-time (OAT) 1D response curves (:func:`run_oat_1d`) under CRN;
- Tornado ±20% sensitivity ranking (:func:`run_tornado`);
- 2D parameter grid sweeps (:func:`run_grid_2d`);
- Latin Hypercube Sampling + Partial Rank Correlation Coefficients
  (:func:`compute_prcc`, :func:`run_lhs_prcc`);
- Sobol variance-based sensitivity indices (:func:`compute_sobol`, :func:`run_sobol`)
  via ``SALib`` with an automatic ``ImportError`` fallback to an internal
  Saltelli/Jansen estimator;
- Flat CSV export (:func:`export_rows_to_csv`).
"""

from __future__ import annotations

import copy
import csv
import math
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy import stats as scipy_stats
from scipy.stats import qmc

from pvzsim.core.stats import ConfidenceInterval, compute_student_ci
from pvzsim.experiments.runner import ScenarioResult, run_replications
from pvzsim.model.config import SECONDS_PER_DAY, ScenarioConfig

DEFAULT_ANALYSIS_METRICS: tuple[str, ...] = (
    "sl",
    "wq1_mean",
    "instant_fill_rate_visit",
    "p_lost",
    "staff_utilization",
    "dock_to_ready_mean",
    "shelf_fill_ratio",
    "economic_cost_C",
)

SobolBackend = Literal["salib", "fallback"]
SobolBackendRequest = Literal["auto", "salib", "fallback"]

_SEGMENT_INDEX_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\[(\d+)\]$")


def _ensure_finite(name: str, value: float) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a real number, got bool")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return val


def _validate_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return int(value)


def export_rows_to_csv(
    rows: Sequence[Mapping[str, Any]],
    path: str | Path,
    *,
    fieldnames: Sequence[str] | None = None,
) -> Path:
    """Export a sequence of flat row dictionaries to a UTF-8 CSV file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)

    if fieldnames is not None:
        resolved_fields = list(fieldnames)
    else:
        seen: dict[str, None] = {}
        for row in rows:
            for key in row.keys():
                seen.setdefault(str(key), None)
        resolved_fields = list(seen.keys())

    with target.open("w", encoding="utf-8", newline="") as fh:
        if not resolved_fields:
            return target
        writer = csv.DictWriter(fh, fieldnames=resolved_fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in resolved_fields})

    return target


# ---------------------------------------------------------------------------
# Factor specification and immutable ScenarioConfig parameter access
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FactorSpec:
    """Specification of a controllable input factor for sensitivity experiments."""

    name: str
    label: str
    low: float
    high: float
    setter: Callable[[ScenarioConfig, float], None] | None = None
    path: str | None = None
    baseline: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("FactorSpec.name must be a non-empty string")
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError("FactorSpec.label must be a non-empty string")
        low_f = _ensure_finite(f"{self.name}.low", self.low)
        high_f = _ensure_finite(f"{self.name}.high", self.high)
        if low_f > high_f:
            raise ValueError(
                f"Factor {self.name!r} has low ({low_f}) > high ({high_f})"
            )
        object.__setattr__(self, "low", low_f)
        object.__setattr__(self, "high", high_f)
        if self.baseline is not None:
            base_f = _ensure_finite(f"{self.name}.baseline", self.baseline)
            object.__setattr__(self, "baseline", base_f)

    def apply(self, config: ScenarioConfig, value: float) -> ScenarioConfig:
        """Return a deep-copied ``ScenarioConfig`` with this factor set to ``value``."""
        return apply_factor(config, self, value)


def _parse_path_tokens(path: str) -> list[tuple[str, int | None]]:
    if not isinstance(path, str) or not path.strip():
        raise ValueError("Parameter path must be a non-empty string")
    tokens: list[tuple[str, int | None]] = []
    for raw_part in path.strip().split("."):
        part = raw_part.strip()
        if not part:
            raise ValueError(f"Invalid empty segment in parameter path {path!r}")
        if part.isdigit():
            tokens.append(("", int(part)))
            continue
        m = _SEGMENT_INDEX_RE.match(part)
        if m is not None:
            tokens.append((m.group(1), int(m.group(2))))
        else:
            tokens.append((part, None))
    return tokens


def _resolve_parent(
    root: Any,
    tokens: Sequence[tuple[str, int | None]],
    full_path: str,
) -> tuple[Any, str | int]:
    cur = root
    for idx, (attr, list_idx) in enumerate(tokens):
        is_last = idx == len(tokens) - 1
        if attr:
            if not hasattr(cur, attr):
                raise AttributeError(
                    f"Config path {full_path!r} failed: {type(cur).__name__} has no attribute {attr!r}"
                )
            if is_last and list_idx is None:
                return cur, attr
            cur = getattr(cur, attr)
            if list_idx is not None:
                if is_last:
                    return cur, list_idx
                cur = cur[list_idx]
        else:
            assert list_idx is not None
            if is_last:
                return cur, list_idx
            cur = cur[list_idx]
    raise ValueError(f"Empty parameter path {full_path!r}")


def _coerce_leaf_value(old_val: Any, new_val: float) -> Any:
    if isinstance(old_val, bool):
        return bool(new_val)
    if isinstance(old_val, int):
        return int(round(new_val))
    if isinstance(old_val, float) or old_val is None:
        return float(new_val)
    raise TypeError(
        f"Cannot assign numeric value {new_val!r} to attribute of type {type(old_val).__name__}"
    )


def get_config_param(config: ScenarioConfig, path: str) -> float:
    """Read a numeric parameter from ``ScenarioConfig`` by dotted path."""
    norm_path = path.strip()
    if norm_path == "arrivals.rate_multiplier":
        return 1.0
    if norm_path == "logistics.T_store_days":
        return float(config.logistics.T_store_sec) / SECONDS_PER_DAY

    tokens = _parse_path_tokens(norm_path)
    parent, key = _resolve_parent(config, tokens, norm_path)
    val = parent[key] if isinstance(key, int) else getattr(parent, key)
    if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
        raise TypeError(
            f"Parameter at {norm_path!r} is not numeric (got {type(val).__name__})"
        )
    return float(val)


def set_config_param(
    config: ScenarioConfig,
    path: str,
    value: float,
) -> ScenarioConfig:
    """Return a deep-copied ``ScenarioConfig`` with ``path`` updated to ``value``.

    Supports dotted attribute paths (including ``logistics.K_s``,
    ``logistics.T_store_sec``, ``operations.search.mean``, ``customer.K_q``,
    ``staff.c_fitting``, ``logistics.flights[0].arrival_sec``), plus convenience
    virtual paths:
    - ``"arrivals.rate_multiplier"``: scales both ``rates_visit_per_sec`` and
      ``rates_order_per_sec`` by ``value``.
    - ``"logistics.T_store_days"``: sets ``logistics.T_store_sec = value * 86400``.
    """
    val = _ensure_finite(f"value({path})", value)
    cfg = copy.deepcopy(config)
    norm_path = path.strip()

    if norm_path == "arrivals.rate_multiplier":
        if val < 0.0:
            raise ValueError(f"arrivals.rate_multiplier must be >= 0, got {val}")
        cfg.arrivals.rates_visit_per_sec = [
            float(r) * val for r in cfg.arrivals.rates_visit_per_sec
        ]
        cfg.arrivals.rates_order_per_sec = [
            float(r) * val for r in cfg.arrivals.rates_order_per_sec
        ]
        return cfg

    if norm_path == "logistics.T_store_days":
        if val < 0.0:
            raise ValueError(f"logistics.T_store_days must be >= 0, got {val}")
        cfg.logistics.T_store_sec = float(val) * SECONDS_PER_DAY
        return cfg

    tokens = _parse_path_tokens(norm_path)
    parent, key = _resolve_parent(cfg, tokens, norm_path)
    if isinstance(key, int):
        old_val = parent[key]
        parent[key] = _coerce_leaf_value(old_val, val)
    else:
        old_val = getattr(parent, key)
        setattr(parent, key, _coerce_leaf_value(old_val, val))
    return cfg


def apply_factor(
    config: ScenarioConfig,
    factor: FactorSpec,
    value: float,
) -> ScenarioConfig:
    """Apply ``factor`` at ``value`` onto a deep copy of ``config``."""
    val = _ensure_finite(factor.name, value)
    if factor.setter is not None:
        cfg = copy.deepcopy(config)
        ret = factor.setter(cfg, val)
        if isinstance(ret, ScenarioConfig):
            return ret
        return cfg
    if factor.path is not None:
        return set_config_param(config, factor.path, val)
    raise ValueError(
        f"Factor {factor.name!r} has neither 'setter' nor 'path' to modify ScenarioConfig"
    )


def _apply_factors_row(
    base_config: ScenarioConfig,
    factors: Sequence[FactorSpec],
    values: Sequence[float] | np.ndarray,
) -> ScenarioConfig:
    cfg = copy.deepcopy(base_config)
    for factor, val in zip(factors, values, strict=True):
        val_f = _ensure_finite(factor.name, float(val))
        if factor.setter is not None:
            ret = factor.setter(cfg, val_f)
            if isinstance(ret, ScenarioConfig):
                cfg = ret
        elif factor.path is not None:
            cfg = set_config_param(cfg, factor.path, val_f)
        else:
            raise ValueError(
                f"Factor {factor.name!r} has neither 'setter' nor 'path' to modify ScenarioConfig"
            )
    return cfg


def _validate_unique_factors(factors: Sequence[FactorSpec]) -> list[FactorSpec]:
    factor_list = list(factors)
    if not factor_list:
        raise ValueError("factors must not be empty")
    seen: set[str] = set()
    for f in factor_list:
        if f.name in seen:
            raise ValueError(f"Duplicate factor name: {f.name!r}")
        seen.add(f.name)
    return factor_list


def _extract_metric_cis(
    scenario_result: ScenarioResult,
    metric_names: Sequence[str],
    *,
    sl_threshold_sec: float,
    alpha: float,
) -> dict[str, ConfidenceInterval]:
    out: dict[str, ConfidenceInterval] = {}
    for m in metric_names:
        if m in scenario_result.summary.metrics and abs(alpha - scenario_result.summary.metrics[m].alpha) < 1e-12:
            out[m] = scenario_result.summary.metrics[m]
        else:
            vals = scenario_result.metric_values(m, sl_tau=sl_threshold_sec)
            out[m] = compute_student_ci(vals, alpha=alpha)
    return out


def _append_ci_columns(
    row: dict[str, Any],
    metrics: Mapping[str, ConfidenceInterval],
    metric_names: Sequence[str],
) -> None:
    for m in metric_names:
        ci = metrics[m]
        row[f"{m}_mean"] = ci.mean
        row[f"{m}_std"] = ci.std
        row[f"{m}_se"] = ci.se
        row[f"{m}_ci_low"] = ci.ci_low
        row[f"{m}_ci_high"] = ci.ci_high
        row[f"{m}_half_width"] = ci.half_width


# ---------------------------------------------------------------------------
# 1. OAT 1D grid response curves
# ---------------------------------------------------------------------------


@dataclass
class OAT1DPoint:
    """Single grid point of a 1D OAT sweep."""

    value: float
    scenario_result: ScenarioResult
    metrics: dict[str, ConfidenceInterval]


@dataclass
class OAT1DResult:
    """Result of a 1D OAT grid scan under Common Random Numbers."""

    factor: FactorSpec
    grid_values: list[float]
    metric_names: tuple[str, ...]
    points: list[OAT1DPoint]
    seed: int
    n_reps: int
    alpha: float = 0.05
    sl_threshold_sec: float = 300.0
    elapsed_sec: float = 0.0

    def to_rows(self) -> list[dict[str, Any]]:
        """Convert 1D OAT points into flat table rows (one row per grid value)."""
        rows: list[dict[str, Any]] = []
        for pt in self.points:
            row: dict[str, Any] = {
                "factor": self.factor.name,
                "label": self.factor.label,
                "value": pt.value,
                "n_reps": len(pt.scenario_result.reps),
            }
            _append_ci_columns(row, pt.metrics, self.metric_names)
            rows.append(row)
        return rows

    def to_csv(self, path: str | Path) -> Path:
        """Export :meth:`to_rows` to CSV at ``path``."""
        return export_rows_to_csv(self.to_rows(), path)


def run_oat_1d(
    base_config: ScenarioConfig,
    factor: FactorSpec,
    grid_values: Sequence[float],
    *,
    metrics: Sequence[str] = DEFAULT_ANALYSIS_METRICS,
    seed: int = 42,
    n_reps: int = 10,
    rep_start: int = 0,
    n_workers: int | None = None,
    trace_level: str = "off",
    sl_threshold_sec: float = 300.0,
    alpha: float = 0.05,
    progress_callback: Callable[[int, int], None] | None = None,
) -> OAT1DResult:
    """Scan ``factor`` across ``grid_values`` using CRN across all grid points."""
    t0 = time.perf_counter()
    vals = [_ensure_finite(f"{factor.name}_grid", v) for v in grid_values]
    if not vals:
        raise ValueError("grid_values must not be empty")
    metric_names = tuple(metrics)
    if not metric_names:
        raise ValueError("metrics must not be empty")

    points: list[OAT1DPoint] = []
    total = len(vals)
    for idx, val in enumerate(vals, start=1):
        cfg = apply_factor(base_config, factor, val)
        scen_res = run_replications(
            cfg,
            seed=seed,
            n_reps=n_reps,
            rep_start=rep_start,
            n_workers=n_workers,
            trace_level=trace_level,
            sl_threshold_sec=sl_threshold_sec,
            alpha=alpha,
        )
        metric_cis = _extract_metric_cis(
            scen_res,
            metric_names,
            sl_threshold_sec=sl_threshold_sec,
            alpha=alpha,
        )
        points.append(OAT1DPoint(value=val, scenario_result=scen_res, metrics=metric_cis))
        if progress_callback is not None:
            progress_callback(idx, total)

    return OAT1DResult(
        factor=factor,
        grid_values=vals,
        metric_names=metric_names,
        points=points,
        seed=int(seed),
        n_reps=_validate_positive_int("n_reps", n_reps),
        alpha=float(alpha),
        sl_threshold_sec=float(sl_threshold_sec),
        elapsed_sec=time.perf_counter() - t0,
    )


# ---------------------------------------------------------------------------
# 2. Tornado ±20% sensitivity analysis
# ---------------------------------------------------------------------------


@dataclass
class TornadoEntry:
    """Low/baseline/high sensitivity comparison for a single factor."""

    factor: FactorSpec
    baseline_param: float
    low_param: float
    high_param: float
    primary_metric: str
    baseline_value: float
    low_value: float
    high_value: float
    swing: float
    baseline_ci: ConfidenceInterval
    low_ci: ConfidenceInterval
    high_ci: ConfidenceInterval
    low_metrics: dict[str, ConfidenceInterval]
    high_metrics: dict[str, ConfidenceInterval]
    low_result: ScenarioResult
    high_result: ScenarioResult
    rank: int = 0


@dataclass
class TornadoResult:
    """Ranked tornado sensitivity analysis result."""

    primary_metric: str
    metric_names: tuple[str, ...]
    rel_delta: float | None
    baseline_result: ScenarioResult
    baseline_metrics: dict[str, ConfidenceInterval]
    entries: list[TornadoEntry]
    seed: int
    n_reps: int
    alpha: float = 0.05
    sl_threshold_sec: float = 300.0
    elapsed_sec: float = 0.0

    def to_rows(self) -> list[dict[str, Any]]:
        """Return ranked tornado entries as flat rows sorted by ``swing`` descending."""
        rows: list[dict[str, Any]] = []
        for entry in self.entries:
            rows.append(
                {
                    "rank": entry.rank,
                    "factor": entry.factor.name,
                    "label": entry.factor.label,
                    "primary_metric": entry.primary_metric,
                    "baseline_param": entry.baseline_param,
                    "low_param": entry.low_param,
                    "high_param": entry.high_param,
                    "baseline_value": entry.baseline_value,
                    "low_value": entry.low_value,
                    "high_value": entry.high_value,
                    "delta_low": entry.low_value - entry.baseline_value,
                    "delta_high": entry.high_value - entry.baseline_value,
                    "swing": entry.swing,
                    "baseline_ci_low": entry.baseline_ci.ci_low,
                    "baseline_ci_high": entry.baseline_ci.ci_high,
                    "low_ci_low": entry.low_ci.ci_low,
                    "low_ci_high": entry.low_ci.ci_high,
                    "high_ci_low": entry.high_ci.ci_low,
                    "high_ci_high": entry.high_ci.ci_high,
                    "n_reps": len(entry.low_result.reps),
                }
            )
        return rows

    def to_csv(self, path: str | Path) -> Path:
        """Export :meth:`to_rows` to CSV at ``path``."""
        return export_rows_to_csv(self.to_rows(), path)


def _resolve_tornado_points(
    base_config: ScenarioConfig,
    factor: FactorSpec,
    *,
    rel_delta: float | None,
    use_factor_bounds: bool,
) -> tuple[float, float, float]:
    if factor.baseline is not None:
        baseline_param = float(factor.baseline)
    elif factor.path is not None:
        baseline_param = get_config_param(base_config, factor.path)
    else:
        baseline_param = 0.5 * (float(factor.low) + float(factor.high))

    if use_factor_bounds or rel_delta is None:
        return baseline_param, float(factor.low), float(factor.high)

    delta_f = _ensure_finite("rel_delta", rel_delta)
    if delta_f <= 0.0:
        raise ValueError(f"rel_delta must be > 0 when provided, got {delta_f}")
    low_param = baseline_param * (1.0 - delta_f)
    high_param = baseline_param * (1.0 + delta_f)
    if math.isclose(low_param, high_param, abs_tol=1e-15):
        return baseline_param, float(factor.low), float(factor.high)
    if low_param > high_param:
        low_param, high_param = high_param, low_param
    return baseline_param, low_param, high_param


def run_tornado(
    base_config: ScenarioConfig,
    factors: Sequence[FactorSpec],
    *,
    primary_metric: str = "sl",
    metrics: Sequence[str] = DEFAULT_ANALYSIS_METRICS,
    rel_delta: float | None = 0.20,
    use_factor_bounds: bool = False,
    seed: int = 42,
    n_reps: int = 10,
    rep_start: int = 0,
    n_workers: int | None = None,
    trace_level: str = "off",
    sl_threshold_sec: float = 300.0,
    alpha: float = 0.05,
    progress_callback: Callable[[int, int], None] | None = None,
) -> TornadoResult:
    """Run OAT tornado comparison (low/baseline/high) and rank factors by swing."""
    t0 = time.perf_counter()
    factor_list = _validate_unique_factors(factors)
    metric_list = list(metrics)
    if primary_metric not in metric_list:
        metric_list.insert(0, primary_metric)
    metric_names = tuple(metric_list)

    total_runs = 1 + 2 * len(factor_list)
    completed = 0

    baseline_res = run_replications(
        base_config,
        seed=seed,
        n_reps=n_reps,
        rep_start=rep_start,
        n_workers=n_workers,
        trace_level=trace_level,
        sl_threshold_sec=sl_threshold_sec,
        alpha=alpha,
    )
    completed += 1
    if progress_callback is not None:
        progress_callback(completed, total_runs)

    baseline_metrics = _extract_metric_cis(
        baseline_res,
        metric_names,
        sl_threshold_sec=sl_threshold_sec,
        alpha=alpha,
    )
    baseline_ci = baseline_metrics[primary_metric]

    entries: list[TornadoEntry] = []
    for factor in factor_list:
        base_p, low_p, high_p = _resolve_tornado_points(
            base_config,
            factor,
            rel_delta=rel_delta,
            use_factor_bounds=use_factor_bounds,
        )

        low_cfg = apply_factor(base_config, factor, low_p)
        low_res = run_replications(
            low_cfg,
            seed=seed,
            n_reps=n_reps,
            rep_start=rep_start,
            n_workers=n_workers,
            trace_level=trace_level,
            sl_threshold_sec=sl_threshold_sec,
            alpha=alpha,
        )
        completed += 1
        if progress_callback is not None:
            progress_callback(completed, total_runs)

        high_cfg = apply_factor(base_config, factor, high_p)
        high_res = run_replications(
            high_cfg,
            seed=seed,
            n_reps=n_reps,
            rep_start=rep_start,
            n_workers=n_workers,
            trace_level=trace_level,
            sl_threshold_sec=sl_threshold_sec,
            alpha=alpha,
        )
        completed += 1
        if progress_callback is not None:
            progress_callback(completed, total_runs)

        low_metrics = _extract_metric_cis(
            low_res,
            metric_names,
            sl_threshold_sec=sl_threshold_sec,
            alpha=alpha,
        )
        high_metrics = _extract_metric_cis(
            high_res,
            metric_names,
            sl_threshold_sec=sl_threshold_sec,
            alpha=alpha,
        )
        low_ci = low_metrics[primary_metric]
        high_ci = high_metrics[primary_metric]
        swing = abs(high_ci.mean - low_ci.mean)

        entries.append(
            TornadoEntry(
                factor=factor,
                baseline_param=base_p,
                low_param=low_p,
                high_param=high_p,
                primary_metric=primary_metric,
                baseline_value=baseline_ci.mean,
                low_value=low_ci.mean,
                high_value=high_ci.mean,
                swing=swing,
                baseline_ci=baseline_ci,
                low_ci=low_ci,
                high_ci=high_ci,
                low_metrics=low_metrics,
                high_metrics=high_metrics,
                low_result=low_res,
                high_result=high_res,
            )
        )

    entries.sort(key=lambda e: e.swing, reverse=True)
    for rank_idx, entry in enumerate(entries, start=1):
        entry.rank = rank_idx

    return TornadoResult(
        primary_metric=primary_metric,
        metric_names=metric_names,
        rel_delta=None if (use_factor_bounds or rel_delta is None) else float(rel_delta),
        baseline_result=baseline_res,
        baseline_metrics=baseline_metrics,
        entries=entries,
        seed=int(seed),
        n_reps=_validate_positive_int("n_reps", n_reps),
        alpha=float(alpha),
        sl_threshold_sec=float(sl_threshold_sec),
        elapsed_sec=time.perf_counter() - t0,
    )


# ---------------------------------------------------------------------------
# 3. 2D parameter grid sweep
# ---------------------------------------------------------------------------


@dataclass
class Grid2DResult:
    """Full factorial 2D grid result with metric matrices and flat CSV export."""

    factor_x: FactorSpec
    factor_y: FactorSpec
    grid_x: list[float]
    grid_y: list[float]
    metric_names: tuple[str, ...]
    results: list[list[ScenarioResult]]
    means: dict[str, np.ndarray]
    stds: dict[str, np.ndarray]
    ci_lows: dict[str, np.ndarray]
    ci_highs: dict[str, np.ndarray]
    half_widths: dict[str, np.ndarray]
    seed: int
    n_reps: int
    alpha: float = 0.05
    sl_threshold_sec: float = 300.0
    elapsed_sec: float = 0.0

    @property
    def shape(self) -> tuple[int, int]:
        """Return ``(len(grid_x), len(grid_y))``."""
        return (len(self.grid_x), len(self.grid_y))

    def to_rows(self) -> list[dict[str, Any]]:
        """Flatten the 2D grid into one row per ``(x, y)`` cell."""
        rows: list[dict[str, Any]] = []
        for ix, x_val in enumerate(self.grid_x):
            for iy, y_val in enumerate(self.grid_y):
                scen_res = self.results[ix][iy]
                row: dict[str, Any] = {
                    "factor_x": self.factor_x.name,
                    "factor_y": self.factor_y.name,
                    "x_idx": ix,
                    "y_idx": iy,
                    "x_value": x_val,
                    "y_value": y_val,
                    "n_reps": len(scen_res.reps),
                }
                for m in self.metric_names:
                    row[f"{m}_mean"] = float(self.means[m][ix, iy])
                    row[f"{m}_std"] = float(self.stds[m][ix, iy])
                    row[f"{m}_ci_low"] = float(self.ci_lows[m][ix, iy])
                    row[f"{m}_ci_high"] = float(self.ci_highs[m][ix, iy])
                    row[f"{m}_half_width"] = float(self.half_widths[m][ix, iy])
                rows.append(row)
        return rows

    def to_csv(self, path: str | Path) -> Path:
        """Export :meth:`to_rows` to CSV at ``path``."""
        return export_rows_to_csv(self.to_rows(), path)


def run_grid_2d(
    base_config: ScenarioConfig,
    factor_x: FactorSpec,
    factor_y: FactorSpec,
    grid_x: Sequence[float],
    grid_y: Sequence[float],
    *,
    metrics: Sequence[str] = DEFAULT_ANALYSIS_METRICS,
    seed: int = 42,
    n_reps: int = 10,
    rep_start: int = 0,
    n_workers: int | None = None,
    trace_level: str = "off",
    sl_threshold_sec: float = 300.0,
    alpha: float = 0.05,
    progress_callback: Callable[[int, int], None] | None = None,
) -> Grid2DResult:
    """Evaluate a full ``grid_x x grid_y`` sweep under Common Random Numbers."""
    t0 = time.perf_counter()
    if factor_x.name == factor_y.name:
        raise ValueError(f"factor_x and factor_y must have distinct names, got {factor_x.name!r}")
    x_vals = [_ensure_finite(f"{factor_x.name}_grid", v) for v in grid_x]
    y_vals = [_ensure_finite(f"{factor_y.name}_grid", v) for v in grid_y]
    if not x_vals or not y_vals:
        raise ValueError("grid_x and grid_y must both be non-empty")
    metric_names = tuple(metrics)
    if not metric_names:
        raise ValueError("metrics must not be empty")

    nx, ny = len(x_vals), len(y_vals)
    results_mat: list[list[ScenarioResult]] = []
    means = {m: np.empty((nx, ny), dtype=float) for m in metric_names}
    stds = {m: np.empty((nx, ny), dtype=float) for m in metric_names}
    ci_lows = {m: np.empty((nx, ny), dtype=float) for m in metric_names}
    ci_highs = {m: np.empty((nx, ny), dtype=float) for m in metric_names}
    half_widths = {m: np.empty((nx, ny), dtype=float) for m in metric_names}

    total = nx * ny
    done = 0
    for ix, xv in enumerate(x_vals):
        row_res: list[ScenarioResult] = []
        for iy, yv in enumerate(y_vals):
            cfg = _apply_factors_row(base_config, (factor_x, factor_y), (xv, yv))
            scen_res = run_replications(
                cfg,
                seed=seed,
                n_reps=n_reps,
                rep_start=rep_start,
                n_workers=n_workers,
                trace_level=trace_level,
                sl_threshold_sec=sl_threshold_sec,
                alpha=alpha,
            )
            row_res.append(scen_res)
            metric_cis = _extract_metric_cis(
                scen_res,
                metric_names,
                sl_threshold_sec=sl_threshold_sec,
                alpha=alpha,
            )
            for m in metric_names:
                ci = metric_cis[m]
                means[m][ix, iy] = ci.mean
                stds[m][ix, iy] = ci.std
                ci_lows[m][ix, iy] = ci.ci_low
                ci_highs[m][ix, iy] = ci.ci_high
                half_widths[m][ix, iy] = ci.half_width
            done += 1
            if progress_callback is not None:
                progress_callback(done, total)
        results_mat.append(row_res)

    return Grid2DResult(
        factor_x=factor_x,
        factor_y=factor_y,
        grid_x=x_vals,
        grid_y=y_vals,
        metric_names=metric_names,
        results=results_mat,
        means=means,
        stds=stds,
        ci_lows=ci_lows,
        ci_highs=ci_highs,
        half_widths=half_widths,
        seed=int(seed),
        n_reps=_validate_positive_int("n_reps", n_reps),
        alpha=float(alpha),
        sl_threshold_sec=float(sl_threshold_sec),
        elapsed_sec=time.perf_counter() - t0,
    )


# ---------------------------------------------------------------------------
# Shared design-matrix evaluation (used by LHS+PRCC and Sobol)
# ---------------------------------------------------------------------------


def _evaluate_design_matrix(
    X: np.ndarray,
    factors: Sequence[FactorSpec],
    *,
    base_config: ScenarioConfig | None,
    metrics: Sequence[str] | None,
    evaluator: Callable[[Mapping[str, float]], Mapping[str, float]] | None,
    sim_seed: int,
    n_reps: int,
    rep_start: int,
    n_workers: int | None,
    trace_level: str,
    sl_threshold_sec: float,
    alpha: float,
    progress_callback: Callable[[int, int], None] | None,
) -> tuple[tuple[str, ...], dict[str, np.ndarray]]:
    n_evals = X.shape[0]
    if evaluator is None:
        if base_config is None:
            raise ValueError("base_config must be provided when evaluator is None")
        metric_names = tuple(DEFAULT_ANALYSIS_METRICS if metrics is None else metrics)
        if not metric_names:
            raise ValueError("metrics must not be empty")
        outputs = {m: np.empty(n_evals, dtype=float) for m in metric_names}
        for i in range(n_evals):
            cfg = _apply_factors_row(base_config, factors, X[i, :])
            scen_res = run_replications(
                cfg,
                seed=sim_seed,
                n_reps=n_reps,
                rep_start=rep_start,
                n_workers=n_workers,
                trace_level=trace_level,
                sl_threshold_sec=sl_threshold_sec,
                alpha=alpha,
            )
            metric_cis = _extract_metric_cis(
                scen_res,
                metric_names,
                sl_threshold_sec=sl_threshold_sec,
                alpha=alpha,
            )
            for m in metric_names:
                outputs[m][i] = metric_cis[m].mean
            if progress_callback is not None:
                progress_callback(i + 1, n_evals)
        return metric_names, outputs

    resolved_metrics: tuple[str, ...] | None = (
        None if metrics is None else tuple(metrics)
    )
    if resolved_metrics is not None and not resolved_metrics:
        raise ValueError("metrics must not be empty")
    outputs_map: dict[str, np.ndarray] | None = None

    for i in range(n_evals):
        param_dict = {
            f.name: float(X[i, j]) for j, f in enumerate(factors)
        }
        res_map = evaluator(param_dict)
        if not isinstance(res_map, Mapping):
            raise TypeError(
                f"evaluator must return a Mapping[str, float], got {type(res_map).__name__}"
            )
        if resolved_metrics is None:
            resolved_metrics = tuple(str(k) for k in res_map.keys())
            if not resolved_metrics:
                raise ValueError("evaluator returned an empty dictionary")
        if outputs_map is None:
            outputs_map = {m: np.empty(n_evals, dtype=float) for m in resolved_metrics}
        for m in resolved_metrics:
            if m not in res_map:
                raise KeyError(f"Metric {m!r} missing from evaluator output at row {i}")
            outputs_map[m][i] = _ensure_finite(f"evaluator[{m!r}]", res_map[m])
        if progress_callback is not None:
            progress_callback(i + 1, n_evals)

    assert resolved_metrics is not None and outputs_map is not None
    return resolved_metrics, outputs_map


# ---------------------------------------------------------------------------
# 4. Latin Hypercube Sampling (LHS) + PRCC
# ---------------------------------------------------------------------------


def generate_lhs_samples(
    factors: Sequence[FactorSpec],
    n_samples: int,
    *,
    seed: int = 42,
) -> np.ndarray:
    """Generate a Latin Hypercube design scaled to each factor's ``[low, high]``."""
    factor_list = _validate_unique_factors(factors)
    n = _validate_positive_int("n_samples", n_samples)
    d = len(factor_list)

    sampler = qmc.LatinHypercube(d=d, seed=int(seed))
    unit = sampler.random(n=n)
    lows = np.array([f.low for f in factor_list], dtype=float)
    highs = np.array([f.high for f in factor_list], dtype=float)
    return lows[None, :] + unit * (highs - lows)[None, :]


def compute_prcc(
    X: np.ndarray,
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Partial Rank Correlation Coefficients (PRCC) and two-sided p-values.

    Parameters
    ----------
    X:
        2D design matrix of shape ``(n_samples, n_factors)``.
    y:
        1D output vector of shape ``(n_samples,)``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(prcc, pvalues)`` each of shape ``(n_factors,)``. Degenerate or
        zero-variance columns safely yield ``prcc = 0.0`` and ``pvalue = 1.0``.
    """
    x_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if x_arr.ndim != 2:
        raise ValueError(f"X must be 2D, got shape {x_arr.shape}")
    if y_arr.ndim != 1:
        raise ValueError(f"y must be 1D, got shape {y_arr.shape}")
    n, d = x_arr.shape
    if y_arr.shape[0] != n:
        raise ValueError(
            f"X and y sample counts do not match: {n} vs {y_arr.shape[0]}"
        )
    if n < 3:
        raise ValueError(f"At least 3 samples are required for PRCC, got {n}")
    if d < 1:
        raise ValueError("X must have at least 1 factor column")
    if not np.all(np.isfinite(x_arr)) or not np.all(np.isfinite(y_arr)):
        raise ValueError("X and y must contain only finite values")

    rx = np.column_stack(
        [scipy_stats.rankdata(x_arr[:, j], method="average") for j in range(d)]
    )
    ry = scipy_stats.rankdata(y_arr, method="average")

    prcc = np.zeros(d, dtype=float)
    pvalues = np.ones(d, dtype=float)

    if float(np.std(ry)) <= 1e-15:
        return prcc, pvalues

    ones = np.ones((n, 1), dtype=float)
    col_non_const = np.array([float(np.std(rx[:, j])) > 1e-15 for j in range(d)])

    for j in range(d):
        if not col_non_const[j]:
            prcc[j] = 0.0
            pvalues[j] = 1.0
            continue

        other_cols = [k for k in range(d) if k != j and col_non_const[k]]
        if other_cols:
            design = np.hstack([ones, rx[:, other_cols]])
        else:
            design = ones

        beta_x, _, rank_design, _ = np.linalg.lstsq(design, rx[:, j], rcond=None)
        beta_y, _, _, _ = np.linalg.lstsq(design, ry, rcond=None)
        res_x = rx[:, j] - design @ beta_x
        res_y = ry - design @ beta_y

        norm_x = float(np.linalg.norm(res_x))
        norm_y = float(np.linalg.norm(res_y))
        if norm_x <= 1e-12 or norm_y <= 1e-12:
            prcc[j] = 0.0
            pvalues[j] = 1.0
            continue

        r = float(np.clip(np.dot(res_x, res_y) / (norm_x * norm_y), -1.0, 1.0))
        prcc[j] = r

        k_cov = max(0, int(rank_design) - 1)
        df = n - 2 - k_cov
        if df <= 0:
            pvalues[j] = 1.0
        elif abs(r) >= 1.0 - 1e-15:
            pvalues[j] = 0.0
        else:
            t_stat = r * math.sqrt(df / max(1e-30, 1.0 - r * r))
            pvalues[j] = float(2.0 * scipy_stats.t.sf(abs(t_stat), df=df))

    return prcc, pvalues


@dataclass
class LHSPRCCResult:
    """Results of Latin Hypercube Sampling and PRCC sensitivity analysis."""

    factors: list[FactorSpec]
    metric_names: tuple[str, ...]
    samples: np.ndarray
    outputs: dict[str, np.ndarray]
    prcc_by_metric: dict[str, dict[str, float]]
    pvalues_by_metric: dict[str, dict[str, float]]
    lhs_seed: int
    sim_seed: int
    n_reps: int
    elapsed_sec: float = 0.0

    def ranked_factors(self, metric: str) -> list[tuple[str, float, float]]:
        """Return ``[(factor_name, prcc, pvalue), ...]`` sorted by ``|prcc|`` descending."""
        if metric not in self.prcc_by_metric:
            raise KeyError(f"Unknown metric {metric!r}")
        prcc_map = self.prcc_by_metric[metric]
        pval_map = self.pvalues_by_metric[metric]
        items = [(f.name, prcc_map[f.name], pval_map[f.name]) for f in self.factors]
        items.sort(key=lambda item: abs(item[1]), reverse=True)
        return items

    def to_rows(self) -> list[dict[str, Any]]:
        """Return tidy rows (one row per ``(metric, factor)``) with rank by ``|prcc|``."""
        rows: list[dict[str, Any]] = []
        n_samples = int(self.samples.shape[0])
        for m in self.metric_names:
            ranked = self.ranked_factors(m)
            rank_map = {name: idx for idx, (name, _, _) in enumerate(ranked, start=1)}
            for f in self.factors:
                val = self.prcc_by_metric[m][f.name]
                rows.append(
                    {
                        "metric": m,
                        "factor": f.name,
                        "label": f.label,
                        "rank": rank_map[f.name],
                        "prcc": val,
                        "abs_prcc": abs(val),
                        "pvalue": self.pvalues_by_metric[m][f.name],
                        "n_samples": n_samples,
                    }
                )
        return rows

    def samples_to_rows(self) -> list[dict[str, Any]]:
        """Return one row per LHS sample point with factor values and metric outputs."""
        rows: list[dict[str, Any]] = []
        for i in range(self.samples.shape[0]):
            row: dict[str, Any] = {"sample_idx": i}
            for j, f in enumerate(self.factors):
                row[f.name] = float(self.samples[i, j])
            for m in self.metric_names:
                row[m] = float(self.outputs[m][i])
            rows.append(row)
        return rows

    def to_csv(self, path: str | Path) -> Path:
        """Export :meth:`to_rows` to CSV at ``path``."""
        return export_rows_to_csv(self.to_rows(), path)


def run_lhs_prcc(
    base_config: ScenarioConfig | None,
    factors: Sequence[FactorSpec],
    *,
    n_samples: int = 64,
    metrics: Sequence[str] | None = None,
    evaluator: Callable[[Mapping[str, float]], Mapping[str, float]] | None = None,
    lhs_seed: int = 42,
    sim_seed: int = 42,
    n_reps: int = 5,
    rep_start: int = 0,
    n_workers: int | None = None,
    trace_level: str = "off",
    sl_threshold_sec: float = 300.0,
    alpha: float = 0.05,
    progress_callback: Callable[[int, int], None] | None = None,
) -> LHSPRCCResult:
    """Run Latin Hypercube Sampling and compute PRCC across target metrics."""
    t0 = time.perf_counter()
    factor_list = _validate_unique_factors(factors)
    n = _validate_positive_int("n_samples", n_samples)
    if n < 3:
        raise ValueError(f"n_samples must be >= 3 for PRCC, got {n}")

    samples = generate_lhs_samples(factor_list, n, seed=lhs_seed)
    metric_names, outputs = _evaluate_design_matrix(
        samples,
        factor_list,
        base_config=base_config,
        metrics=metrics,
        evaluator=evaluator,
        sim_seed=sim_seed,
        n_reps=n_reps,
        rep_start=rep_start,
        n_workers=n_workers,
        trace_level=trace_level,
        sl_threshold_sec=sl_threshold_sec,
        alpha=alpha,
        progress_callback=progress_callback,
    )

    prcc_by_metric: dict[str, dict[str, float]] = {}
    pvalues_by_metric: dict[str, dict[str, float]] = {}
    for m in metric_names:
        prcc_arr, pval_arr = compute_prcc(samples, outputs[m])
        prcc_by_metric[m] = {
            f.name: float(prcc_arr[j]) for j, f in enumerate(factor_list)
        }
        pvalues_by_metric[m] = {
            f.name: float(pval_arr[j]) for j, f in enumerate(factor_list)
        }

    return LHSPRCCResult(
        factors=factor_list,
        metric_names=metric_names,
        samples=samples,
        outputs=outputs,
        prcc_by_metric=prcc_by_metric,
        pvalues_by_metric=pvalues_by_metric,
        lhs_seed=int(lhs_seed),
        sim_seed=int(sim_seed),
        n_reps=_validate_positive_int("n_reps", n_reps),
        elapsed_sec=time.perf_counter() - t0,
    )


# ---------------------------------------------------------------------------
# 5. Sobol sensitivity indices (SALib + safe Saltelli/Jansen fallback)
# ---------------------------------------------------------------------------


def _try_import_salib() -> tuple[Any, Any] | None:
    try:
        from SALib.analyze import sobol as salib_sobol_analyze
        from SALib.sample import sobol as salib_sobol_sample
    except ImportError:
        return None
    return salib_sobol_sample, salib_sobol_analyze


def _generate_saltelli_fallback(
    problem: Mapping[str, Any],
    n_base: int,
    *,
    calc_second_order: bool,
    seed: int,
) -> np.ndarray:
    d = int(problem["num_vars"])
    bounds = np.asarray(problem["bounds"], dtype=float)
    lows = bounds[:, 0]
    highs = bounds[:, 1]

    sobol_seq = qmc.Sobol(d=2 * d, scramble=True, seed=int(seed))
    m_pow = max(1, math.ceil(math.log2(n_base)))
    unit_ab = sobol_seq.random_base2(m=m_pow)[:n_base]
    a_mat = lows[None, :] + unit_ab[:, :d] * (highs - lows)[None, :]
    b_mat = lows[None, :] + unit_ab[:, d:] * (highs - lows)[None, :]

    step = (2 * d + 2) if calc_second_order else (d + 2)
    out = np.empty((n_base * step, d), dtype=float)
    for i in range(n_base):
        offset = i * step
        out[offset] = a_mat[i]
        for j in range(d):
            ab_row = a_mat[i].copy()
            ab_row[j] = b_mat[i, j]
            out[offset + 1 + j] = ab_row
        if calc_second_order:
            for j in range(d):
                ba_row = b_mat[i].copy()
                ba_row[j] = a_mat[i, j]
                out[offset + 1 + d + j] = ba_row
        out[offset + step - 1] = b_mat[i]
    return out


def _saltelli_jansen_estimates(
    y_a: np.ndarray,
    y_b: np.ndarray,
    y_ab: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    pooled = np.concatenate([y_a, y_b])
    var_y = float(np.var(pooled, ddof=1)) if pooled.size > 1 else 0.0
    if var_y <= 1e-15:
        d = y_ab.shape[1]
        return np.zeros(d, dtype=float), np.zeros(d, dtype=float)

    mean_y = float(np.mean(pooled))
    yb_centered = y_b - mean_y
    s1 = np.mean(yb_centered[:, None] * (y_ab - y_a[:, None]), axis=0) / var_y
    st = 0.5 * np.mean((y_a[:, None] - y_ab) ** 2, axis=0) / var_y
    return s1, st


def _compute_sobol_fallback(
    problem: Mapping[str, Any],
    y: np.ndarray,
    *,
    calc_second_order: bool,
    num_resamples: int,
    conf_level: float,
    seed: int,
) -> dict[str, Any]:
    d = int(problem["num_vars"])
    step = (2 * d + 2) if calc_second_order else (d + 2)
    if y.size == 0 or y.size % step != 0:
        raise ValueError(
            f"Sobol output length {y.size} must be a positive multiple of step={step}"
        )
    n_base = y.size // step

    y_a = y[0::step]
    y_b = y[(step - 1)::step]
    y_ab = np.column_stack([y[(1 + j)::step] for j in range(d)])

    s1, st = _saltelli_jansen_estimates(y_a, y_b, y_ab)

    if n_base < 2 or num_resamples < 2 or float(np.ptp(y)) <= 1e-15:
        zeros = np.zeros(d, dtype=float)
        return {
            "S1": s1,
            "ST": st,
            "S1_conf": zeros.copy(),
            "ST_conf": zeros.copy(),
            "backend": "fallback",
        }

    rng = np.random.default_rng(int(seed))
    boot_s1 = np.empty((num_resamples, d), dtype=float)
    boot_st = np.empty((num_resamples, d), dtype=float)
    for b in range(num_resamples):
        idx = rng.integers(0, n_base, size=n_base)
        b_s1, b_st = _saltelli_jansen_estimates(y_a[idx], y_b[idx], y_ab[idx])
        boot_s1[b] = b_s1
        boot_st[b] = b_st

    z = float(scipy_stats.norm.ppf(0.5 + 0.5 * float(conf_level)))
    s1_conf = z * np.std(boot_s1, axis=0, ddof=1)
    st_conf = z * np.std(boot_st, axis=0, ddof=1)

    return {
        "S1": np.asarray(s1, dtype=float),
        "ST": np.asarray(st, dtype=float),
        "S1_conf": np.asarray(s1_conf, dtype=float),
        "ST_conf": np.asarray(st_conf, dtype=float),
        "backend": "fallback",
    }


def compute_sobol(
    problem: Mapping[str, Any],
    y: Sequence[float] | np.ndarray,
    *,
    calc_second_order: bool = False,
    num_resamples: int = 100,
    conf_level: float = 0.95,
    seed: int = 42,
    backend: SobolBackendRequest = "auto",
) -> dict[str, Any]:
    """Compute first-order (``S1``) and total-effect (``ST``) Sobol indices.

    Uses ``SALib.analyze.sobol.analyze`` when available and ``backend != "fallback"``;
    if ``SALib`` cannot be imported and ``backend == "auto"``, transparently
    falls back to the internal Saltelli/Jansen estimator.
    """
    if backend not in ("auto", "salib", "fallback"):
        raise ValueError(f"Invalid Sobol backend {backend!r}")
    y_arr = np.asarray(y, dtype=float)
    if y_arr.ndim != 1:
        raise ValueError(f"y must be 1D, got shape {y_arr.shape}")
    if y_arr.size == 0 or not np.all(np.isfinite(y_arr)):
        raise ValueError("y must be non-empty and finite")

    d = int(problem["num_vars"])
    use_salib = False
    salib_mods: tuple[Any, Any] | None = None
    if backend != "fallback":
        salib_mods = _try_import_salib()
        if salib_mods is None:
            if backend == "salib":
                raise ImportError("SALib is required when backend='salib'")
        else:
            use_salib = True

    used_backend: SobolBackend = "salib" if use_salib else "fallback"

    if float(np.ptp(y_arr)) <= 1e-15:
        zeros = np.zeros(d, dtype=float)
        return {
            "S1": zeros.copy(),
            "ST": zeros.copy(),
            "S1_conf": zeros.copy(),
            "ST_conf": zeros.copy(),
            "backend": used_backend,
        }

    if use_salib and salib_mods is not None:
        _, salib_analyze = salib_mods
        si = salib_analyze.analyze(
            dict(problem),
            y_arr,
            calc_second_order=bool(calc_second_order),
            num_resamples=int(num_resamples),
            conf_level=float(conf_level),
            print_to_console=False,
            seed=int(seed),
        )
        return {
            "S1": np.asarray(si["S1"], dtype=float),
            "ST": np.asarray(si["ST"], dtype=float),
            "S1_conf": np.asarray(si["S1_conf"], dtype=float),
            "ST_conf": np.asarray(si["ST_conf"], dtype=float),
            "backend": "salib",
        }

    return _compute_sobol_fallback(
        problem,
        y_arr,
        calc_second_order=bool(calc_second_order),
        num_resamples=int(num_resamples),
        conf_level=float(conf_level),
        seed=int(seed),
    )


@dataclass
class SobolResult:
    """Results of Sobol global variance-based sensitivity analysis."""

    factors: list[FactorSpec]
    metric_names: tuple[str, ...]
    samples: np.ndarray
    outputs: dict[str, np.ndarray]
    S1: dict[str, dict[str, float]]
    ST: dict[str, dict[str, float]]
    S1_conf: dict[str, dict[str, float]]
    ST_conf: dict[str, dict[str, float]]
    backend: SobolBackend
    n_base: int
    calc_second_order: bool
    sobol_seed: int
    sim_seed: int
    n_reps: int
    elapsed_sec: float = 0.0

    def ranked_factors(self, metric: str) -> list[tuple[str, float, float]]:
        """Return ``[(factor_name, S1, ST), ...]`` sorted by ``ST`` descending."""
        if metric not in self.ST:
            raise KeyError(f"Unknown metric {metric!r}")
        items = [
            (f.name, self.S1[metric][f.name], self.ST[metric][f.name])
            for f in self.factors
        ]
        items.sort(key=lambda item: item[2], reverse=True)
        return items

    def to_rows(self) -> list[dict[str, Any]]:
        """Return tidy rows (one row per ``(metric, factor)``) with ``S1``, ``ST``, and CIs."""
        rows: list[dict[str, Any]] = []
        n_evals = int(self.samples.shape[0])
        for m in self.metric_names:
            ranked = self.ranked_factors(m)
            rank_map = {name: idx for idx, (name, _, _) in enumerate(ranked, start=1)}
            for f in self.factors:
                rows.append(
                    {
                        "metric": m,
                        "factor": f.name,
                        "label": f.label,
                        "rank": rank_map[f.name],
                        "S1": self.S1[m][f.name],
                        "S1_conf": self.S1_conf[m][f.name],
                        "ST": self.ST[m][f.name],
                        "ST_conf": self.ST_conf[m][f.name],
                        "backend": self.backend,
                        "n_base": self.n_base,
                        "n_evals": n_evals,
                    }
                )
        return rows

    def to_csv(self, path: str | Path) -> Path:
        """Export :meth:`to_rows` to CSV at ``path``."""
        return export_rows_to_csv(self.to_rows(), path)


def run_sobol(
    base_config: ScenarioConfig | None,
    factors: Sequence[FactorSpec],
    *,
    n_base: int = 32,
    metrics: Sequence[str] | None = None,
    evaluator: Callable[[Mapping[str, float]], Mapping[str, float]] | None = None,
    calc_second_order: bool = False,
    num_resamples: int = 100,
    conf_level: float = 0.95,
    sobol_seed: int = 42,
    sim_seed: int = 42,
    n_reps: int = 5,
    rep_start: int = 0,
    n_workers: int | None = None,
    trace_level: str = "off",
    sl_threshold_sec: float = 300.0,
    alpha: float = 0.05,
    backend: SobolBackendRequest = "auto",
    progress_callback: Callable[[int, int], None] | None = None,
) -> SobolResult:
    """Run Sobol sensitivity analysis using ``SALib`` or the Saltelli/Jansen fallback."""
    t0 = time.perf_counter()
    if backend not in ("auto", "salib", "fallback"):
        raise ValueError(f"Invalid Sobol backend {backend!r}")
    factor_list = _validate_unique_factors(factors)
    for f in factor_list:
        if f.low >= f.high:
            raise ValueError(
                f"Sobol requires strict bounds low < high for factor {f.name!r}, got [{f.low}, {f.high}]"
            )
    n_base_int = _validate_positive_int("n_base", n_base)

    problem: dict[str, Any] = {
        "num_vars": len(factor_list),
        "names": [f.name for f in factor_list],
        "bounds": [[float(f.low), float(f.high)] for f in factor_list],
    }

    salib_mods: tuple[Any, Any] | None = None
    if backend != "fallback":
        salib_mods = _try_import_salib()
        if salib_mods is None and backend == "salib":
            raise ImportError("SALib is required when backend='salib'")

    if salib_mods is not None:
        salib_sample, _ = salib_mods
        samples = np.asarray(
            salib_sample.sample(
                problem,
                n_base_int,
                calc_second_order=bool(calc_second_order),
                seed=int(sobol_seed),
            ),
            dtype=float,
        )
        used_backend: SobolBackend = "salib"
    else:
        samples = _generate_saltelli_fallback(
            problem,
            n_base_int,
            calc_second_order=bool(calc_second_order),
            seed=int(sobol_seed),
        )
        used_backend = "fallback"

    metric_names, outputs = _evaluate_design_matrix(
        samples,
        factor_list,
        base_config=base_config,
        metrics=metrics,
        evaluator=evaluator,
        sim_seed=sim_seed,
        n_reps=n_reps,
        rep_start=rep_start,
        n_workers=n_workers,
        trace_level=trace_level,
        sl_threshold_sec=sl_threshold_sec,
        alpha=alpha,
        progress_callback=progress_callback,
    )

    s1_map: dict[str, dict[str, float]] = {}
    st_map: dict[str, dict[str, float]] = {}
    s1_conf_map: dict[str, dict[str, float]] = {}
    st_conf_map: dict[str, dict[str, float]] = {}

    for m in metric_names:
        si = compute_sobol(
            problem,
            outputs[m],
            calc_second_order=bool(calc_second_order),
            num_resamples=int(num_resamples),
            conf_level=float(conf_level),
            seed=int(sobol_seed),
            backend=used_backend,
        )
        s1_map[m] = {f.name: float(si["S1"][j]) for j, f in enumerate(factor_list)}
        st_map[m] = {f.name: float(si["ST"][j]) for j, f in enumerate(factor_list)}
        s1_conf_map[m] = {
            f.name: float(si["S1_conf"][j]) for j, f in enumerate(factor_list)
        }
        st_conf_map[m] = {
            f.name: float(si["ST_conf"][j]) for j, f in enumerate(factor_list)
        }

    return SobolResult(
        factors=factor_list,
        metric_names=metric_names,
        samples=samples,
        outputs=outputs,
        S1=s1_map,
        ST=st_map,
        S1_conf=s1_conf_map,
        ST_conf=st_conf_map,
        backend=used_backend,
        n_base=n_base_int,
        calc_second_order=bool(calc_second_order),
        sobol_seed=int(sobol_seed),
        sim_seed=int(sim_seed),
        n_reps=_validate_positive_int("n_reps", n_reps),
        elapsed_sec=time.perf_counter() - t0,
    )


__all__ = [
    "DEFAULT_ANALYSIS_METRICS",
    "FactorSpec",
    "Grid2DResult",
    "LHSPRCCResult",
    "OAT1DPoint",
    "OAT1DResult",
    "SobolBackend",
    "SobolBackendRequest",
    "SobolResult",
    "TornadoEntry",
    "TornadoResult",
    "apply_factor",
    "compute_prcc",
    "compute_sobol",
    "export_rows_to_csv",
    "generate_lhs_samples",
    "get_config_param",
    "run_grid_2d",
    "run_lhs_prcc",
    "run_oat_1d",
    "run_sobol",
    "run_tornado",
    "set_config_param",
]
