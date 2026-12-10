"""Reproducible coursework experiment suite for ``pvzsim``.

Runs all 7 research blocks for the coursework and saves outputs strictly as
CSV tables + PNG/SVG figures (no HTML reports):
1. ``calibration``        -- empirical chronometry fitting (K-S, AD, AIC)
2. ``staffing``           -- shift comparisons, paired CRN, constrained staff-hours optimization
3. ``logistics_policies`` -- flight schedule, notify_at, hot_pick, break_policy="zero_cap"
4. ``dispatch_policies``  -- non_preemptive_steps vs aging vs preemptive_resume
5. ``sensitivity``        -- 1D OAT around rho~1, Tornado +-20%, 2D grid, LHS + PRCC
6. ``stress``             -- baseline, black_friday, flight_delay_3h, staff_absence, warehouse_overflow
7. ``validation``         -- all 10 analytical & Kolmogorov ODE benchmarks

Safe for Windows ``spawn`` multiprocessing: no top-level execution on import.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import argparse
import copy
import math
import os
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from scipy import stats as scipy_stats

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pvzsim.core.stats import paired_crn_comparison
from pvzsim.experiments.analysis import (
    FactorSpec,
    export_rows_to_csv,
    run_grid_2d,
    run_lhs_prcc,
    run_oat_1d,
    run_tornado,
)
from pvzsim.experiments.calibration import (
    CALIBRATION_FAMILIES,
    CalibrationReport,
    calibrate_operations_from_csv,
    load_chronometry_csv,
)
from pvzsim.experiments.runner import (
    PairedCRNResult,
    ScenarioResult,
    run_paired_crn,
    run_replications,
)
from pvzsim.experiments.scenarios import (
    compute_daily_staff_hours,
    generate_candidate_shift_configs,
    optimize_staffing_schedule,
    scenario_baseline,
    scenario_black_friday,
    scenario_dispatch_policy,
    scenario_evening_flight_18,
    scenario_flight_delay_3h,
    scenario_morning_flight,
    scenario_notify_at,
    scenario_single_staff,
    scenario_staff_absence,
    scenario_two_staff_full_day,
    scenario_warehouse_overflow,
)
from pvzsim.gui.experiments_ui import run_all_benchmarks
from pvzsim.model.config import SECONDS_PER_HOUR, ScenarioConfig

ALL_SECTIONS: tuple[str, ...] = (
    "calibration",
    "staffing",
    "logistics_policies",
    "dispatch_policies",
    "sensitivity",
    "stress",
    "validation",
)

CORE_KPIS: tuple[str, ...] = (
    "sl",
    "sl_served",
    "wq1_mean",
    "wq2_mean",
    "p_lost",
    "p_balk",
    "p_renege",
    "instant_fill_rate_visit",
    "instant_fill_rate_parcel",
    "dock_to_ready_mean",
    "dock_to_stock_mean",
    "staff_utilization",
    "shelf_mean",
    "shelf_fill_ratio",
    "overflow_prob",
    "overtime_sec",
    "economic_cost_C",
)


@dataclass(frozen=True)
class ModeBudget:
    """Simulation budget settings for ``smoke`` vs ``full`` coursework runs."""

    mode: str
    horizon_days: float
    warmup_days: float
    sens_horizon_days: float
    sens_warmup_days: float
    n_reps: int
    n_reps_opt: int
    n_reps_oat: int
    n_reps_tornado: int
    n_reps_grid: int
    n_reps_lhs: int
    lhs_samples: int
    calibration_bootstrap: int
    validation_budget: str
    oat_grid: tuple[float, ...]
    tornado_factors: tuple[FactorSpec, ...]
    grid_ks: tuple[float, ...]
    grid_tstore_days: tuple[float, ...]


_SENS_FACTORS_FULL: tuple[FactorSpec, ...] = (
    FactorSpec(
        "rate_multiplier",
        "Множитель потока λ",
        0.6,
        1.7,
        path="arrivals.rate_multiplier",
        baseline=1.0,
    ),
    FactorSpec(
        "K_s",
        "Ёмкость полок K_s",
        150.0,
        550.0,
        path="logistics.K_s",
        baseline=550.0,
    ),
    FactorSpec(
        "T_store_days",
        "Срок хранения (сут)",
        3.0,
        14.0,
        path="logistics.T_store_days",
        baseline=7.0,
    ),
    FactorSpec(
        "search_mean",
        "Поиск посылки (сек)",
        15.0,
        60.0,
        path="operations.search.mean",
        baseline=30.0,
    ),
    FactorSpec(
        "p_fitting",
        "Доля примерки",
        0.05,
        0.40,
        path="customer.p_fitting",
        baseline=0.18,
    ),
    FactorSpec(
        "p_refusal",
        "Доля отказов",
        0.01,
        0.18,
        path="customer.p_refusal",
        baseline=0.06,
    ),
)

_TORNADO_FACTORS_FULL: tuple[FactorSpec, ...] = (
    _SENS_FACTORS_FULL[0],
    _SENS_FACTORS_FULL[3],
    FactorSpec(
        "identify_mean",
        "Идентификация (сек)",
        6.0,
        24.0,
        path="operations.identify.mean",
        baseline=15.0,
    ),
    FactorSpec(
        "handover_mean",
        "Выдача (сек)",
        10.0,
        40.0,
        path="operations.handover.mean",
        baseline=20.0,
    ),
    _SENS_FACTORS_FULL[1],
    _SENS_FACTORS_FULL[4],
)

_TORNADO_FACTORS_SMOKE: tuple[FactorSpec, ...] = (
    _SENS_FACTORS_FULL[0],
    _SENS_FACTORS_FULL[3],
    _SENS_FACTORS_FULL[4],
)


def build_budget(mode: str) -> ModeBudget:
    """Return computation budget for ``mode`` (``'smoke'`` or ``'full'``)."""
    norm = str(mode).strip().lower()
    if norm == "smoke":
        return ModeBudget(
            mode="smoke",
            horizon_days=1.0,
            warmup_days=0.0,
            sens_horizon_days=1.0,
            sens_warmup_days=0.0,
            n_reps=2,
            n_reps_opt=2,
            n_reps_oat=2,
            n_reps_tornado=2,
            n_reps_grid=2,
            n_reps_lhs=2,
            lhs_samples=8,
            calibration_bootstrap=25,
            validation_budget="fast",
            oat_grid=(0.7, 1.0, 1.4),
            tornado_factors=_TORNADO_FACTORS_SMOKE,
            grid_ks=(150.0, 550.0),
            grid_tstore_days=(3.0, 7.0),
        )
    if norm == "full":
        return ModeBudget(
            mode="full",
            horizon_days=7.0,
            warmup_days=2.0,
            sens_horizon_days=4.0,
            sens_warmup_days=1.0,
            n_reps=16,
            n_reps_opt=12,
            n_reps_oat=8,
            n_reps_tornado=8,
            n_reps_grid=6,
            n_reps_lhs=5,
            lhs_samples=32,
            calibration_bootstrap=250,
            validation_budget="standard",
            oat_grid=(0.6, 0.75, 0.9, 1.0, 1.1, 1.25, 1.4, 1.6),
            tornado_factors=_TORNADO_FACTORS_FULL,
            grid_ks=(150.0, 250.0, 350.0, 450.0, 550.0),
            grid_tstore_days=(3.0, 5.0, 7.0, 10.0, 14.0),
        )
    raise ValueError(f"Unsupported mode {mode!r}; expected 'smoke' or 'full'")


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.5,
        }
    )


def _save_figure(fig: Figure, output_dir: Path, stem: str) -> tuple[Path, Path]:
    """Save figure strictly as PNG + SVG and close it to free resources."""
    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / f"{stem}.png"
    svg_path = output_dir / f"{stem}.svg"
    fig.savefig(png_path, dpi=150, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)
    return png_path, svg_path


def _apply_horizon(
    cfg: ScenarioConfig,
    horizon_days: float,
    warmup_days: float,
) -> ScenarioConfig:
    out = copy.deepcopy(cfg)
    out.general.horizon_days = float(horizon_days)
    out.general.warmup_days = float(min(warmup_days, max(0.0, horizon_days - 0.5)))
    return out


def _resolve_workers(mode: str, workers_arg: int | None) -> int:
    if workers_arg is not None:
        if workers_arg < 1:
            raise ValueError(f"--workers must be >= 1, got {workers_arg}")
        return int(workers_arg)
    if mode == "smoke":
        return 1
    return max(1, min(6, os.cpu_count() or 4))


def _scenario_summary_row(
    label: str,
    cfg: ScenarioConfig,
    scen_res: ScenarioResult,
    *,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "scenario": label,
        "config_name": cfg.name,
        "n_reps": len(scen_res.reps),
        "staff_hours_per_day": compute_daily_staff_hours(cfg),
    }
    if extra:
        row.update(extra)
    metrics = scen_res.summary.metrics
    for kpi in CORE_KPIS:
        if kpi in metrics:
            ci = metrics[kpi]
            row[f"{kpi}_mean"] = ci.mean
            row[f"{kpi}_std"] = ci.std
            row[f"{kpi}_ci_low"] = ci.ci_low
            row[f"{kpi}_ci_high"] = ci.ci_high
    on_break_vals = [
        float(r.staff_time_by_state.get("ON_BREAK", 0.0)) for r in scen_res.results
    ]
    row["on_break_sec_mean"] = float(np.mean(on_break_vals)) if on_break_vals else 0.0
    return row


def _paired_crn_rows(
    pair_name: str,
    paired: PairedCRNResult,
    *,
    extra: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for metric_name, comp in paired.comparisons.items():
        row: dict[str, Any] = {
            "pair": pair_name,
            "scenario_a": paired.result_a.config_name,
            "scenario_b": paired.result_b.config_name,
            "metric": metric_name,
            "n_reps": comp.n,
            "mean_a": comp.mean_a,
            "mean_b": comp.mean_b,
            "mean_diff_a_minus_b": comp.mean_diff,
            "std_diff": comp.std_diff,
            "ci_low": comp.ci_low,
            "ci_high": comp.ci_high,
            "t_stat": comp.t_stat,
            "t_pvalue": comp.t_pvalue,
            "wilcoxon_stat": comp.wilcoxon_stat,
            "wilcoxon_pvalue": comp.wilcoxon_pvalue,
            "significant_05": bool(comp.t_pvalue < 0.05),
        }
        if extra:
            row.update(extra)
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Section 1: Empirical chronometry calibration
# ---------------------------------------------------------------------------


def _eval_fitted_pdf(family: str, params: dict[str, float], x: np.ndarray) -> np.ndarray:
    if family == "gamma":
        return scipy_stats.gamma.pdf(x, a=params["k"], scale=params["scale"])
    if family == "lognormal":
        return scipy_stats.lognorm.pdf(
            x, s=params["sigma"], scale=math.exp(params["mu"])
        )
    if family == "weibull":
        return scipy_stats.weibull_min.pdf(x, c=params["k"], scale=params["scale"])
    if family == "exp":
        return scipy_stats.expon.pdf(x, scale=params["scale"])
    return np.zeros_like(x)


def run_section_calibration(
    output_dir: Path,
    budget: ModeBudget,
    seed: int,
) -> dict[str, Any]:
    """Calibrate operation distributions from ``data/chronometry_template.csv``."""
    csv_input = _REPO_ROOT / "data" / "chronometry_template.csv"
    samples_by_op = load_chronometry_csv(csv_input)
    reports: dict[str, CalibrationReport] = calibrate_operations_from_csv(
        csv_input,
        families=CALIBRATION_FAMILIES,
        seed=seed,
        bootstrap_samples=budget.calibration_bootstrap,
    )

    all_rows: list[dict[str, Any]] = []
    best_rows: list[dict[str, Any]] = []
    for op, rep in reports.items():
        best_fam = rep.best_fit.family
        for fam, fit in rep.all_fits.items():
            all_rows.append(
                {
                    "operation": op,
                    "family": fam,
                    "is_best": fam == best_fam,
                    "n": fit.n,
                    "sample_mean": rep.moments.mean,
                    "sample_scv": rep.moments.scv,
                    "fit_mean": fit.mean,
                    "fit_scv": fit.scv,
                    "ks_stat": fit.ks_stat,
                    "ks_pvalue": fit.ks_pvalue,
                    "ad_stat": fit.ad_stat,
                    "ad_pvalue": fit.ad_pvalue,
                    "log_likelihood": fit.log_likelihood,
                    "aic": fit.aic,
                    "params": str(dict(fit.params)),
                }
            )
        bf = rep.best_fit
        best_rows.append(
            {
                "operation": op,
                "best_family": bf.family,
                "n": bf.n,
                "sample_mean": rep.moments.mean,
                "sample_scv": rep.moments.scv,
                "mean": bf.mean,
                "scv": bf.scv,
                "ks_stat": bf.ks_stat,
                "ks_pvalue": bf.ks_pvalue,
                "ad_stat": bf.ad_stat,
                "ad_pvalue": bf.ad_pvalue,
                "aic": bf.aic,
                "median": rep.moments.median,
                "q90": rep.moments.q90,
                "q95": rep.moments.q95,
            }
        )

    export_rows_to_csv(all_rows, output_dir / "01_calibration_summary.csv")
    export_rows_to_csv(best_rows, output_dir / "01_calibration_best.csv")

    ops = list(reports.keys())
    n_ops = len(ops)
    ncols = 4 if n_ops > 4 else max(1, n_ops)
    nrows = math.ceil(n_ops / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.0 * ncols, 3.3 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    family_colors = {
        "gamma": "#2563eb",
        "lognormal": "#dc2626",
        "weibull": "#16a34a",
        "exp": "#9333ea",
    }

    for idx, op in enumerate(ops):
        ax = axes_flat[idx]
        rep = reports[op]
        arr = np.asarray(samples_by_op[op], dtype=float)
        bins = min(14, max(8, int(round(math.sqrt(arr.size) * 1.5))))
        ax.hist(
            arr,
            bins=bins,
            density=True,
            color="#cbd5e1",
            edgecolor="#475569",
            alpha=0.75,
            label="Замеры",
        )
        x_hi = float(np.quantile(arr, 0.99)) * 1.15
        x_lo = max(1e-3, float(np.min(arr)) * 0.5)
        x_grid = np.linspace(x_lo, max(x_lo + 1.0, x_hi), 220)
        for fam, fit in rep.all_fits.items():
            is_best = fam == rep.best_fit.family
            y_pdf = _eval_fitted_pdf(fam, fit.params, x_grid)
            ax.plot(
                x_grid,
                y_pdf,
                color=family_colors.get(fam, "#0f172a"),
                linewidth=2.2 if is_best else 1.1,
                linestyle="-" if is_best else "--",
                alpha=0.95 if is_best else 0.70,
                label=f"{fam}{'*' if is_best else ''} (AD p={fit.ad_pvalue:.2f})",
            )
        bf = rep.best_fit
        ax.set_title(f"{op}: {bf.family} (m={bf.mean:.1f}с, c²={bf.scv:.2f})")
        ax.set_xlabel("Длительность (сек)")
        ax.set_ylabel("Плотность")
        ax.legend(fontsize=7.2, loc="upper right")

    for j in range(n_ops, len(axes_flat)):
        axes_flat[j].axis("off")

    fig.suptitle(
        "Калибровка длительностей операций ПВЗ по хронометражу (K-S / AD)",
        fontsize=12,
        y=1.02,
    )
    fig.tight_layout()
    _save_figure(fig, output_dir, "01_calibration_distributions")
    return {"reports": reports, "best_rows": best_rows}


# ---------------------------------------------------------------------------
# Section 2: Staffing comparisons & constrained staff-hours optimization
# ---------------------------------------------------------------------------


def run_section_staffing(
    output_dir: Path,
    budget: ModeBudget,
    seed: int,
    workers: int,
) -> dict[str, Any]:
    """Compare single/baseline/two_staff_full_day and run constrained optimization."""
    cfg_single = _apply_horizon(
        scenario_single_staff(), budget.horizon_days, budget.warmup_days
    )
    cfg_base = _apply_horizon(
        scenario_baseline(), budget.horizon_days, budget.warmup_days
    )
    cfg_two = _apply_horizon(
        scenario_two_staff_full_day(), budget.horizon_days, budget.warmup_days
    )

    crn_metrics = (
        "sl",
        "wq1_mean",
        "p_lost",
        "instant_fill_rate_visit",
        "staff_utilization",
        "economic_cost_C",
    )
    paired_1_vs_base = run_paired_crn(
        cfg_single,
        cfg_base,
        seed=seed,
        n_reps=budget.n_reps,
        metrics=crn_metrics,
        n_workers=workers,
    )
    paired_base_vs_2 = run_paired_crn(
        cfg_base,
        cfg_two,
        seed=seed,
        n_reps=budget.n_reps,
        metrics=crn_metrics,
        n_workers=workers,
    )

    summary_rows = [
        _scenario_summary_row("single_staff", cfg_single, paired_1_vs_base.result_a),
        _scenario_summary_row("baseline", cfg_base, paired_1_vs_base.result_b),
        _scenario_summary_row("two_staff_full_day", cfg_two, paired_base_vs_2.result_b),
    ]
    export_rows_to_csv(summary_rows, output_dir / "02_staffing_scenarios.csv")

    crn_rows = _paired_crn_rows("single_vs_baseline", paired_1_vs_base) + _paired_crn_rows(
        "baseline_vs_two_staff", paired_base_vs_2
    )
    export_rows_to_csv(crn_rows, output_dir / "02_staffing_paired_crn.csv")

    candidates = generate_candidate_shift_configs(cfg_base)
    opt_res = optimize_staffing_schedule(
        candidates,
        sl_min=0.80,
        sl_tau=300.0,
        p_lost_max=0.10,
        n_reps=budget.n_reps_opt,
        seed=seed,
        n_workers=workers,
    )
    best_name = opt_res.best_evaluation.name if opt_res.best_evaluation else None
    opt_rows = []
    for ev in opt_res.evaluations:
        row = ev.to_dict()
        row["is_optimal"] = ev.name == best_name
        opt_rows.append(row)
    export_rows_to_csv(opt_rows, output_dir / "02_staffing_optimization.csv")

    # Figure: 2 panels (constrained optimization frontier + 3 shift regimes)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6))

    evs = sorted(opt_res.evaluations, key=lambda e: e.staff_hours_per_day)
    xs = [e.staff_hours_per_day for e in evs]
    ys = [e.sl_mean for e in evs]
    yerr = [
        [max(0.0, e.sl_mean - e.sl_ci_low) for e in evs],
        [max(0.0, e.sl_ci_high - e.sl_mean) for e in evs],
    ]
    colors = [
        "#f59e0b"
        if e.name == best_name
        else ("#16a34a" if e.feasible else "#dc2626")
        for e in evs
    ]
    short_label_map = {
        "shift_c1_full_day": "c=1 (12ч)",
        "shift_1_plus_evening_4h": "1+веч.4ч",
        "shift_1_plus_evening_5h": "1+веч.5ч",
        "shift_1_plus_evening_6h": "1+веч.6ч",
        "shift_1_plus_day_and_evening": "1+день+веч.",
        "shift_c2_full_day": "c=2 (24ч)",
    }
    ax1.errorbar(xs, ys, yerr=yerr, fmt="none", ecolor="#64748b", capsize=3, zorder=1)
    for idx_e, (e, x, y, col) in enumerate(zip(evs, xs, ys, colors)):
        marker = "*" if e.name == best_name else "o"
        size = 170 if e.name == best_name else 65
        ax1.scatter([x], [y], color=col, marker=marker, s=size, zorder=3, edgecolors="#0f172a")
        short = short_label_map.get(e.name, e.name.replace("shift_", ""))
        y_off = 10 if idx_e % 2 == 0 else -14
        ax1.annotate(
            short,
            (x, y),
            textcoords="offset points",
            xytext=(0, y_off),
            ha="center",
            fontsize=7.6,
        )
    ax1.axhline(0.80, color="#0284c7", linestyle="--", linewidth=1.3, label="Порог SL >= 0.80")
    ax1.set_title("Условная минимизация трудозатрат (SL ≥ 0.80, P_lost ≤ 0.10)")
    ax1.set_xlabel("Трудозатраты (чел.-час/сутки)")
    ax1.set_ylabel("SL(300 с)")
    ax1.set_ylim(0.5, 1.03)
    ax1.legend(loc="lower right")

    # Right panel: single_staff vs baseline vs two_staff_full_day
    names_lbl = ["single_staff\n(12 ч)", "baseline\n(17 ч)", "two_staff_full_day\n(24 ч)"]
    x_pos = np.arange(len(summary_rows))
    width = 0.26
    sl_vals = [r["sl_mean"] for r in summary_rows]
    sl_err = [
        [max(0.0, r["sl_mean"] - r["sl_ci_low"]) for r in summary_rows],
        [max(0.0, r["sl_ci_high"] - r["sl_mean"]) for r in summary_rows],
    ]
    plost_vals = [r["p_lost_mean"] for r in summary_rows]
    util_vals = [r["staff_utilization_mean"] for r in summary_rows]

    ax2.bar(x_pos - width, sl_vals, width, yerr=sl_err, capsize=3, label="SL(300 с)", color="#2563eb")
    ax2.bar(x_pos, util_vals, width, label="Утилизация U", color="#0ea5e9")
    ax2.bar(x_pos + width, plost_vals, width, label="P_lost", color="#ef4444")
    ax2.axhline(0.80, color="#1d4ed8", linestyle=":", linewidth=1.1)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(names_lbl)
    ax2.set_ylim(0.0, 1.05)
    ax2.set_title("Сравнение схем смен персонала (95% ДИ)")
    ax2.set_ylabel("Доля / значение")
    ax2.legend(loc="upper right")

    fig.tight_layout()
    _save_figure(fig, output_dir, "02_staffing_optimization")
    return {"summary_rows": summary_rows, "opt_res": opt_res}


# ---------------------------------------------------------------------------
# Section 3: Logistics policies (flights, notify_at, hot_pick, zero_cap break)
# ---------------------------------------------------------------------------


def _build_c1_break_pair(
    horizon_days: float,
    warmup_days: float,
) -> tuple[ScenarioConfig, ScenarioConfig]:
    """Build c=1 configs with 13:00-13:30 break under break_policy='ignore' vs 'zero_cap'."""
    cfg_ign = _apply_horizon(scenario_single_staff(), horizon_days, warmup_days)
    cfg_ign.name = "c1_break_ignore"
    cfg_ign.staff.break_policy = "ignore"
    cfg_ign.staff.employees[0].shifts[0].break_start_sec = 13.0 * SECONDS_PER_HOUR
    cfg_ign.staff.employees[0].shifts[0].break_end_sec = 13.5 * SECONDS_PER_HOUR

    cfg_zc = copy.deepcopy(cfg_ign)
    cfg_zc.name = "c1_break_zero_cap"
    cfg_zc.staff.break_policy = "zero_cap"
    return cfg_ign, cfg_zc


def run_section_logistics_policies(
    output_dir: Path,
    budget: ModeBudget,
    seed: int,
    workers: int,
) -> dict[str, Any]:
    """Compare flight schedules, notify_at, hot_pick, and break_policy='zero_cap'."""
    cfg_hp_off = _apply_horizon(scenario_baseline(), budget.horizon_days, budget.warmup_days)
    cfg_hp_off.name = "hot_pick_off"
    cfg_hp_on = copy.deepcopy(cfg_hp_off)
    cfg_hp_on.name = "hot_pick_on"
    cfg_hp_on.logistics.hot_pick = True

    cfg_brk_ign, cfg_brk_zc = _build_c1_break_pair(
        budget.horizon_days, budget.warmup_days
    )

    pairs: list[tuple[str, str, str, ScenarioConfig, ScenarioConfig]] = [
        (
            "Рейс: 10:00 vs 18:00",
            "morning_flight",
            "evening_flight_18",
            _apply_horizon(scenario_morning_flight(), budget.horizon_days, budget.warmup_days),
            _apply_horizon(scenario_evening_flight_18(), budget.horizon_days, budget.warmup_days),
        ),
        (
            "Уведомление: scan vs shelve",
            "notify_scan",
            "notify_shelve",
            _apply_horizon(scenario_notify_at("scan"), budget.horizon_days, budget.warmup_days),
            _apply_horizon(scenario_notify_at("shelve"), budget.horizon_days, budget.warmup_days),
        ),
        (
            "Горячая выдача: off vs on",
            "hot_pick=False",
            "hot_pick=True",
            cfg_hp_off,
            cfg_hp_on,
        ),
        (
            "Перерыв c=1: ignore vs zero_cap",
            "break=ignore",
            "break=zero_cap",
            cfg_brk_ign,
            cfg_brk_zc,
        ),
    ]

    crn_metrics = (
        "instant_fill_rate_visit",
        "instant_fill_rate_parcel",
        "sl",
        "wq1_mean",
        "dock_to_ready_mean",
        "dock_to_stock_mean",
        "p_lost",
        "staff_utilization",
    )

    summary_rows: list[dict[str, Any]] = []
    crn_rows: list[dict[str, Any]] = []
    pair_plot_data: list[tuple[str, str, str, ScenarioResult, ScenarioResult]] = []

    for idx, (group_lbl, lbl_a, lbl_b, cfg_a, cfg_b) in enumerate(pairs):
        paired = run_paired_crn(
            cfg_a,
            cfg_b,
            seed=seed + idx * 101,
            n_reps=budget.n_reps,
            metrics=crn_metrics,
            n_workers=workers,
        )
        summary_rows.append(
            _scenario_summary_row(
                lbl_a, cfg_a, paired.result_a, extra={"policy_group": group_lbl, "variant": "A"}
            )
        )
        summary_rows.append(
            _scenario_summary_row(
                lbl_b, cfg_b, paired.result_b, extra={"policy_group": group_lbl, "variant": "B"}
            )
        )
        crn_rows.extend(
            _paired_crn_rows(f"{lbl_a} vs {lbl_b}", paired, extra={"policy_group": group_lbl})
        )
        pair_plot_data.append((group_lbl, lbl_a, lbl_b, paired.result_a, paired.result_b))

    export_rows_to_csv(summary_rows, output_dir / "03_logistics_policies_summary.csv")
    export_rows_to_csv(crn_rows, output_dir / "03_logistics_policies_paired_crn.csv")

    # 2x2 figure: instant_fill_rate_visit, sl, wq1_mean, dock_to_ready_mean
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2))
    metric_specs = [
        ("instant_fill_rate_visit", "Instant fill rate (визиты)", (0.0, 1.05)),
        ("sl", "Уровень сервиса SL(300 с)", (0.0, 1.05)),
        ("wq1_mean", "Ожидание в очереди W_q^(1) (сек)", None),
        ("dock_to_ready_mean", "Время готовности Dock-to-ready (сек)", None),
    ]
    short_groups = [
        "Рейс\n(10:00 vs 18:00)",
        "notify_at\n(scan vs shelve)",
        "hot_pick\n(False vs True)",
        "Перерыв c=1\n(ignore vs zero_cap)",
    ]
    x = np.arange(len(pair_plot_data))
    w = 0.34

    for ax, (m_key, m_title, ylim) in zip(axes.ravel(), metric_specs):
        vals_a, err_a_lo, err_a_hi = [], [], []
        vals_b, err_b_lo, err_b_hi = [], [], []
        for _, _, _, res_a, res_b in pair_plot_data:
            cia = res_a.summary.metrics[m_key]
            cib = res_b.summary.metrics[m_key]
            vals_a.append(cia.mean)
            err_a_lo.append(max(0.0, cia.mean - cia.ci_low))
            err_a_hi.append(max(0.0, cia.ci_high - cia.mean))
            vals_b.append(cib.mean)
            err_b_lo.append(max(0.0, cib.mean - cib.ci_low))
            err_b_hi.append(max(0.0, cib.ci_high - cib.mean))

        ax.bar(
            x - w / 2,
            vals_a,
            w,
            yerr=[err_a_lo, err_a_hi],
            capsize=3,
            color="#3b82f6",
            label="Вариант A (утро / scan / off / ignore)",
        )
        ax.bar(
            x + w / 2,
            vals_b,
            w,
            yerr=[err_b_lo, err_b_hi],
            capsize=3,
            color="#f97316",
            label="Вариант B (вечер 18 / shelve / on / zero_cap)",
        )
        ax.set_xticks(x)
        ax.set_xticklabels(short_groups, fontsize=8.5)
        ax.set_title(m_title)
        if ylim is not None:
            ax.set_ylim(*ylim)
        ax.legend(fontsize=7.8, loc="best")

    fig.suptitle(
        "Влияние расписания рейсов, notify_at, hot_pick и break_policy='zero_cap' (95% ДИ)",
        fontsize=11.5,
        y=1.01,
    )
    fig.tight_layout()
    _save_figure(fig, output_dir, "03_logistics_policies")
    return {"summary_rows": summary_rows, "crn_rows": crn_rows}


# ---------------------------------------------------------------------------
# Section 4: Dispatch policies
# ---------------------------------------------------------------------------


def run_section_dispatch_policies(
    output_dir: Path,
    budget: ModeBudget,
    seed: int,
    workers: int,
) -> dict[str, Any]:
    """Compare non_preemptive_steps vs aging vs preemptive_resume."""
    cfg_np = _apply_horizon(
        scenario_dispatch_policy("non_preemptive_steps"),
        budget.horizon_days,
        budget.warmup_days,
    )
    cfg_ag = _apply_horizon(
        scenario_dispatch_policy("aging", aging_alpha=0.002),
        budget.horizon_days,
        budget.warmup_days,
    )
    cfg_pr = _apply_horizon(
        scenario_dispatch_policy("preemptive_resume"),
        budget.horizon_days,
        budget.warmup_days,
    )

    crn_metrics = (
        "dock_to_ready_mean",
        "wq1_mean",
        "sl",
        "staff_utilization",
        "p_lost",
        "class_switches_count",
    )
    p_np_ag = run_paired_crn(
        cfg_np, cfg_ag, seed=seed, n_reps=budget.n_reps, metrics=crn_metrics, n_workers=workers
    )
    p_np_pr = run_paired_crn(
        cfg_np, cfg_pr, seed=seed, n_reps=budget.n_reps, metrics=crn_metrics, n_workers=workers
    )

    rows = [
        _scenario_summary_row("non_preemptive_steps", cfg_np, p_np_ag.result_a),
        _scenario_summary_row("aging (α=0.002)", cfg_ag, p_np_ag.result_b),
        _scenario_summary_row("preemptive_resume", cfg_pr, p_np_pr.result_b),
    ]
    export_rows_to_csv(rows, output_dir / "04_dispatch_policies.csv")
    crn_rows = _paired_crn_rows("np_vs_aging", p_np_ag) + _paired_crn_rows(
        "np_vs_preemptive_resume", p_np_pr
    )
    export_rows_to_csv(crn_rows, output_dir / "04_dispatch_policies_paired_crn.csv")

    fig, axes = plt.subplots(1, 4, figsize=(14.5, 3.8))
    specs = [
        ("dock_to_ready_mean", "Dock-to-ready (сек)"),
        ("wq1_mean", "W_q^(1) (сек)"),
        ("sl", "SL(300 с)"),
        ("staff_utilization", "Утилизация U"),
    ]
    labels = ["NP steps", "Aging\n(α=0.002)", "Preemptive\nresume"]
    palette = ["#2563eb", "#f59e0b", "#10b981"]
    x = np.arange(len(rows))

    for ax, (m_key, title) in zip(axes, specs):
        means = [r[f"{m_key}_mean"] for r in rows]
        yerr = [
            [max(0.0, r[f"{m_key}_mean"] - r[f"{m_key}_ci_low"]) for r in rows],
            [max(0.0, r[f"{m_key}_ci_high"] - r[f"{m_key}_mean"]) for r in rows],
        ]
        ax.bar(x, means, yerr=yerr, capsize=4, color=palette, width=0.55)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_title(title)

    fig.suptitle("Сравнение политик диспетчера StaffPool (95% ДИ)", fontsize=11.5, y=1.03)
    fig.tight_layout()
    _save_figure(fig, output_dir, "04_dispatch_policies")
    return {"rows": rows, "crn_rows": crn_rows}


# ---------------------------------------------------------------------------
# Section 5: Sensitivity analysis (1D OAT, Tornado ±20%, 2D grid, LHS + PRCC)
# ---------------------------------------------------------------------------


def run_section_sensitivity(
    output_dir: Path,
    budget: ModeBudget,
    seed: int,
    workers: int,
) -> dict[str, Any]:
    """Run 1D OAT, Tornado +-20%, 2D grid, and LHS+PRCC sensitivity analyses."""
    base_cfg = _apply_horizon(
        scenario_baseline(), budget.sens_horizon_days, budget.sens_warmup_days
    )
    metrics = (
        "sl",
        "wq1_mean",
        "instant_fill_rate_visit",
        "p_lost",
        "staff_utilization",
        "dock_to_ready_mean",
        "shelf_fill_ratio",
        "overflow_prob",
    )

    # 5a) 1D OAT on rate_multiplier around rho ~ 1
    rate_factor = FactorSpec(
        "rate_multiplier",
        "Множитель потока λ",
        float(min(budget.oat_grid)),
        float(max(budget.oat_grid)),
        path="arrivals.rate_multiplier",
        baseline=1.0,
    )
    oat_res = run_oat_1d(
        base_cfg,
        rate_factor,
        budget.oat_grid,
        metrics=metrics,
        seed=seed,
        n_reps=budget.n_reps_oat,
        n_workers=workers,
    )
    oat_res.to_csv(output_dir / "05_sensitivity_oat_1d.csv")

    fig_oat, (ax_sl, ax_wq) = plt.subplots(1, 2, figsize=(11.6, 4.2))
    gx = np.asarray(oat_res.grid_values, dtype=float)
    sl_m = np.array([pt.metrics["sl"].mean for pt in oat_res.points])
    sl_l = np.array([pt.metrics["sl"].ci_low for pt in oat_res.points])
    sl_h = np.array([pt.metrics["sl"].ci_high for pt in oat_res.points])
    ax_sl.plot(gx, sl_m, "o-", color="#2563eb", linewidth=2.0, label="SL(300 с)")
    ax_sl.fill_between(gx, sl_l, sl_h, color="#93c5fd", alpha=0.45, label="95% ДИ")
    ax_sl.axhline(0.80, color="#dc2626", linestyle="--", linewidth=1.2, label="Порог 0.80")
    ax_sl.axvline(1.0, color="#64748b", linestyle=":", linewidth=1.0)
    ax_sl.set_title("1D OAT: уровень сервиса SL(300 с)")
    ax_sl.set_xlabel("Множитель интенсивности потока (rate_multiplier)")
    ax_sl.set_ylabel("SL(300 с)")
    ax_sl.set_ylim(0.0, 1.05)
    ax_sl.legend()

    wq_m = np.array([pt.metrics["wq1_mean"].mean for pt in oat_res.points])
    wq_l = np.array([pt.metrics["wq1_mean"].ci_low for pt in oat_res.points])
    wq_h = np.array([pt.metrics["wq1_mean"].ci_high for pt in oat_res.points])
    ax_wq.plot(gx, wq_m, "s-", color="#ea580c", linewidth=2.0, label="W_q^(1)")
    ax_wq.fill_between(gx, wq_l, wq_h, color="#fdba74", alpha=0.45, label="95% ДИ")
    ax_wq.axvline(1.0, color="#64748b", linestyle=":", linewidth=1.0)
    ax_wq.set_title("1D OAT: среднее ожидание в очереди W_q^(1)")
    ax_wq.set_xlabel("Множитель интенсивности потока (rate_multiplier)")
    ax_wq.set_ylabel("W_q^(1) (сек)")
    ax_wq.legend()
    fig_oat.tight_layout()
    _save_figure(fig_oat, output_dir, "05_sensitivity_oat_1d")

    # 5b) Tornado ±20%
    tornado_res = run_tornado(
        base_cfg,
        budget.tornado_factors,
        primary_metric="sl",
        metrics=metrics,
        rel_delta=0.20,
        seed=seed,
        n_reps=budget.n_reps_tornado,
        n_workers=workers,
    )
    tornado_res.to_csv(output_dir / "05_sensitivity_tornado.csv")

    fig_tor, ax_tor = plt.subplots(figsize=(9.0, 4.4))
    entries = list(reversed(tornado_res.entries))
    y_pos = np.arange(len(entries))
    base_val = tornado_res.baseline_metrics["sl"].mean
    d_low = [e.low_value - base_val for e in entries]
    d_high = [e.high_value - base_val for e in entries]
    ax_tor.barh(y_pos, d_low, color="#ef4444", alpha=0.85, height=0.55, label="-20% параметра")
    ax_tor.barh(y_pos, d_high, color="#16a34a", alpha=0.85, height=0.55, label="+20% параметра")
    ax_tor.axvline(0.0, color="#0f172a", linewidth=1.2)
    ax_tor.set_yticks(y_pos)
    ax_tor.set_yticklabels([e.factor.label for e in entries])
    ax_tor.set_xlabel(f"Отклонение SL(300 с) от базы ({base_val:.3f})")
    ax_tor.set_title("Торнадо-диаграмма чувствительности SL(300 с) при ±20%")
    ax_tor.legend(loc="best")
    fig_tor.tight_layout()
    _save_figure(fig_tor, output_dir, "05_sensitivity_tornado")

    # 5c) 2D Grid: K_s x T_store_days
    f_ks = FactorSpec("K_s", "Ёмкость полок K_s", min(budget.grid_ks), max(budget.grid_ks), path="logistics.K_s")
    f_ts = FactorSpec(
        "T_store_days",
        "Срок хранения T_store (сут)",
        min(budget.grid_tstore_days),
        max(budget.grid_tstore_days),
        path="logistics.T_store_days",
    )
    grid_res = run_grid_2d(
        base_cfg,
        f_ks,
        f_ts,
        budget.grid_ks,
        budget.grid_tstore_days,
        metrics=metrics,
        seed=seed,
        n_reps=budget.n_reps_grid,
        n_workers=workers,
    )
    grid_res.to_csv(output_dir / "05_sensitivity_grid_2d.csv")

    fig_g, (ax_g1, ax_g2) = plt.subplots(1, 2, figsize=(11.8, 4.4))
    for ax_g, m_key, title, cmap in (
        (ax_g1, "shelf_fill_ratio", "Заполнение полок I / K_s", "YlOrRd"),
        (ax_g2, "sl", "Уровень сервиса SL(300 с)", "YlGn"),
    ):
        mat = grid_res.means[m_key]
        im = ax_g.imshow(mat, origin="lower", aspect="auto", cmap=cmap)
        ax_g.set_xticks(np.arange(len(grid_res.grid_y)))
        ax_g.set_xticklabels([f"{v:g}" for v in grid_res.grid_y])
        ax_g.set_yticks(np.arange(len(grid_res.grid_x)))
        ax_g.set_yticklabels([f"{int(round(v))}" for v in grid_res.grid_x])
        ax_g.set_xlabel("Срок хранения T_store (сут)")
        ax_g.set_ylabel("Ёмкость полок K_s")
        ax_g.set_title(title)
        fig_g.colorbar(im, ax=ax_g, fraction=0.046, pad=0.04)
        vmin, vmax = float(np.min(mat)), float(np.max(mat))
        mid = 0.5 * (vmin + vmax)
        for ix in range(mat.shape[0]):
            for iy in range(mat.shape[1]):
                val = float(mat[ix, iy])
                txt_col = "white" if (cmap == "YlOrRd" and val > mid) else "#0f172a"
                ax_g.text(iy, ix, f"{val:.2f}", ha="center", va="center", color=txt_col, fontsize=8.0)

    fig_g.suptitle("2D-анализ чувствительности: K_s × T_store", fontsize=11.5, y=1.02)
    fig_g.tight_layout()
    _save_figure(fig_g, output_dir, "05_sensitivity_grid_2d")

    # 5d) LHS + PRCC
    lhs_res = run_lhs_prcc(
        base_cfg,
        _SENS_FACTORS_FULL,
        n_samples=budget.lhs_samples,
        metrics=("sl", "instant_fill_rate_visit", "dock_to_ready_mean", "p_lost"),
        lhs_seed=seed,
        sim_seed=seed,
        n_reps=budget.n_reps_lhs,
        n_workers=workers,
    )
    lhs_res.to_csv(output_dir / "05_sensitivity_lhs_prcc.csv")
    export_rows_to_csv(lhs_res.samples_to_rows(), output_dir / "05_sensitivity_lhs_samples.csv")

    fig_prcc, axes_p = plt.subplots(1, 3, figsize=(13.8, 4.2))
    prcc_targets = (
        ("sl", "SL(300 с)"),
        ("instant_fill_rate_visit", "Instant fill rate"),
        ("dock_to_ready_mean", "Dock-to-ready"),
    )
    for ax_p, (m_key, m_title) in zip(axes_p, prcc_targets):
        ranked = list(reversed(lhs_res.ranked_factors(m_key)))
        f_labels = [next(f.label for f in lhs_res.factors if f.name == name) for name, _, _ in ranked]
        abs_vals = [abs(prcc_v) for _, prcc_v, _ in ranked]
        signs = ["+" if prcc_v >= 0 else "-" for _, prcc_v, _ in ranked]
        colors_p = ["#2563eb" if s == "+" else "#dc2626" for s in signs]
        y_p = np.arange(len(ranked))
        ax_p.barh(y_p, abs_vals, color=colors_p, alpha=0.85, height=0.58)
        for yp, av, sgn, (_, _, pv) in zip(y_p, abs_vals, signs, ranked):
            star = "*" if pv < 0.05 else ""
            ax_p.text(
                min(0.96, av + 0.02),
                yp,
                f"{sgn}{av:.2f}{star}",
                va="center",
                fontsize=7.8,
            )
        ax_p.set_yticks(y_p)
        ax_p.set_yticklabels(f_labels, fontsize=8.0)
        ax_p.set_xlim(0.0, 1.15)
        ax_p.set_xlabel("|PRCC| (синий +, красный −, * p<0.05)")
        ax_p.set_title(m_title)

    fig_prcc.suptitle(
        f"Глобальный анализ чувствительности LHS + PRCC (N={budget.lhs_samples})",
        fontsize=11.5,
        y=1.03,
    )
    fig_prcc.tight_layout()
    _save_figure(fig_prcc, output_dir, "05_sensitivity_lhs_prcc")

    return {
        "oat": oat_res,
        "tornado": tornado_res,
        "grid_2d": grid_res,
        "lhs_prcc": lhs_res,
    }


# ---------------------------------------------------------------------------
# Section 6: Stress scenarios
# ---------------------------------------------------------------------------


def run_section_stress(
    output_dir: Path,
    budget: ModeBudget,
    seed: int,
    workers: int,
) -> dict[str, Any]:
    """Run baseline + 4 stress scenarios and export comparison table and chart."""
    stress_specs: list[tuple[str, ScenarioConfig]] = [
        ("baseline", _apply_horizon(scenario_baseline(), budget.horizon_days, budget.warmup_days)),
        (
            "black_friday",
            _apply_horizon(scenario_black_friday(2.5), budget.horizon_days, budget.warmup_days),
        ),
        (
            "flight_delay_3h",
            _apply_horizon(scenario_flight_delay_3h(10800.0), budget.horizon_days, budget.warmup_days),
        ),
        (
            "staff_absence",
            _apply_horizon(scenario_staff_absence(), budget.horizon_days, budget.warmup_days),
        ),
        (
            "warehouse_overflow",
            _apply_horizon(
                scenario_warehouse_overflow(K_s=150, overflow_policy="BLOCK"),
                budget.horizon_days,
                budget.warmup_days,
            ),
        ),
    ]

    results_by_name: dict[str, ScenarioResult] = {}
    rows: list[dict[str, Any]] = []
    for name, cfg in stress_specs:
        res = run_replications(
            cfg,
            seed=seed,
            n_reps=budget.n_reps,
            n_workers=workers,
            trace_level="off",
        )
        results_by_name[name] = res
        rows.append(_scenario_summary_row(name, cfg, res))

    # Add CRN delta vs baseline for convenience
    base_res = results_by_name["baseline"]
    base_sl = base_res.metric_values("sl")
    for row in rows:
        name = row["scenario"]
        if name == "baseline":
            row["delta_sl_vs_base"] = 0.0
            row["crn_sl_pvalue"] = 1.0
        else:
            comp = paired_crn_comparison(results_by_name[name].metric_values("sl"), base_sl)
            row["delta_sl_vs_base"] = comp.mean_diff
            row["crn_sl_pvalue"] = comp.t_pvalue

    export_rows_to_csv(rows, output_dir / "06_stress_scenarios.csv")

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.0))
    panels = [
        ("sl", "Уровень сервиса SL(300 с)", (0.0, 1.05)),
        ("wq1_mean", "Среднее ожидание W_q^(1) (сек)", None),
        ("instant_fill_rate_visit", "Instant fill rate (визиты)", (0.0, 1.05)),
        ("p_lost", "Доля потерь P_lost", (0.0, 1.05)),
    ]
    labels = ["baseline", "black\nfriday", "flight\ndelay 3h", "staff\nabsence", "warehouse\noverflow"]
    colors = ["#2563eb", "#dc2626", "#f59e0b", "#7c3aed", "#059669"]
    x = np.arange(len(rows))

    for ax, (m_key, title, ylim) in zip(axes.ravel(), panels):
        means = [r[f"{m_key}_mean"] for r in rows]
        yerr = [
            [max(0.0, r[f"{m_key}_mean"] - r[f"{m_key}_ci_low"]) for r in rows],
            [max(0.0, r[f"{m_key}_ci_high"] - r[f"{m_key}_mean"]) for r in rows],
        ]
        ax.bar(x, means, yerr=yerr, capsize=4, color=colors, width=0.58)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_title(title)
        if ylim is not None:
            ax.set_ylim(*ylim)

    fig.suptitle("Стресс-сценарии ПВЗ Ozon (95% ДИ)", fontsize=12, y=1.01)
    fig.tight_layout()
    _save_figure(fig, output_dir, "06_stress_scenarios")
    return {"rows": rows}


# ---------------------------------------------------------------------------
# Section 7: Analytical & Kolmogorov ODE validation
# ---------------------------------------------------------------------------


def run_section_validation(
    output_dir: Path,
    budget: ModeBudget,
    seed: int,
) -> dict[str, Any]:
    """Run all 10 analytical & ODE benchmarks and save CSV + ODE plot."""
    report = run_all_benchmarks(
        budget=budget.validation_budget,
        seed=seed,
        n_workers=1,
    )
    export_rows_to_csv(report.to_rows(), output_dir / "07_validation_benchmarks.csv")
    if report.ode_sim_bins:
        export_rows_to_csv(report.ode_sim_bins, output_dir / "07_validation_ode_bins.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4))
    if report.ode_result is not None:
        ode = report.ode_result
        ax1.plot(ode.t_grid, ode.lq_t, color="#0f172a", linewidth=2.0, label="ОДУ L_q(t)")
        if report.ode_sim_bins:
            mids = np.array([b["t_mid"] for b in report.ode_sim_bins], dtype=float)
            s_means = np.array([b["sim_mean"] for b in report.ode_sim_bins], dtype=float)
            s_low = np.array([b["ci_low"] for b in report.ode_sim_bins], dtype=float)
            s_high = np.array([b["ci_high"] for b in report.ode_sim_bins], dtype=float)
            yerr = np.vstack(
                [np.maximum(0.0, s_means - s_low), np.maximum(0.0, s_high - s_means)]
            )
            ax1.errorbar(
                mids,
                s_means,
                yerr=yerr,
                fmt="o",
                color="#0284c7",
                ecolor="#38bdf8",
                capsize=4,
                label="Симуляция (95% ДИ)",
            )
    ax1.set_title("M_t/M/c(t)/K: L_q(t) против ОДУ Колмогорова")
    ax1.set_xlabel("Время (сек)")
    ax1.set_ylabel("Длина очереди L_q(t)")
    ax1.legend()

    if report.mt_g_inf_grid:
        g = np.asarray(report.mt_g_inf_grid, dtype=float)
        ana = np.asarray(report.mt_g_inf_ana, dtype=float)
        sim_m = np.asarray(report.mt_g_inf_sim_mean, dtype=float)
        sim_l = np.asarray(report.mt_g_inf_sim_low, dtype=float)
        sim_h = np.asarray(report.mt_g_inf_sim_high, dtype=float)
        ax2.plot(g, ana, color="#0f172a", linewidth=2.0, label="Аналитика m(t)")
        ax2.fill_between(g, sim_l, sim_h, color="#86efac", alpha=0.45, label="95% ДИ сим.")
        ax2.plot(g, sim_m, "o--", color="#15803d", linewidth=1.6, label="Симуляция E[N(t)]")
    ax2.set_title("M_t/G/∞: нестационарная занятость примерочных m(t)")
    ax2.set_xlabel("Время (сек)")
    ax2.set_ylabel("Занятость m(t)")
    ax2.legend()

    passed_cnt = sum(1 for r in report.rows if r.passed)
    fig.suptitle(
        f"Валидация модели: {passed_cnt}/{len(report.rows)} эталонов в 95% ДИ (бюджет {report.budget})",
        fontsize=11.5,
        y=1.02,
    )
    fig.tight_layout()
    _save_figure(fig, output_dir, "07_validation_kolmogorov_ode")
    return {"report": report, "passed": passed_cnt, "total": len(report.rows)}


# ---------------------------------------------------------------------------
# CLI & orchestrator
# ---------------------------------------------------------------------------


def _parse_sections(raw_sections: Sequence[str] | None) -> list[str]:
    if not raw_sections:
        return list(ALL_SECTIONS)
    selected: list[str] = []
    for item in raw_sections:
        for part in str(item).split(","):
            name = part.strip()
            if not name:
                continue
            if name not in ALL_SECTIONS:
                raise ValueError(
                    f"Unknown section {name!r}; expected one of {list(ALL_SECTIONS)}"
                )
            if name not in selected:
                selected.append(name)
    if not selected:
        raise ValueError("At least one section must be selected")
    return selected


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for coursework experiments."""
    parser = argparse.ArgumentParser(
        description="Run reproducible coursework experiments for pvzsim (CSV + PNG + SVG)."
    )
    parser.add_argument(
        "--mode",
        choices=("smoke", "full"),
        default="full",
        help="Execution budget: 'smoke' (fast) or 'full' (coursework quality).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Shortcut alias for --mode smoke.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/coursework",
        help="Target directory for CSV, PNG, and SVG outputs.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Master random seed (default: 42).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Optional number of worker processes for parallel replications.",
    )
    parser.add_argument(
        "--sections",
        nargs="+",
        default=None,
        help=f"Optional subset of sections: {', '.join(ALL_SECTIONS)}.",
    )
    return parser.parse_args(argv)


def run_coursework_suite(
    *,
    mode: str = "full",
    output_dir: str | Path = "outputs/coursework",
    seed: int = 42,
    workers: int | None = None,
    sections: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Execute selected coursework experiment blocks and write CSV + PNG + SVG."""
    t_start = time.perf_counter()
    _configure_matplotlib()
    budget = build_budget(mode)
    out_path = Path(output_dir)
    if not out_path.is_absolute():
        out_path = _REPO_ROOT / out_path
    out_path.mkdir(parents=True, exist_ok=True)

    resolved_workers = _resolve_workers(budget.mode, workers)
    selected_sections = _parse_sections(sections)

    summary: dict[str, Any] = {
        "mode": budget.mode,
        "output_dir": str(out_path),
        "seed": int(seed),
        "workers": resolved_workers,
        "sections": {},
    }

    for sec in selected_sections:
        t_sec = time.perf_counter()
        print(f"[coursework:{budget.mode}] Running section '{sec}'...", flush=True)
        if sec == "calibration":
            sec_res = run_section_calibration(out_path, budget, seed)
        elif sec == "staffing":
            sec_res = run_section_staffing(out_path, budget, seed, resolved_workers)
        elif sec == "logistics_policies":
            sec_res = run_section_logistics_policies(out_path, budget, seed, resolved_workers)
        elif sec == "dispatch_policies":
            sec_res = run_section_dispatch_policies(out_path, budget, seed, resolved_workers)
        elif sec == "sensitivity":
            sec_res = run_section_sensitivity(out_path, budget, seed, resolved_workers)
        elif sec == "stress":
            sec_res = run_section_stress(out_path, budget, seed, resolved_workers)
        elif sec == "validation":
            sec_res = run_section_validation(out_path, budget, seed)
        else:
            raise AssertionError(f"Unhandled section {sec!r}")
        elapsed_sec = time.perf_counter() - t_sec
        summary["sections"][sec] = {"elapsed_sec": elapsed_sec, "result": sec_res}
        print(f"[coursework:{budget.mode}] Finished '{sec}' in {elapsed_sec:.2f}s", flush=True)

    summary["total_elapsed_sec"] = time.perf_counter() - t_start
    print(
        f"[coursework:{budget.mode}] All {len(selected_sections)} sections finished in "
        f"{summary['total_elapsed_sec']:.2f}s -> {out_path}",
        flush=True,
    )
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    mode = "smoke" if args.smoke else args.mode
    run_coursework_suite(
        mode=mode,
        output_dir=args.output_dir,
        seed=int(args.seed),
        workers=args.workers,
        sections=args.sections,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
