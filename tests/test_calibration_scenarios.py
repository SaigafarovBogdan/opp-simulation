"""Tests for Stage 10 empirical calibration and scenario/staffing optimization modules."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from pvzsim.core.distributions import make_sampler
from pvzsim.experiments.calibration import (
    DEFAULT_CHRONOMETRY_OPERATIONS,
    CalibrationReport,
    FitResult,
    SampleMoments,
    calibrate_operation,
    calibrate_operations_from_csv,
    estimate_sample_moments,
    fit_distribution,
    generate_synthetic_chronometry,
    load_chronometry_csv,
    write_chronometry_csv,
)
from pvzsim.experiments.scenarios import (
    SCENARIO_BUILDERS,
    StaffingOptimizationResult,
    build_scenario,
    compute_daily_staff_hours,
    generate_candidate_shift_configs,
    list_scenarios,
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
from pvzsim.model.config import (
    SECONDS_PER_HOUR,
    DistConfig,
    EmployeeConfig,
    ScenarioConfig,
    ShiftInterval,
)
from pvzsim.model.schedule import daily_open_windows
from pvzsim.model.validator import validate_config
from pvzsim.runtime.engine import run as engine_run


# ---------------------------------------------------------------------------
# 1. Calibration tests
# ---------------------------------------------------------------------------


def test_gamma_synthetic_calibration_ks_and_ad_not_rejected() -> None:
    """On Gamma(k=2.5, scale=6.0) (mean=15, scv=0.4, N=200), K-S and AD do not reject gamma."""
    rng = np.random.default_rng(42)
    samples = rng.gamma(shape=2.5, scale=6.0, size=200)

    moments = estimate_sample_moments(samples)
    assert isinstance(moments, SampleMoments)
    assert moments.n == 200
    assert moments.mean == pytest.approx(15.0, rel=0.10)
    assert moments.scv == pytest.approx(0.4, rel=0.25)
    assert moments.min_val <= moments.median <= moments.q90 <= moments.q95 <= moments.max_val

    fit = fit_distribution(samples, "gamma", seed=42, bootstrap_samples=250)
    assert isinstance(fit, FitResult)
    assert fit.family == "gamma"
    assert fit.ks_pvalue > 0.05
    assert fit.ad_pvalue > 0.05
    assert fit.mean == pytest.approx(15.0, rel=0.10)
    assert fit.scv == pytest.approx(0.4, rel=0.25)
    assert isinstance(fit.dist_config, DistConfig)

    # Resulting DistConfig must compile cleanly in DistributionSampler
    sampler = make_sampler(fit.dist_config)
    eff_mean, eff_scv, _ = sampler.effective_moments()
    assert eff_mean == pytest.approx(fit.mean, rel=1e-6)
    assert eff_scv == pytest.approx(fit.scv, rel=1e-6)


def test_fit_all_families_and_deterministic_bootstrap() -> None:
    """All candidate families fit cleanly and AD bootstrap p-values are deterministic for fixed seed."""
    rng = np.random.default_rng(123)
    samples = rng.lognormal(mean=3.0, sigma=0.6, size=100)

    report1 = calibrate_operation(samples, seed=99, bootstrap_samples=150, operation="search")
    report2 = calibrate_operation(samples, seed=99, bootstrap_samples=150, operation="search")

    assert isinstance(report1, CalibrationReport)
    assert set(report1.all_fits.keys()) == {"gamma", "lognormal", "weibull", "exp"}
    for fam, res in report1.all_fits.items():
        assert res.ks_pvalue == report2.all_fits[fam].ks_pvalue
        assert res.ad_stat == pytest.approx(report2.all_fits[fam].ad_stat, rel=1e-12)
        assert res.ad_pvalue == pytest.approx(report2.all_fits[fam].ad_pvalue, rel=1e-12)
    assert report1.best_fit.family == report2.best_fit.family
    assert report1.to_dist_config().family == report1.best_fit.dist_config.family


def test_fit_zero_variance_returns_deterministic() -> None:
    """Constant samples produce a deterministic DistConfig."""
    const_samples = [12.5] * 35
    fit_det = fit_distribution(const_samples, "det")
    assert fit_det.family == "det"
    assert fit_det.mean == pytest.approx(12.5)
    assert fit_det.scv == 0.0
    assert fit_det.ks_pvalue == 1.0
    assert fit_det.ad_pvalue == 1.0

    report = calibrate_operation(const_samples)
    assert report.best_fit.family == "det"
    assert report.to_dist_config().family == "det"
    assert report.to_dist_config().mean == pytest.approx(12.5)


def test_csv_load_write_single_and_multi_column(tmp_path: Path) -> None:
    """load_chronometry_csv handles multi-column, single-column with header, and headerless CSVs."""
    data = generate_synthetic_chronometry(n_per_op=35, seed=7)
    assert set(data.keys()) == set(DEFAULT_CHRONOMETRY_OPERATIONS)
    assert all(len(v) == 35 for v in data.values())

    multi_path = tmp_path / "chronometry_multi.csv"
    write_chronometry_csv(data, multi_path)
    loaded_multi = load_chronometry_csv(multi_path)
    assert set(loaded_multi.keys()) == set(DEFAULT_CHRONOMETRY_OPERATIONS)
    for op, vals in data.items():
        assert loaded_multi[op] == pytest.approx(vals, abs=1e-3)

    single_hdr_path = tmp_path / "single_header.csv"
    single_hdr_path.write_text("duration_sec\n10.5\n12.0\n15.2\n11.8\n", encoding="utf-8")
    loaded_hdr = load_chronometry_csv(single_hdr_path)
    assert loaded_hdr == {"default": [10.5, 12.0, 15.2, 11.8]}

    single_nohdr_path = tmp_path / "single_noheader.csv"
    single_nohdr_path.write_text("9.1\n14.3\n18.7\n", encoding="utf-8")
    loaded_nohdr = load_chronometry_csv(single_nohdr_path, default_operation="scan")
    assert loaded_nohdr == {"scan": [9.1, 14.3, 18.7]}


def test_chronometry_template_csv_exists_and_calibrates() -> None:
    """Repository data/chronometry_template.csv contains 40 samples/op and calibrates cleanly."""
    repo_root = Path(__file__).resolve().parents[1]
    template_path = repo_root / "data" / "chronometry_template.csv"
    assert template_path.exists(), f"Missing template CSV at {template_path}"

    raw = load_chronometry_csv(template_path)
    assert set(raw.keys()) == set(DEFAULT_CHRONOMETRY_OPERATIONS)
    for op in DEFAULT_CHRONOMETRY_OPERATIONS:
        assert len(raw[op]) == 40

    reports = calibrate_operations_from_csv(template_path, seed=42, bootstrap_samples=150)
    assert set(reports.keys()) == set(DEFAULT_CHRONOMETRY_OPERATIONS)
    for op, rep in reports.items():
        assert rep.moments.n == 40
        assert rep.best_fit.ad_pvalue > 0.05
        assert rep.best_fit.ks_pvalue > 0.05
        dist_cfg = rep.to_dist_config()
        assert make_sampler(dist_cfg).effective_moments()[0] > 0.0


def test_calibration_validation_errors(tmp_path: Path) -> None:
    """Invalid inputs raise informative ValueError / FileNotFoundError."""
    with pytest.raises(ValueError):
        estimate_sample_moments([])
    with pytest.raises(ValueError):
        fit_distribution([1.0, -2.0, 3.0], "gamma")
    with pytest.raises(ValueError):
        fit_distribution([1.0, 2.0, 3.0], "unknown_family")
    with pytest.raises(FileNotFoundError):
        load_chronometry_csv(tmp_path / "does_not_exist.csv")


# ---------------------------------------------------------------------------
# 2. Scenarios library smoke & KPI direction tests
# ---------------------------------------------------------------------------


def _short_horizon(cfg: ScenarioConfig, *, horizon_days: float = 3.0, warmup_days: float = 1.0) -> ScenarioConfig:
    cfg.general.horizon_days = horizon_days
    cfg.general.warmup_days = warmup_days
    return cfg


def test_all_registered_scenarios_validate_and_run() -> None:
    """Every registered scenario in SCENARIO_BUILDERS is valid and runs cleanly via engine.run."""
    names = list_scenarios()
    assert len(names) == len(SCENARIO_BUILDERS)
    expected = {
        "baseline",
        "single_staff",
        "two_staff_full_day",
        "morning_flight",
        "evening_flight_18",
        "notify_at",
        "dispatch_policy",
        "black_friday",
        "flight_delay_3h",
        "staff_absence",
        "warehouse_overflow",
    }
    assert expected.issubset(set(names))

    for name in names:
        cfg = _short_horizon(build_scenario(name))
        val = validate_config(cfg)
        assert val.is_valid, f"Scenario {name!r} failed validation: {val.errors}"
        res = engine_run(cfg, seed=42, rep=0, trace_level="off")
        assert res.order_conservation_ok
        assert res.arrivals_total > 0


@pytest.mark.parametrize("policy", ["non_preemptive_steps", "aging", "preemptive_resume"])
def test_dispatch_policy_variants_run(policy: str) -> None:
    """All three dispatch policies configure and run cleanly."""
    cfg = _short_horizon(scenario_dispatch_policy(policy=policy, aging_alpha=0.002))
    assert cfg.staff.dispatch_policy == policy
    res = engine_run(cfg, seed=42, rep=0)
    assert res.order_conservation_ok


@pytest.mark.parametrize("overflow_policy", ["BLOCK", "PARTIAL", "OVERFLOW_ZONE"])
def test_warehouse_overflow_variants_increase_overflow_metrics(overflow_policy: str) -> None:
    """Tight K_s=150 triggers overflow across all overflow policies vs baseline."""
    base_res = engine_run(_short_horizon(scenario_baseline()), seed=42, rep=0)
    ovf_res = engine_run(
        _short_horizon(scenario_warehouse_overflow(K_s=150, overflow_policy=overflow_policy)),
        seed=42,
        rep=0,
    )
    assert ovf_res.overflow_prob > base_res.overflow_prob
    assert ovf_res.shelf_fill_ratio > base_res.shelf_fill_ratio


def test_stress_scenarios_kpi_directions() -> None:
    """Stress and comparative scenarios shift KPIs in the expected physical direction."""
    base_res = engine_run(_short_horizon(scenario_baseline()), seed=42, rep=0)
    bf_res = engine_run(_short_horizon(scenario_black_friday(multiplier=2.5)), seed=42, rep=0)
    assert bf_res.lq_mean > base_res.lq_mean
    assert bf_res.wq1_mean > base_res.wq1_mean

    one_staff_res = engine_run(_short_horizon(scenario_single_staff()), seed=42, rep=0)
    two_staff_res = engine_run(_short_horizon(scenario_two_staff_full_day()), seed=42, rep=0)
    absence_res = engine_run(_short_horizon(scenario_staff_absence()), seed=42, rep=0)
    assert two_staff_res.sl() > one_staff_res.sl()
    assert two_staff_res.wq1_mean < one_staff_res.wq1_mean
    assert absence_res.sl() < base_res.sl()

    delay_res = engine_run(_short_horizon(scenario_flight_delay_3h(delay_sec=10800.0)), seed=42, rep=0)
    assert delay_res.instant_fill_rate_visit < base_res.instant_fill_rate_visit

    morning_res = engine_run(_short_horizon(scenario_morning_flight()), seed=42, rep=0)
    eve18_res = engine_run(_short_horizon(scenario_evening_flight_18()), seed=42, rep=0)
    assert eve18_res.instant_fill_rate_visit < morning_res.instant_fill_rate_visit

    scan_res = engine_run(_short_horizon(scenario_notify_at("scan")), seed=42, rep=0)
    shelve_res = engine_run(_short_horizon(scenario_notify_at("shelve")), seed=42, rep=0)
    assert scan_res.dock_to_ready_mean < shelve_res.dock_to_ready_mean


# ---------------------------------------------------------------------------
# 3. Daily staff-hours and constrained staffing optimization tests
# ---------------------------------------------------------------------------


def test_compute_daily_staff_hours_exact() -> None:
    """compute_daily_staff_hours accurately accounts for shifts, weekdays, and zero_cap breaks."""
    assert compute_daily_staff_hours(scenario_baseline()) == pytest.approx(17.0)
    assert compute_daily_staff_hours(scenario_single_staff()) == pytest.approx(12.0)
    assert compute_daily_staff_hours(scenario_two_staff_full_day()) == pytest.approx(24.0)

    # Employee working 3 days/week for 8h with a 1h zero_cap break -> 3/7 * 7 = 3.0 h/day
    cfg = scenario_single_staff()
    cfg.staff.break_policy = "zero_cap"
    cfg.staff.employees = [
        EmployeeConfig(
            emp_id="E1",
            name="Part-week",
            shifts=[
                ShiftInterval(
                    start_sec=10.0 * SECONDS_PER_HOUR,
                    end_sec=18.0 * SECONDS_PER_HOUR,
                    break_start_sec=13.0 * SECONDS_PER_HOUR,
                    break_end_sec=14.0 * SECONDS_PER_HOUR,
                )
            ],
            weekdays=[4, 5, 6],
        )
    ]
    assert compute_daily_staff_hours(cfg) == pytest.approx(3.0)


def test_candidate_schedules_keep_opening_windows_and_days_off() -> None:
    base = ScenarioConfig.default_ozon()
    hour = SECONDS_PER_HOUR
    base.staff.employees = [
        EmployeeConfig(weekdays=[0, 2], shifts=[ShiftInterval(9 * hour, 11 * hour), ShiftInterval(16 * hour, 20 * hour)]),
        EmployeeConfig(weekdays=[4], shifts=[ShiftInterval(14 * hour, 18 * hour)]),
    ]
    expected = [daily_open_windows(base.staff, day_idx) for day_idx in range(7)]

    candidates = generate_candidate_shift_configs(base)
    assert candidates
    assert compute_daily_staff_hours(candidates[0]) == pytest.approx(16 / 7)
    for candidate in candidates:
        assert [daily_open_windows(candidate.staff, day_idx) for day_idx in range(7)] == expected


def test_optimize_staffing_schedule_selects_min_feasible_hours() -> None:
    """optimize_staffing_schedule evaluates candidates and selects minimum feasible staff-hours."""
    base = ScenarioConfig.default_ozon()
    base.general.horizon_days = 2.0
    base.general.warmup_days = 0.0

    # Fast subset: c=1 (12h), 1+evening 5h (17h), c=2 (24h)
    all_candidates = generate_candidate_shift_configs(base)
    assert len(all_candidates) >= 5
    fast_candidates = [all_candidates[0], all_candidates[2], all_candidates[-1]]

    opt = optimize_staffing_schedule(
        fast_candidates,
        sl_min=0.80,
        sl_tau=300.0,
        p_lost_max=0.25,
        n_reps=2,
        seed=42,
        n_workers=1,
    )
    assert isinstance(opt, StaffingOptimizationResult)
    assert len(opt.evaluations) == 3
    assert [ev.staff_hours_per_day for ev in opt.evaluations] == pytest.approx([12.0, 17.0, 24.0])
    assert opt.feasible_found is True
    assert opt.best_evaluation is not None
    assert opt.best_config is not None
    expected_min_hours = min(ev.staff_hours_per_day for ev in opt.feasible_evaluations)
    assert opt.best_evaluation.staff_hours_per_day == pytest.approx(expected_min_hours)
    assert len(opt.summary_table()) == 3

    # Impossible constraint yields feasible_found=False
    infeasible_opt = optimize_staffing_schedule(
        [all_candidates[0]],
        sl_min=0.9999,
        sl_tau=1.0,
        p_lost_max=0.0,
        n_reps=2,
        seed=42,
        n_workers=1,
    )
    assert infeasible_opt.feasible_found is False
    assert infeasible_opt.best_evaluation is None
    assert infeasible_opt.best_config is None
