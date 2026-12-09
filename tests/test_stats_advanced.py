"""Unit and integration tests for Stage 9 advanced statistics in pvzsim.core.stats."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from scipy import stats as scipy_stats

from pvzsim.core.stats import (
    SUMMARY_KPI_NAMES,
    BootstrapCI,
    ConfidenceInterval,
    PairedComparisonResult,
    RunResult,
    ScenarioResultSummary,
    SequentialStopStatus,
    StatsCollector,
    TimeProfileBand,
    aggregate_rho_profiles,
    aggregate_run_results,
    aggregate_time_profiles,
    cluster_bootstrap_quantile_ci,
    compute_student_ci,
    evaluate_sequential_stopping,
    extract_run_metric,
    paired_crn_comparison,
)


def test_compute_student_ci_edge_cases_and_exact_formula() -> None:
    # n == 0
    ci0 = compute_student_ci([], alpha=0.05)
    assert isinstance(ci0, ConfidenceInterval)
    assert ci0.n == 0
    assert ci0.mean == 0.0
    assert ci0.std == 0.0
    assert ci0.se == 0.0
    assert ci0.half_width == 0.0
    assert ci0.ci_low == 0.0
    assert ci0.ci_high == 0.0
    assert ci0.alpha == pytest.approx(0.05)

    # n == 1
    ci1 = compute_student_ci([42.5], alpha=0.05)
    assert ci1.n == 1
    assert ci1.mean == pytest.approx(42.5)
    assert ci1.std == 0.0
    assert ci1.se == 0.0
    assert ci1.half_width == 0.0
    assert ci1.ci_low == pytest.approx(42.5)
    assert ci1.ci_high == pytest.approx(42.5)

    # Zero variance for n >= 2
    ci_zero = compute_student_ci([3.5, 3.5, 3.5, 3.5], alpha=0.10)
    assert ci_zero.n == 4
    assert ci_zero.mean == pytest.approx(3.5)
    assert ci_zero.std == 0.0
    assert ci_zero.se == 0.0
    assert ci_zero.half_width == 0.0
    assert ci_zero.ci_low == pytest.approx(3.5)
    assert ci_zero.ci_high == pytest.approx(3.5)

    # Non-trivial sample: verify against scipy.stats.t.ppf
    vals = [10.0, 12.0, 14.0, 11.0, 13.0, 15.0]
    ci = compute_student_ci(vals, alpha=0.05)
    arr = np.asarray(vals, dtype=float)
    expected_mean = float(np.mean(arr))
    expected_std = float(np.std(arr, ddof=1))
    expected_se = expected_std / math.sqrt(len(vals))
    expected_t = float(scipy_stats.t.ppf(0.975, df=len(vals) - 1))
    expected_hw = expected_t * expected_se

    assert ci.n == 6
    assert ci.mean == pytest.approx(expected_mean)
    assert ci.std == pytest.approx(expected_std)
    assert ci.se == pytest.approx(expected_se)
    assert ci.half_width == pytest.approx(expected_hw)
    assert ci.ci_low == pytest.approx(expected_mean - expected_hw)
    assert ci.ci_high == pytest.approx(expected_mean + expected_hw)
    assert ci.contains(expected_mean)
    assert not ci.contains(expected_mean + 2.0 * expected_hw)

    with pytest.raises(ValueError):
        compute_student_ci([1.0, 2.0], alpha=0.0)
    with pytest.raises(ValueError):
        compute_student_ci([1.0, float("nan")], alpha=0.05)


def test_sequential_stopping_small_mean_uses_abs_tol_and_avoids_infinite_sampling() -> None:
    # Mean ~ 0.001: relative tolerance (0.05 * 0.001 = 5e-5) is tiny,
    # so abs_tols (delta = 1e-3) must allow stopping once half_width <= 1e-3.
    rng = np.random.default_rng(123)
    small_metric = rng.normal(loc=0.001, scale=0.0012, size=30).tolist()
    # Adjust exact sample mean close to 0.001
    small_metric = [x - float(np.mean(small_metric)) + 0.001 for x in small_metric]

    # With n < n_min it must NOT converge
    early = evaluate_sequential_stopping(
        {"p_balk": small_metric[:10]},
        n_min=20,
        rel_tol=0.05,
        abs_tols=1e-3,
        alpha=0.05,
    )
    assert isinstance(early, SequentialStopStatus)
    assert early.converged is False
    assert early.n == 10
    assert early.n_min == 20

    # At n = 30, half_width is ~ 0.00045 <= delta=0.001 even though half_width >> 0.05 * 0.001
    done = evaluate_sequential_stopping(
        {"p_balk": small_metric},
        n_min=20,
        rel_tol=0.05,
        abs_tols=1e-3,
        alpha=0.05,
    )
    assert done.metric_cis["p_balk"].mean == pytest.approx(0.001, abs=1e-12)
    assert done.metric_cis["p_balk"].half_width > 0.05 * abs(done.metric_cis["p_balk"].mean)
    assert done.metric_cis["p_balk"].half_width <= 1e-3
    assert done.converged is True
    assert done.worst_metric == "p_balk"
    assert done.worst_ratio == pytest.approx(done.metric_cis["p_balk"].half_width / 1e-3)
    assert done.worst_ratio <= 1.0


def test_sequential_stopping_bonferroni_and_worst_metric() -> None:
    rng = np.random.default_rng(7)
    # Metric A is tight; Metric B is noisy (bottleneck); Metric C is constant (ratio 0.0)
    a = (0.90 + rng.normal(0.0, 0.01, size=25)).tolist()
    b = (20.0 + rng.normal(0.0, 5.0, size=25)).tolist()
    c = [0.5] * 25

    status_bonf = evaluate_sequential_stopping(
        {"sl": a, "wq1_mean": b, "const": c},
        n_min=20,
        rel_tol=0.05,
        abs_tols={"sl": 1e-3, "wq1_mean": 1e-2, "const": 1e-3},
        alpha=0.05,
        bonferroni=True,
    )
    status_nobonf = evaluate_sequential_stopping(
        {"sl": a, "wq1_mean": b, "const": c},
        n_min=20,
        rel_tol=0.05,
        abs_tols={"sl": 1e-3, "wq1_mean": 1e-2, "const": 1e-3},
        alpha=0.05,
        bonferroni=False,
    )

    assert status_bonf.alpha == pytest.approx(0.05)
    assert status_bonf.alpha_adj == pytest.approx(0.05 / 3.0)
    assert status_nobonf.alpha_adj == pytest.approx(0.05)
    assert status_bonf.ratios["const"] == 0.0
    assert status_bonf.worst_metric == "wq1_mean"
    assert status_bonf.worst_ratio == pytest.approx(status_bonf.ratios["wq1_mean"])
    assert status_bonf.metric_cis["wq1_mean"].half_width > status_nobonf.metric_cis["wq1_mean"].half_width
    assert status_bonf.converged is False


def test_cluster_bootstrap_quantile_ci_determinism_and_intracluster_correlation() -> None:
    rng = np.random.default_rng(101)
    n_reps = 30
    n_per_rep = 80

    # High intra-cluster correlation: replication-level random effect dominates
    rep_shifts = rng.normal(0.0, 12.0, size=n_reps)
    correlated_reps = [
        (50.0 + rep_shifts[r] + rng.normal(0.0, 2.0, size=n_per_rep)).tolist()
        for r in range(n_reps)
    ]

    # Independent points across all clusters with comparable total marginal variance
    sigma_total = math.sqrt(12.0**2 + 2.0**2)
    iid_reps = [
        (50.0 + rng.normal(0.0, sigma_total, size=n_per_rep)).tolist()
        for _ in range(n_reps)
    ]

    for q in (0.90, 0.95, 0.99):
        ci_corr_1 = cluster_bootstrap_quantile_ci(correlated_reps, q, n_boot=600, alpha=0.05, seed=42)
        ci_corr_2 = cluster_bootstrap_quantile_ci(correlated_reps, q, n_boot=600, alpha=0.05, seed=42)
        ci_iid = cluster_bootstrap_quantile_ci(iid_reps, q, n_boot=600, alpha=0.05, seed=42)

        assert isinstance(ci_corr_1, BootstrapCI)
        # Strict determinism for the same seed
        assert ci_corr_1 == ci_corr_2
        assert ci_corr_1.n_reps == n_reps
        assert ci_corr_1.n_boot == 600
        assert ci_corr_1.ci_low <= ci_corr_1.estimate <= ci_corr_1.ci_high

        # Cluster bootstrap CI must be substantially wider under high intra-cluster correlation
        width_corr = ci_corr_1.ci_high - ci_corr_1.ci_low
        width_iid = ci_iid.ci_high - ci_iid.ci_low
        assert width_corr > 2.0 * width_iid

    # Empty replications filtered gracefully; all-empty returns zeros
    ci_with_empty = cluster_bootstrap_quantile_ci([[], [1.0, 2.0, 3.0], []], 0.90, n_boot=50, seed=1)
    assert ci_with_empty.n_reps == 1
    assert ci_with_empty.se == 0.0
    assert ci_with_empty.ci_low == pytest.approx(ci_with_empty.estimate)

    ci_all_empty = cluster_bootstrap_quantile_ci([[], []], 0.95, n_boot=50, seed=1)
    assert ci_all_empty.n_reps == 0
    assert ci_all_empty.estimate == 0.0


def test_paired_crn_comparison_ttest_wilcoxon_and_zero_diff_edge_case() -> None:
    # Identical arrays (all differences == 0): safe handling without NaN or warnings
    identical = [12.3, 15.1, 9.8, 11.4, 14.0, 10.5]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        zero_res = paired_crn_comparison(identical, identical, alpha=0.05)
    assert not caught
    assert isinstance(zero_res, PairedComparisonResult)
    assert zero_res.n == len(identical)
    assert zero_res.mean_diff == 0.0
    assert zero_res.std_diff == 0.0
    assert zero_res.se_diff == 0.0
    assert zero_res.ci_low == 0.0
    assert zero_res.ci_high == 0.0
    assert zero_res.t_stat == 0.0
    assert zero_res.t_pvalue == 1.0
    assert zero_res.wilcoxon_stat == 0.0
    assert zero_res.wilcoxon_pvalue == 1.0

    # Significant paired difference (CRN)
    x_a = [20.1, 22.3, 19.8, 24.5, 21.0, 23.2, 18.9, 25.1, 20.7, 22.8]
    x_b = [15.0, 17.5, 14.9, 19.2, 16.4, 18.0, 14.1, 20.0, 15.9, 17.4]
    res = paired_crn_comparison(x_a, x_b, alpha=0.05)

    d = np.asarray(x_a) - np.asarray(x_b)
    t_exp = scipy_stats.ttest_1samp(d, 0.0)
    w_exp = scipy_stats.wilcoxon(d)

    assert res.n == 10
    assert res.mean_a == pytest.approx(float(np.mean(x_a)))
    assert res.mean_b == pytest.approx(float(np.mean(x_b)))
    assert res.mean_diff == pytest.approx(float(np.mean(d)))
    assert res.std_diff == pytest.approx(float(np.std(d, ddof=1)))
    assert res.t_stat == pytest.approx(float(t_exp.statistic))
    assert res.t_pvalue == pytest.approx(float(t_exp.pvalue))
    assert res.wilcoxon_stat == pytest.approx(float(w_exp.statistic))
    assert res.wilcoxon_pvalue == pytest.approx(float(w_exp.pvalue))
    assert res.t_pvalue < 1e-6
    assert res.wilcoxon_pvalue < 0.01
    assert res.ci_low > 0.0

    # Constant non-zero difference: no crash / no NaN
    const_res = paired_crn_comparison([2.0, 3.0, 4.0, 5.0], [1.0, 2.0, 3.0, 4.0])
    assert const_res.mean_diff == pytest.approx(1.0)
    assert const_res.std_diff == 0.0
    assert math.isinf(const_res.t_stat) and const_res.t_stat > 0
    assert const_res.t_pvalue == 0.0

    with pytest.raises(ValueError):
        paired_crn_comparison([1.0, 2.0], [1.0])


def test_time_profiles_rho_profiles_and_aggregate_run_results() -> None:
    starts = [0.0, 3600.0, 7200.0]
    ends = [3600.0, 7200.0, 10800.0]
    profiles = [
        [0.2, 0.5, 0.8],
        [0.4, 0.6, 0.9],
        [0.3, 0.4, 0.7],
        [0.3, 0.5, 0.8],
    ]
    band = aggregate_time_profiles(profiles, starts, ends, alpha=0.05)
    assert isinstance(band, TimeProfileBand)
    assert band.n_reps == 4
    assert band.bin_starts_sec == starts
    assert band.bin_ends_sec == ends
    assert band.mean == pytest.approx([0.3, 0.5, 0.8])
    for b in range(3):
        assert band.ci_low[b] < band.mean[b] < band.ci_high[b]

    # Build real RunResult instances via StatsCollector so rho_profile_sim is authentic
    results: list[RunResult] = []
    for rep in range(5):
        sc = StatsCollector(t_start=0.0, warmup_end=0.0)
        sc.record_staff_state(0.0, "E1", "IDLE", initial=True)
        sc.record_staff_state(1800.0, "E1", "SERVING_SESSION")
        sc.record_staff_state(1800.0 + (rep + 1) * 300.0, "E1", "IDLE")

        sc.record_arrival(100.0, f"C:{rep}:1")
        sc.record_served(
            150.0,
            f"C:{rep}:1",
            t_arr=100.0,
            wq1=10.0 + rep * 2.0,
            service_total=40.0,
        )
        sc.record_arrival(200.0, f"C:{rep}:2")
        sc.record_served(
            280.0,
            f"C:{rep}:2",
            t_arr=200.0,
            wq1=30.0 + rep * 3.0,
            service_total=50.0,
        )
        res = sc.finalize(
            t_end=7200.0,
            seed=42,
            rep=rep,
            sl_threshold_sec=25.0,
            breaks_sec=[0.0, 3600.0, 7200.0],
        )
        results.append(res)

    rho_band = aggregate_rho_profiles(results, alpha=0.05)
    assert rho_band.n_reps == 5
    assert rho_band.bin_starts_sec == [0.0, 3600.0]
    assert rho_band.bin_ends_sec == [3600.0, 7200.0]
    # Across reps 0..4, busy time in bin [0, 3600) is 300, 600, 900, 1200, 1500 -> mean util = 900/3600 = 0.25
    assert rho_band.mean[0] == pytest.approx(0.25)
    assert rho_band.mean[1] == pytest.approx(0.0)

    # extract_run_metric checks
    assert extract_run_metric(results[0], "sl") == pytest.approx(0.5)  # wq1 = 10 <= 25, wq1 = 30 > 25
    assert extract_run_metric(results[0], "sl", sl_tau=50.0) == pytest.approx(1.0)
    assert extract_run_metric(results[0], "sl_served", sl_tau=5.0) == pytest.approx(0.0)
    assert extract_run_metric(results[0], "wq1_mean") == pytest.approx(results[0].wq1_mean)
    with pytest.raises(ValueError):
        extract_run_metric(results[0], "nonexistent_metric")
    with pytest.raises(ValueError):
        extract_run_metric(results[0], "order_conservation_ok")

    summary = aggregate_run_results(results, alpha=0.05, sl_tau=25.0, bootstrap_seed=42, n_boot=200)
    assert isinstance(summary, ScenarioResultSummary)
    assert summary.n_reps == 5
    assert set(summary.metrics.keys()) == set(SUMMARY_KPI_NAMES)
    assert set(summary.wq1_quantiles.keys()) == {"p90", "p95", "p99"}
    assert set(summary.t_sys_quantiles.keys()) == {"p90", "p95", "p99"}
    assert summary.rho_band == rho_band
    assert summary.wq1_quantiles["p90"].estimate <= summary.wq1_quantiles["p95"].estimate
    assert summary.wq1_quantiles["p95"].estimate <= summary.wq1_quantiles["p99"].estimate

    # Empty results summary does not crash
    empty_summary = aggregate_run_results([])
    assert empty_summary.n_reps == 0
    assert empty_summary.metrics["sl"].n == 0
    assert empty_summary.wq1_quantiles["p95"].n_reps == 0
    assert empty_summary.rho_band.n_reps == 0
