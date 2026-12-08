"""Unit and statistical verification tests for pvzsim.core.arrivals."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from pvzsim.core.arrivals import (
    cumulative_intensity,
    daily_rates,
    generate_day_arrivals,
    generate_horizon_arrivals,
    nhpp_by_inversion,
    nhpp_by_thinning,
    nhpp_by_thinning_fn,
    sample_cox_multiplier,
)
from pvzsim.core.rng import make_rng
from pvzsim.model.config import SECONDS_PER_DAY, SECONDS_PER_HOUR, ArrivalsConfig


def _ozon_profile() -> tuple[np.ndarray, np.ndarray]:
    cfg = ArrivalsConfig()
    return (
        np.asarray(cfg.breaks_sec, dtype=float),
        np.asarray(cfg.rates_visit_per_sec, dtype=float),
    )


def test_nhpp_cox_cv_zero_chi2_dispersion_and_interval_counts() -> None:
    """At cox_cv=0, interval counts satisfy Poisson mean == variance (chi2 dispersion)."""
    cfg = ArrivalsConfig(
        cox_cv=0.0,
        weekday_mults=[1.0] * 7,
        promo_mults=[1.0],
    )
    breaks = np.asarray(cfg.breaks_sec, dtype=float)
    rates, z_d = daily_rates(cfg, day_index=0, kind="visit")
    assert z_d == 1.0

    n_reps = 400
    n_intervals = len(rates)
    counts = np.zeros((n_reps, n_intervals), dtype=int)

    for rep in range(n_reps):
        rng = make_rng(2026, rep, "arr_chi2", 0)
        events = nhpp_by_inversion(breaks, rates, rng)
        counts[rep], _ = np.histogram(events, bins=breaks)

    expected_per_interval = rates * np.diff(breaks)
    sample_means = counts.mean(axis=0)
    sample_vars = counts.var(axis=0, ddof=1)

    # 1. Exact Poisson Pearson chi2 across intervals: sum((O_j - E_j)^2 / E_j) ~ chi2_M,
    #    plus conditional multinomial profile shape check via scipy.stats.chisquare.
    observed_totals = counts.sum(axis=0).astype(float)
    expected_totals = n_reps * expected_per_interval
    poisson_chi2 = float(np.sum((observed_totals - expected_totals) ** 2 / expected_totals))
    p_poisson = float(stats.chi2.sf(poisson_chi2, df=n_intervals))
    assert p_poisson > 0.01

    cond_expected = observed_totals.sum() * (expected_totals / expected_totals.sum())
    chi2_shape = stats.chisquare(f_obs=observed_totals, f_exp=cond_expected)
    assert chi2_shape.pvalue > 0.01

    # 2. Fisher's dispersion test per interval: (R - 1) * s^2 / mean ~ chi2_{R - 1}.
    dispersion_stats = (n_reps - 1) * sample_vars / sample_means
    ratio = sample_vars / sample_means
    assert np.all((ratio > 0.75) & (ratio < 1.25))

    # Combined dispersion across independent intervals: sum ~ chi2_{M * (R - 1)}.
    combined_disp = float(np.sum(dispersion_stats))
    df_total = n_intervals * (n_reps - 1)
    p_low = float(stats.chi2.cdf(combined_disp, df=df_total))
    p_two_sided = 2.0 * min(p_low, 1.0 - p_low)
    assert p_two_sided > 0.01


@pytest.mark.parametrize("method", ["inversion", "thinning"])
def test_nhpp_cox_cv_zero_time_rescaling_ks(method: str) -> None:
    """Time-rescaling theorem: Lambda(T_k) - Lambda(T_{k-1}) ~ Exp(1) via K-S test."""
    breaks = np.array([0.0, 3600.0, 7200.0, 10800.0, 14400.0, 18000.0])
    # Include a zero-intensity interval in the middle [7200, 10800)
    rates = np.array([6.0, 18.0, 0.0, 30.0, 12.0]) / SECONDS_PER_HOUR
    total_lambda = float(cumulative_intensity(breaks, rates, breaks[-1]))

    n_reps = 150
    rescaled_times: list[np.ndarray] = []
    fn = nhpp_by_inversion if method == "inversion" else nhpp_by_thinning

    for rep in range(n_reps):
        rng = make_rng(777, rep, f"rescaling_{method}", 0)
        events = fn(breaks, rates, rng)
        assert np.all((events >= breaks[0]) & (events < breaks[-1]))
        # Verify zero-intensity gap has zero events.
        assert not np.any((events >= 7200.0) & (events < 10800.0))
        lam_t = cumulative_intensity(breaks, rates, events)
        rescaled_times.append(rep * total_lambda + lam_t)

    concatenated = np.concatenate(rescaled_times)
    inter_arrivals = np.diff(np.concatenate(([0.0], concatenated)))
    assert inter_arrivals.size > 5000

    ks = stats.kstest(inter_arrivals, "expon", args=(0.0, 1.0))
    assert ks.pvalue > 0.05


def test_nhpp_inversion_vs_thinning_cross_validation() -> None:
    """Cross-check nhpp_by_inversion against nhpp_by_thinning (2-sample K-S & counts)."""
    breaks, rates = _ozon_profile()
    n_reps = 300

    inv_samples: list[np.ndarray] = []
    thin_samples: list[np.ndarray] = []
    inv_counts = np.empty(n_reps, dtype=int)
    thin_counts = np.empty(n_reps, dtype=int)

    for rep in range(n_reps):
        ev_inv = nhpp_by_inversion(breaks, rates, make_rng(101, rep, "inv_cross", 0))
        ev_thin = nhpp_by_thinning(breaks, rates, make_rng(202, rep, "thin_cross", 0))
        inv_samples.append(ev_inv)
        thin_samples.append(ev_thin)
        inv_counts[rep] = ev_inv.size
        thin_counts[rep] = ev_thin.size

    expected_mean = float(cumulative_intensity(breaks, rates, breaks[-1]))
    assert abs(inv_counts.mean() - expected_mean) < 3.0 * inv_counts.std(ddof=1) / math.sqrt(n_reps)
    assert abs(thin_counts.mean() - expected_mean) < 3.0 * thin_counts.std(ddof=1) / math.sqrt(n_reps)

    t_res = stats.ttest_ind(inv_counts, thin_counts, equal_var=False)
    assert t_res.pvalue > 0.05

    all_inv = np.concatenate(inv_samples)
    all_thin = np.concatenate(thin_samples)
    ks2 = stats.ks_2samp(all_inv, all_thin)
    assert ks2.pvalue > 0.05


def test_nhpp_by_thinning_fn_continuous_rate_time_rescaling() -> None:
    """nhpp_by_thinning_fn matches theoretical Lambda(t) for a smooth rate function."""
    t_start = 0.0
    t_end = 1000.0
    # lambda(t) = 0.05 * (1 + sin(2*pi*t / 1000)) -> max_rate = 0.10, integral = 50.0
    omega = 2.0 * math.pi / t_end

    def rate_fn(t: float) -> float:
        return 0.05 * (1.0 + math.sin(omega * t))

    def cum_fn(t: np.ndarray) -> np.ndarray:
        return 0.05 * (t + (1.0 - np.cos(omega * t)) / omega)

    total_lambda = float(cum_fn(np.array(t_end)))
    n_reps = 150
    rescaled: list[np.ndarray] = []
    counts = np.empty(n_reps, dtype=int)

    for rep in range(n_reps):
        ev = nhpp_by_thinning_fn(t_start, t_end, 0.10, rate_fn, make_rng(909, rep, "thin_fn", 0))
        counts[rep] = ev.size
        rescaled.append(rep * total_lambda + cum_fn(ev))

    assert abs(counts.mean() - total_lambda) < 3.0 * counts.std(ddof=1) / math.sqrt(n_reps)
    inter = np.diff(np.concatenate(([0.0], np.concatenate(rescaled))))
    ks = stats.kstest(inter, "expon", args=(0.0, 1.0))
    assert ks.pvalue > 0.05


def test_cox_multiplier_moments_and_overdispersion() -> None:
    """At cox_cv > 0, E[Z_d] ~ 1, Var(Z_d) ~ cox_cv^2, and Var(N_d) > E[N_d]."""
    cox_cv = 0.35
    n_samples = 20_000
    rng = make_rng(555, 0, "cox_moments", 0)
    z_samples = np.array([sample_cox_multiplier(cox_cv, rng) for _ in range(n_samples)])

    assert np.all(z_samples > 0.0)
    assert abs(z_samples.mean() - 1.0) < 0.015
    assert abs(z_samples.var(ddof=1) - cox_cv**2) < 0.015

    # Compare daily count variance against Poisson mean under Cox process.
    cfg = ArrivalsConfig(
        cox_cv=cox_cv,
        weekday_mults=[1.0] * 7,
        promo_mults=[1.0],
    )
    mu_base = float(
        cumulative_intensity(cfg.breaks_sec, cfg.rates_visit_per_sec, cfg.breaks_sec[-1])
    )
    n_days = 600
    counts = np.empty(n_days, dtype=int)
    for d in range(n_days):
        arr = generate_day_arrivals(cfg, d, seed=888, rep=0, kind="visit")
        counts[d] = arr.size

    mean_n = float(counts.mean())
    var_n = float(counts.var(ddof=1))
    expected_var = mu_base + (cox_cv**2) * (mu_base**2)

    assert abs(mean_n - mu_base) < 3.0 * math.sqrt(expected_var / n_days)
    assert var_n > 2.0 * mean_n  # strong overdispersion: ~3500 vs ~165
    assert abs(var_n - expected_var) / expected_var < 0.25


@pytest.mark.parametrize("seed", [1, 42, 999])
def test_crn_monotonicity_for_nhpp_by_inversion(seed: int) -> None:
    """Scaling intensity by 2.5 with same RNG keeps counts non-decreasing and S_k monotone."""
    breaks = np.array([0.0, 3600.0, 7200.0, 10800.0, 14400.0])
    base_rates = np.array([8.0, 0.0, 20.0, 12.0]) / SECONDS_PER_HOUR
    scaled_rates = 2.5 * base_rates

    base_events = nhpp_by_inversion(breaks, base_rates, make_rng(seed, 0, "crn_arr", 0))
    scaled_events = nhpp_by_inversion(breaks, scaled_rates, make_rng(seed, 0, "crn_arr", 0))

    assert len(scaled_events) >= len(base_events)
    n_base = len(base_events)
    if n_base > 0:
        # Underlying unit-rate Poisson marks S_k = Lambda(T_k) are identical for k <= n_base.
        s_base = cumulative_intensity(breaks, base_rates, base_events)
        s_scaled = cumulative_intensity(breaks, scaled_rates, scaled_events[:n_base])
        assert np.allclose(s_base, s_scaled, rtol=1e-12, atol=1e-12)
        # Higher intensity produces earlier (or equal) arrival times for each k-th event.
        assert np.all(scaled_events[:n_base] <= base_events + 1e-12)


def test_zero_and_empty_profiles_do_not_divide_by_zero() -> None:
    """Empty, zero-rate, and partially zero-rate profiles never divide by zero."""
    rng_inv = make_rng(10, 0, "zero_inv", 0)
    rng_thin = make_rng(10, 0, "zero_thin", 0)

    assert nhpp_by_inversion([], [], rng_inv).size == 0
    assert nhpp_by_inversion([0.0], [], rng_inv).size == 0
    assert nhpp_by_inversion([0.0, 3600.0, 7200.0], [0.0, 0.0], rng_inv).size == 0

    assert nhpp_by_thinning([], [], rng_thin).size == 0
    assert nhpp_by_thinning([0.0], [], rng_thin).size == 0
    assert nhpp_by_thinning([0.0, 3600.0, 7200.0], [0.0, 0.0], rng_thin).size == 0

    assert nhpp_by_thinning_fn(0.0, 0.0, 1.0, lambda t: 0.5, rng_thin).size == 0
    assert nhpp_by_thinning_fn(0.0, 100.0, 0.0, lambda t: 0.0, rng_thin).size == 0

    # Leading, middle, and trailing zero intervals.
    breaks = [0.0, 100.0, 200.0, 300.0, 400.0, 500.0]
    rates = [0.0, 0.2, 0.0, 0.3, 0.0]
    ev_inv = nhpp_by_inversion(breaks, rates, make_rng(11, 0, "gaps_inv", 0))
    ev_thin = nhpp_by_thinning(breaks, rates, make_rng(11, 0, "gaps_thin", 0))

    for ev in (ev_inv, ev_thin):
        assert ev.size > 0
        assert np.all(np.isfinite(ev))
        assert np.all(((ev >= 100.0) & (ev < 200.0)) | ((ev >= 300.0) & (ev < 400.0)))


def test_daily_rates_modifiers_and_kinds() -> None:
    """daily_rates applies weekday_mults, promo_mults, Cox Z_d, and visit/order kinds."""
    cfg = ArrivalsConfig(
        breaks_sec=[0.0, 3600.0, 7200.0],
        rates_visit_per_sec=[0.01, 0.02],
        rates_order_per_sec=[0.03, 0.04],
        weekday_mults=[0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 0.7],
        promo_mults=[1.0, 2.5],
        cox_cv=0.0,
    )

    rates_v0, z0 = daily_rates(cfg, day_index=0, kind="visit")
    assert z0 == 1.0
    assert np.allclose(rates_v0, np.array([0.01, 0.02]) * 0.8 * 1.0)

    rates_o1, z1 = daily_rates(cfg, day_index=1, kind="order")
    assert z1 == 1.0
    assert np.allclose(rates_o1, np.array([0.03, 0.04]) * 0.9 * 2.5)

    # Explicit weekday_index overrides day_index % 7.
    rates_wd, _ = daily_rates(cfg, day_index=0, kind="visit", weekday_index=5)
    assert np.allclose(rates_wd, np.array([0.01, 0.02]) * 1.3 * 1.0)

    # Cox multiplier when cox_cv > 0.
    cfg_cox = ArrivalsConfig(
        breaks_sec=[0.0, 3600.0],
        rates_visit_per_sec=[0.05],
        weekday_mults=[1.0] * 7,
        promo_mults=[1.5],
        cox_cv=0.25,
    )
    rng_cox = make_rng(123, 4, "cox_visit", 2)
    z_expected = sample_cox_multiplier(0.25, make_rng(123, 4, "cox_visit", 2))
    rates_cox, z_actual = daily_rates(cfg_cox, day_index=2, kind="visit", rng_cox=rng_cox)
    assert z_actual == pytest.approx(z_expected)
    assert np.allclose(rates_cox, np.array([0.05 * 1.5 * z_expected]))


def test_generate_day_and_horizon_arrivals_determinism() -> None:
    """generate_day_arrivals and generate_horizon_arrivals are deterministic via make_rng."""
    cfg = ArrivalsConfig(cox_cv=0.2)

    d0_a = generate_day_arrivals(cfg, 0, seed=42, rep=3, kind="order")
    d0_b = generate_day_arrivals(cfg, 0, seed=42, rep=3, kind="order")
    d0_diff_rep = generate_day_arrivals(cfg, 0, seed=42, rep=4, kind="order")
    assert np.array_equal(d0_a, d0_b)
    assert not np.array_equal(d0_a, d0_diff_rep)

    horizon_a = generate_horizon_arrivals(cfg, horizon_days=3, seed=42, rep=3, kind="visit")
    horizon_b = generate_horizon_arrivals(cfg, horizon_days=3, seed=42, rep=3, kind="visit")
    assert np.array_equal(horizon_a, horizon_b)
    assert np.all(np.diff(horizon_a) >= 0.0)
    assert horizon_a[0] >= 0.0
    assert horizon_a[-1] < 3.0 * SECONDS_PER_DAY

    # Fractional horizon clips cleanly at horizon_days * SECONDS_PER_DAY.
    half_day_cfg = ArrivalsConfig(
        breaks_sec=[0.0, SECONDS_PER_DAY],
        rates_visit_per_sec=[50.0 / SECONDS_PER_HOUR],
        cox_cv=0.0,
    )
    frac_arr = generate_horizon_arrivals(half_day_cfg, horizon_days=0.5, seed=7, rep=0)
    assert frac_arr.size > 0
    assert np.all(frac_arr < 0.5 * SECONDS_PER_DAY)


def test_arrivals_input_validation_errors() -> None:
    """Invalid profiles, parameters, or missing rng_cox raise ValueError."""
    rng = make_rng(1, 0, "err", 0)

    with pytest.raises(ValueError):
        nhpp_by_inversion([0.0, 10.0], [0.1, 0.2], rng)
    with pytest.raises(ValueError):
        nhpp_by_inversion([10.0, 0.0], [0.1], rng)
    with pytest.raises(ValueError):
        nhpp_by_inversion([0.0, 10.0], [-0.1], rng)
    with pytest.raises(ValueError):
        nhpp_by_thinning_fn(10.0, 5.0, 1.0, lambda t: 0.5, rng)
    with pytest.raises(ValueError):
        nhpp_by_thinning_fn(0.0, 100.0, 0.5, lambda t: 1.0, rng)
    with pytest.raises(ValueError):
        sample_cox_multiplier(-0.1, rng)

    cfg = ArrivalsConfig(cox_cv=0.2)
    with pytest.raises(ValueError):
        daily_rates(cfg, day_index=0, kind="invalid")
    with pytest.raises(ValueError):
        daily_rates(cfg, day_index=-1, kind="visit")
    with pytest.raises(ValueError):
        daily_rates(cfg, day_index=0, kind="visit", rng_cox=None)
    with pytest.raises(ValueError):
        generate_day_arrivals(cfg, day_index=0, method="invalid")
    with pytest.raises(ValueError):
        generate_horizon_arrivals(cfg, horizon_days=-1)
