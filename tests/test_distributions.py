"""Tests for pvzsim.core.distributions: families, wrappers, moments, and edge cases."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate

from pvzsim.core.distributions import (
    DistributionSampler,
    effective_moments,
    make_sampler,
    pdf_grid,
    sample_dist,
)
from pvzsim.core.rng import make_rng
from pvzsim.model.config import DIST_FAMILIES, DistConfig, ScenarioConfig

N_SAMPLES = 100_000


def _assert_sample_matches_moments(
    cfg: DistConfig,
    *,
    n: int = N_SAMPLES,
    seed: int = 2025,
    rel_tol_scv: float = 0.03,
) -> tuple[float, float, float]:
    """Verify sample mean and SCV match effective_moments on N samples."""
    sampler = make_sampler(cfg)
    eff_mean, eff_scv, eff_m2 = sampler.effective_moments()
    assert effective_moments(cfg) == pytest.approx((eff_mean, eff_scv, eff_m2), rel=1e-12, abs=1e-12)

    rng = make_rng(seed, 0, "dist_test", 0)
    samples = sampler.sample(rng, size=n)
    assert isinstance(samples, np.ndarray)
    assert samples.shape == (n,)
    assert np.all(np.isfinite(samples))

    if cfg.trunc_min is not None:
        assert float(np.min(samples)) >= cfg.trunc_min - 1e-12
    if cfg.trunc_max is not None:
        assert float(np.max(samples)) <= cfg.trunc_max + 1e-12

    sample_mean = float(np.mean(samples))
    sample_m2 = float(np.mean(samples * samples))
    sample_var = float(np.var(samples, ddof=1))

    if eff_scv == 0.0:
        assert sample_mean == pytest.approx(eff_mean, abs=1e-12)
        assert sample_var == pytest.approx(0.0, abs=1e-12)
        return eff_mean, eff_scv, eff_m2

    eff_var = eff_scv * eff_mean * eff_mean
    se_mean = math.sqrt(eff_var / n)
    assert abs(sample_mean - eff_mean) <= max(4.5 * se_mean, 1e-9)

    sample_scv = sample_var / (sample_mean * sample_mean)
    assert sample_scv == pytest.approx(eff_scv, rel=rel_tol_scv, abs=1e-3)
    assert sample_m2 == pytest.approx(eff_m2, rel=max(0.02, rel_tol_scv))
    return eff_mean, eff_scv, eff_m2


@pytest.mark.parametrize(
    "cfg, expected_mean, expected_scv, rel_tol",
    [
        (DistConfig(family="det", mean=12.5, scv=0.0), 12.5, 0.0, 1e-9),
        (DistConfig(family="exp", mean=18.0, scv=1.0), 18.0, 1.0, 0.02),
        (DistConfig(family="gamma", mean=15.0, scv=0.4), 15.0, 0.4, 0.02),
        (DistConfig(family="gamma", mean=25.0, scv=1.6), 25.0, 1.6, 0.025),
        (DistConfig(family="gamma", mean=10.0, scv=0.0), 10.0, 0.0, 1e-9),
        (DistConfig(family="erlang", mean=20.0, scv=0.5, params={"k": 2}), 20.0, 0.5, 0.02),
        (DistConfig(family="erlang", mean=30.0, scv=0.25), 30.0, 0.25, 0.02),
        (DistConfig(family="lognormal", mean=240.0, scv=1.2), 240.0, 1.2, 0.03),
        (DistConfig(family="lognormal", mean=40.0, scv=0.35), 40.0, 0.35, 0.02),
        (DistConfig(family="h2", mean=50.0, scv=2.5), 50.0, 2.5, 0.03),
        (DistConfig(family="h2", mean=50.0, scv=1.0), 50.0, 1.0, 0.02),
        (DistConfig(family="weibull", mean=30.0, scv=0.4), 30.0, 0.4, 0.02),
        (DistConfig(family="weibull", mean=30.0, scv=2.2), 30.0, 2.2, 0.035),
        (DistConfig(family="weibull", mean=20.0, scv=0.0, params={"k": 2.0}), 20.0, None, 0.02),
        (
            DistConfig(family="pert", mean=0.0, scv=0.0, three_point=(10.0, 20.0, 50.0)),
            (10.0 + 4.0 * 20.0 + 50.0) / 6.0,
            None,
            0.02,
        ),
        (
            DistConfig(family="triangular", mean=0.0, scv=0.0, three_point=(10.0, 20.0, 50.0)),
            (10.0 + 20.0 + 50.0) / 3.0,
            None,
            0.02,
        ),
        (
            DistConfig(family="normal_pos", mean=180.0, scv=0.5, params={"sd": 120.0}),
            None,
            None,
            0.02,
        ),
        (
            DistConfig(family="normal_pos", mean=10.0, scv=0.5, params={"sd": 25.0}),
            None,
            None,
            0.025,
        ),
        (
            DistConfig(family="normal_pos", mean=50.0, scv=0.25),
            None,
            None,
            0.02,
        ),
        (
            DistConfig(family="normal_pos", mean=20.0, scv=0.5, params={"sd": 15.0, "mode": "truncated"}),
            None,
            None,
            0.02,
        ),
        (
            DistConfig(
                family="mix",
                mean=0.0,
                scv=0.0,
                mix_components=[
                    {"weight": 3.0, "family": "gamma", "mean": 20.0, "scv": 0.4},
                    {"weight": 1.0, "family": "exp", "mean": 100.0, "scv": 1.0},
                ],
            ),
            0.75 * 20.0 + 0.25 * 100.0,
            None,
            0.025,
        ),
    ],
)
def test_all_families_moments_and_sampling(
    cfg: DistConfig,
    expected_mean: float | None,
    expected_scv: float | None,
    rel_tol: float,
) -> None:
    eff_mean, eff_scv, _ = _assert_sample_matches_moments(cfg, rel_tol_scv=rel_tol)
    if expected_mean is not None:
        assert eff_mean == pytest.approx(expected_mean, rel=1e-9, abs=1e-9)
    if expected_scv is not None:
        assert eff_scv == pytest.approx(expected_scv, rel=1e-7, abs=1e-9)


def test_every_dist_family_is_covered() -> None:
    covered = set(DIST_FAMILIES)
    for fam in covered:
        if fam in ("pert", "triangular"):
            cfg = DistConfig(family=fam, three_point=(5.0, 10.0, 20.0))
        elif fam == "mix":
            cfg = DistConfig(
                family="mix",
                mix_components=[{"weight": 1.0, "family": "exp", "mean": 10.0}],
            )
        elif fam == "h2":
            cfg = DistConfig(family="h2", mean=10.0, scv=2.0)
        else:
            cfg = DistConfig(family=fam, mean=10.0, scv=0.5)
        s = make_sampler(cfg)
        val = s.sample(make_rng(1, 0, "cov", 0))
        assert isinstance(val, float)
        assert math.isfinite(val)


@pytest.mark.parametrize(
    "cfg, rel_tol",
    [
        # Shifted Lognormal (from SMO.md 2.1 / OperationsConfig.search)
        (DistConfig(family="lognormal", mean=30.0, scv=0.5, shift=5.0), 0.02),
        # Shifted Gamma (OperationsConfig.unload)
        (DistConfig(family="gamma", mean=240.0, scv=0.3, shift=60.0), 0.02),
        # Truncated Gamma (two-sided)
        (
            DistConfig(
                family="gamma",
                mean=600.0,
                scv=0.4,
                trunc_min=300.0,
                trunc_max=1200.0,
            ),
            0.02,
        ),
        # Shifted + Truncated Lognormal
        (
            DistConfig(
                family="lognormal",
                mean=30.0,
                scv=0.8,
                shift=5.0,
                trunc_min=15.0,
                trunc_max=100.0,
            ),
            0.02,
        ),
        # Upper-tail truncated Exp (p_a > 0.5 exercises survival-function branch)
        (
            DistConfig(
                family="exp",
                mean=10.0,
                scv=1.0,
                shift=2.0,
                trunc_min=25.0,
                trunc_max=60.0,
            ),
            0.02,
        ),
        # Lower-only truncated Weibull
        (
            DistConfig(
                family="weibull",
                mean=25.0,
                scv=0.6,
                trunc_min=15.0,
                trunc_max=None,
            ),
            0.02,
        ),
        # Truncated H2
        (
            DistConfig(
                family="h2",
                mean=40.0,
                scv=3.0,
                shift=3.0,
                trunc_min=10.0,
                trunc_max=120.0,
            ),
            0.025,
        ),
        # Shifted & Truncated PERT
        (
            DistConfig(
                family="pert",
                three_point=(10.0, 20.0, 50.0),
                shift=5.0,
                trunc_min=20.0,
                trunc_max=45.0,
            ),
            0.02,
        ),
        # Truncated Triangular
        (
            DistConfig(
                family="triangular",
                three_point=(0.0, 15.0, 40.0),
                trunc_min=5.0,
                trunc_max=30.0,
            ),
            0.02,
        ),
        # Truncated normal_pos including point mass at shift=2.0
        (
            DistConfig(
                family="normal_pos",
                mean=5.0,
                scv=1.0,
                shift=2.0,
                params={"sd": 10.0},
                trunc_min=2.0,
                trunc_max=20.0,
            ),
            0.02,
        ),
        # Truncated normal_pos strictly above point mass
        (
            DistConfig(
                family="normal_pos",
                mean=5.0,
                scv=1.0,
                shift=2.0,
                params={"sd": 10.0},
                trunc_min=5.0,
                trunc_max=20.0,
            ),
            0.02,
        ),
        # Truncated mixture (including nested dist dict)
        (
            DistConfig(
                family="mix",
                shift=10.0,
                trunc_min=20.0,
                trunc_max=500.0,
                mix_components=[
                    {
                        "weight": 0.9,
                        "dist": {"family": "normal_pos", "mean": 100.0, "params": {"sd": 60.0}},
                    },
                    {"weight": 0.1, "family": "gamma", "mean": 800.0, "scv": 0.5},
                ],
            ),
            0.03,
        ),
    ],
)
def test_shift_and_truncation_combinations(cfg: DistConfig, rel_tol: float) -> None:
    _assert_sample_matches_moments(cfg, rel_tol_scv=rel_tol)


def test_truncated_effective_moments_match_quad_reference() -> None:
    for cfg in [
        DistConfig(family="gamma", mean=50.0, scv=0.4, shift=5.0, trunc_min=20.0, trunc_max=90.0),
        DistConfig(family="lognormal", mean=30.0, scv=1.2, shift=4.0, trunc_min=12.0, trunc_max=110.0),
        DistConfig(family="weibull", mean=25.0, scv=0.6, trunc_min=10.0, trunc_max=70.0),
        DistConfig(family="h2", mean=40.0, scv=2.5, trunc_min=15.0, trunc_max=150.0),
        DistConfig(family="pert", three_point=(10.0, 20.0, 50.0), shift=3.0, trunc_min=18.0, trunc_max=45.0),
    ]:
        sampler = make_sampler(cfg)
        eff_mean, eff_scv, eff_m2 = sampler.effective_moments()
        lo, hi = sampler.support_bounds()
        q_m1, _ = integrate.quad(lambda x: x * float(sampler.pdf(x)), lo, hi, epsabs=1e-11, epsrel=1e-10)
        q_m2, _ = integrate.quad(
            lambda x: (x * x) * float(sampler.pdf(x)), lo, hi, epsabs=1e-11, epsrel=1e-10
        )
        assert eff_mean == pytest.approx(q_m1, rel=1e-9)
        assert eff_m2 == pytest.approx(q_m2, rel=1e-9)
        expected_scv = (q_m2 - q_m1 * q_m1) / (q_m1 * q_m1)
        assert eff_scv == pytest.approx(expected_scv, rel=1e-8)


def test_reproducibility_with_make_rng_and_return_shapes() -> None:
    cfg = DistConfig(family="lognormal", mean=30.0, scv=0.5, shift=5.0, trunc_min=10.0, trunc_max=100.0)
    s1 = sample_dist(cfg, make_rng(77, 1, "customer", 5))
    s2 = sample_dist(cfg, make_rng(77, 1, "customer", 5))
    assert isinstance(s1, float)
    assert s1 == s2

    arr1 = sample_dist(cfg, make_rng(77, 1, "customer", 5), size=100)
    arr2 = sample_dist(cfg, make_rng(77, 1, "customer", 5), size=100)
    assert isinstance(arr1, np.ndarray)
    assert arr1.shape == (100,)
    assert np.array_equal(arr1, arr2)

    empty = sample_dist(cfg, make_rng(77, 1, "customer", 5), size=0)
    assert isinstance(empty, np.ndarray)
    assert empty.shape == (0,)

    mat = sample_dist(cfg, make_rng(77, 1, "customer", 5), size=(3, 4))
    assert mat.shape == (3, 4)


def test_mean_zero_and_degenerate_edge_cases() -> None:
    for fam in ("det", "exp", "gamma", "erlang", "lognormal", "h2", "weibull", "normal_pos"):
        scv = 1.5 if fam == "h2" else 0.5
        cfg = DistConfig(family=fam, mean=0.0, scv=scv, shift=3.5)
        eff_mean, eff_scv, eff_m2 = effective_moments(cfg)
        assert eff_mean == pytest.approx(3.5)
        assert eff_scv == pytest.approx(0.0)
        assert eff_m2 == pytest.approx(12.25)
        val = sample_dist(cfg, make_rng(1, 0, "zero", 0))
        assert val == pytest.approx(3.5)

    # det inside trunc bounds works
    det_ok = DistConfig(family="det", mean=10.0, shift=2.0, trunc_min=12.0, trunc_max=12.0)
    assert effective_moments(det_ok) == pytest.approx((12.0, 0.0, 144.0))
    assert sample_dist(det_ok, make_rng(1, 0, "det", 0)) == pytest.approx(12.0)

    # Symmetric fallback for pert/triangular when three_point is omitted
    sym_tri = DistConfig(family="triangular", mean=10.0, scv=0.1)
    assert effective_moments(sym_tri)[:2] == pytest.approx((10.0, 0.1))
    sym_pert = DistConfig(family="pert", mean=10.0, scv=0.1)
    assert effective_moments(sym_pert)[:2] == pytest.approx((10.0, 0.1))


@pytest.mark.parametrize(
    "bad_cfg",
    [
        # Invalid truncation order
        DistConfig(family="gamma", mean=10.0, scv=0.5, trunc_min=20.0, trunc_max=10.0),
        # Equal bounds on continuous distribution (zero mass)
        DistConfig(family="gamma", mean=10.0, scv=0.5, trunc_min=10.0, trunc_max=10.0),
        # Truncation completely below support
        DistConfig(family="exp", mean=10.0, scv=1.0, shift=5.0, trunc_min=0.0, trunc_max=4.0),
        # Truncation completely above bounded support
        DistConfig(family="triangular", three_point=(5.0, 10.0, 15.0), trunc_min=20.0),
        # Deterministic outside truncation
        DistConfig(family="det", mean=10.0, shift=2.0, trunc_min=15.0, trunc_max=20.0),
        # Extreme tail underflow (zero IEEE mass)
        DistConfig(family="exp", mean=1.0, scv=1.0, trunc_min=5000.0, trunc_max=6000.0),
        # Invalid family / negative params
        DistConfig(family="unknown_family", mean=10.0, scv=0.5),
        DistConfig(family="gamma", mean=-1.0, scv=0.5),
        DistConfig(family="gamma", mean=10.0, scv=-0.1),
        DistConfig(family="h2", mean=10.0, scv=0.8),
        DistConfig(family="erlang", mean=10.0, scv=0.5, params={"k": 0}),
        DistConfig(family="erlang", mean=10.0, scv=0.5, params={"k": 2.5}),
        DistConfig(family="weibull", mean=10.0, scv=0.5, params={"k": -1.0}),
        DistConfig(family="pert", three_point=(20.0, 10.0, 30.0)),
        DistConfig(family="pert", three_point=(10.0, 20.0, 30.0), params={"gamma": 0.0}),
        DistConfig(family="normal_pos", mean=10.0, scv=0.5, params={"sd": -2.0}),
        DistConfig(family="mix", mix_components=[]),
        DistConfig(
            family="mix",
            mix_components=[{"weight": -1.0, "family": "exp", "mean": 10.0}],
        ),
        DistConfig(
            family="mix",
            mix_components=[{"weight": 0.0, "family": "exp", "mean": 10.0}],
        ),
    ],
)
def test_invalid_configs_raise_value_error(bad_cfg: DistConfig) -> None:
    with pytest.raises(ValueError):
        make_sampler(bad_cfg)


def test_default_ozon_operations_and_pdf_grid() -> None:
    cfg = ScenarioConfig.default_ozon()
    rng = make_rng(123, 0, "ozon", 0)

    for name in cfg.operations._FIELD_NAMES:
        d_cfg = getattr(cfg.operations, name)
        sampler = make_sampler(d_cfg)
        m, scv, m2 = sampler.effective_moments()
        assert m > 0.0 and scv >= 0.0 and m2 >= m * m
        sample = sampler.sample(rng)
        assert sample >= 0.0
        xg, yg = pdf_grid(d_cfg, n_points=200)
        assert xg.shape == (200,) and yg.shape == (200,)
        assert np.all(np.diff(xg) > 0.0)
        assert np.all(yg >= 0.0)
        area = float(np.trapezoid(yg, xg))
        assert area == pytest.approx(1.0, abs=0.02)

    # Check logistics.delay_dist (Normal^+ + Gamma mixture)
    _assert_sample_matches_moments(cfg.logistics.delay_dist, rel_tol_scv=0.04)
    xg, yg = pdf_grid(cfg.logistics.delay_dist, n_points=300)
    assert xg.shape == (300,) and np.all(yg >= 0.0)

    # Check deterministic pdf_grid
    det_xg, det_yg = pdf_grid(DistConfig(family="det", mean=15.0), n_points=51)
    assert float(np.sum(det_yg) * (det_xg[1] - det_xg[0])) == pytest.approx(1.0)


def test_cdf_ppf_consistency_across_wrappers() -> None:
    qs = np.array([0.05, 0.25, 0.5, 0.75, 0.95])
    for cfg in [
        DistConfig(family="gamma", mean=20.0, scv=0.4, shift=5.0, trunc_min=10.0, trunc_max=40.0),
        DistConfig(family="h2", mean=40.0, scv=2.5, shift=2.0, trunc_min=5.0, trunc_max=100.0),
        DistConfig(
            family="mix",
            shift=3.0,
            trunc_min=8.0,
            trunc_max=90.0,
            mix_components=[
                {"weight": 0.6, "family": "gamma", "mean": 15.0, "scv": 0.4},
                {"weight": 0.4, "family": "exp", "mean": 40.0, "scv": 1.0},
            ],
        ),
    ]:
        sampler = make_sampler(cfg)
        xs = sampler.ppf(qs)
        assert np.allclose(sampler.cdf(xs), qs, atol=1e-7)

