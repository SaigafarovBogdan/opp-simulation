"""Unit and validation tests for Stage 4: analytical benchmarks, Kolmogorov ODE, and CRN SimPy cross-check."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pvzsim.core.distributions import effective_moments, make_sampler
from pvzsim.core.rng import make_rng
from pvzsim.experiments.benchmarks import (
    arrivals_to_breaks,
    compute_trace_bucket_metrics,
    run_simple_simpy_resource,
    solve_erlang_a,
    solve_kolmogorov_ode,
    solve_mg1,
    solve_mm1,
    solve_mmc,
    solve_mmck,
    staff_schedule_to_breaks,
    student_t_ci,
)
from pvzsim.model.config import (
    SECONDS_PER_DAY,
    DistConfig,
    EmployeeConfig,
    ScenarioConfig,
    ShiftInterval,
)
from pvzsim.runtime.engine import run


def _make_stationary_mode_a_config(
    *,
    horizon_days: float,
    warmup_days: float,
    rate_per_sec: float,
    n_staff: int,
    service_dist: DistConfig,
    k_q: int = 10_000,
    balk_gamma: float = math.inf,
    patience_dist: DistConfig | None = None,
) -> ScenarioConfig:
    cfg = ScenarioConfig.default_ozon()
    cfg.general.mode = "exogenous_A"
    cfg.general.horizon_days = horizon_days
    cfg.general.warmup_days = warmup_days

    cfg.arrivals.breaks_sec = [0.0, SECONDS_PER_DAY]
    cfg.arrivals.rates_visit_per_sec = [rate_per_sec]
    cfg.arrivals.weekday_mults = [1.0]
    cfg.arrivals.promo_mults = [1.0]
    cfg.arrivals.cox_cv = 0.0
    cfg.arrivals.return_only_share = 0.0
    cfg.arrivals.p_notready = 0.0
    cfg.arrivals.parcels_per_order_pmf = {1: 1.0}

    cfg.operations.identify = service_dist
    cfg.operations.search = DistConfig(family="det", mean=0.0, scv=0.0)
    cfg.operations.handover = DistConfig(family="det", mean=0.0, scv=0.0)
    cfg.operations.fitting = DistConfig(family="det", mean=0.0, scv=0.0)
    cfg.operations.return_process = DistConfig(family="det", mean=0.0, scv=0.0)

    cfg.customer.K_q = k_q
    cfg.customer.balk_gamma = balk_gamma
    cfg.customer.p_fitting = 0.0
    cfg.customer.p_refusal = 0.0
    cfg.customer.p_retry = 0.0
    cfg.customer.queue_patience = (
        patience_dist if patience_dist is not None else DistConfig(family="det", mean=1e9, scv=0.0)
    )

    shifts = [ShiftInterval(start_sec=0.0, end_sec=SECONDS_PER_DAY)]
    cfg.staff.employees = [
        EmployeeConfig(emp_id=f"E{i+1}", name=f"Emp {i+1}", shifts=list(shifts))
        for i in range(n_staff)
    ]
    return cfg


# ---------------------------------------------------------------------------
# Fast unit tests of analytical formulas & Kolmogorov ODE properties
# ---------------------------------------------------------------------------


def test_arrival_profiles_use_shift_windows_for_visits_only() -> None:
    cfg = ScenarioConfig.default_ozon()
    cfg.arrivals.breaks_sec = [0.0, SECONDS_PER_DAY]
    cfg.arrivals.rates_visit_per_sec = [0.5]
    cfg.arrivals.rates_order_per_sec = [0.25]
    cfg.arrivals.weekday_mults = [1.0]
    cfg.arrivals.promo_mults = [1.0]
    cfg.staff.employees = [
        EmployeeConfig(weekdays=[0], shifts=[ShiftInterval(10.0, 20.0), ShiftInterval(30.0, 40.0)])
    ]
    horizon = SECONDS_PER_DAY + 50.0

    breaks, visit_rates = arrivals_to_breaks(cfg.arrivals, horizon, staff_cfg=cfg.staff)
    assert breaks == [0.0, 10.0, 20.0, 30.0, 40.0, SECONDS_PER_DAY, horizon]
    assert visit_rates == [0.0, 0.5, 0.0, 0.5, 0.0, 0.0]
    assert arrivals_to_breaks(cfg.arrivals, horizon, staff_cfg=cfg.staff, kind="order") == (
        [0.0, SECONDS_PER_DAY, horizon], [0.25, 0.25]
    )


def test_reference_simulator_filters_visits_and_counts_working_time() -> None:
    cfg = _make_stationary_mode_a_config(
        horizon_days=50.0 / SECONDS_PER_DAY,
        warmup_days=15.0 / SECONDS_PER_DAY,
        rate_per_sec=0.0,
        n_staff=1,
        service_dist=DistConfig(family="det", mean=1.0, scv=0.0),
    )
    cfg.staff.employees[0].shifts = [ShiftInterval(10.0, 20.0), ShiftInterval(30.0, 40.0)]
    res = run_simple_simpy_resource(cfg, arrival_times=[9, 10, 19, 20, 25, 30, 39, 40])

    assert res.arrivals_total == res.served_count == 3
    assert res.staff_time_by_state == {"SERVING_SESSION": 3.0, "IDLE": 12.0}


def test_reference_simulator_keeps_mode_a_rng_indices_for_explicit_visits() -> None:
    cfg = _make_stationary_mode_a_config(
        horizon_days=1.0,
        warmup_days=0.0,
        rate_per_sec=0.0,
        n_staff=1,
        service_dist=DistConfig(family="exp", mean=2.0, scv=1.0),
    )
    cfg.staff.employees[0].shifts = [ShiftInterval(100.0, 165.0), ShiftInterval(300.0, 340.0)]
    times = [49.0, 115.0, 166.0, 310.0]

    main = run(cfg, arrival_times=times)
    reference = run_simple_simpy_resource(cfg, arrival_times=times)
    assert main.served_count == reference.served_count == 2
    assert main.service_total_list == pytest.approx(reference.service_total_list)


def test_mm1_matches_mmc_with_c1_and_zero_arrival() -> None:
    """M/M/1 agrees identically with M/M/c at c=1, and handles lam=0 cleanly."""
    lam, mu = 0.015, 0.025
    m1 = solve_mm1(lam, mu)
    mc = solve_mmc(lam, mu, c=1)

    assert m1.rho == pytest.approx(0.6)
    assert m1.rho == pytest.approx(mc.rho)
    assert m1.p_wait == pytest.approx(mc.p_wait)
    assert m1.lq == pytest.approx(mc.lq)
    assert m1.ls == pytest.approx(mc.ls)
    assert m1.wq == pytest.approx(mc.wq)
    assert m1.ws == pytest.approx(mc.ws)
    assert m1.utilization == pytest.approx(mc.utilization)

    z = solve_mm1(0.0, mu)
    assert z.lq == 0.0
    assert z.wq == 0.0
    assert z.ws == pytest.approx(1.0 / mu)
    assert z.utilization == 0.0


def test_mmck_converges_to_mmc_and_erlang_b() -> None:
    """M/M/c/K converges to M/M/c as K -> inf, and matches Erlang-B when K_sys == c."""
    lam, mu, c = 0.04, 0.02, 3
    mc = solve_mmc(lam, mu, c)
    mk_large = solve_mmck(lam, mu, c, k_sys=80)

    assert mk_large.state_probs is not None
    assert len(mk_large.state_probs) == 81
    assert sum(mk_large.state_probs) == pytest.approx(1.0, abs=1e-12)
    assert mk_large.p_balk < 1e-12
    assert mk_large.lq == pytest.approx(mc.lq, rel=1e-9)
    assert mk_large.wq == pytest.approx(mc.wq, rel=1e-9)
    assert mk_large.p_wait == pytest.approx(mc.p_wait, rel=1e-9)
    assert mk_large.utilization == pytest.approx(mc.utilization, rel=1e-9)

    # Erlang-B loss system: K_sys = c (K_q = 0)
    a = lam / mu
    erlang_b = (a**c / math.factorial(c)) / sum(a**k / math.factorial(k) for k in range(c + 1))
    mb = solve_mmck(lam, mu, c, k_sys=c)
    assert mb.p_balk == pytest.approx(erlang_b, rel=1e-12)
    assert mb.p_wait == pytest.approx(0.0)
    assert mb.lq == pytest.approx(0.0)
    assert mb.wq == pytest.approx(0.0)
    assert mb.lam_eff == pytest.approx(lam * (1.0 - erlang_b))
    assert mb.utilization == pytest.approx(mb.lam_eff / (c * mu))


def test_mg1_exponential_deterministic_and_effective_moments() -> None:
    """M/G/1 matches M/M/1 for Exp, gives exact M/D/1 half-wait, and uses effective_moments."""
    lam = 0.02
    mean = 30.0

    # Exp -> matches M/M/1
    mg_exp = solve_mg1(lam, DistConfig(family="exp", mean=mean, scv=1.0))
    mm1 = solve_mm1(lam, 1.0 / mean)
    assert mg_exp.wq == pytest.approx(mm1.wq, rel=1e-12)
    assert mg_exp.lq == pytest.approx(mm1.lq, rel=1e-12)
    assert mg_exp.ls == pytest.approx(mm1.ls, rel=1e-12)

    # Det -> M/D/1 has exact half W_q and L_q of M/M/1
    mg_det = solve_mg1(lam, DistConfig(family="det", mean=mean, scv=0.0))
    assert mg_det.wq == pytest.approx(0.5 * mm1.wq, rel=1e-12)
    assert mg_det.lq == pytest.approx(0.5 * mm1.lq, rel=1e-12)

    # Shifted + truncated Lognormal -> uses effective_moments
    cfg_st = DistConfig(family="lognormal", mean=2.0, scv=1.8, shift=0.5, trunc_max=6.0)
    eff_m, eff_scv, eff_m2 = effective_moments(cfg_st)
    mg_st = solve_mg1(0.25, cfg_st)
    mg_tup = solve_mg1(0.25, (eff_m, eff_scv, eff_m2))
    assert mg_st.wq == pytest.approx(mg_tup.wq, rel=1e-12)
    assert mg_st.scv == pytest.approx(eff_scv, rel=1e-12)

    # Verify effective_moments agrees with large sample from DistributionSampler
    rng = make_rng(123, 0, "dist_check")
    samples = make_sampler(cfg_st).sample(rng, size=50_000)
    assert float(np.mean(samples)) == pytest.approx(eff_m, rel=0.01)
    assert float(np.mean(samples**2)) == pytest.approx(eff_m2, rel=0.02)


def test_erlang_a_identities_and_theta_zero_limit() -> None:
    """Erlang-A satisfies birth-death conservation identities, overloaded ergodicity, and theta->0 limit."""
    lam, mu, theta, c = 0.8, 0.25, 0.15, 2  # Overloaded rho = 1.6 > 1, yet ergodic!
    ea = solve_erlang_a(lam, mu, theta, c)
    assert ea.state_probs is not None
    assert sum(ea.state_probs) == pytest.approx(1.0, abs=1e-12)
    # Flow balance: lam = theta * L_q + c * mu * U
    assert lam == pytest.approx(theta * ea.lq + c * mu * ea.utilization, rel=1e-11)
    assert ea.p_renege == pytest.approx(theta * ea.lq / lam, rel=1e-11)
    assert ea.wq == pytest.approx(ea.lq / lam, rel=1e-11)
    assert ea.ws == pytest.approx(ea.ls / lam, rel=1e-11)
    assert ea.wq_served is not None
    assert 0.0 < ea.wq_served < ea.ws
    # Verify survival-probability identity: P(served) = sum_{n<c} p_n + sum_{n>=c} p_n * (c*mu)/(c*mu+(n-c+1)*theta)
    probs = np.asarray(ea.state_probs, dtype=float)
    j_arr = np.arange(probs.size - c, dtype=float)
    q_srv = (c * mu) / (c * mu + (j_arr + 1.0) * theta)
    p_srv_cond = float(np.sum(probs[:c]) + np.dot(probs[c:], q_srv))
    assert 1.0 - ea.p_renege == pytest.approx(p_srv_cond, rel=1e-11)

    # Underloaded limit as theta -> 0 approaches Erlang-C
    lam_u, mu_u, c_u = 0.35, 0.25, 2
    mc = solve_mmc(lam_u, mu_u, c_u)
    ea_zero = solve_erlang_a(lam_u, mu_u, 0.0, c_u)
    ea_tiny = solve_erlang_a(lam_u, mu_u, 1e-6, c_u)
    assert ea_zero.lq == pytest.approx(mc.lq, rel=1e-12)
    assert ea_tiny.lq == pytest.approx(mc.lq, rel=1e-3)
    assert ea_tiny.p_renege < 1e-5


def test_kolmogorov_ode_conservation_and_stationary_limit() -> None:
    """Kolmogorov ODE conserves total probability=1 across discontinuities and matches M/M/c/K at steady state."""
    lam, mu, c, k_q = 0.45, 0.25, 2, 4
    k_sys = k_q + c
    t_grid = np.linspace(0.0, 200.0, 21)
    ode_kq = solve_kolmogorov_ode(t_grid, lam, mu, c, k_q, capacity_mode="k_q")
    ode_ksys = solve_kolmogorov_ode(t_grid, lam, mu, c, ("k_sys", k_sys))

    assert ode_kq.max_prob_sum_error < 1e-8
    assert ode_kq.min_prob_value > -1e-9
    assert np.allclose(ode_kq.probs, ode_ksys.probs, atol=1e-10)

    mmck = solve_mmck(lam, mu, c, k_sys)
    assert mmck.state_probs is not None
    assert np.allclose(ode_kq.probs[-1], np.asarray(mmck.state_probs), atol=1e-6)
    assert ode_kq.lq_t[-1] == pytest.approx(mmck.lq, abs=1e-5)
    assert ode_kq.ls_t[-1] == pytest.approx(mmck.ls, abs=1e-5)
    assert ode_kq.p_balk_t[-1] == pytest.approx(mmck.p_balk, abs=1e-5)
    assert ode_kq.utilization_t[-1] == pytest.approx(mmck.utilization, abs=1e-5)

    # Piecewise discontinuities in both lambda(t) and c(t) with finite balk_gamma
    t_pw = [0.0, 25.0, 50.0, 75.0, 100.0]
    ode_pw = solve_kolmogorov_ode(
        t_pw,
        ([0.0, 30.0, 70.0, 100.0], [0.2, 0.9, 0.3]),
        0.4,
        ([0.0, 40.0, 80.0, 100.0], [1, 3, 2]),
        k_q=3 if False else 3,  # positional k_q_or_k_sys below
        balk_gamma=2.0,
    ) if False else solve_kolmogorov_ode(
        t_pw,
        ([0.0, 30.0, 70.0, 100.0], [0.2, 0.9, 0.3]),
        0.4,
        ([0.0, 40.0, 80.0, 100.0], [1, 3, 2]),
        3,
        balk_gamma=2.0,
        capacity_mode="k_q",
    )
    assert ode_pw.max_prob_sum_error < 1e-7
    assert ode_pw.min_prob_value > -1e-9
    assert ode_pw.breakpoints == (0.0, 30.0, 40.0, 70.0, 80.0, 100.0)
    assert ode_pw.expected_arrivals == pytest.approx(0.2 * 30.0 + 0.9 * 40.0 + 0.3 * 30.0, rel=1e-7)
    bins = ode_pw.bin_metrics()
    assert len(bins) == 4
    assert sum(b["expected_arrivals"] for b in bins) == pytest.approx(ode_pw.expected_arrivals)


def test_benchmarks_input_validation_errors() -> None:
    """Invalid parameters raise clear ValueError / TypeError."""
    with pytest.raises(ValueError, match="stability"):
        solve_mm1(0.5, 0.5)
    with pytest.raises(ValueError, match="stability"):
        solve_mmc(0.75, 0.25, 3)
    with pytest.raises(ValueError, match="stability"):
        solve_mg1(0.5, DistConfig(family="gamma", mean=2.0, scv=0.5))
    with pytest.raises(ValueError):
        solve_mmck(0.2, 0.1, c=3, k_sys=2)
    with pytest.raises(ValueError):
        solve_erlang_a(0.2, 0.1, theta=-0.1, c=2)
    with pytest.raises(ValueError):
        solve_kolmogorov_ode([0.0, 0.0], 0.1, 0.2, 1, 2)
    with pytest.raises(ValueError):
        solve_kolmogorov_ode([0.0, 10.0], 0.1, 0.2, 1, 2, p0=[0.5, 0.2])


# ---------------------------------------------------------------------------
# Validation tests against StaffPool (ModeASimulation) and simpy.Resource
# ---------------------------------------------------------------------------


@pytest.mark.validation
def test_validation_mm1_staff_pool() -> None:
    """Validate StaffPool against exact M/M/1 analytical benchmark in 95% Student-t CI."""
    lam = 0.25
    mean_s = 2.4
    mu = 1.0 / mean_s
    cfg = _make_stationary_mode_a_config(
        horizon_days=0.035,
        warmup_days=0.005,
        rate_per_sec=lam,
        n_staff=1,
        service_dist=DistConfig(family="exp", mean=mean_s, scv=1.0),
    )
    bm = solve_mm1(lam, mu)
    reps = [run(cfg, seed=1100, rep=r) for r in range(16)]

    ci_wq = student_t_ci([r.wq1_mean for r in reps])
    ci_lq = student_t_ci([r.lq_mean for r in reps])
    ci_u = student_t_ci([r.staff_utilization for r in reps])

    assert ci_wq.contains(bm.wq), f"M/M/1 W_q {bm.wq:.4f} outside 95% CI [{ci_wq.low:.4f}, {ci_wq.high:.4f}]"
    assert ci_lq.contains(bm.lq), f"M/M/1 L_q {bm.lq:.4f} outside 95% CI [{ci_lq.low:.4f}, {ci_lq.high:.4f}]"
    assert ci_u.contains(bm.utilization), f"M/M/1 U {bm.utilization:.4f} outside 95% CI [{ci_u.low:.4f}, {ci_u.high:.4f}]"


@pytest.mark.validation
def test_validation_mmc_staff_pool() -> None:
    """Validate StaffPool (c=3) against Erlang-C M/M/3 benchmark in 95% Student-t CI."""
    lam = 0.75
    mean_s = 2.8
    mu = 1.0 / mean_s
    c = 3
    cfg = _make_stationary_mode_a_config(
        horizon_days=0.015,
        warmup_days=0.002,
        rate_per_sec=lam,
        n_staff=c,
        service_dist=DistConfig(family="exp", mean=mean_s, scv=1.0),
    )
    bm = solve_mmc(lam, mu, c)
    reps = [run(cfg, seed=2100, rep=r) for r in range(16)]

    ci_wq = student_t_ci([r.wq1_mean for r in reps])
    ci_lq = student_t_ci([r.lq_mean for r in reps])
    ci_u = student_t_ci([r.staff_utilization for r in reps])

    assert ci_wq.contains(bm.wq), f"M/M/3 W_q {bm.wq:.4f} outside 95% CI [{ci_wq.low:.4f}, {ci_wq.high:.4f}]"
    assert ci_lq.contains(bm.lq), f"M/M/3 L_q {bm.lq:.4f} outside 95% CI [{ci_lq.low:.4f}, {ci_lq.high:.4f}]"
    assert ci_u.contains(bm.utilization), f"M/M/3 U {bm.utilization:.4f} outside 95% CI [{ci_u.low:.4f}, {ci_u.high:.4f}]"


@pytest.mark.validation
def test_validation_mmck_staff_pool() -> None:
    """Validate StaffPool (c=2, K_q=3 -> M/M/2/5) against finite-capacity benchmark in 95% CI."""
    lam = 0.5
    mean_s = 3.6
    mu = 1.0 / mean_s
    c, k_q = 2, 3
    cfg = _make_stationary_mode_a_config(
        horizon_days=0.02,
        warmup_days=0.002,
        rate_per_sec=lam,
        n_staff=c,
        service_dist=DistConfig(family="exp", mean=mean_s, scv=1.0),
        k_q=k_q,
        balk_gamma=math.inf,
    )
    bm = solve_mmck(lam, mu, c, k_sys=k_q + c)
    reps = [run(cfg, seed=3100, rep=r) for r in range(16)]

    ci_pb = student_t_ci([r.p_balk for r in reps])
    ci_wq = student_t_ci([r.wq1_mean for r in reps])
    ci_lq = student_t_ci([r.lq_mean for r in reps])
    ci_u = student_t_ci([r.staff_utilization for r in reps])

    assert ci_pb.contains(bm.p_balk), f"M/M/2/5 P_balk {bm.p_balk:.4f} outside 95% CI [{ci_pb.low:.4f}, {ci_pb.high:.4f}]"
    assert ci_wq.contains(bm.wq), f"M/M/2/5 W_q {bm.wq:.4f} outside 95% CI [{ci_wq.low:.4f}, {ci_wq.high:.4f}]"
    assert ci_lq.contains(bm.lq), f"M/M/2/5 L_q {bm.lq:.4f} outside 95% CI [{ci_lq.low:.4f}, {ci_lq.high:.4f}]"
    assert ci_u.contains(bm.utilization), f"M/M/2/5 U {bm.utilization:.4f} outside 95% CI [{ci_u.low:.4f}, {ci_u.high:.4f}]"


@pytest.mark.validation
def test_validation_mg1_gamma_and_shifted_truncated_lognormal() -> None:
    """Validate StaffPool against Pollaczek-Khinchine M/G/1 for Gamma and shifted+truncated Lognormal."""
    lam = 0.25

    # Case 1: Gamma(scv=0.4)
    d_gamma = DistConfig(family="gamma", mean=2.6, scv=0.4)
    cfg_g = _make_stationary_mode_a_config(
        horizon_days=0.035,
        warmup_days=0.005,
        rate_per_sec=lam,
        n_staff=1,
        service_dist=d_gamma,
    )
    bm_g = solve_mg1(lam, d_gamma)
    reps_g = [run(cfg_g, seed=4100, rep=r) for r in range(16)]

    for name, vals, ref in (
        ("Gamma W_q", [r.wq1_mean for r in reps_g], bm_g.wq),
        ("Gamma L_q", [r.lq_mean for r in reps_g], bm_g.lq),
        ("Gamma U", [r.staff_utilization for r in reps_g], bm_g.utilization),
    ):
        ci = student_t_ci(vals)
        assert ci.contains(ref), f"M/G/1 {name} {ref:.4f} outside 95% CI [{ci.low:.4f}, {ci.high:.4f}]"

    # Case 2: Shifted + truncated Lognormal (checks effective_moments integration)
    d_ln = DistConfig(family="lognormal", mean=2.0, scv=1.8, shift=0.5, trunc_max=6.0)
    cfg_ln = _make_stationary_mode_a_config(
        horizon_days=0.025,
        warmup_days=0.004,
        rate_per_sec=lam,
        n_staff=1,
        service_dist=d_ln,
    )
    bm_ln = solve_mg1(lam, d_ln)
    reps_ln = [run(cfg_ln, seed=4600, rep=r) for r in range(18)]

    for name, vals, ref in (
        ("ShiftTruncLN W_q", [r.wq1_mean for r in reps_ln], bm_ln.wq),
        ("ShiftTruncLN L_q", [r.lq_mean for r in reps_ln], bm_ln.lq),
        ("ShiftTruncLN U", [r.staff_utilization for r in reps_ln], bm_ln.utilization),
    ):
        ci = student_t_ci(vals)
        assert ci.contains(ref), f"M/G/1 {name} {ref:.4f} outside 95% CI [{ci.low:.4f}, {ci.high:.4f}]"


@pytest.mark.validation
def test_validation_erlang_a_staff_pool() -> None:
    """Validate StaffPool against Erlang-A (M/M/2 + Exp patience) for P_renege, W_q, L_q, and U."""
    lam = 0.6
    mean_s = 4.0
    mu = 1.0 / mean_s
    mean_pat = 10.0
    theta = 1.0 / mean_pat
    c = 2
    cfg = _make_stationary_mode_a_config(
        horizon_days=0.02,
        warmup_days=0.002,
        rate_per_sec=lam,
        n_staff=c,
        service_dist=DistConfig(family="exp", mean=mean_s, scv=1.0),
        patience_dist=DistConfig(family="exp", mean=mean_pat, scv=1.0),
    )
    bm = solve_erlang_a(lam, mu, theta, c)
    reps = [run(cfg, seed=5100, rep=r) for r in range(16)]

    ci_pr = student_t_ci([r.p_renege for r in reps])
    ci_wq_srv = student_t_ci([r.wq1_mean for r in reps])
    ci_wq_unc = student_t_ci([r.lq_integral / max(1, r.arrivals_total) for r in reps])
    ci_lq = student_t_ci([r.lq_mean for r in reps])
    ci_u = student_t_ci([r.staff_utilization for r in reps])

    assert bm.wq_served is not None
    assert ci_pr.contains(bm.p_renege), f"Erlang-A P_renege {bm.p_renege:.4f} outside CI [{ci_pr.low:.4f}, {ci_pr.high:.4f}]"
    assert ci_wq_srv.contains(bm.wq_served), f"Erlang-A W_q,served {bm.wq_served:.4f} outside CI [{ci_wq_srv.low:.4f}, {ci_wq_srv.high:.4f}]"
    assert ci_wq_unc.contains(bm.wq), f"Erlang-A W_q {bm.wq:.4f} outside CI [{ci_wq_unc.low:.4f}, {ci_wq_unc.high:.4f}]"
    assert ci_lq.contains(bm.lq), f"Erlang-A L_q {bm.lq:.4f} outside CI [{ci_lq.low:.4f}, {ci_lq.high:.4f}]"
    assert ci_u.contains(bm.utilization), f"Erlang-A U {bm.utilization:.4f} outside CI [{ci_u.low:.4f}, {ci_u.high:.4f}]"


@pytest.mark.validation
def test_validation_nonstationary_mt_m_ct_k_vs_kolmogorov_ode() -> None:
    """Validate non-stationary M_t/M/c(t)/K with changing shifts (1->2) against Kolmogorov ODE."""
    horizon_sec = 360.0
    breaks = [0.0, 60.0, 120.0, 180.0, 240.0, 300.0, 360.0]
    rates = [0.30, 0.70, 1.15, 1.05, 0.80, 0.35]
    mu = 0.5

    cfg = ScenarioConfig.default_ozon()
    cfg.general.mode = "exogenous_A"
    cfg.general.horizon_days = horizon_sec / SECONDS_PER_DAY
    cfg.general.warmup_days = 0.0

    cfg.arrivals.breaks_sec = breaks
    cfg.arrivals.rates_visit_per_sec = rates
    cfg.arrivals.weekday_mults = [1.0]
    cfg.arrivals.promo_mults = [1.0]
    cfg.arrivals.cox_cv = 0.0
    cfg.arrivals.return_only_share = 0.0
    cfg.arrivals.p_notready = 0.0
    cfg.arrivals.parcels_per_order_pmf = {1: 1.0}

    cfg.operations.identify = DistConfig(family="exp", mean=1.0 / mu, scv=1.0)
    cfg.operations.search = DistConfig(family="det", mean=0.0, scv=0.0)
    cfg.operations.handover = DistConfig(family="det", mean=0.0, scv=0.0)
    cfg.operations.fitting = DistConfig(family="det", mean=0.0, scv=0.0)
    cfg.operations.return_process = DistConfig(family="det", mean=0.0, scv=0.0)

    cfg.customer.K_q = 4
    cfg.customer.balk_gamma = math.inf
    cfg.customer.queue_patience = DistConfig(family="det", mean=1e9, scv=0.0)
    cfg.customer.p_fitting = 0.0
    cfg.customer.p_refusal = 0.0
    cfg.customer.p_retry = 0.0

    # Shift schedule: 1 employee on [0, 120), 2 employees on [120, 360]
    cfg.staff.employees = [
        EmployeeConfig(emp_id="E1", name="Emp 1", shifts=[ShiftInterval(0.0, horizon_sec)]),
        EmployeeConfig(emp_id="E2", name="Emp 2", shifts=[ShiftInterval(120.0, horizon_sec)]),
    ]

    ode = solve_kolmogorov_ode(
        breaks,
        arrivals_to_breaks(cfg.arrivals, horizon_sec, staff_cfg=cfg.staff),
        mu,
        staff_schedule_to_breaks(cfg.staff, horizon_sec),
        cfg.customer.K_q,
        balk_gamma=cfg.customer.balk_gamma,
    )
    assert ode.max_prob_sum_error < 1e-10
    ode_bins = ode.bin_metrics(breaks)

    n_reps = 32
    sim_bin_lq: list[list[float]] = [[] for _ in range(len(breaks) - 1)]
    p_balks: list[float] = []
    lq_means: list[float] = []
    wq_unconds: list[float] = []

    for r in range(n_reps):
        res = run(cfg, seed=7700, rep=r, trace_level="full")
        assert res.trace_events is not None
        bm = compute_trace_bucket_metrics(res.trace_events, breaks)
        assert sum(row["lq_integral"] for row in bm) == pytest.approx(res.lq_integral, abs=1e-9)
        for i, row in enumerate(bm):
            sim_bin_lq[i].append(row["lq_mean"])
        p_balks.append(res.p_balk)
        lq_means.append(res.lq_mean)
        admitted = max(1, res.arrivals_total - res.balked_count)
        wq_unconds.append(res.lq_integral / admitted)

    for i, ob in enumerate(ode_bins):
        ci_b = student_t_ci(sim_bin_lq[i])
        assert ci_b.contains(ob["lq_mean"]), (
            f"Bin {i} [{ob['t_start']:.0f}, {ob['t_end']:.0f}) L_q={ob['lq_mean']:.4f} "
            f"outside 95% CI [{ci_b.low:.4f}, {ci_b.high:.4f}]"
        )

    ci_pb = student_t_ci(p_balks)
    ci_lq = student_t_ci(lq_means)
    ci_wq = student_t_ci(wq_unconds)
    assert ci_pb.contains(ode.p_balk), f"M_t/M/c(t)/K P_balk {ode.p_balk:.4f} outside 95% CI [{ci_pb.low:.4f}, {ci_pb.high:.4f}]"
    assert ci_lq.contains(ode.lq_mean), f"M_t/M/c(t)/K L_q {ode.lq_mean:.4f} outside 95% CI [{ci_lq.low:.4f}, {ci_lq.high:.4f}]"
    assert ci_wq.contains(ode.wq_integral), f"M_t/M/c(t)/K W_q {ode.wq_integral:.4f} outside 95% CI [{ci_wq.low:.4f}, {ci_wq.high:.4f}]"


@pytest.mark.validation
def test_validation_crn_staff_pool_vs_simple_simpy_resource() -> None:
    """Cross-validate StaffPool against independent plain simpy.Resource under CRN."""
    cfg = _make_stationary_mode_a_config(
        horizon_days=0.02,
        warmup_days=0.002,
        rate_per_sec=0.5,
        n_staff=2,
        service_dist=DistConfig(family="gamma", mean=3.0, scv=0.6),
        k_q=5,
        balk_gamma=2.0,
        patience_dist=DistConfig(family="exp", mean=12.0, scv=1.0),
    )

    for rep in range(5):
        r_pool = run(cfg, seed=8800, rep=rep)
        r_simp = run_simple_simpy_resource(cfg, seed=8800, rep=rep)

        assert r_pool.little_queue_diff < 1e-9
        assert r_simp.little_queue_diff < 1e-9
        assert r_pool.arrivals_total == r_simp.arrivals_total
        assert r_pool.balked_count == r_simp.balked_count
        assert r_pool.reneged_count == r_simp.reneged_count
        assert r_pool.served_count == r_simp.served_count
        assert r_pool.wq1_mean == pytest.approx(r_simp.wq1_mean, abs=1e-12)
        assert r_pool.lq_mean == pytest.approx(r_simp.lq_mean, abs=1e-12)
        assert r_pool.staff_utilization == pytest.approx(r_simp.staff_utilization, abs=1e-12)
