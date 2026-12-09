"""Tests for Stage 10 sensitivity analysis and experimental plans (pvzsim/experiments/analysis.py)."""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from pvzsim.experiments.analysis import (
    DEFAULT_ANALYSIS_METRICS,
    FactorSpec,
    Grid2DResult,
    LHSPRCCResult,
    OAT1DResult,
    SobolResult,
    TornadoResult,
    apply_factor,
    compute_prcc,
    compute_sobol,
    export_rows_to_csv,
    get_config_param,
    run_grid_2d,
    run_lhs_prcc,
    run_oat_1d,
    run_sobol,
    run_tornado,
    set_config_param,
)
from pvzsim.model.config import SECONDS_PER_DAY, ScenarioConfig


def _make_fast_ozon_config(*, horizon_days: float = 1.0) -> ScenarioConfig:
    cfg = ScenarioConfig.default_ozon()
    cfg.name = "analysis_fast_ozon"
    cfg.general.horizon_days = horizon_days
    cfg.general.warmup_days = 0.0
    return cfg


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


# ---------------------------------------------------------------------------
# 1. FactorSpec, set_config_param, get_config_param, export_rows_to_csv
# ---------------------------------------------------------------------------


def test_set_config_param_immutable_and_supports_paths() -> None:
    """set_config_param deep-copies config, preserves int fields, and scales arrivals."""
    base = _make_fast_ozon_config()
    orig_ks = base.logistics.K_s
    orig_visit_rates = list(base.arrivals.rates_visit_per_sec)
    orig_order_rates = list(base.arrivals.rates_order_per_sec)

    cfg_ks = set_config_param(base, "logistics.K_s", 420.4)
    assert isinstance(cfg_ks.logistics.K_s, int)
    assert cfg_ks.logistics.K_s == 420
    assert base.logistics.K_s == orig_ks

    cfg_tstore = set_config_param(base, "logistics.T_store_sec", 5.0 * SECONDS_PER_DAY)
    assert cfg_tstore.logistics.T_store_sec == pytest.approx(5.0 * SECONDS_PER_DAY)
    assert get_config_param(cfg_tstore, "logistics.T_store_days") == pytest.approx(5.0)

    cfg_search = set_config_param(base, "operations.search.mean", 45.0)
    assert cfg_search.operations.search.mean == pytest.approx(45.0)
    assert base.operations.search.mean == pytest.approx(30.0)

    cfg_kq = set_config_param(base, "customer.K_q", 8.7)
    assert isinstance(cfg_kq.customer.K_q, int)
    assert cfg_kq.customer.K_q == 9

    cfg_fit = set_config_param(base, "staff.c_fitting", 4.2)
    assert isinstance(cfg_fit.staff.c_fitting, int)
    assert cfg_fit.staff.c_fitting == 4

    cfg_mult = set_config_param(base, "arrivals.rate_multiplier", 1.5)
    assert cfg_mult.arrivals.rates_visit_per_sec == pytest.approx(
        [r * 1.5 for r in orig_visit_rates]
    )
    assert cfg_mult.arrivals.rates_order_per_sec == pytest.approx(
        [r * 1.5 for r in orig_order_rates]
    )
    assert base.arrivals.rates_visit_per_sec == orig_visit_rates
    assert base.arrivals.rates_order_per_sec == orig_order_rates

    cfg_flight = set_config_param(base, "logistics.flights[0].arrival_sec", 39600.0)
    assert cfg_flight.logistics.flights[0].arrival_sec == pytest.approx(39600.0)


def test_factor_spec_custom_setter_and_csv_export(tmp_path: Path) -> None:
    """FactorSpec supports custom setters without mutating base config, and CSV export works."""
    base = _make_fast_ozon_config()

    def set_p_fitting(cfg: ScenarioConfig, value: float) -> None:
        cfg.customer.p_fitting = value

    factor = FactorSpec(
        name="p_fitting",
        label="Вероятность примерки",
        low=0.1,
        high=0.5,
        setter=set_p_fitting,
        baseline=0.25,
    )
    modified = apply_factor(base, factor, 0.42)
    assert modified.customer.p_fitting == pytest.approx(0.42)
    assert base.customer.p_fitting == pytest.approx(0.25)

    out_csv = export_rows_to_csv(
        [{"a": 1, "b": "x"}, {"a": 2, "b": "y"}],
        tmp_path / "nested" / "table.csv",
    )
    assert out_csv.exists()
    rows = _read_csv_rows(out_csv)
    assert rows == [{"a": "1", "b": "x"}, {"a": "2", "b": "y"}]


# ---------------------------------------------------------------------------
# 2. LHS + PRCC
# ---------------------------------------------------------------------------


def test_compute_prcc_ranking_and_edge_cases() -> None:
    """compute_prcc assigns largest |PRCC| to dominant factor and guards degenerate inputs."""
    rng = np.random.default_rng(123)
    n = 120
    x1 = rng.uniform(0.0, 1.0, size=n)
    x2 = rng.uniform(0.0, 1.0, size=n)
    x3 = rng.uniform(0.0, 1.0, size=n)
    # Strong positive monotonic dependence on x1, weaker negative on x2, negligible x3
    y = np.exp(3.0 * x1) - 1.2 * (x2 ** 2) + 0.02 * x3 + rng.normal(0.0, 0.05, size=n)
    X = np.column_stack([x1, x2, x3])

    prcc, pvals = compute_prcc(X, y)
    assert prcc.shape == (3,)
    assert pvals.shape == (3,)
    assert np.all(np.isfinite(prcc))
    assert np.all(np.isfinite(pvals))
    assert abs(prcc[0]) > abs(prcc[1]) > abs(prcc[2])
    assert prcc[0] > 0.85
    assert prcc[1] < -0.50
    assert pvals[0] < 1e-10
    assert pvals[1] < 1e-5

    # Degenerate constant factor column and constant output
    X_deg = np.column_stack([x1, np.full(n, 5.0), x2])
    prcc_deg, pval_deg = compute_prcc(X_deg, y)
    assert prcc_deg[1] == 0.0
    assert pval_deg[1] == 1.0
    assert abs(prcc_deg[0]) > 0.85

    prcc_const_y, pval_const_y = compute_prcc(X, np.ones(n))
    assert np.all(prcc_const_y == 0.0)
    assert np.all(pval_const_y == 1.0)


def test_run_lhs_prcc_with_analytic_evaluator_and_csv(tmp_path: Path) -> None:
    """run_lhs_prcc identifies the dominant factor and exports tidy CSV rows."""
    factors = [
        FactorSpec(name="rate", label="Интенсивность", low=0.5, high=2.0),
        FactorSpec(name="search", label="Поиск", low=10.0, high=60.0),
        FactorSpec(name="noise", label="Шум", low=0.0, high=1.0),
    ]

    def evaluator(params: dict[str, float]) -> dict[str, float]:
        # Dominant negative effect of rate on SL, smaller negative effect of search
        sl_val = 1.0 - 0.35 * params["rate"] - 0.002 * params["search"] + 0.001 * params["noise"]
        wq_val = 5.0 * (params["rate"] ** 2) + 0.3 * params["search"]
        return {"sl": sl_val, "wq": wq_val}

    res = run_lhs_prcc(
        None,
        factors,
        n_samples=80,
        evaluator=evaluator,
        lhs_seed=77,
    )
    assert isinstance(res, LHSPRCCResult)
    assert res.samples.shape == (80, 3)
    assert res.metric_names == ("sl", "wq")

    ranked_sl = res.ranked_factors("sl")
    assert ranked_sl[0][0] == "rate"
    assert abs(res.prcc_by_metric["sl"]["rate"]) > abs(res.prcc_by_metric["sl"]["search"])
    assert abs(res.prcc_by_metric["sl"]["search"]) > abs(res.prcc_by_metric["sl"]["noise"])
    assert res.prcc_by_metric["sl"]["rate"] < -0.9

    csv_path = res.to_csv(tmp_path / "lhs_prcc.csv")
    assert csv_path.exists()
    csv_rows = _read_csv_rows(csv_path)
    assert len(csv_rows) == 2 * 3
    assert {"metric", "factor", "rank", "prcc", "abs_prcc", "pvalue", "n_samples"} <= set(
        csv_rows[0].keys()
    )
    assert len(res.samples_to_rows()) == 80


# ---------------------------------------------------------------------------
# 3. Sobol sensitivity indices (SALib + ImportError fallback)
# ---------------------------------------------------------------------------


def test_run_sobol_ishigami_salib(tmp_path: Path) -> None:
    """run_sobol computes S1 and ST via SALib accurately on the Ishigami function."""
    factors = [
        FactorSpec(name="x1", label="X1", low=-math.pi, high=math.pi),
        FactorSpec(name="x2", label="X2", low=-math.pi, high=math.pi),
        FactorSpec(name="x3", label="X3", low=-math.pi, high=math.pi),
    ]

    def ishigami(p: dict[str, float]) -> dict[str, float]:
        x1, x2, x3 = p["x1"], p["x2"], p["x3"]
        y = math.sin(x1) + 7.0 * (math.sin(x2) ** 2) + 0.1 * (x3 ** 4) * math.sin(x1)
        return {"y": y}

    res = run_sobol(
        None,
        factors,
        n_base=512,
        evaluator=ishigami,
        sobol_seed=42,
        backend="auto",
    )
    assert isinstance(res, SobolResult)
    assert res.backend == "salib"
    assert res.samples.shape == (512 * (3 + 2), 3)

    # Analytical Ishigami indices: S1 ~ [0.314, 0.442, 0.0], ST ~ [0.558, 0.442, 0.244]
    s1 = res.S1["y"]
    st = res.ST["y"]
    assert s1["x1"] == pytest.approx(0.3139, abs=0.06)
    assert s1["x2"] == pytest.approx(0.4424, abs=0.06)
    assert abs(s1["x3"]) < 0.05
    assert st["x1"] == pytest.approx(0.5576, abs=0.08)
    assert st["x2"] == pytest.approx(0.4424, abs=0.06)
    assert st["x3"] == pytest.approx(0.2437, abs=0.06)
    assert st["x3"] > s1["x3"] + 0.15

    csv_path = res.to_csv(tmp_path / "sobol_ishigami.csv")
    rows = _read_csv_rows(csv_path)
    assert len(rows) == 3
    assert all(r["backend"] == "salib" for r in rows)


def test_run_sobol_fallback_when_salib_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """When SALib import raises ImportError, run_sobol and compute_sobol fall back cleanly."""
    for mod_name in (
        "SALib",
        "SALib.sample",
        "SALib.sample.sobol",
        "SALib.analyze",
        "SALib.analyze.sobol",
    ):
        monkeypatch.setitem(sys.modules, mod_name, None)

    factors = [
        FactorSpec(name="x1", label="X1", low=0.0, high=1.0),
        FactorSpec(name="x2", label="X2", low=0.0, high=1.0),
        FactorSpec(name="x3", label="X3", low=0.0, high=1.0),
    ]

    # Additive model: Var(5*x1) = 25/12, Var(2*x2) = 4/12, Var(0.5*x3) = 0.25/12
    # Exact S1 = ST = [25/29.25, 4/29.25, 0.25/29.25] ~ [0.8547, 0.1368, 0.0085]
    def linear_eval(p: dict[str, float]) -> dict[str, float]:
        return {"y": 100.0 + 5.0 * p["x1"] + 2.0 * p["x2"] + 0.5 * p["x3"]}

    res = run_sobol(
        None,
        factors,
        n_base=256,
        evaluator=linear_eval,
        sobol_seed=11,
        backend="auto",
    )
    assert res.backend == "fallback"
    assert res.samples.shape == (256 * (3 + 2), 3)
    assert res.S1["y"]["x1"] == pytest.approx(25.0 / 29.25, abs=0.05)
    assert res.S1["y"]["x2"] == pytest.approx(4.0 / 29.25, abs=0.05)
    assert res.S1["y"]["x3"] == pytest.approx(0.25 / 29.25, abs=0.03)
    assert res.ST["y"]["x1"] == pytest.approx(25.0 / 29.25, abs=0.05)
    assert res.ST["y"]["x2"] == pytest.approx(4.0 / 29.25, abs=0.05)
    assert res.ST["y"]["x3"] == pytest.approx(0.25 / 29.25, abs=0.03)
    assert res.ranked_factors("y")[0][0] == "x1"

    # Explicit backend="salib" raises ImportError when SALib is absent, while compute_sobol auto works
    problem = {
        "num_vars": 3,
        "names": ["x1", "x2", "x3"],
        "bounds": [[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]],
    }
    direct = compute_sobol(problem, res.outputs["y"], backend="auto", seed=11)
    assert direct["backend"] == "fallback"
    assert direct["S1"].shape == (3,)
    with pytest.raises(ImportError):
        compute_sobol(problem, res.outputs["y"], backend="salib")


# ---------------------------------------------------------------------------
# 4. pvzsim integration: OAT 1D, Tornado ±20%, 2D Grid + CSV export
# ---------------------------------------------------------------------------


def test_run_oat_1d_pvzsim_and_csv(tmp_path: Path) -> None:
    """run_oat_1d runs pvzsim under CRN, returns expected table shape, and writes CSV."""
    cfg = _make_fast_ozon_config(horizon_days=1.0)
    factor = FactorSpec(
        name="rate_mult",
        label="Множитель потока",
        low=0.7,
        high=1.4,
        path="arrivals.rate_multiplier",
        baseline=1.0,
    )
    grid = [0.7, 1.0, 1.4]

    res1 = run_oat_1d(
        cfg,
        factor,
        grid,
        seed=42,
        n_reps=2,
        n_workers=1,
    )
    res2 = run_oat_1d(
        cfg,
        factor,
        grid,
        seed=42,
        n_reps=2,
        n_workers=1,
    )
    assert isinstance(res1, OAT1DResult)
    assert len(res1.points) == 3
    assert res1.metric_names == DEFAULT_ANALYSIS_METRICS

    # CRN determinism check
    for p1, p2 in zip(res1.points, res2.points, strict=True):
        assert p1.metrics["sl"].mean == p2.metrics["sl"].mean
        assert p1.metrics["staff_utilization"].mean == p2.metrics["staff_utilization"].mean

    # Higher arrival multiplier increases staff utilization
    assert (
        res1.points[2].metrics["staff_utilization"].mean
        > res1.points[0].metrics["staff_utilization"].mean
    )

    rows = res1.to_rows()
    assert len(rows) == 3
    for m in DEFAULT_ANALYSIS_METRICS:
        assert f"{m}_mean" in rows[0]
        assert f"{m}_ci_low" in rows[0]
        assert f"{m}_ci_high" in rows[0]

    csv_path = res1.to_csv(tmp_path / "oat_1d.csv")
    assert csv_path.exists()
    csv_rows = _read_csv_rows(csv_path)
    assert len(csv_rows) == 3
    assert [float(r["value"]) for r in csv_rows] == pytest.approx(grid)


def test_run_tornado_pvzsim_and_csv(tmp_path: Path) -> None:
    """run_tornado evaluates baseline and ±20% endpoints, ranks by swing, and exports CSV."""
    cfg = _make_fast_ozon_config(horizon_days=1.0)
    factors = [
        FactorSpec(
            name="rate_mult",
            label="Интенсивность потока",
            low=0.8,
            high=1.2,
            path="arrivals.rate_multiplier",
            baseline=1.0,
        ),
        FactorSpec(
            name="search_mean",
            label="Время поиска",
            low=20.0,
            high=40.0,
            path="operations.search.mean",
        ),
        FactorSpec(
            name="K_s",
            label="Ёмкость полок K_s",
            low=400.0,
            high=700.0,
            path="logistics.K_s",
        ),
    ]

    res = run_tornado(
        cfg,
        factors,
        primary_metric="staff_utilization",
        rel_delta=0.20,
        seed=42,
        n_reps=2,
        n_workers=1,
    )
    assert isinstance(res, TornadoResult)
    assert len(res.entries) == 3
    assert [e.rank for e in res.entries] == [1, 2, 3]
    swings = [e.swing for e in res.entries]
    assert swings == sorted(swings, reverse=True)

    by_name = {e.factor.name: e for e in res.entries}
    assert by_name["rate_mult"].low_param == pytest.approx(0.8)
    assert by_name["rate_mult"].high_param == pytest.approx(1.2)
    assert by_name["search_mean"].baseline_param == pytest.approx(30.0)
    assert by_name["search_mean"].low_param == pytest.approx(24.0)
    assert by_name["search_mean"].high_param == pytest.approx(36.0)
    assert by_name["K_s"].low_param == pytest.approx(440.0)
    assert by_name["K_s"].high_param == pytest.approx(660.0)

    rows = res.to_rows()
    assert len(rows) == 3
    csv_path = res.to_csv(tmp_path / "tornado.csv")
    assert csv_path.exists()
    csv_rows = _read_csv_rows(csv_path)
    assert len(csv_rows) == 3
    assert [int(r["rank"]) for r in csv_rows] == [1, 2, 3]


def test_run_grid_2d_pvzsim_and_csv(tmp_path: Path) -> None:
    """run_grid_2d builds (nx, ny) metric matrices and exports flattened CSV rows."""
    cfg = _make_fast_ozon_config(horizon_days=1.0)
    fx = FactorSpec(
        name="K_s",
        label="Ёмкость полок K_s",
        low=300.0,
        high=600.0,
        path="logistics.K_s",
    )
    fy = FactorSpec(
        name="rate_mult",
        label="Множитель потока",
        low=0.8,
        high=1.2,
        path="arrivals.rate_multiplier",
    )
    grid_x = [300.0, 550.0]
    grid_y = [0.8, 1.2]

    res = run_grid_2d(
        cfg,
        fx,
        fy,
        grid_x,
        grid_y,
        metrics=("sl", "shelf_fill_ratio", "staff_utilization"),
        seed=42,
        n_reps=2,
        n_workers=1,
    )
    assert isinstance(res, Grid2DResult)
    assert res.shape == (2, 2)
    for m in ("sl", "shelf_fill_ratio", "staff_utilization"):
        assert res.means[m].shape == (2, 2)
        assert res.ci_lows[m].shape == (2, 2)
        assert res.ci_highs[m].shape == (2, 2)
        assert np.all(np.isfinite(res.means[m]))

    # Smaller shelf capacity yields higher shelf_fill_ratio at identical arrival rate
    assert res.means["shelf_fill_ratio"][0, 1] >= res.means["shelf_fill_ratio"][1, 1]

    rows = res.to_rows()
    assert len(rows) == 4
    csv_path = res.to_csv(tmp_path / "grid_2d.csv")
    assert csv_path.exists()
    csv_rows = _read_csv_rows(csv_path)
    assert len(csv_rows) == 4
    assert {"factor_x", "factor_y", "x_value", "y_value", "sl_mean", "shelf_fill_ratio_mean"} <= set(
        csv_rows[0].keys()
    )


def test_run_lhs_prcc_and_sobol_on_pvzsim(tmp_path: Path) -> None:
    """Verify run_lhs_prcc and run_sobol execute directly on ScenarioConfig via pvzsim."""
    cfg = _make_fast_ozon_config(horizon_days=1.0)
    factors = [
        FactorSpec(
            name="rate_mult",
            label="Множитель потока",
            low=0.8,
            high=1.2,
            path="arrivals.rate_multiplier",
        ),
        FactorSpec(
            name="search_mean",
            label="Время поиска",
            low=20.0,
            high=40.0,
            path="operations.search.mean",
        ),
    ]

    lhs_res = run_lhs_prcc(
        cfg,
        factors,
        n_samples=5,
        metrics=("sl", "staff_utilization"),
        lhs_seed=10,
        sim_seed=42,
        n_reps=1,
        n_workers=1,
    )
    assert lhs_res.samples.shape == (5, 2)
    assert len(lhs_res.to_rows()) == 4
    assert lhs_res.to_csv(tmp_path / "pvz_lhs.csv").exists()

    sobol_res = run_sobol(
        cfg,
        factors,
        n_base=2,
        metrics=("sl", "staff_utilization"),
        sobol_seed=10,
        sim_seed=42,
        n_reps=1,
        n_workers=1,
    )
    assert sobol_res.samples.shape == (2 * (2 + 2), 2)
    assert len(sobol_res.to_rows()) == 4
    assert sobol_res.to_csv(tmp_path / "pvz_sobol.csv").exists()

