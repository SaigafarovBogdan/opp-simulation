"""Stage 13 GUI smoke and integration tests for `ExperimentsPanel` and `ValidationSubtab`."""

from __future__ import annotations

import csv
import gc
import threading
import time
import tkinter as tk
from pathlib import Path

import pytest

from pvzsim.gui.experiments_ui import (
    ALL_BENCHMARK_NAMES,
    DEFAULT_FACTORS,
    FACTOR_BY_NAME,
    ExperimentOutput,
    ExperimentsPanel,
    ValidationReport,
    ValidationSubtab,
    run_all_benchmarks,
)
from pvzsim.model.config import SECONDS_PER_HOUR, DistConfig, EmployeeConfig, ScenarioConfig, ShiftInterval


def _make_fast_gui_config(
    *,
    name: str = "gui_fast_ozon",
    horizon_days: float = 0.5,
    mode: str = "exogenous_A",
) -> ScenarioConfig:
    cfg = ScenarioConfig.default_ozon()
    cfg.name = name
    cfg.general.mode = mode
    cfg.general.horizon_days = horizon_days
    cfg.general.warmup_days = 0.0
    cfg.general.round_the_clock = False
    cfg.general.open_sec = 9.0 * SECONDS_PER_HOUR
    cfg.general.close_sec = 21.0 * SECONDS_PER_HOUR

    cfg.arrivals.breaks_sec = [cfg.general.open_sec, cfg.general.close_sec]
    cfg.arrivals.rates_visit_per_sec = [10.0 / SECONDS_PER_HOUR]
    cfg.arrivals.rates_order_per_sec = [10.0 / SECONDS_PER_HOUR]
    cfg.arrivals.weekday_mults = [1.0]
    cfg.arrivals.promo_mults = [1.0]
    cfg.arrivals.cox_cv = 0.0

    cfg.operations.identify = DistConfig(family="exp", mean=12.0, scv=1.0)
    cfg.operations.search = DistConfig(family="gamma", mean=25.0, scv=0.5)
    cfg.operations.handover = DistConfig(family="exp", mean=15.0, scv=1.0)
    cfg.staff.employees = [
        EmployeeConfig(
            emp_id="E1",
            name="Emp 1",
            shifts=[
                ShiftInterval(
                    start_sec=cfg.general.open_sec,
                    end_sec=cfg.general.close_sec,
                )
            ],
        )
    ]
    return cfg


def test_experiments_panel_init_config_getter_and_destroy_smoke() -> None:
    """Create ExperimentsPanel under Tkinter, test config_getter/set_config/get_config and destroy()."""

    def _run() -> None:
        cfg_a = _make_fast_gui_config(name="cfg_alpha")
        cfg_b = _make_fast_gui_config(name="cfg_beta")
        current_box = [cfg_a]

        root = tk.Tk()
        try:
            root.withdraw()
            panel = ExperimentsPanel(root, config_getter=lambda: current_box[0], config=cfg_a)
            panel.pack(fill="both", expand=True)
            root.update()

            assert panel.get_config().name == "cfg_alpha"
            current_box[0] = cfg_b
            assert panel.get_config().name == "cfg_beta"

            for code in ("single", "paired_crn", "oat", "grid_2d", "sensitivity"):
                panel.select_plan(code)
                root.update()
                assert panel._active_plan_code() == code

            panel2 = ExperimentsPanel(root, config=cfg_a)
            panel2.pack()
            root.update()
            panel2.set_config(cfg_b)
            assert panel2.get_config().name == "cfg_beta"
            assert isinstance(panel2.validation_subtab, ValidationSubtab)

            panel._schedule_poll()
            panel.destroy()
            panel2.destroy()
            root.update()
        finally:
            root.destroy()

    _run()
    gc.collect()


def test_short_experiments_sync_and_background_run_with_plots() -> None:
    """Run short single, paired CRN, OAT, 2D grid, and LHS+PRCC plans and check tables + figures."""

    def _run() -> None:
        cfg = _make_fast_gui_config(horizon_days=0.5, mode="exogenous_A")
        root = tk.Tk()
        try:
            root.withdraw()
            panel = ExperimentsPanel(root, config=cfg)
            panel.pack(fill="both", expand=True)
            root.update()

            # 1. Background async run of single scenario
            panel.select_plan("single")
            panel.n_reps_var.set("3")
            panel.n_workers_var.set("1")
            panel.seed_var.set("42")
            panel.start_experiment()
            assert panel.wait_for_completion(timeout=20.0) is True
            root.update()

            assert panel.last_output is not None
            assert panel.last_output.plan == "single"
            assert len(panel.last_rows) >= 20
            assert len(panel.tree.get_children()) == len(panel.last_rows)
            assert any(r["metric"] == "wq1_p95" for r in panel.last_rows)
            assert len(panel.figure.axes) == 2

            # 2. Paired CRN comparison
            cfg_alt = _make_fast_gui_config(name="fast_two_staff", horizon_days=0.5, mode="exogenous_A")
            cfg_alt.staff.employees.append(
                EmployeeConfig(
                    emp_id="E2",
                    name="Emp 2",
                    shifts=[ShiftInterval(cfg_alt.general.open_sec, cfg_alt.general.close_sec)],
                )
            )
            out_crn = panel.run_experiment_sync(
                "paired_crn",
                params_override={
                    "n_reps": 3,
                    "n_workers": 1,
                    "scenario_a": "<Текущая конфигурация>",
                    "scenario_b": "single_staff",
                },
                config=cfg_alt,
            )
            assert isinstance(out_crn, ExperimentOutput)
            assert out_crn.plan == "paired_crn"
            assert len(panel.last_rows) >= 5
            first_row = panel.last_rows[0]
            for key in ("mean_a", "mean_b", "Delta", "ci_95", "p_value_ttest", "p_value_wilcoxon"):
                assert key in first_row
            assert len(panel.figure.axes) == 2

            # 3. OAT 1D + Tornado
            panel.oat_grid_var.set("0.8, 1.2")
            out_oat = panel.run_experiment_sync(
                "oat",
                params_override={
                    "n_reps": 2,
                    "n_workers": 1,
                    "grid_values": [0.8, 1.2],
                    "include_tornado": True,
                },
            )
            assert out_oat.plan == "oat"
            assert any(r["kind"] == "OAT_1D" for r in panel.last_rows)
            assert any(str(r["kind"]).startswith("Tornado_") for r in panel.last_rows)
            assert len(panel.figure.axes) == 2

            # 4. 2D Grid
            out_grid = panel.run_experiment_sync(
                "grid_2d",
                params_override={
                    "n_reps": 2,
                    "n_workers": 1,
                    "grid_x": [0.8, 1.2],
                    "grid_y": [10.0, 20.0],
                    "factor_x": FACTOR_BY_NAME["rate_multiplier"],
                    "factor_y": FACTOR_BY_NAME["search_mean"],
                    "metric": "wq1_mean",
                },
            )
            assert out_grid.plan == "grid_2d"
            assert len(panel.last_rows) == 4
            assert len(panel.figure.axes) >= 1

            # 5. LHS + PRCC
            out_lhs = panel.run_experiment_sync(
                "sensitivity",
                params_override={
                    "n_reps": 2,
                    "n_workers": 1,
                    "method": "LHS + PRCC",
                    "n_samples": 4,
                    "factors": list(DEFAULT_FACTORS[:3]),
                    "metric": "wq1_mean",
                },
            )
            assert out_lhs.plan == "sensitivity"
            assert len(panel.last_rows) == 3
            assert len(panel.figure.axes) == 1
            root.update()
            panel.destroy()
        finally:
            root.destroy()

    _run()
    gc.collect()


def test_validation_subtab_runs_all_benchmarks_and_plots_ode(tmp_path: Path) -> None:
    """Smoke-test ValidationSubtab running all 10 benchmarks (incl. Kolmogorov ODE & M_t/G/inf)."""

    def _run() -> None:
        root = tk.Tk()
        try:
            root.withdraw()
            panel = ExperimentsPanel(root, config=_make_fast_gui_config())
            panel.pack(fill="both", expand=True)
            val_tab = panel.validation_subtab
            panel.sub_notebook.select(val_tab)
            root.update()

            val_tab.budget_var.set("fast")
            val_tab.n_workers_var.set("1")
            val_tab.start_benchmarks()
            assert val_tab.wait_for_completion(timeout=45.0) is True
            root.update()

            report = val_tab.last_report
            assert isinstance(report, ValidationReport)
            assert len(report.rows) == len(ALL_BENCHMARK_NAMES)
            assert report.ode_result is not None
            assert len(report.ode_sim_bins) == 6
            assert len(report.mt_g_inf_grid) == 6

            children = val_tab.tree.get_children()
            assert len(children) == len(ALL_BENCHMARK_NAMES)
            for row in report.rows:
                assert row.passed is True, f"Benchmark {row.name} failed 95% CI: {row}"

            assert len(val_tab.figure.axes) == 2

            csv_path = tmp_path / "validation.csv"
            png_path = tmp_path / "validation.png"
            svg_path = tmp_path / "validation.svg"
            assert panel.export_csv(csv_path) == csv_path
            assert panel.export_figure(png_path) == png_path
            assert panel.export_figure(svg_path) == svg_path
            assert csv_path.stat().st_size > 50
            assert png_path.read_bytes().startswith(b"\x89PNG")
            assert "<svg" in svg_path.read_text(encoding="utf-8")
            panel.destroy()
        finally:
            root.destroy()

    _run()
    gc.collect()


def test_export_csv_png_svg_and_cancellation(tmp_path: Path) -> None:
    """Verify CSV/PNG/SVG export files from ExperimentsPanel and safe cancellation."""

    def _run() -> None:
        cfg = _make_fast_gui_config(horizon_days=0.5, mode="exogenous_A")
        root = tk.Tk()
        try:
            root.withdraw()
            panel = ExperimentsPanel(root, config=cfg)
            panel.pack(fill="both", expand=True)
            root.update()

            panel.run_experiment_sync("single", params_override={"n_reps": 2, "n_workers": 1})
            root.update()

            csv_out = tmp_path / "exp_table.csv"
            png_out = tmp_path / "exp_plot.png"
            svg_out = tmp_path / "exp_plot.svg"

            panel.export_csv(csv_out)
            panel.export_figure(png_out)
            panel.export_figure(svg_out)

            assert csv_out.exists() and csv_out.stat().st_size > 100
            with csv_out.open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            assert len(rows) >= 20
            assert "metric" in rows[0] and "mean" in rows[0]

            assert png_out.exists() and png_out.read_bytes().startswith(b"\x89PNG")
            assert svg_out.exists()
            svg_text = svg_out.read_text(encoding="utf-8")
            assert "<svg" in svg_text and "</svg>" in svg_text

            cancel_ev = threading.Event()
            cancel_ev.set()
            with pytest.raises(Exception):
                run_all_benchmarks(["M/M/1"], cancel_event=cancel_ev)

            panel.n_reps_var.set("50")
            panel.start_experiment()
            time.sleep(0.05)
            panel.cancel()
            assert panel.wait_for_completion(timeout=15.0) is True
            root.update()
            panel.destroy()
        finally:
            root.destroy()

    _run()
    gc.collect()
