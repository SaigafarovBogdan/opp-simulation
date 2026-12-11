"""End-to-end tests for scripts/run_coursework_experiments.py."""

from __future__ import annotations

import csv
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT_PATH = _REPO_ROOT / "scripts" / "run_coursework_experiments.py"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _assert_nonempty_plot_pair(out_dir: Path, stem: str) -> None:
    png_path = out_dir / f"{stem}.png"
    svg_path = out_dir / f"{stem}.svg"
    assert png_path.exists() and png_path.stat().st_size > 1000, f"Missing/empty {png_path}"
    assert svg_path.exists() and svg_path.stat().st_size > 1000, f"Missing/empty {svg_path}"
    assert png_path.read_bytes().startswith(b"\x89PNG"), f"Invalid PNG header: {png_path}"
    svg_text = svg_path.read_text(encoding="utf-8")
    assert "<svg" in svg_text, f"Invalid SVG content: {svg_path}"


def test_script_import_and_cli_parsing() -> None:
    """Importing the script has no side effects and CLI flags parse cleanly."""
    spec = importlib.util.spec_from_file_location("run_coursework_experiments", _SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    args_smoke = mod.parse_args(["--smoke", "--output-dir", "custom_out", "--seed", "7"])
    assert args_smoke.smoke is True
    assert args_smoke.output_dir == "custom_out"
    assert args_smoke.seed == 7

    args_full = mod.parse_args(
        ["--mode", "full", "--workers", "2", "--sections", "calibration", "validation"]
    )
    assert args_full.mode == "full"
    assert args_full.workers == 2
    assert args_full.sections == ["calibration", "validation"]
    assert mod.build_budget("smoke").mode == "smoke"
    assert mod.build_budget("full").mode == "full"


def test_coursework_smoke_end_to_end_outputs(tmp_path: Path) -> None:
    """Running --mode smoke produces non-empty CSV, PNG, SVG for all 7 blocks and no HTML."""
    out_dir = tmp_path / "coursework_smoke"
    proc = subprocess.run(
        [
            sys.executable,
            str(_SCRIPT_PATH),
            "--mode",
            "smoke",
            "--output-dir",
            str(out_dir),
            "--seed",
            "42",
        ],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

    # Strictly no HTML files
    html_files = list(out_dir.rglob("*.html")) + list(out_dir.rglob("*.htm"))
    assert html_files == [], f"Unexpected HTML files generated: {html_files}"

    expected_plots = (
        "01_calibration_distributions",
        "02_staffing_optimization",
        "03_logistics_policies",
        "04_dispatch_policies",
        "05_sensitivity_oat_1d",
        "05_sensitivity_tornado",
        "05_sensitivity_grid_2d",
        "05_sensitivity_lhs_prcc",
        "06_stress_scenarios",
        "07_validation_kolmogorov_ode",
    )
    for stem in expected_plots:
        _assert_nonempty_plot_pair(out_dir, stem)

    # 1. Calibration CSVs
    cal_best = _read_csv(out_dir / "01_calibration_best.csv")
    cal_all = _read_csv(out_dir / "01_calibration_summary.csv")
    assert len(cal_best) == 7
    assert len(cal_all) == 28  # 7 ops * 4 candidate families
    assert {"operation", "best_family", "mean", "scv", "ks_stat", "ks_pvalue", "ad_stat", "ad_pvalue", "aic"} <= set(cal_best[0].keys())

    # 2. Staffing CSVs
    staff_rows = _read_csv(out_dir / "02_staffing_scenarios.csv")
    assert [r["scenario"] for r in staff_rows] == [
        "single_staff",
        "baseline",
        "two_staff_full_day",
    ]
    crn_staff = _read_csv(out_dir / "02_staffing_paired_crn.csv")
    assert len(crn_staff) > 0
    opt_rows = _read_csv(out_dir / "02_staffing_optimization.csv")
    assert len(opt_rows) >= 5
    assert {"name", "staff_hours_per_day", "feasible", "is_optimal"} <= set(opt_rows[0].keys())
    if any(r["feasible"] == "True" for r in opt_rows):
        assert sum(1 for r in opt_rows if r["is_optimal"] == "True") == 1

    # 3. Logistics policies CSVs
    log_rows = _read_csv(out_dir / "03_logistics_policies_summary.csv")
    assert {r["scenario"] for r in log_rows} == {
        "morning_flight",
        "evening_flight_18",
        "notify_scan",
        "notify_shelve",
        "hot_pick=False",
        "hot_pick=True",
        "without_break",
        "with_break",
    }
    log_crn = _read_csv(out_dir / "03_logistics_policies_paired_crn.csv")
    assert len(log_crn) > 0
    without_break = next(r for r in log_rows if r["scenario"] == "without_break")
    with_break = next(r for r in log_rows if r["scenario"] == "with_break")
    assert float(without_break["on_break_sec_mean"]) == 0.0
    assert float(with_break["on_break_sec_mean"]) > 0.0

    # 4. Dispatch policies CSVs
    disp_rows = _read_csv(out_dir / "04_dispatch_policies.csv")
    assert len(disp_rows) == 3
    disp_crn = _read_csv(out_dir / "04_dispatch_policies_paired_crn.csv")
    assert len(disp_crn) > 0

    # 5. Sensitivity CSVs
    oat_rows = _read_csv(out_dir / "05_sensitivity_oat_1d.csv")
    tor_rows = _read_csv(out_dir / "05_sensitivity_tornado.csv")
    grid_rows = _read_csv(out_dir / "05_sensitivity_grid_2d.csv")
    lhs_rows = _read_csv(out_dir / "05_sensitivity_lhs_prcc.csv")
    lhs_samples = _read_csv(out_dir / "05_sensitivity_lhs_samples.csv")
    assert len(oat_rows) == 3
    assert len(tor_rows) == 3
    assert len(grid_rows) == 4
    assert len(lhs_rows) == 24  # 4 metrics * 6 factors
    assert len(lhs_samples) == 8

    # 6. Stress CSV
    stress_rows = _read_csv(out_dir / "06_stress_scenarios.csv")
    assert [r["scenario"] for r in stress_rows] == [
        "baseline",
        "black_friday",
        "flight_delay_3h",
        "staff_absence",
        "warehouse_overflow",
    ]

    # 7. Validation CSVs
    val_rows = _read_csv(out_dir / "07_validation_benchmarks.csv")
    ode_bins = _read_csv(out_dir / "07_validation_ode_bins.csv")
    assert len(val_rows) == 10
    assert all(r["status"] == "OK" for r in val_rows), f"Validation failures: {val_rows}"
    assert len(ode_bins) == 6


def test_coursework_selective_sections_with_multiprocessing(tmp_path: Path) -> None:
    """Selective --sections with --workers 2 runs cleanly on Windows spawn."""
    out_dir = tmp_path / "coursework_sel"
    proc = subprocess.run(
        [
            sys.executable,
            str(_SCRIPT_PATH),
            "--smoke",
            "--workers",
            "2",
            "--sections",
            "calibration",
            "dispatch_policies",
            "--output-dir",
            str(out_dir),
        ],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert (out_dir / "01_calibration_best.csv").exists()
    assert (out_dir / "04_dispatch_policies.csv").exists()
    assert not (out_dir / "06_stress_scenarios.csv").exists()
