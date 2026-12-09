"""Stage 11 GUI smoke and integration tests for PVZApp, ConfigInspector, and widgets."""

from __future__ import annotations

from pathlib import Path
import tkinter as tk

import pytest

from pvzsim.gui.app import PVZApp, PVZMainWindow
from pvzsim.gui.inspector import ConfigInspector, display_to_internal, internal_to_display
from pvzsim.gui.widgets import (
    DistributionEditor,
    PriorityTable,
    RateCurveEditor,
    ShiftGantt,
)
from pvzsim.model.config import (
    SECONDS_PER_DAY,
    SECONDS_PER_HOUR,
    SECONDS_PER_MINUTE,
    DistConfig,
    FlightSchedule,
    ScenarioConfig,
)


def test_unit_conversion_helpers() -> None:
    assert internal_to_display(32400.0, "sec", "hour") == pytest.approx(9.0)
    assert display_to_internal(9.0, "sec", "hour") == pytest.approx(32400.0)
    assert internal_to_display(1800.0, "sec", "min") == pytest.approx(30.0)
    assert display_to_internal(25.0, "sec", "min") == pytest.approx(1500.0)
    assert internal_to_display(7.0 * SECONDS_PER_DAY, "sec", "days") == pytest.approx(7.0)
    assert display_to_internal(10.0, "sec", "days") == pytest.approx(10.0 * SECONDS_PER_DAY)
    assert internal_to_display(12.0 / SECONDS_PER_HOUR, "1/sec", "1/hour") == pytest.approx(12.0)
    assert display_to_internal(12.0, "1/sec", "1/hour") == pytest.approx(12.0 / SECONDS_PER_HOUR)


def test_pvz_app_and_widgets_initialization_smoke() -> None:
    app = PVZApp(config=ScenarioConfig.default_ozon())
    try:
        app.withdraw()
        app.update()

        assert len(app.notebook.tabs()) == 3
        assert app.notebook.tab(app.tab_model, "text") == "Модель и схема"
        assert app.notebook.tab(app.tab_replay, "text") == "Просмотр прогона (Replay)"
        assert app.notebook.tab(app.tab_experiments, "text") == "Эксперименты и валидация"

        assert isinstance(app.inspector, ConfigInspector)
        assert app.pipeline_canvas is not None
        assert app.replay_container is not None
        assert app.experiments_container is not None
        assert len(app.section_tree.get_children()) >= 6

        assert app.validation_result.is_valid is True
        assert str(app.run_button["state"]) == "normal"

        # Switch across all sections and sub-keys smoothly
        for section, sub_key in (
            ("general", None),
            ("arrivals", None),
            ("operations", "search"),
            ("customer", "delivery_patience"),
            ("staff", "shifts"),
            ("staff", "priorities"),
            ("logistics", "flights"),
            ("logistics", "delay_dist"),
        ):
            app.select_section(section, sub_key=sub_key)
            app.update()
            assert app.inspector.current_section == section
    finally:
        app.destroy()


def test_standalone_widgets_initialization_smoke() -> None:
    cfg = ScenarioConfig.default_ozon()
    root = tk.Tk()
    try:
        root.withdraw()

        dist_ed = DistributionEditor(root, dist_cfg=cfg.operations.search, title="search")
        dist_ed.pack()
        rate_ed = RateCurveEditor(root, config=cfg)
        rate_ed.pack()
        gantt = ShiftGantt(root, config=cfg)
        gantt.pack()
        prio = PriorityTable(root, staff_cfg=cfg.staff)
        prio.pack()
        inspector = ConfigInspector(root, config=cfg)
        inspector.pack()

        root.update()

        assert dist_ed.get_config().family == cfg.operations.search.family
        assert gantt.daily_staff_hours == pytest.approx(17.0)
        assert prio.get_config().dispatch_policy == "non_preemptive_steps"
        assert rate_ed._rows  # populated from breaks_sec
    finally:
        root.destroy()


def test_inspector_unit_conversion_and_widget_sync() -> None:
    cfg = ScenarioConfig.default_ozon()
    changes: list[ScenarioConfig] = []
    root = tk.Tk()
    try:
        root.withdraw()
        win = PVZMainWindow(root, config=cfg)
        win.pack(fill="both", expand=True)
        root.update()

        inspector = win.inspector
        orig_on_change = inspector._on_change

        def wrapped_change(c: ScenarioConfig) -> None:
            changes.append(c)
            if orig_on_change is not None:
                orig_on_change(c)

        inspector._on_change = wrapped_change

        # 1. General: open_sec (hours -> sec)
        inspector.select_section("general")
        inspector.set_field_value("general", "open_sec", 8.5)
        assert win.config.general.open_sec == pytest.approx(8.5 * SECONDS_PER_HOUR)

        # 2. Customer: eta_max_wait_sec (min -> sec)
        inspector.select_section("customer")
        inspector.set_field_value("customer", "eta_max_wait_sec", 25.0)
        assert win.config.customer.eta_max_wait_sec == pytest.approx(25.0 * SECONDS_PER_MINUTE)

        # 3. Logistics: T_store_sec (days -> sec) & FlightTableEditor
        inspector.select_section("logistics", sub_key="flights")
        inspector.set_field_value("logistics", "T_store_sec", 10.0)
        assert win.config.logistics.T_store_sec == pytest.approx(10.0 * SECONDS_PER_DAY)

        n_before = len(win.config.logistics.flights)
        inspector.flight_table.add_flight(
            FlightSchedule(
                flight_id="F3",
                arrival_sec=14.0 * SECONDS_PER_HOUR,
                cutoff_sec=12.0 * SECONDS_PER_HOUR,
                is_outbound=False,
            )
        )
        assert len(win.config.logistics.flights) == n_before + 1
        assert win.config.logistics.flights[-1].flight_id == "F3"

        # 4. Operations: DistributionEditor sync
        inspector.select_section("operations", sub_key="search")
        op_ed = inspector.operation_editor
        op_ed.mean_var.set("42")
        op_ed.scv_var.set("0.6")
        op_ed._commit_from_ui()
        assert win.config.operations.search.mean == pytest.approx(42.0)
        assert win.config.operations.search.scv == pytest.approx(0.6)

        # 5. Arrivals: RateCurveEditor (1/hour -> 1/sec) + scalar/PMF fields
        inspector.select_section("arrivals")
        inspector.rate_curve_editor.set_interval_rates(0, 12.0, 15.0)
        assert win.config.arrivals.rates_visit_per_sec[0] == pytest.approx(12.0 / SECONDS_PER_HOUR)
        assert win.config.arrivals.rates_order_per_sec[0] == pytest.approx(15.0 / SECONDS_PER_HOUR)

        inspector.set_field_value("arrivals", "p_notready", 0.2)
        assert win.config.arrivals.p_notready == pytest.approx(0.2)
        inspector.set_field_value("arrivals", "weekday_mults", "1, 1, 1, 1, 1, 1.2, 1.2")
        assert win.config.arrivals.weekday_mults == pytest.approx([1.0, 1.0, 1.0, 1.0, 1.0, 1.2, 1.2])

        # 6. Staff: ShiftGantt and PriorityTable
        inspector.select_section("staff", sub_key="shifts")
        inspector.shift_gantt.c_fitting_var.set("4")
        inspector.shift_gantt._commit_changes()
        assert win.config.staff.c_fitting == 4

        inspector.select_section("staff", sub_key="priorities")
        inspector.priority_table.dispatch_policy_var.set("aging")
        inspector.priority_table.aging_alpha_var.set("0.002")
        inspector.priority_table.priority_vars[3].set("2")
        inspector.priority_table._commit_changes()
        assert win.config.staff.dispatch_policy == "aging"
        assert win.config.staff.aging_alpha == pytest.approx(0.002)
        assert win.config.staff.class_priorities[3] == 2

        root.update()
        assert len(changes) >= 6
    finally:
        root.destroy()


def test_validator_panel_blocks_run_button_on_errors_and_recovers() -> None:
    app = PVZApp(config=ScenarioConfig.default_ozon())
    try:
        app.withdraw()
        app.update()

        assert app.validation_result.is_valid is True
        assert str(app.run_button["state"]) == "normal"

        # Case 1: open_sec >= close_sec -> error, run_button disabled
        app.select_section("general")
        app.inspector.set_field_value("general", "open_sec", 22.0)
        app.update()

        assert app.validation_result.is_valid is False
        assert any(iss.code == "GENERAL_OPEN_AFTER_CLOSE" for iss in app.validation_result.errors)
        assert str(app.run_button["state"]) == "disabled"
        tree_items = [
            app.validator_panel.tree.item(iid, "values")
            for iid in app.validator_panel.tree.get_children()
        ]
        assert any(row[0] == "ERROR" and row[1] == "GENERAL_OPEN_AFTER_CLOSE" for row in tree_items)

        # Fix open_sec -> run_button becomes active again
        app.inspector.set_field_value("general", "open_sec", 9.0)
        app.update()
        assert app.validation_result.is_valid is True
        assert str(app.run_button["state"]) == "normal"

        # Case 2: scv = -1 in DistributionEditor -> error, run_button disabled
        app.select_section("operations", sub_key="identify")
        op_ed = app.inspector.operation_editor
        op_ed.scv_var.set("-1")
        op_ed._commit_from_ui()
        app.update()

        assert app.validation_result.is_valid is False
        assert any(iss.code == "DIST_INVALID_SCV" for iss in app.validation_result.errors)
        assert str(app.run_button["state"]) == "disabled"

        # Reset to default Ozon -> recovered and run_button enabled
        app.reset_default_ozon()
        app.update()
        assert app.validation_result.is_valid is True
        assert str(app.run_button["state"]) == "normal"
        assert app.config.operations.identify.scv == pytest.approx(0.4)
    finally:
        app.destroy()


def test_save_json_and_open_json_roundtrip(tmp_path: Path) -> None:
    json_file = tmp_path / "custom_pvz_scenario.json"
    app = PVZApp(config=ScenarioConfig.default_ozon())
    try:
        app.withdraw()
        app.update()

        app.inspector.set_field_value("general", "name", "ozon_stage11_test")
        app.inspector.set_field_value("general", "open_sec", 8.0)
        app.inspector.set_field_value("customer", "eta_max_wait_sec", 20.0)
        app.inspector.set_field_value("logistics", "T_store_sec", 5.0)
        app.inspector.set_field_value("logistics", "K_s", 700)
        app.inspector.set_field_value(
            "operations",
            "handover",
            DistConfig(family="gamma", mean=25.0, scv=0.35),
        )

        saved_path = app.save_json(json_file)
        assert saved_path == json_file
        assert json_file.exists()

        # Reset back to default Ozon before reloading
        app.reset_default_ozon()
        assert app.config.name == "default_ozon"
        assert app.config.logistics.K_s == 550
        assert app.config.general.open_sec == pytest.approx(9.0 * SECONDS_PER_HOUR)

        loaded = app.open_json(json_file)
        app.update()

        assert loaded is not None
        assert app.config.name == "ozon_stage11_test"
        assert app.config.general.open_sec == pytest.approx(8.0 * SECONDS_PER_HOUR)
        assert app.config.customer.eta_max_wait_sec == pytest.approx(20.0 * SECONDS_PER_MINUTE)
        assert app.config.logistics.T_store_sec == pytest.approx(5.0 * SECONDS_PER_DAY)
        assert app.config.logistics.K_s == 700
        assert app.config.operations.handover.mean == pytest.approx(25.0)
        assert app.config.operations.handover.scv == pytest.approx(0.35)
        assert app.inspector.auto_forms["general"].vars["open_sec"].get() == "8"
        assert app.inspector.auto_forms["logistics"].vars["T_store_sec"].get() == "5"
    finally:
        app.destroy()
