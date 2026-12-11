"""Stage 11 GUI smoke and integration tests for PVZApp, ConfigInspector, and widgets."""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
import tkinter as tk
from tkinter import ttk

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
    FlightSchedule,
    ScenarioConfig,
)
from pvzsim.model.schedule import daily_open_windows


def _button_with_text(editor: tk.Misc, text: str) -> ttk.Button:
    children = editor.winfo_children()
    while children:
        widget = children.pop()
        if isinstance(widget, ttk.Button) and widget.cget("text") == text:
            return widget
        children.extend(widget.winfo_children())
    raise AssertionError(f"Button not found: {text!r}")


def _assert_children_fit(parent: tk.Misc) -> None:
    boxes: list[tuple[tk.Misc, int, int, int, int]] = []
    for child in parent.winfo_children():
        if not child.winfo_ismapped():
            continue
        x, y = child.winfo_x(), child.winfo_y()
        width, height = child.winfo_width(), child.winfo_height()
        assert 0 <= x < x + width <= parent.winfo_width(), str(child)
        assert 0 <= y < y + height <= parent.winfo_height(), str(child)
        if isinstance(child, (ttk.Label, ttk.Button, ttk.Checkbutton, ttk.Radiobutton)):
            assert width >= child.winfo_reqwidth(), str(child)
            assert height >= child.winfo_reqheight(), str(child)
        elif isinstance(child, ttk.Entry):
            assert width >= min(50, child.winfo_reqwidth()), str(child)
        boxes.append((child, x, y, x + width, y + height))
        _assert_children_fit(child)
    for (a, ax, ay, ar, ab), (b, bx, by, br, bb) in combinations(boxes, 2):
        assert ar <= bx or br <= ax or ab <= by or bb <= ay, f"{a} overlaps {b}"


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

        assert app.main_window.phase == "settings"
        assert isinstance(app.inspector, ConfigInspector)
        assert app.pipeline_canvas is not None
        assert not app.cget("menu")
        header_buttons = (
            app.main_window.open_button,
            app.main_window.save_button,
            app.run_button,
        )
        assert len({button.master for button in header_buttons}) == 1
        obsolete = {"close_policy", "open_sec", "close_sec", "round_the_clock"}
        assert obsolete.isdisjoint(app.inspector.auto_forms["general"].widgets)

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


@pytest.mark.parametrize("minimum", [False, True], ids=["default", "minimum"])
def test_model_editors_fit_scroll_view_at_supported_sizes(minimum: bool) -> None:
    app = PVZApp()
    try:
        size = app.minsize() if minimum else (1280, 820)
        app.update()
        app.geometry(f"{size[0]}x{size[1]}")
        app.update()
        assert (app.winfo_width(), app.winfo_height()) == size
        _assert_children_fit(app.run_button.master)
        inspector = app.inspector
        for section, sub_key, editor in (
            ("general", None, inspector.auto_forms["general"]),
            ("arrivals", None, inspector.rate_curve_editor),
            ("operations", "return_process", None),
            ("customer", None, inspector.auto_forms["customer"]),
            ("customer", "queue_patience", inspector.dist_editors["queue_patience"]),
            ("customer", "delivery_patience", inspector.dist_editors["delivery_patience"]),
            ("staff", "shifts", inspector.shift_gantt),
            ("staff", "priorities", inspector.priority_table),
            ("logistics", None, inspector.auto_forms["logistics"]),
            ("logistics", "flights", inspector.flight_table),
            ("logistics", "delay_dist", inspector.dist_editors["delay_dist"]),
        ):
            app.select_section(section, sub_key)
            app.update()
            if section == "operations":
                editor = inspector.operation_editor
            assert editor is not None
            assert editor.winfo_ismapped(), (section, sub_key)
            (view,) = (v for v in inspector._scroll_views if v.winfo_ismapped())
            canvas = view._canvas
            assert canvas.winfo_height() >= 200
            assert canvas.winfo_width() == view.inner.winfo_width()
            _assert_children_fit(view.inner)
            if canvas.yview()[1] < 1.0:
                canvas.yview_moveto(1.0)
                app.update_idletasks()
                assert canvas.yview()[1] == pytest.approx(1.0)
                assert view.inner.winfo_rooty() + view.inner.winfo_height() == (
                    canvas.winfo_rooty() + canvas.winfo_height()
                )
    finally:
        app.destroy()


def test_mouse_wheel_scrolls_only_the_editor_under_it() -> None:
    app = PVZApp()
    try:
        width, height = app.minsize()
        app.geometry(f"{width}x{height}")
        app.select_section("arrivals")
        app.update()
        editor = app.inspector.rate_curve_editor
        (view,) = (v for v in app.inspector._scroll_views if v.winfo_ismapped())
        canvas = view._canvas
        if app.tk.call("tk", "windowingsystem") == "x11":
            wheel, kwargs = "<Button-5>", {}
        else:
            wheel, kwargs = "<MouseWheel>", {"delta": -120}

        editor.tree.event_generate(wheel, **kwargs)
        assert editor.tree.yview()[0] > 0.0
        assert canvas.yview()[0] == 0.0

        editor.tree.yview_moveto(1.0)
        editor.tree.event_generate(wheel, **kwargs)
        assert canvas.yview()[0] > 0.0

        editor.cox_entry.event_generate(wheel, **kwargs)
        scroll_position = canvas.yview()[0]
        assert scroll_position > 0.0
        app.pipeline_canvas.event_generate(wheel, **kwargs)
        assert canvas.yview()[0] == scroll_position

        last_entry = app.inspector.arrival_tables["visit_lag_days_pmf"].rows[-1].widgets[1]
        assert last_entry.winfo_rooty() >= canvas.winfo_rooty() + canvas.winfo_height()
        last_entry.focus_force()
        app.update()
        assert canvas.winfo_rooty() <= last_entry.winfo_rooty()
        assert last_entry.winfo_rooty() + last_entry.winfo_height() <= (
            canvas.winfo_rooty() + canvas.winfo_height()
        )
    finally:
        app.destroy()


def test_shift_editor_changes_opening_windows_for_the_selected_weekday() -> None:
    app = PVZApp()
    try:
        app.withdraw()
        app.select_section("staff", sub_key="shifts")
        app.update()
        editor = app.inspector.shift_gantt
        editor.start_hour_var.set("8.5")
        editor.end_hour_var.set("12")
        editor.break_start_hour_var.set("10")
        editor.break_end_hour_var.set("10.5")
        _button_with_text(editor, "Обновить смену").invoke()

        editor.start_hour_var.set("14")
        editor.end_hour_var.set("15")
        editor.break_start_hour_var.set("")
        editor.break_end_hour_var.set("")
        _button_with_text(editor, "Добавить смену").invoke()
        app.update()
        assert editor.shift_tree.selection() == ("1",)

        editor.weekdays_var.set("0")
        _button_with_text(editor, "Обновить сотрудника").invoke()
        app.update()
        assert daily_open_windows(app.config.staff, day_idx=0) == [
            (start * SECONDS_PER_HOUR, end * SECONDS_PER_HOUR)
            for start, end in ((8.5, 12), (14, 15), (16, 21))
        ]
        assert daily_open_windows(app.config.staff, day_idx=1) == [
            (16 * SECONDS_PER_HOUR, 21 * SECONDS_PER_HOUR)
        ]
        _button_with_text(editor, "Удалить смену").invoke()
        assert len(app.config.staff.employees[0].shifts) == 1
        shift = app.config.staff.employees[0].shifts[0]
        assert shift.start_sec == 8.5 * SECONDS_PER_HOUR
        assert (shift.break_start_sec, shift.break_end_sec) == (10 * SECONDS_PER_HOUR, 10.5 * SECONDS_PER_HOUR)
        assert editor.daily_staff_hours == pytest.approx(5.0 + 3.0 / 7.0)
    finally:
        app.destroy()


def test_shift_coverage_keeps_the_grid_visible_between_shift_bars() -> None:
    cfg = ScenarioConfig.default_ozon()
    shift = cfg.staff.employees[1].shifts[0]
    shift.break_start_sec = 18 * SECONDS_PER_HOUR
    shift.break_end_sec = 18.5 * SECONDS_PER_HOUR
    root = tk.Tk()
    try:
        root.withdraw()
        canvas = ShiftGantt(root, config=cfg).gantt_canvas
        items = canvas.find_all()
        filled_rectangles = [
            item for item in items if canvas.type(item) == "rectangle" and canvas.itemcget(item, "fill")
        ]
        assert len(filled_rectangles) == 3  # Two shifts and one break, without row backgrounds.
        assert sum(bool(canvas.itemcget(item, "stipple")) for item in filled_rectangles) == 1
        assert sum(canvas.type(item) == "line" for item in items) == 7  # Every 4 hours from 00:00 to 24:00.
    finally:
        root.destroy()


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


def test_inspector_unit_conversion_and_widget_sync(monkeypatch: pytest.MonkeyPatch) -> None:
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

        # 1. General: model horizon
        inspector.select_section("general")
        inspector.set_field_value("general", "horizon_days", 8.5)
        assert win.config.general.horizon_days == pytest.approx(8.5)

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
        monkeypatch.setattr("pvzsim.gui.widgets.distribution_editor._PREVIEW_DELAY_MS", 0)
        op_ed.mean_var.set("42")
        op_ed.scv_var.set("0.6")
        root.update()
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


def test_invalid_configuration_blocks_run_and_recovers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    app = PVZApp(config=ScenarioConfig.default_ozon())
    try:
        app.withdraw()
        app.update()

        assert app.validation_result.is_valid is True
        assert str(app.run_button["state"]) == "normal"

        # Case 1: nonpositive horizon -> error, run_button disabled
        app.select_section("general")
        app.inspector.set_field_value("general", "horizon_days", 0)
        app.update()

        assert app.validation_result.is_valid is False
        assert any(iss.code == "GENERAL_HORIZON_NONPOSITIVE" for iss in app.validation_result.errors)
        assert str(app.run_button["state"]) == "disabled"
        assert app.main_window._issue_label.cget("text")
        assert app.main_window.config_errors[0].field == "general.horizon_days"

        # Restore the horizon -> run_button becomes active again
        app.inspector.set_field_value("general", "horizon_days", 7.0)
        app.update()
        assert app.validation_result.is_valid is True
        assert str(app.run_button["state"]) == "normal"

        # Invalid draft stays local and blocks Save/Run instead of reusing the old SCV.
        app.select_section("operations", sub_key="identify")
        op_ed = app.inspector.operation_editor
        monkeypatch.setattr("pvzsim.gui.widgets.distribution_editor._PREVIEW_DELAY_MS", 0)
        op_ed.scv_var.set("-1")
        app.update()

        assert app.inspector.has_pending_changes()
        assert op_ed.error_var.get()
        assert app.config.operations.identify.scv == pytest.approx(0.4)
        assert not app.main_window.start_run()
        target = tmp_path / "invalid_draft.json"
        with pytest.raises(ValueError, match="SCV"):
            app.save_json(target)
        assert op_ed.scv_var.get() == "-1"
        assert not target.exists()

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
        shifts = app.inspector.shift_gantt
        shifts.start_hour_var.set("8")
        _button_with_text(shifts, "Обновить смену").invoke()
        app.inspector.set_field_value("customer", "eta_max_wait_sec", 20.0)
        app.inspector.set_field_value("logistics", "T_store_sec", 5.0)
        app.inspector.set_field_value("logistics", "K_s", 700)
        app.select_section("operations", sub_key="handover")
        op_ed = app.inspector.operation_editor
        op_ed.family_var.set("gamma")
        op_ed.mean_var.set("25")
        op_ed.scv_var.set("0.35")
        assert op_ed.has_pending_changes()

        saved_path = app.save_json(json_file)
        assert saved_path == json_file
        assert json_file.exists()

        # Reset back to default Ozon before reloading
        app.reset_default_ozon()
        assert app.config.name == "default_ozon"
        assert app.config.logistics.K_s == 550
        assert app.config.staff.employees[0].shifts[0].start_sec == 9.0 * SECONDS_PER_HOUR

        loaded = app.open_json(json_file)
        app.update()

        assert loaded is not None
        assert app.config.name == "ozon_stage11_test"
        assert app.config.staff.employees[0].shifts[0].start_sec == 8.0 * SECONDS_PER_HOUR
        assert app.config.customer.eta_max_wait_sec == pytest.approx(20.0 * SECONDS_PER_MINUTE)
        assert app.config.logistics.T_store_sec == pytest.approx(5.0 * SECONDS_PER_DAY)
        assert app.config.logistics.K_s == 700
        assert app.config.operations.handover.mean == pytest.approx(25.0)
        assert app.config.operations.handover.scv == pytest.approx(0.35)
        assert shifts.start_hour_var.get() == "8"
        assert app.inspector.auto_forms["logistics"].vars["T_store_sec"].get() == "5"
    finally:
        app.destroy()
