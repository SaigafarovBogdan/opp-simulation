"""Regression tests for scenario drafts independent of the application shell."""

from __future__ import annotations

import tkinter as tk
from collections.abc import Iterator
from copy import deepcopy
from tkinter import ttk
from unittest.mock import Mock

import pytest

from pvzsim.gui.inspector import ConfigInspector
from pvzsim.gui.theme import COLORS, install_theme
from pvzsim.gui.widgets import distribution_editor
from pvzsim.model.config import SECONDS_PER_HOUR, DistConfig, ScenarioConfig


@pytest.fixture
def root() -> Iterator[tk.Tk]:
    root = tk.Tk()
    root.withdraw()
    try:
        yield root
    finally:
        root.destroy()


@pytest.fixture
def inspector(root: tk.Tk) -> ConfigInspector:
    return ConfigInspector(root, config=ScenarioConfig.default_ozon())


@pytest.fixture
def live_preview(monkeypatch: pytest.MonkeyPatch) -> None:
    # Run the real Tk timer on the next update without waiting for wall-clock time.
    monkeypatch.setattr(distribution_editor, "_PREVIEW_DELAY_MS", 0)


def test_nested_notebooks_use_flat_clam_palette(root: tk.Tk) -> None:
    install_theme(root)
    inspector = ConfigInspector(root)
    style = ttk.Style(root)
    notebook = "Inspector.TNotebook"
    assert style.theme_use() == "clam"
    for section in ("staff", "logistics", "customer"):
        assert inspector._notebooks[section].cget("style") == notebook

    fill_options = ("background", "lightcolor", "darkcolor")
    for state in ((), ("active",), ("disabled",)):
        assert style.lookup(notebook, "bordercolor", state) == COLORS["border"]
        for option in fill_options:
            assert style.lookup(notebook, option, state) == COLORS["surface"]

    tab = f"{notebook}.Tab"
    for state, fill, text in (
        ((), "page", "muted"),
        (("active",), "surface", "ink"),
        (("selected",), "blue_soft", "blue"),
        (("selected", "active"), "blue_soft", "blue"),
        (("disabled",), "page", "faint"),
        (("disabled", "active"), "page", "faint"),
    ):
        assert style.lookup(tab, "foreground", state) == COLORS[text]
        assert style.lookup(tab, "bordercolor", state) == COLORS["border"]
        for option in fill_options:
            assert style.lookup(tab, option, state) == COLORS[fill]


def test_unfocused_fields_survive_navigation_and_refresh(inspector: ConfigInspector) -> None:
    general = inspector.auto_forms["general"].vars
    assert set(general) == {"name", "horizon_days", "warmup_days"}
    general["name"].set("Другой сценарий")
    general["horizon_days"].set("3,75")
    inspector.select_section("operations", "search")
    search = inspector.operation_editor
    search.mean_var.set("NaN")
    inspector.select_section("operations", "handover")
    incoming = deepcopy(inspector.config)
    incoming.customer.K_q = 20
    inspector.set_config(incoming)

    with pytest.raises(ValueError, match="Среднее"):
        inspector.commit_pending()
    assert inspector.current_section == "operations"
    assert inspector.operation_editor is search
    assert search.error_var.get()
    assert search.mean_var.get() == "NaN"
    assert general["horizon_days"].get() == "3,75"
    assert incoming.general.horizon_days == 7
    assert inspector.has_pending_changes()

    search.mean_var.set("42")
    config = inspector.commit_pending()
    assert config.name == "Другой сценарий"
    assert config.general.horizon_days == 3.75
    assert config.operations.search.mean == 42
    assert config.customer.K_q == 20
    assert not inspector.has_pending_changes()


@pytest.mark.usefixtures("live_preview")
def test_operation_editor_debounces_and_applies_valid_edits(
    root: tk.Tk, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = ScenarioConfig.default_ozon()
    config.operations.search = DistConfig(family="gamma", mean=12, scv=0.4)
    changes: list[DistConfig] = []
    inspector = ConfigInspector(root, config, on_change=lambda cfg: changes.append(deepcopy(cfg.operations.search)))
    inspector.select_section("operations", "search")
    editor = inspector.operation_editor
    preview = Mock(wraps=editor.refresh_preview)
    monkeypatch.setattr(editor, "refresh_preview", preview)

    editor.family_combo.set("Экспоненциальное")
    editor.family_combo.event_generate("<<ComboboxSelected>>")
    root.update()
    assert preview.call_count == 1
    assert editor.ax.get_ylabel() == "Плотность, 1/с"
    assert editor.moments_var.get().startswith("Среднее 12.00 с · SCV 1")
    assert changes == [DistConfig(family="exp", mean=12, scv=1)]

    editor.mean_entry.delete(0, "end")
    editor.mean_entry.insert(0, "24")
    editor.shift_var.set("5")
    assert preview.call_count == 1
    assert config.operations.search.mean == 12
    root.update()
    assert preview.call_count == 2
    assert editor.moments_var.get().startswith("Среднее 29.00 с")
    assert list(editor.ax.lines[-1].get_xdata()) == [29, 29]
    applied = DistConfig(family="exp", mean=24, scv=1, shift=5)
    assert config.operations.search == applied
    assert len(changes) == 2

    editor.mean_var.set("NaN")
    root.update()
    assert editor.mean_var.get() == "NaN"
    assert "Среднее" in editor.error_var.get()
    assert not editor.moments_var.get()
    assert not editor.ax.axison
    assert inspector.has_pending_changes()
    assert config.operations.search == applied
    assert len(changes) == 2

    editor.mean_var.set("42")
    root.update()
    assert preview.call_count == 4
    assert not editor.error_var.get()
    assert editor.ax.axison
    assert editor.moments_var.get().startswith("Среднее 47.00 с")
    assert config.operations.search == DistConfig(family="exp", mean=42, scv=1, shift=5)
    assert not inspector.has_pending_changes()
    assert len(changes) == 3

    editor.family_combo.set("Гамма")
    editor.family_combo.event_generate("<<ComboboxSelected>>")
    root.update()
    assert config.operations.search == DistConfig(family="gamma", mean=42, scv=0.4, shift=5)
    assert len(changes) == 4
    assert not inspector.has_pending_changes()


@pytest.mark.usefixtures("live_preview")
def test_operation_preview_tracks_three_point_mode_and_parameters(root: tk.Tk, inspector: ConfigInspector) -> None:
    inspector.select_section("operations", "search")
    original = DistConfig(family="pert", mean=14, scv=0.02, three_point=(5, 8, 20))
    inspector.set_field_value("operations", "search", original)
    editor = inspector.operation_editor
    assert editor.moments_var.get().startswith("Среднее 9.50 с")

    editor.pert_gamma_var.set("1")
    root.update()
    assert editor.moments_var.get().startswith("Среднее 11.00 с")
    assert inspector.config.operations.search.params == {"gamma": 1}
    editor.tp_m_var.set("11")
    root.update()
    assert editor.moments_var.get().startswith("Среднее 12.00 с")
    assert inspector.config.operations.search.three_point == (5, 11, 20)

    editor._method_combo.set("По среднему и SCV")
    editor._method_combo.event_generate("<<ComboboxSelected>>")
    root.update()
    assert editor.moments_var.get().startswith("Среднее 14.00 с · SCV 0.02")
    assert inspector.config.operations.search.three_point is None
    assert not editor.has_pending_changes()


@pytest.mark.usefixtures("live_preview")
def test_operation_preview_tracks_nested_mixture_edits_and_clears_local_errors(
    root: tk.Tk, inspector: ConfigInspector,
) -> None:
    inspector.select_section("operations", "search")
    original = DistConfig(family="mix", mix_components=[{
        "weight": 1, "family": "mix", "mix_components": [
            {"weight": 1, "family": "det", "mean": 10},
            {"weight": 1, "family": "det", "mean": 30},
        ],
    }])
    inspector.set_field_value("operations", "search", original)
    editor = inspector.operation_editor
    branch = editor._components[0]._fields
    leaf = branch._components[0]
    assert editor.moments_var.get().startswith("Среднее 20.00 с")

    leaf.weight_var.set("3")
    root.update()
    assert editor.moments_var.get().startswith("Среднее 15.00 с")
    leaf._fields.mean_var.set("14")
    root.update()
    assert editor.moments_var.get().startswith("Среднее 18.00 с")
    applied = deepcopy(inspector.config.operations.search)
    saved_leaf = applied.mix_components[0]["mix_components"][0]
    assert saved_leaf["weight"] == 3
    assert saved_leaf["mean"] == 14

    leaf.weight_var.set("?")
    root.update()
    assert leaf.weight_var.get() == "?"
    assert "Вес" in leaf._fields.error_var.get()
    assert "Компонент" in branch.error_var.get()
    assert "Компонент" in editor.error_var.get()
    assert not editor.moments_var.get()
    assert inspector.config.operations.search == applied

    leaf.weight_var.set("1")
    leaf._fields.mean_var.set("10")
    root.update()
    assert not leaf._fields.error_var.get()
    assert not branch.error_var.get()
    assert not editor.error_var.get()
    assert editor.moments_var.get().startswith("Среднее 20.00 с")
    assert not editor.has_pending_changes()
    restored = deepcopy(inspector.config.operations.search)

    branch.add_component()
    root.update()
    assert editor.moments_var.get().startswith("Среднее 23.33 с")
    assert len(inspector.config.operations.search.mix_components[0]["mix_components"]) == 3
    removed = branch._components[-1]
    variables = (removed.weight_var, removed._fields.error_var, *removed._fields._draft.variables)
    branch._remove_component(removed)
    assert all(not variable.trace_info() for variable in variables)
    root.update()
    assert editor.moments_var.get().startswith("Среднее 20.00 с")
    assert inspector.config.operations.search == restored
    assert not editor.has_pending_changes()


@pytest.mark.usefixtures("live_preview")
@pytest.mark.parametrize(
    ("section", "key"),
    (("logistics", "delay_dist"), ("customer", "queue_patience"), ("customer", "delivery_patience")),
)
def test_distribution_tabs_preview_and_apply_without_a_button(
    root: tk.Tk, inspector: ConfigInspector, section: str, key: str,
) -> None:
    inspector.select_section(section, key)
    original = DistConfig(family="det", mean=12, scv=0)
    inspector.set_field_value(section, key, original)
    editor = inspector.dist_editors[key]
    assert editor.ax.get_ylabel() == "Вероятность"

    editor.family_combo.set("Экспоненциальное")
    editor.family_combo.event_generate("<<ComboboxSelected>>")
    root.update()
    assert editor.ax.get_ylabel() == "Плотность, 1/с"
    assert editor.moments_var.get().startswith("Среднее 12.00 с · SCV 1")

    editor.mean_var.set("42")
    root.update()
    assert editor.moments_var.get().startswith("Среднее 42.00 с")
    assert list(editor.ax.lines[-1].get_xdata()) == [42, 42]
    assert getattr(getattr(inspector.config, section), key) == DistConfig(family="exp", mean=42, scv=1)
    assert not inspector.has_pending_changes()
    assert not any(
        isinstance(child, ttk.Button) and child.cget("text") in ("Применить параметры", "Обновить график")
        for child in editor.winfo_children()
    )


@pytest.mark.usefixtures("live_preview")
def test_operation_preview_cancels_stale_callbacks(
    root: tk.Tk, inspector: ConfigInspector, monkeypatch: pytest.MonkeyPatch,
) -> None:
    inspector.select_section("operations", "search")
    inspector.set_field_value("operations", "search", DistConfig(family="det", mean=7))
    editor = inspector.operation_editor
    preview = Mock(wraps=editor.refresh_preview)
    monkeypatch.setattr(editor, "refresh_preview", preview)
    editor.mean_var.set("42")
    inspector.set_config(deepcopy(inspector.config))
    root.update()
    assert preview.call_count == 1
    assert editor.moments_var.get().startswith("Среднее 42.00 с")
    assert inspector.config.operations.search.mean == 42

    replacement = deepcopy(inspector.config)
    replacement.operations.search = DistConfig(family="det", mean=9)
    editor.mean_var.set("43")
    inspector.set_config(replacement, discard_pending=True)
    root.update()
    assert preview.call_count == 2
    assert editor.mean_var.get() == "9"
    assert editor.moments_var.get().startswith("Среднее 9.00 с")
    assert not editor.has_pending_changes()

    editor.mean_var.set("44")
    timer = editor._preview_after_id
    assert timer is not None
    background_errors: list[str] = []
    root.tk.createcommand("bgerror", background_errors.append)
    try:
        editor.canvas.draw_idle()
        editor.destroy()
        assert timer not in root.tk.call("after", "info")
        root.update()
        assert not background_errors
    finally:
        root.tk.deletecommand("bgerror")
    assert preview.call_count == 2


def test_mode_change_can_skip_scenario_checks_but_not_syntax(inspector: ConfigInspector) -> None:
    form = inspector.auto_forms["general"]
    form.vars["horizon_days"].set("?")
    with pytest.raises(ValueError, match="Горизонт"):
        inspector.commit_pending(validate=False)
    assert form.widgets["horizon_days"].instate(["invalid"])
    form.vars["horizon_days"].set("1")
    with pytest.raises(ValueError, match="warmup_days"):
        inspector.commit_pending()
    assert inspector.has_pending_changes()
    assert inspector.commit_pending(validate=False).general.horizon_days == 1
    with pytest.raises(ValueError, match="warmup_days"):
        inspector.commit_pending()
    inspector.set_config(ScenarioConfig.default_ozon(), discard_pending=True)
    assert not inspector.has_pending_changes()
    assert inspector.commit_pending().general.horizon_days == 7


def test_pmf_and_nested_mixture_round_trip_without_raw_text(inspector: ConfigInspector) -> None:
    config = inspector.config
    nested_dist = {
        "family": "normal_pos", "mean": 3.0, "scv": 0.5,
        "params": {"sigma": 2.0, "mode": "truncated", "metadata": "retain"},
    }
    config.logistics.delay_dist = DistConfig(family="mix", mean=10, scv=1, mix_components=[{
        "weight": 1, "family": "mix", "mix_components": [{"weight": 1, "dist": nested_dist}],
    }])
    original = deepcopy(config)
    inspector.set_config(config)
    assert inspector.commit_pending() == original

    table = inspector.arrival_tables["parcels_per_order_pmf"]
    table.rows[0].value.set("0,55")
    branch = inspector.dist_editors["delay_dist"]._components[0]._fields
    component = branch._components[0]._fields
    component.normal_sd_var.set("4")
    with pytest.raises(ValueError, match="Сумма вероятностей"):
        inspector.commit_pending()
    assert component.normal_sd_var.get() == "4"
    table.rows[1].value.set("0,40")

    config = inspector.commit_pending()
    assert config.arrivals.parcels_per_order_pmf == {1: 0.55, 2: 0.40, 3: 0.05}
    saved = config.logistics.delay_dist.mix_components[0]["mix_components"][0]["dist"]
    assert saved["params"] == {"sd": 4, "mode": "truncated", "metadata": "retain"}
    assert not inspector.has_pending_changes()


def test_explicit_rows_block_commit_until_applied(inspector: ConfigInspector) -> None:
    rate = inspector.rate_curve_editor
    rate.visit_h_var.set("9")
    with pytest.raises(ValueError, match="Интервал не применён"):
        inspector.commit_pending()
    rate._update_selected_interval()
    assert inspector.commit_pending().arrivals.rates_visit_per_sec[0] == 9 / SECONDS_PER_HOUR

    shifts = inspector.shift_gantt
    shifts.start_hour_var.set("8,5")
    with pytest.raises(ValueError, match="Строка смены не применена"):
        inspector.commit_pending()
    shifts._update_shift()
    assert inspector.commit_pending().staff.employees[0].shifts[0].start_sec == 8.5 * SECONDS_PER_HOUR

    flights = inspector.flight_table
    flights._arr_var.set("11")
    mode_a = deepcopy(inspector.config)
    mode_a.general.mode = "exogenous_A"
    inspector.set_config(mode_a)
    assert not inspector._logistics_nb.winfo_manager()
    with pytest.raises(ValueError, match="Переключитесь в режим B"):
        inspector.commit_pending()
    assert flights._arr_var.get() == "11"
    assert mode_a.logistics.flights[0].arrival_sec == 10 * SECONDS_PER_HOUR

    mode_b = deepcopy(mode_a)
    mode_b.general.mode = "endogenous_B"
    inspector.set_config(mode_b)
    assert inspector._logistics_nb.winfo_manager()
    assert flights._arr_var.get() == "11"
    flights.update_btn.invoke()
    assert inspector.commit_pending().logistics.flights[0].arrival_sec == 11 * SECONDS_PER_HOUR
    assert not inspector.has_pending_changes()
