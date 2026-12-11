"""Regression tests for scenario drafts independent of the application shell."""

from __future__ import annotations

import tkinter as tk
from collections.abc import Iterator
from copy import deepcopy
from tkinter import ttk

import pytest

from pvzsim.gui.inspector import ConfigInspector
from pvzsim.gui.theme import COLORS, install_theme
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
