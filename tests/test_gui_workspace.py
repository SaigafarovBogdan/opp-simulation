"""Integration tests of the desktop scenario workflow."""

from __future__ import annotations

import gc
from collections.abc import Iterator
from time import monotonic, sleep
import tkinter as tk
from tkinter import ttk

import pytest

from pvzsim.gui.app import PVZApp
from pvzsim.model.config import SECONDS_PER_DAY, SECONDS_PER_HOUR, DistConfig, ScenarioConfig


def _wait_for_run(app: PVZApp) -> None:
    deadline = monotonic() + 10
    while app.main_window.is_running and monotonic() < deadline:
        app.update()
        sleep(0.01)
    assert not app.main_window.is_running


@pytest.fixture
def workspace() -> Iterator[PVZApp]:
    # Finalize widgets from earlier tests on the Tk thread, not on the simulation worker.
    gc.collect()
    try:
        app = PVZApp()
    except tk.TclError as exc:
        if "display" in str(exc).lower():
            pytest.skip("Tk display unavailable")
        raise
    app.withdraw()
    try:
        yield app
    finally:
        app.destroy()


def test_single_run_uses_current_fields_and_returns_to_settings(workspace: PVZApp) -> None:
    app = workspace
    window = app.main_window
    graph = app.pipeline_view
    last_run = window._last_run_button
    clock = window._clock
    width, height = app.minsize()
    app.geometry(f"{width}x{height}")
    app.deiconify()
    assert not window._context_actions.pack_slaves()
    app.inspector.set_field_value("general", "warmup_days", 0)
    fields = app.inspector.auto_forms["general"].vars
    fields["horizon_days"].set("1")  # No FocusOut or Enter before launch.
    window.seed_var.set("23")
    window.threshold_var.set("2,5")
    window.diagnostics_var.set(True)

    app.run_button.invoke()
    assert window.phase == "settings" and window.is_running
    assert app.run_button.instate(("disabled",))
    assert window.start_run() is False
    _wait_for_run(app)

    assert window.phase == "simulation"
    session = window.run_session
    assert session is not None
    assert session.options.seed == 23
    assert session.options.sl_threshold_sec == 150
    assert session.validation is not None
    assert session.result.t_end == SECONDS_PER_DAY
    assert session.result.trace_events
    timeline = app.replay_panel
    assert timeline is not None and timeline.winfo_manager() == "grid"
    dashboard = window._results_dashboard
    assert dashboard is not None and dashboard.winfo_manager() == "grid"
    assert window.settings_card.winfo_manager() == ""
    assert app.pipeline_view is graph and graph.config == session.config
    app.update_idletasks()
    assert graph.winfo_height() >= 245
    assert 120 <= timeline.winfo_height() <= 245
    graph_height = graph.winfo_height()
    window.status.toggle()
    app.update_idletasks()
    assert window.status._journal.winfo_ismapped()
    assert graph.winfo_height() == graph_height
    window.status.toggle()
    assert window._context_actions.pack_slaves() == [clock]
    assert clock.winfo_ismapped()
    timeline.seek_to(17 * SECONDS_PER_HOUR)
    assert timeline.state.is_open
    assert window._graph_hint.cget("text") == "ПВЗ открыт"
    assert clock.cget("text") == "День 1 · 17:00:00"

    app.run_button.invoke()
    assert window.phase == "settings"
    assert app.config.general.horizon_days == 1
    assert not timeline.is_playing and timeline.winfo_manager() == ""
    assert not dashboard.winfo_ismapped()
    assert window.settings_card.winfo_manager() == "grid"
    assert app.pipeline_view is graph

    window.mode_buttons["exogenous_A"].invoke()
    app.update_idletasks()
    assert graph.config.general.mode == "exogenous_A"
    assert window.mode_buttons["exogenous_A"].cget("style") == "Active.Tab.TButton"
    assert window._context_actions.pack_slaves() == [last_run]
    assert last_run.winfo_ismapped() and last_run.winfo_width() >= last_run.winfo_reqwidth()
    assert last_run.winfo_rootx() >= window._subtitle.winfo_rootx() + window._subtitle.winfo_width()
    action_right = last_run.winfo_rootx() + last_run.winfo_width()
    assert action_right <= app.winfo_rootx() + app.winfo_width()
    assert last_run.cget("text") == "Последний прогон"
    assert str(last_run.cget("compound")) == "left"
    (image,) = last_run.cget("image")
    assert int(app.tk.call("image", "width", image)) > 0

    last_run.invoke()
    app.update_idletasks()
    assert window.phase == "simulation" and window.run_session is session
    assert dashboard.winfo_ismapped() and window._results_dashboard is dashboard
    assert timeline.current_t == 17 * SECONDS_PER_HOUR
    assert graph.config.general.mode == "endogenous_B"
    assert app.config.general.mode == "exogenous_A"
    assert window.mode_buttons["endogenous_B"].cget("style") == "Active.Tab.TButton"
    mode_a, mode_b = window.mode_buttons["exogenous_A"], window.mode_buttons["endogenous_B"]
    assert mode_a.instate(("disabled",)) and mode_b.instate(("disabled",))
    style = ttk.Style(app)
    assert style.lookup(str(mode_a.cget("style")), "background", mode_a.state()) != style.lookup(
        str(mode_b.cget("style")), "background", mode_b.state()
    )
    assert window.preset_var.get() == "Снимок прогона"
    assert window._context_actions.pack_slaves() == [clock]
    assert clock.winfo_ismapped() and clock.winfo_rootx() + clock.winfo_width() == action_right
    assert clock.cget("text") == "День 1 · 17:00:00"
    assert window._graph_hint.cget("text") == "ПВЗ открыт"
    timeline.seek_to(SECONDS_PER_DAY)
    assert clock.cget("text") == timeline.cursor_label == "День 1 · 24:00:00"
    assert window._graph_hint.cget("text") == "ПВЗ закрыт"


def test_invalid_draft_never_runs_or_saves_stale_values(workspace: PVZApp, tmp_path) -> None:
    app = workspace
    window = app.main_window
    fields = app.inspector.auto_forms["general"].vars
    fields["horizon_days"].set("завтра")
    app.run_button.invoke()
    assert not window.is_running
    assert window.run_session is None
    assert window.status.history[-1][1] == "error"
    target = tmp_path / "scenario.json"
    with pytest.raises(ValueError):
        app.save_json(target)
    assert not target.exists()
    assert fields["horizon_days"].get() == "завтра"

    fields["horizon_days"].set("9")
    app.save_json(target)
    assert ScenarioConfig.from_json(target).general.horizon_days == 9
    assert window.preset_var.get() == "Свой сценарий"


def test_mode_a_roundtrip_preserves_mode_b_fields(workspace: PVZApp) -> None:
    window = workspace.main_window
    workspace.inspector.set_field_value("logistics", "K_s", 713)
    window.mode_buttons["exogenous_A"].invoke()
    assert workspace.config.general.mode == "exogenous_A"
    window.mode_buttons["endogenous_B"].invoke()
    assert workspace.config.general.mode == "endogenous_B"
    assert workspace.config.logistics.K_s == 713


def test_bad_import_and_expandable_journal(workspace: PVZApp, tmp_path) -> None:
    window = workspace.main_window
    bad = tmp_path / "bad.json"
    bad.write_text('{"arrivals": {"rates_order_per_sec": []}}', encoding="utf-8")
    with pytest.raises(ValueError):
        workspace.open_json(bad)
    assert workspace.config == ScenarioConfig.default_ozon()
    assert not window.status.expanded
    assert "не открыт" in window.status.message.get()
    window.status.toggle()
    assert window.status.expanded
    assert "не открыт" in window.status._text.get("1.0", "end")
    window.status.toggle()
    assert not window.status.expanded


def test_no_top_level_experiments_or_validator_and_header_fits(workspace: PVZApp) -> None:
    app = workspace
    app.deiconify()
    width, height = app.minsize()
    app.geometry(f"{width}x{height}")
    app.update()
    window = app.main_window
    assert not any(isinstance(w, ttk.Notebook) for w in window.winfo_children())
    assert not hasattr(window, "experiments_panel")
    assert not hasattr(window, "validator_panel")
    for widget in (window.run_button, window.preset, window.open_button, window.save_button, *window.mode_buttons.values()):
        assert widget.winfo_ismapped()
        assert widget.winfo_width() >= widget.winfo_reqwidth()


def test_failed_run_keeps_the_workspace_editable(workspace: PVZApp, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args):
        raise RuntimeError("test runtime failure")

    monkeypatch.setattr("pvzsim.gui.app.execute_run", fail)
    workspace.run_button.invoke()
    _wait_for_run(workspace)
    window = workspace.main_window
    assert window.phase == "settings" and window.run_session is None
    assert window.run_button.instate(("!disabled",))
    assert window.status.history[-1][1] == "error"
    assert "test runtime failure" in window.status.message.get()


def test_preset_replacement_confirms_even_not_yet_committed_changes(workspace: PVZApp, monkeypatch: pytest.MonkeyPatch) -> None:
    window = workspace.main_window
    fields = workspace.inspector.auto_forms["general"].vars
    fields["horizon_days"].set("9")
    workspace.select_section("operations", "identify")
    editor = workspace.inspector.operation_editor
    editor.mean_var.set("83")
    monkeypatch.setattr("pvzsim.gui.app.messagebox.askyesno", lambda *_args, **_kwargs: False)
    window.preset_var.set("Один сотрудник")
    window._on_preset()
    assert fields["horizon_days"].get() == "9"
    assert editor.mean_var.get() == "83"
    assert len(workspace.config.staff.employees) == 2

    monkeypatch.setattr("pvzsim.gui.app.messagebox.askyesno", lambda *_args, **_kwargs: True)
    window.preset_var.set("Один сотрудник")
    window._on_preset()
    assert workspace.config.general.horizon_days == 7
    assert len(workspace.config.staff.employees) == 1
    assert not workspace.inspector.has_pending_changes()


def test_open_path_requires_explicit_discard_of_an_existing_draft(
    workspace: PVZApp, tmp_path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "scenario.json"
    incoming = ScenarioConfig.default_ozon()
    incoming.name = "Новый сценарий"
    incoming.operations.identify = DistConfig(family="det", mean=17)
    incoming.to_json(target)
    fields = workspace.inspector.auto_forms["general"].vars
    fields["horizon_days"].set("9")
    workspace.select_section("operations", "identify")
    editor = workspace.inspector.operation_editor
    monkeypatch.setattr("pvzsim.gui.widgets.distribution_editor._PREVIEW_DELAY_MS", 0)
    editor.mean_var.set("83")
    workspace.update()
    moments = editor.moments_var.get()
    assert moments.startswith("Среднее 83.00 с")
    assert workspace.config.operations.identify.mean == 83
    assert not editor.has_pending_changes()

    with pytest.raises(ValueError, match="Сохраните изменения"):
        workspace.open_json(target)
    assert fields["horizon_days"].get() == "9"
    assert editor.mean_var.get() == "83"
    assert editor.moments_var.get() == moments

    editor.mean_var.set("92")  # Replace the scenario before this preview runs.
    workspace.open_json(target, discard_changes=True)
    workspace.update()
    assert editor.mean_var.get() == "17"
    assert editor.moments_var.get().startswith("Среднее 17.00 с")
    assert list(editor.ax.lines[0].get_xdata()) == [17, 17]
    assert fields["horizon_days"].get() == "7"
    assert not workspace.main_window.has_unsaved_changes()

    saved = tmp_path / "saved.json"
    workspace.save_json(saved)
    assert ScenarioConfig.from_json(saved) == ScenarioConfig.from_json(target)


def test_result_view_failure_preserves_last_valid_run(workspace: PVZApp, monkeypatch: pytest.MonkeyPatch) -> None:
    app = workspace
    window = app.main_window
    window.set_mode("exogenous_A")
    app.inspector.set_field_value("general", "warmup_days", 0)
    app.inspector.set_field_value("general", "horizon_days", 0.6)
    assert window.start_run()
    _wait_for_run(app)
    saved = window.run_session
    dashboard = window._results_dashboard
    assert saved is not None and saved.validation is None
    assert saved.config.general.mode == "exogenous_A"

    window.show_settings()
    window.set_mode("endogenous_B")

    def fail(*_args):
        raise RuntimeError("test result view failure")

    monkeypatch.setattr("pvzsim.gui.dashboard.ResultsDashboard", fail)
    assert window.start_run()
    _wait_for_run(app)
    assert window.phase == "settings" and window.run_session is saved
    assert window._results_dashboard is dashboard
    assert "test result view failure" in window.status.message.get()
    window.show_last_run()
    assert window.phase == "simulation" and app.pipeline_view.config.general.mode == "exogenous_A"
