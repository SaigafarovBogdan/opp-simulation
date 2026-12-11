"""Desktop workspace for configuring, running and inspecting a PVZ scenario."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import TYPE_CHECKING

from pvzsim.experiments.scenarios import build_scenario
from pvzsim.gui.inspector import ConfigInspector
from pvzsim.gui.pipeline_view import PipelineView, ReplayState
from pvzsim.gui.result_data import DashboardData, build_dashboard
from pvzsim.gui.run_workflow import RunOptions, RunSession, execute_run
from pvzsim.gui.status_bar import StatusBar
from pvzsim.gui.theme import COLORS, install_theme, rule, surface
from pvzsim.gui.timeline import RunTrace, TimelinePanel
from pvzsim.gui.widgets._layout import wrap_label
from pvzsim.model.config import ScenarioConfig
from pvzsim.model.validator import ValidationIssue, ValidationResult, validate_config, validate_fields

if TYPE_CHECKING:
    from pvzsim.gui.dashboard import ResultsDashboard


PRESETS = {
    "Базовый Ozon": ScenarioConfig.default_ozon,
    "Один сотрудник": lambda: build_scenario("single_staff"),
    "Два сотрудника весь день": lambda: build_scenario("two_staff_full_day"),
    "Пиковый спрос": lambda: build_scenario("black_friday"),
    "Рейс задержан на 3 ч": lambda: build_scenario("flight_delay_3h"),
    "Малый склад": lambda: build_scenario("warehouse_overflow"),
}
DEFAULT_PRESET = next(iter(PRESETS))
MODES = {"A": "exogenous_A", "B": "endogenous_B"}
FIELD_ERRORS = {
    "GENERAL_HORIZON_NONPOSITIVE": "Горизонт должен быть больше нуля.",
    "GENERAL_WARMUP_NEGATIVE": "Период прогрева не может быть отрицательным.",
    "GENERAL_WARMUP_EXCEEDS_HORIZON": "Период прогрева не может превышать горизонт прогона.",
}


PreparedRun = tuple[RunSession, RunTrace, DashboardData]


def _worker(out: SimpleQueue[PreparedRun | Exception], config: ScenarioConfig, options: RunOptions) -> None:
    # Never touch Tk from the worker thread.
    try:
        session = execute_run(config, options)
        out.put((session, RunTrace(session.result, session.config), build_dashboard(session)))
    except Exception as exc:
        out.put(exc)


def _history_icon(master: tk.Misc) -> tk.PhotoImage:
    pixels = (
        "................",
        "......#####.....",
        "....##.....##...",
        "...##.......##..",
        "...#.........#..",
        "...#....#....##.",
        "...#....#.....#.",
        ".#####..#.....#.",
        "..###...##....#.",
        "...#......#...#.",
        ".............##.",
        "....#........#..",
        "....##......##..",
        ".....##....##...",
        ".......####.....",
        "................",
    )
    icon = tk.PhotoImage(master=master, width=len(pixels[0]), height=len(pixels))
    for y, row in enumerate(pixels):
        for x, pixel in enumerate(row):
            if pixel == "#":
                icon.put(COLORS["ink"], to=(x, y))
    return icon


class PVZMainWindow(ttk.Frame):
    """Settings and simulation share the same header and technical journal."""

    def __init__(self, master: tk.Misc, config: ScenarioConfig | None = None) -> None:
        super().__init__(master, style="Page.TFrame")
        self._config = deepcopy(config) if config is not None else ScenarioConfig.default_ozon()
        self._clean_config = deepcopy(self._config)
        self._preview_config = ScenarioConfig.default_ozon()
        self._preset_label = DEFAULT_PRESET if self._config == ScenarioConfig.default_ozon() else "Свой сценарий"
        self.phase = "settings"
        self.run_session: RunSession | None = None
        self.replay_panel: TimelinePanel | None = None
        self._results_dashboard: ResultsDashboard | None = None
        self._issues: list[ValidationIssue] = []
        self._pending_run: SimpleQueue[PreparedRun | Exception] | None = None
        self._poll_id: str | None = None
        self._locked_controls: list[ttk.Widget] = []

        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        self._build_header()
        self._build_workspace()
        self.status = StatusBar(self)
        self.status.grid(row=2, column=0, sticky="ew")
        self._sync_config()
        self.status.publish("Готово к настройке сценария.")

    @property
    def config(self) -> ScenarioConfig:
        return self._config

    @property
    def is_running(self) -> bool:
        return self._pending_run is not None

    @property
    def config_errors(self) -> list[ValidationIssue]:
        return [issue for issue in self._issues if issue.level == "error"]

    @property
    def validation_result(self) -> ValidationResult:
        """Return explicit diagnostics for callers outside the workspace UI."""
        return validate_config(self._config)

    def _build_header(self) -> None:
        bar = ttk.Frame(self, style="Surface.TFrame")
        bar.grid(row=0, column=0, sticky="ew")
        header = ttk.Frame(bar, padding=(16, 11))
        header.pack(fill="x")
        rule(bar).pack(fill="x")

        logo = tk.Canvas(header, width=34, height=34, background=COLORS["teal_soft"], highlightthickness=0)
        logo.pack(side="left", padx=(0, 9))
        for x, y in ((8, 9), (26, 9), (8, 25), (26, 25)):
            logo.create_line(17, 17, x, y, fill=COLORS["teal"], width=1.5)
            logo.create_oval(x-2, y-2, x+2, y+2, fill=COLORS["surface"], outline=COLORS["teal"])
        logo.create_oval(14, 14, 20, 20, fill=COLORS["teal"], outline="")
        brand = ttk.Frame(header)
        brand.pack(side="left", padx=(0, 10))
        ttk.Label(brand, text="PVZSim", style="Title.TLabel").pack(anchor="w")
        ttk.Label(brand, text="СМО пункта выдачи", style="Caption.TLabel").pack(anchor="w")

        self.run_button = ttk.Button(header, text="Запустить прогон", style="Accent.TButton",
                                     command=self._handle_primary)
        self.run_button.pack(side="right", padx=(10, 0))
        self.save_button = ttk.Button(header, text="Сохранить", command=self.save_json)
        self.save_button.pack(side="right", padx=(5, 0))
        self.open_button = ttk.Button(header, text="Открыть", command=self.open_json)
        self.open_button.pack(side="right", padx=(12, 0))

        modes = ttk.Frame(header)
        modes.pack(side="right", padx=(14, 0))
        ttk.Label(modes, text="Режим", style="Caption.TLabel").pack(side="left", padx=(0, 5))
        self.mode_buttons: dict[str, ttk.Button] = {}
        for key, mode in MODES.items():
            button = ttk.Button(modes, text=key, width=3, style="Tab.TButton",
                                command=lambda mode=mode: self.set_mode(mode))
            button.pack(side="left", padx=(3, 0))
            self.mode_buttons[mode] = button

        self.preset_var = tk.StringVar(self, value=self._preset_label)
        self.preset = ttk.Combobox(header, textvariable=self.preset_var, values=tuple(PRESETS),
                                   width=24, state="readonly")
        self.preset.pack(side="right")
        self.preset.bind("<<ComboboxSelected>>", self._on_preset)
        ttk.Label(header, text="Пресет", style="Caption.TLabel").pack(side="right", padx=(0, 7))

    def _build_workspace(self) -> None:
        self.workspace = ttk.Frame(self, style="Page.TFrame", padding=(16, 10, 16, 12))
        self.workspace.grid(row=1, column=0, sticky="nsew")
        self.workspace.columnconfigure(0, weight=1)
        self.workspace.rowconfigure(1, weight=1)

        context = ttk.Frame(self.workspace, style="Page.TFrame", padding=(0, 0, 0, 10))
        context.grid(row=0, column=0, sticky="ew")
        context.columnconfigure(1, weight=1)
        self._heading = ttk.Label(context, style="Page.Title.TLabel")
        self._heading.grid(row=0, column=0, sticky="w")
        self._subtitle = ttk.Label(context, style="Page.TLabel")
        self._subtitle.grid(row=1, column=0, columnspan=2, sticky="w", pady=(2, 0))
        self._context_actions = ttk.Frame(context, style="Page.TFrame")
        self._context_actions.grid(row=0, column=2, rowspan=2, sticky="e", padx=(12, 0))
        self._clock = ttk.Label(self._context_actions, style="Page.Clock.TLabel")
        self._progress = ttk.Progressbar(self._context_actions, mode="indeterminate", length=85)
        self._last_run_icon = _history_icon(self)
        self._last_run_button = ttk.Button(
            self._context_actions, text="Последний прогон", image=self._last_run_icon,
            compound="left", command=self.show_last_run,
        )

        self.settings_panes = tk.PanedWindow(self.workspace, orient="horizontal", sashwidth=12,
                                            sashrelief="flat", borderwidth=0, background=COLORS["page"])
        self.settings_panes.grid(row=1, column=0, sticky="nsew")
        self._graph_lane = ttk.Frame(self.settings_panes, style="Page.TFrame")
        self._graph_lane.columnconfigure(0, weight=1)
        self._graph_lane.rowconfigure(0, weight=1)
        graph = surface(self._graph_lane)
        graph.grid(row=0, column=0, sticky="nsew")
        graph.columnconfigure(0, weight=1)
        graph.rowconfigure(2, weight=1)
        graph_heading = ttk.Frame(graph, padding=(12, 8))
        graph_heading.grid(row=0, column=0, sticky="ew")
        ttk.Label(graph_heading, text="Схема ПВЗ", style="Heading.TLabel").pack(side="left")
        self._graph_hint = ttk.Label(graph_heading, style="Caption.TLabel")
        self._graph_hint.pack(side="right")
        rule(graph).grid(row=1, column=0, sticky="ew")
        self.pipeline_view = PipelineView(graph, config=self._preview_config, on_block_click=self.select_section)
        self.pipeline_view.grid(row=2, column=0, sticky="nsew")

        self._side_lane = ttk.Frame(self.settings_panes, style="Page.TFrame")
        self._side_lane.columnconfigure(0, weight=1)
        self._side_lane.rowconfigure(0, weight=1)
        self.settings_card = surface(self._side_lane)
        self.settings_card.grid(row=0, column=0, sticky="nsew")
        self.settings_card.columnconfigure(0, weight=1)
        self.settings_card.rowconfigure(2, weight=1)
        ttk.Label(self.settings_card, text="Настройки сценария", style="Title.TLabel").grid(
            row=0, column=0, sticky="ew", padx=13, pady=(10, 6))
        self._issue_strip = ttk.Frame(self.settings_card, padding=(12, 4))
        self._issue_strip.columnconfigure(0, weight=1)
        self._issue_label = ttk.Label(self._issue_strip, style="Error.TLabel", wraplength=285)
        self._issue_label.grid(row=0, column=0, sticky="ew")
        wrap_label(self._issue_label)
        ttk.Button(self._issue_strip, text="К полю", command=self._show_issue, style="Compact.TButton").grid(
            row=0, column=1, padx=(8, 0), sticky="ne")
        self.inspector = ConfigInspector(self.settings_card, config=self._config, on_change=self._on_inspector_change)
        self.inspector.grid(row=2, column=0, sticky="nsew")
        self._build_run_options(self.settings_card)
        self.settings_panes.add(self._graph_lane, minsize=540, stretch="always")
        self.settings_panes.add(self._side_lane, minsize=420, width=466, stretch="never")

        self._results_card = surface(self._side_lane)
        self._results_card.columnconfigure(0, weight=1)
        self._results_card.rowconfigure(0, weight=1)

    def _build_run_options(self, parent: tk.Misc) -> None:
        options = ttk.Frame(parent, padding=(12, 7))
        options.grid(row=4, column=0, sticky="ew")
        rule(parent).grid(row=3, column=0, sticky="ew")

        self.seed_var = tk.StringVar(self, value="42")
        self.threshold_var = tk.StringVar(self, value="5")
        self.diagnostics_var = tk.BooleanVar(self, value=False)
        top = ttk.Frame(options)
        top.pack(fill="x")
        self._options_toggle = ttk.Button(top, text="Параметры прогона ▴", style="Compact.TButton", command=self._toggle_options)
        self._options_toggle.pack(side="left")
        self._options_summary = ttk.Label(top, style="Caption.TLabel")
        self._options_summary.pack(side="right")

        self._options_panel = ttk.Frame(options)
        fields = ttk.Frame(self._options_panel)
        fields.pack(anchor="w", pady=(9, 4))
        ttk.Label(fields, text="Seed").pack(side="left")
        ttk.Entry(fields, textvariable=self.seed_var, width=9, font="TkFixedFont").pack(side="left", padx=(5, 12))
        ttk.Label(fields, text="Порог SL, мин").pack(side="left")
        ttk.Entry(fields, textvariable=self.threshold_var, width=7, font="TkFixedFont").pack(side="left", padx=(5, 0))
        definitions = ttk.Label(
            self._options_panel,
            text="Seed делает прогон воспроизводимым. SL — доля визитов, завершённых с ожиданием в очереди до порога.",
            style="Caption.TLabel", wraplength=360,
        )
        definitions.pack(fill="x", pady=(0, 4))
        wrap_label(definitions)
        ttk.Checkbutton(self._options_panel, text="Диагностика модели", variable=self.diagnostics_var).pack(anchor="w")
        hint = ttk.Label(self._options_panel, text="Добавляет в результаты оценку загрузки и проверки модели.",
                         style="Caption.TLabel", wraplength=360)
        hint.pack(fill="x", anchor="w")
        wrap_label(hint)
        self._options_error = ttk.Label(self._options_panel, style="Error.TLabel", wraplength=360)
        wrap_label(self._options_error)
        self._options_open = False
        for variable in (self.seed_var, self.threshold_var, self.diagnostics_var):
            variable.trace_add("write", self._update_options_summary)
        self._update_options_summary()

    def _toggle_options(self) -> None:
        self._options_open = not self._options_open
        if self._options_open:
            self._options_panel.pack(fill="x")
        else:
            self._options_panel.pack_forget()
        self._options_toggle.configure(text=f"Параметры прогона {'▾' if self._options_open else '▴'}")

    def _update_options_summary(self, *_args: str) -> None:
        def shorten(value: str, limit: int) -> str:
            return value if len(value) <= limit else value[:limit - 1] + "…"

        marker = "  ·  диагностика" if self.diagnostics_var.get() else ""
        seed = shorten(self.seed_var.get(), 10)
        threshold = shorten(self.threshold_var.get(), 6)
        self._options_summary.configure(text=f"Seed {seed}  ·  SL {threshold} мин{marker}")
        self._options_error.pack_forget()

    def _sync_context(self) -> None:
        preview = self.phase == "settings" or self.run_session is None
        config = self._config if preview else self.run_session.config
        self._heading.configure(text="Конструктор модели" if preview else "Результаты прогона")
        name = " ".join(config.name.split()) or "Без названия"
        if name == "default_ozon":
            name = "Базовый Ozon"
        limit = 70 if preview else 34
        self._subtitle.configure(text="Сценарий: " + (name if len(name) <= limit else name[:limit - 1] + "…"))
        if preview:
            self._subtitle.grid_configure(row=1, column=0, columnspan=2, padx=0, pady=(2, 0))
            self._context_actions.grid_configure(rowspan=2)
        else:
            self._subtitle.grid_configure(row=0, column=1, columnspan=1, padx=(12, 0), pady=0)
            self._context_actions.grid_configure(rowspan=1)
        self.status.context.set(f"{config.general.horizon_days:g} сут  ·  Прогрев {config.general.warmup_days:g} сут")
        self._last_run_button.pack_forget()
        if preview and self.run_session is not None and not self.is_running:
            self._last_run_button.pack(side="right")
        if preview:
            self._clock.pack_forget()
        else:
            self._clock.pack(side="right")
        self.preset.configure(state="readonly" if preview and not self.is_running else "disabled")
        self._update_preset_label()
        self.save_button.configure(state="normal" if preview and not self.is_running else "disabled")
        for mode, button in self.mode_buttons.items():
            button.configure(style="Active.Tab.TButton" if mode == config.general.mode else "Tab.TButton",
                             state="normal" if preview and not self.is_running else "disabled")
        self._update_primary()

    def _update_primary(self) -> None:
        if self.is_running:
            label, disabled = "Расчёт…", True
        elif self.phase == "simulation":
            label, disabled = "К настройкам", False
        else:
            label, disabled = "Запустить прогон", bool(self.config_errors)
        self.run_button.configure(text=label, state="disabled" if disabled else "normal")

    def _sync_config(self) -> None:
        self._issues = validate_fields(self._config)
        issues = self.config_errors
        if issues:
            self._issue_label.configure(text=FIELD_ERRORS.get(issues[0].code, issues[0].message))
            self._issue_strip.grid(row=1, column=0, sticky="ew")
        else:
            self._issue_strip.grid_remove()
            self._preview_config = deepcopy(self._config)
        if self.phase == "settings":
            self._render_preview()
        self._sync_context()

    def _show_issue(self) -> None:
        if not self.config_errors:
            return
        field = self.config_errors[0].field.split(".")
        section = field[0].split("[")[0] if len(field) > 1 else "general"
        sub_key = field[1].split("[")[0] if len(field) > 1 else None
        if section == "staff" and sub_key == "employees":
            sub_key = "shifts"
        elif section == "staff" and sub_key in {"class_priorities", "dispatch_policy", "aging_alpha"}:
            sub_key = "priorities"
        self.select_section(section or "general", sub_key)

    def _render_preview(self) -> None:
        self.pipeline_view.set_preview(self._preview_config)
        self._graph_hint.configure(
            style="Caption.TLabel",
            text="Последние верные параметры" if self.config_errors else "Выберите узел, чтобы открыть настройки",
        )

    def _render_frame(self, state: ReplayState, _t_sec: float) -> None:
        if self.phase != "simulation" or self.run_session is None or self.replay_panel is None:
            return
        self.pipeline_view.render_state(state, self.run_session.config)
        label = "ПВЗ открыт" if state.is_open else "ПВЗ закрыт"
        if self._graph_hint.cget("text") != label:
            self._graph_hint.configure(text=label, style="SuccessBadge.TLabel" if state.is_open else "IdleBadge.TLabel")
        stamp = self.replay_panel.cursor_label
        if self._clock.cget("text") != stamp:
            self._clock.configure(text=stamp)

    def select_section(self, section: str, sub_key: str | None = None) -> None:
        if self.phase == "settings" and not self.is_running:
            self.inspector.select_section(section, sub_key)

    def _on_inspector_change(self, config: ScenarioConfig) -> None:
        self._config = config
        if hasattr(self, "status"):
            self._sync_config()

    def _update_preset_label(self) -> None:
        dirty = " *" if self._config != self._clean_config else ""
        self.preset_var.set("Снимок прогона" if self.phase == "simulation" else self._preset_label + dirty)

    def has_unsaved_changes(self) -> bool:
        return self._config != self._clean_config or self.inspector.has_pending_changes()

    def _confirm_replace(self) -> bool:
        if not self.has_unsaved_changes():
            return True
        return messagebox.askyesno("Заменить сценарий?", "Несохранённые изменения сценария будут потеряны.",
                                   parent=self, default="no")

    def _on_preset(self, _event: tk.Event | None = None) -> None:
        label = self.preset_var.get()
        if not self.is_running and label in PRESETS and self._confirm_replace():
            self._replace_config(PRESETS[label](), label)
            self.status.publish(f"Выбран пресет «{label}».")
        else:
            self._update_preset_label()

    def set_mode(self, mode: str) -> None:
        if self.is_running or mode == self._config.general.mode:
            return
        if mode not in MODES.values():
            raise ValueError(f"Неизвестный режим: {mode}")
        self.show_settings()
        self.inspector.set_field_value("general", "mode", mode)
        self.status.publish("Выбран режим A." if mode == MODES["A"] else "Выбран режим B.")

    def _replace_config(self, config: ScenarioConfig, label: str) -> None:
        if self.is_running:
            raise ValueError("Дождитесь завершения прогона.")
        if not isinstance(config, ScenarioConfig):
            raise TypeError("Ожидается конфигурация сценария PVZSim.")
        config = deepcopy(config)
        self.inspector.set_config(config, discard_pending=True)
        self._config = config
        self._clean_config = deepcopy(config)
        self._preset_label = label
        self.show_settings()
        self._sync_config()

    def load_config(self, config: ScenarioConfig) -> ValidationResult:
        self._replace_config(config, DEFAULT_PRESET if config == ScenarioConfig.default_ozon() else "Свой сценарий")
        return self.validation_result

    def reset_default_ozon(self) -> ValidationResult:
        self._replace_config(ScenarioConfig.default_ozon(), DEFAULT_PRESET)
        self.status.publish("Восстановлен базовый сценарий Ozon.")
        return self.validation_result

    def open_json(self, path: str | Path | None = None, *, discard_changes: bool = False) -> ScenarioConfig | None:
        if self.is_running:
            return None
        interactive = path is None
        if interactive:
            path = filedialog.askopenfilename(parent=self, title="Открыть сценарий", filetypes=[("Сценарий PVZSim", "*.json")])
        if not path:
            return None
        target = Path(path)
        try:
            config = ScenarioConfig.from_json(target)
            errors = [item.message for item in validate_fields(config) if item.level == "error"]
            if errors:
                raise ValueError(errors[0])
            if not discard_changes:
                if interactive and not self._confirm_replace():
                    return None
                if not interactive and self.has_unsaved_changes():
                    raise ValueError("Сохраните изменения перед открытием другого сценария.")
            self._replace_config(config, "Свой сценарий")
        except (AttributeError, KeyError, OSError, OverflowError, TypeError, ValueError) as exc:
            self.status.publish(f"Сценарий не открыт: {exc}", "error")
            if not interactive:
                raise
            return None
        self.status.publish(f"Открыт сценарий из {target.name}.")
        return self._config

    def save_json(self, path: str | Path | None = None, *, external_units: bool = True) -> Path | None:
        if self.is_running:
            return None
        interactive = path is None
        try:
            config = self._read_current_config()
            if interactive:
                path = filedialog.asksaveasfilename(parent=self, title="Сохранить сценарий", defaultextension=".json",
                                                    initialfile=f"{config.name}.json", filetypes=[("Сценарий PVZSim", "*.json")])
            if not path:
                return None
            target = Path(path)
            config.to_json(target, external_units=external_units)
        except (OSError, TypeError, ValueError) as exc:
            self.status.publish(f"Сценарий не сохранён: {exc}", "error")
            if not interactive:
                raise
            return None
        self._clean_config = deepcopy(config)
        if self._preset_label in PRESETS and config != PRESETS[self._preset_label]():
            self._preset_label = "Свой сценарий"
        self._update_preset_label()
        self.status.publish(f"Сценарий сохранён в {target.name}.")
        return target

    def _read_current_config(self) -> ScenarioConfig:
        config = self.inspector.commit_pending()
        self._on_inspector_change(config)
        if self.config_errors:
            self._show_issue()
            raise ValueError(self.config_errors[0].message)
        return deepcopy(config)

    def _handle_primary(self) -> None:
        if self.phase == "simulation":
            self.show_settings()
        else:
            self.start_run()

    def start_run(self) -> bool:
        if self.is_running or self.phase != "settings":
            return False
        try:
            config = self._read_current_config()
        except ValueError as exc:
            self.status.publish(f"Прогон не запущен: {exc}", "error")
            return False
        try:
            options = RunOptions.from_text(self.seed_var.get(), self.threshold_var.get(), self.diagnostics_var.get())
        except ValueError as exc:
            if not self._options_open:
                self._toggle_options()
            self._options_error.configure(text=str(exc))
            self._options_error.pack(fill="x", pady=(4, 0))
            self.status.publish(f"Прогон не запущен: {exc}", "error")
            return False

        self._pending_run = SimpleQueue()
        self._set_busy(True)
        self.status.publish("Выполняется расчёт и запись трассы событий…", "busy")
        try:
            Thread(target=_worker, args=(self._pending_run, config, options), daemon=True, name="pvz-run").start()
        except RuntimeError as exc:
            self._pending_run = None
            self._set_busy(False)
            self.status.publish(f"Не удалось начать расчёт: {exc}", "error")
            return False
        self._poll_id = self.after(35, self._poll_run)
        return True

    def _set_busy(self, busy: bool) -> None:
        if busy:
            candidates = [self.open_button, self.save_button, self.preset, *self.mode_buttons.values()]
            children = self.settings_card.winfo_children()
            while children:
                widget = children.pop()
                children.extend(widget.winfo_children())
                if isinstance(widget, (ttk.Button, ttk.Entry, ttk.Checkbutton, ttk.Radiobutton, ttk.Treeview)):
                    candidates.append(widget)
            self._locked_controls = [widget for widget in candidates if not widget.instate(("disabled",))]
            for widget in self._locked_controls:
                widget.state(("disabled",))
            self._progress.pack(side="right")
            self._progress.start(12)
        else:
            for widget in self._locked_controls:
                if widget.winfo_exists():
                    widget.state(("!disabled",))
            self._locked_controls.clear()
            self._progress.stop()
            self._progress.pack_forget()
        self._sync_context()

    def _poll_run(self) -> None:
        self._poll_id = None
        assert self._pending_run is not None
        try:
            outcome = self._pending_run.get_nowait()
        except Empty:
            self._poll_id = self.after(35, self._poll_run)
            return
        self._pending_run = None
        self._set_busy(False)
        if isinstance(outcome, Exception):
            message = str(outcome) or type(outcome).__name__
            self.status.publish(f"Расчёт не завершён: {message}", "error")
            return
        session, trace, data = outcome
        if not self._prepare_views(trace, data):
            return
        self.run_session = session
        self.show_last_run()
        self.status.publish("Прогон завершён. Трасса и итоги готовы к просмотру.")

    def _prepare_views(self, trace: RunTrace, data: DashboardData) -> bool:
        timeline = None
        dashboard = None
        try:
            from pvzsim.gui.dashboard import ResultsDashboard

            timeline = TimelinePanel(self._graph_lane, on_frame=self._render_frame)
            timeline.load_trace(trace)
            dashboard = ResultsDashboard(self._results_card, data)
            dashboard.grid(row=0, column=0, sticky="nsew")
        except Exception as exc:
            if timeline is not None:
                timeline.destroy()
            if dashboard is not None:
                dashboard.destroy()
            self.status.publish(f"Не удалось открыть результаты прогона: {exc}", "error")
            return False
        if self.replay_panel is not None:
            self.replay_panel.destroy()
        if self._results_dashboard is not None:
            self._results_dashboard.destroy()
        self.replay_panel = timeline
        self._results_dashboard = dashboard
        return True

    def show_last_run(self) -> None:
        if self.is_running or self.run_session is None or self.replay_panel is None:
            return
        self.phase = "simulation"
        self.settings_card.grid_remove()
        self._results_card.grid(row=0, column=0, sticky="nsew")
        self.replay_panel.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        self._render_frame(self.replay_panel.state, self.replay_panel.current_t)
        self._sync_context()

    def show_settings(self) -> None:
        was_simulating = self.phase == "simulation"
        if self.replay_panel is not None:
            self.replay_panel.pause()
            self.replay_panel.grid_remove()
        self.phase = "settings"
        self._results_card.grid_remove()
        self.settings_card.grid()
        if was_simulating:
            self._render_preview()
        self._sync_context()

    def destroy(self) -> None:
        if self._poll_id is not None:
            self.after_cancel(self._poll_id)
            self._poll_id = None
        self._progress.stop()
        self._pending_run = None
        super().destroy()


class PVZApp(tk.Tk):
    """PVZSim desktop entry point."""

    def __init__(self, config: ScenarioConfig | None = None) -> None:
        super().__init__()
        self.title("PVZSim — Модель пункта выдачи")
        self.geometry(f"{min(self.winfo_screenwidth() - 40, 1440)}x{min(self.winfo_screenheight() - 100, 900)}")
        self.minsize(1120, 700)
        install_theme(self)
        self.main_window = PVZMainWindow(self, config=config)
        self.main_window.pack(fill="both", expand=True)
        self.protocol("WM_DELETE_WINDOW", self._close)

    def _close(self) -> None:
        warnings: list[str] = []
        if self.main_window.is_running:
            warnings.append("Текущий расчёт ещё не завершён. Его результат будет потерян.")
        if self.main_window.has_unsaved_changes():
            warnings.append("Несохранённые изменения сценария будут потеряны.")
        if not warnings or messagebox.askyesno("Закрыть PVZSim?", "\n".join(warnings), parent=self, default="no"):
            self.destroy()

    @property
    def config(self) -> ScenarioConfig:
        return self.main_window.config

    @property
    def inspector(self) -> ConfigInspector:
        return self.main_window.inspector

    @property
    def run_button(self) -> ttk.Button:
        return self.main_window.run_button

    @property
    def validation_result(self) -> ValidationResult:
        return self.main_window.validation_result

    @property
    def pipeline_view(self) -> PipelineView:
        return self.main_window.pipeline_view

    @property
    def pipeline_canvas(self) -> tk.Canvas:
        return self.pipeline_view.canvas

    @property
    def replay_panel(self) -> TimelinePanel | None:
        return self.main_window.replay_panel

    def select_section(self, section: str, sub_key: str | None = None) -> None:
        self.main_window.select_section(section, sub_key)

    def load_config(self, config: ScenarioConfig) -> ValidationResult:
        return self.main_window.load_config(config)

    def open_json(self, path: str | Path | None = None, *, discard_changes: bool = False) -> ScenarioConfig | None:
        return self.main_window.open_json(path, discard_changes=discard_changes)

    def save_json(self, path: str | Path | None = None, *, external_units: bool = True) -> Path | None:
        return self.main_window.save_json(path, external_units=external_units)

    def reset_default_ozon(self) -> ValidationResult:
        return self.main_window.reset_default_ozon()


def launch_app(config: ScenarioConfig | None = None) -> None:
    PVZApp(config).mainloop()
