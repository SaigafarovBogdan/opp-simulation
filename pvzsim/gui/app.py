"""Main Tkinter desktop application shell for `pvzsim`."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any

from pvzsim.gui.experiments_ui import ExperimentsPanel
from pvzsim.gui.inspector import ConfigInspector
from pvzsim.gui.pipeline_view import PipelineView
from pvzsim.gui.replay_panel import ReplayPanel
from pvzsim.model.config import OperationsConfig, ScenarioConfig
from pvzsim.model.validator import ValidationResult, validate_config

_TREE_TARGETS: dict[str, tuple[str, str | None]] = {
    "sec:general": ("general", None),
    "sec:arrivals": ("arrivals", None),
    "sec:operations": ("operations", None),
    "sec:customer": ("customer", None),
    "sec:customer:queue_patience": ("customer", "queue_patience"),
    "sec:customer:delivery_patience": ("customer", "delivery_patience"),
    "sec:staff": ("staff", None),
    "sec:staff:shifts": ("staff", "shifts"),
    "sec:staff:priorities": ("staff", "priorities"),
    "sec:logistics": ("logistics", None),
    "sec:logistics:flights": ("logistics", "flights"),
    "sec:logistics:delay_dist": ("logistics", "delay_dist"),
}
for _op in OperationsConfig._FIELD_NAMES:
    _TREE_TARGETS[f"sec:operations:{_op}"] = ("operations", _op)


class ValidatorPanel(ttk.Frame):
    """Bottom validation diagnostic panel with rho summary, A1 balance, and issue table."""

    def __init__(self, master: tk.Misc) -> None:
        super().__init__(master, padding=6)
        self._result: ValidationResult | None = None

        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        summary_bar = ttk.Frame(self, padding=(0, 0, 0, 4))
        summary_bar.grid(row=0, column=0, columnspan=2, sticky="ew")

        self._badge_var = tk.StringVar(value="Статус: —")
        self._badge_label = ttk.Label(
            summary_bar,
            textvariable=self._badge_var,
            font=("TkDefaultFont", 9, "bold"),
            padding=(6, 2),
        )
        self._badge_label.pack(side="left", padx=(0, 12))

        self._rho_var = tk.StringVar(value="ρ_mean: — | ρ_max: —")
        ttk.Label(summary_bar, textvariable=self._rho_var).pack(side="left", padx=(0, 16))

        self._a1_var = tk.StringVar(value="Баланс A1: —")
        ttk.Label(summary_bar, textvariable=self._a1_var).pack(side="left")

        columns = ("level", "code", "field", "message")
        self.tree = ttk.Treeview(self, columns=columns, show="headings", height=5)
        self.tree.heading("level", text="Уровень")
        self.tree.heading("code", text="Код")
        self.tree.heading("field", text="Поле")
        self.tree.heading("message", text="Сообщение")
        self.tree.column("level", width=85, anchor="center", stretch=False)
        self.tree.column("code", width=210, anchor="w", stretch=False)
        self.tree.column("field", width=180, anchor="w", stretch=False)
        self.tree.column("message", width=520, anchor="w", stretch=True)

        self.tree.tag_configure("error", foreground="#991b1b", background="#fee2e2")
        self.tree.tag_configure("warning", foreground="#92400e", background="#fef3c7")
        self.tree.tag_configure("info", foreground="#1e40af", background="#dbeafe")
        self.tree.tag_configure("ok", foreground="#166534", background="#dcfce7")

        self.tree.grid(row=1, column=0, sticky="nsew")
        vbar = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vbar.set)
        vbar.grid(row=1, column=1, sticky="ns")

    @property
    def result(self) -> ValidationResult | None:
        return self._result

    def set_result(self, result: ValidationResult) -> None:
        """Render a `ValidationResult` into summary labels and color-coded table rows."""
        self._result = result

        n_err = len(result.errors)
        n_warn = len(result.warnings)
        n_info = len(result.infos)

        if n_err > 0:
            self._badge_var.set(f"ОШИБКИ: {n_err} | Предупреждения: {n_warn}")
            self._badge_label.configure(foreground="#991b1b", background="#fee2e2")
        elif n_warn > 0:
            self._badge_var.set(f"Предупреждения: {n_warn} | Инфо: {n_info}")
            self._badge_label.configure(foreground="#92400e", background="#fef3c7")
        else:
            self._badge_var.set("Готово к запуску (ошибок нет)")
            self._badge_label.configure(foreground="#166534", background="#dcfce7")

        rho_mean_str = "inf" if result.rho_mean == float("inf") else f"{result.rho_mean:.3f}"
        rho_max_str = "inf" if result.rho_max == float("inf") else f"{result.rho_max:.3f}"
        self._rho_var.set(f"ρ_mean = {rho_mean_str} | ρ_max = {rho_max_str}")

        fb = result.flow_balance
        cap = fb.shelf_capacity_K_s
        ratio_pct = (100.0 * fb.expected_little_stock / cap) if cap > 0 else 0.0
        self._a1_var.set(
            f"A1 Литтл / K_s: {fb.expected_little_stock:.1f} / {cap} ({ratio_pct:.1f}%) | "
            f"Приток: {fb.daily_parcels:.1f}/сут | Пропускн.: {fb.daily_service_capacity_parcels:.1f}/сут"
        )

        for item in self.tree.get_children():
            self.tree.delete(item)

        if not result.issues:
            self.tree.insert(
                "",
                "end",
                values=("ok", "VALID_OK", "—", "Конфигурация прошла все проверки без замечаний."),
                tags=("ok",),
            )
            return

        for idx, issue in enumerate(result.issues):
            self.tree.insert(
                "",
                "end",
                iid=f"issue:{idx}",
                values=(issue.level.upper(), issue.code, issue.field or "—", issue.message),
                tags=(issue.level,),
            )


class PVZMainWindow(ttk.Frame):
    """Three-tab main workspace frame for PVZ model editing, replay, and experiments."""

    def __init__(
        self,
        master: tk.Misc,
        config: ScenarioConfig | None = None,
        *,
        on_run: Callable[[ScenarioConfig, ValidationResult], None] | None = None,
    ) -> None:
        super().__init__(master)
        self._config: ScenarioConfig = config if config is not None else ScenarioConfig.default_ozon()
        self._on_run = on_run
        self._validation_result: ValidationResult = validate_config(self._config)
        self._status_var = tk.StringVar(value="Загружен базовый сценарий Ozon.")

        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        self._build_toolbar()
        self._build_notebook()
        self._build_status_bar()

        self.load_config(self._config)

    @property
    def config(self) -> ScenarioConfig:
        return self._config

    @property
    def validation_result(self) -> ValidationResult:
        return self._validation_result

    def _build_toolbar(self) -> None:
        toolbar = ttk.Frame(self, padding=(8, 6))
        toolbar.grid(row=0, column=0, sticky="ew")

        self.open_button = ttk.Button(toolbar, text="Открыть JSON", command=lambda: self.open_json())
        self.open_button.pack(side="left", padx=(0, 6))

        self.save_button = ttk.Button(toolbar, text="Сохранить JSON", command=lambda: self.save_json())
        self.save_button.pack(side="left", padx=(0, 6))

        self.reset_button = ttk.Button(
            toolbar,
            text="Сбросить в базовый Озон",
            command=self.reset_default_ozon,
        )
        self.reset_button.pack(side="left", padx=(0, 12))

        self.run_button = ttk.Button(
            toolbar,
            text="Проверить / Запустить",
            command=self._handle_run_clicked,
        )
        self.run_button.pack(side="right")

        self._scenario_label_var = tk.StringVar(value=f"Сценарий: {self._config.name}")
        ttk.Label(
            toolbar,
            textvariable=self._scenario_label_var,
            font=("TkDefaultFont", 9, "bold"),
        ).pack(side="right", padx=(0, 16))

    def _build_notebook(self) -> None:
        self.notebook = ttk.Notebook(self)
        self.notebook.grid(row=1, column=0, sticky="nsew", padx=6, pady=(0, 4))

        self.tab_model = ttk.Frame(self.notebook)
        self.tab_replay = ttk.Frame(self.notebook)
        self.tab_experiments = ttk.Frame(self.notebook)

        self.notebook.add(self.tab_model, text="Модель и схема")
        self.notebook.add(self.tab_replay, text="Просмотр прогона (Replay)")
        self.notebook.add(self.tab_experiments, text="Эксперименты и валидация")

        self._build_model_tab()
        self._build_replay_tab()
        self._build_experiments_tab()

    def _build_model_tab(self) -> None:
        self.tab_model.columnconfigure(0, weight=1)
        self.tab_model.rowconfigure(0, weight=1)

        vertical_pane = ttk.PanedWindow(self.tab_model, orient="vertical")
        vertical_pane.grid(row=0, column=0, sticky="nsew")

        top_pane = ttk.PanedWindow(vertical_pane, orient="horizontal")
        vertical_pane.add(top_pane, weight=4)

        left_pane = ttk.Frame(top_pane, padding=4)
        left_pane.columnconfigure(0, weight=1)
        left_pane.rowconfigure(0, weight=1)
        left_pane.rowconfigure(1, weight=1)
        top_pane.add(left_pane, weight=1)

        tree_frame = ttk.LabelFrame(left_pane, text="Разделы ScenarioConfig", padding=4)
        tree_frame.grid(row=0, column=0, sticky="nsew", pady=(0, 4))
        tree_frame.columnconfigure(0, weight=1)
        tree_frame.rowconfigure(0, weight=1)

        self.section_tree = ttk.Treeview(tree_frame, show="tree", selectmode="browse", height=12)
        self.section_tree.grid(row=0, column=0, sticky="nsew")
        tree_vbar = ttk.Scrollbar(tree_frame, orient="vertical", command=self.section_tree.yview)
        self.section_tree.configure(yscrollcommand=tree_vbar.set)
        tree_vbar.grid(row=0, column=1, sticky="ns")

        self._populate_section_tree()
        self.section_tree.bind("<<TreeviewSelect>>", self._on_tree_select)

        self.pipeline_container = ttk.LabelFrame(
            left_pane, text="Схема ПВЗ (пайплайн)", padding=4
        )
        self.pipeline_container.grid(row=1, column=0, sticky="nsew")
        self.pipeline_container.columnconfigure(0, weight=1)
        self.pipeline_container.rowconfigure(0, weight=1)

        self.pipeline_view = PipelineView(
            self.pipeline_container,
            config=self._config,
            on_block_click=self.select_section,
            compact=True,
            width=340,
            height=220,
        )
        self.pipeline_view.grid(row=0, column=0, sticky="nsew")
        self.pipeline_canvas = self.pipeline_view.canvas

        right_pane = ttk.Frame(top_pane, padding=4)
        right_pane.columnconfigure(0, weight=1)
        right_pane.rowconfigure(0, weight=1)
        top_pane.add(right_pane, weight=3)

        self.inspector = ConfigInspector(
            right_pane,
            config=self._config,
            on_change=self._on_inspector_change,
        )
        self.inspector.grid(row=0, column=0, sticky="nsew")

        bottom_frame = ttk.LabelFrame(vertical_pane, text="Валидатор модели и баланс A1", padding=2)
        vertical_pane.add(bottom_frame, weight=1)
        bottom_frame.columnconfigure(0, weight=1)
        bottom_frame.rowconfigure(0, weight=1)

        self.validator_panel = ValidatorPanel(bottom_frame)
        self.validator_panel.grid(row=0, column=0, sticky="nsew")

    def _build_replay_tab(self) -> None:
        self.tab_replay.columnconfigure(0, weight=1)
        self.tab_replay.rowconfigure(0, weight=1)
        self.replay_container = ttk.Frame(self.tab_replay, padding=4)
        self.replay_container.grid(row=0, column=0, sticky="nsew")
        self.replay_container.columnconfigure(0, weight=1)
        self.replay_container.rowconfigure(0, weight=1)
        self.replay_panel = ReplayPanel(
            self.replay_container,
            config_getter=lambda: self._config,
            config=self._config,
        )
        self.replay_panel.grid(row=0, column=0, sticky="nsew")

    def _build_experiments_tab(self) -> None:
        self.tab_experiments.columnconfigure(0, weight=1)
        self.tab_experiments.rowconfigure(0, weight=1)
        self.experiments_container = ttk.Frame(self.tab_experiments, padding=4)
        self.experiments_container.grid(row=0, column=0, sticky="nsew")
        self.experiments_container.columnconfigure(0, weight=1)
        self.experiments_container.rowconfigure(0, weight=1)
        self.experiments_panel = ExperimentsPanel(
            self.experiments_container,
            config_getter=lambda: self._config,
            config=self._config,
        )
        self.experiments_panel.grid(row=0, column=0, sticky="nsew")

    def _build_status_bar(self) -> None:
        bar = ttk.Frame(self, padding=(8, 2, 8, 6))
        bar.grid(row=2, column=0, sticky="ew")
        ttk.Label(bar, textvariable=self._status_var, foreground="#334155").pack(side="left")

    def _populate_section_tree(self) -> None:
        self.section_tree.insert("", "end", iid="sec:general", text="Общие настройки (general)")
        self.section_tree.insert("", "end", iid="sec:arrivals", text="Потоки прибытия (arrivals)")

        ops_node = self.section_tree.insert(
            "", "end", iid="sec:operations", text="Длительности операций (operations)", open=False
        )
        for op_name in OperationsConfig._FIELD_NAMES:
            meta = OperationsConfig.__dataclass_fields__[op_name].metadata
            self.section_tree.insert(
                ops_node,
                "end",
                iid=f"sec:operations:{op_name}",
                text=f"{op_name} ({meta.get('label', op_name)})",
            )

        cust_node = self.section_tree.insert(
            "", "end", iid="sec:customer", text="Поведение клиентов (customer)", open=True
        )
        self.section_tree.insert(
            cust_node, "end", iid="sec:customer:queue_patience", text="Терпение в очереди"
        )
        self.section_tree.insert(
            cust_node, "end", iid="sec:customer:delivery_patience", text="Терпение ожидания доставки"
        )

        staff_node = self.section_tree.insert(
            "", "end", iid="sec:staff", text="Персонал и приоритеты (staff)", open=True
        )
        self.section_tree.insert(staff_node, "end", iid="sec:staff:shifts", text="Смены и кабинки")
        self.section_tree.insert(
            staff_node, "end", iid="sec:staff:priorities", text="Приоритеты классов 0..5"
        )

        log_node = self.section_tree.insert(
            "", "end", iid="sec:logistics", text="Логистика и склад (logistics)", open=True
        )
        self.section_tree.insert(log_node, "end", iid="sec:logistics:flights", text="Расписание рейсов")
        self.section_tree.insert(log_node, "end", iid="sec:logistics:delay_dist", text="Задержка рейса")

    def _on_tree_select(self, _event: tk.Event[Any] | None = None) -> None:
        sel = self.section_tree.selection()
        if not sel:
            return
        target = _TREE_TARGETS.get(sel[0])
        if target is not None:
            section, sub_key = target
            self.inspector.select_section(section, sub_key=sub_key)

    def select_section(self, section: str, sub_key: str | None = None) -> None:
        """Select a section in both the left navigation tree and `ConfigInspector`."""
        self.inspector.select_section(section, sub_key=sub_key)
        target_iid = f"sec:{section}:{sub_key}" if sub_key else f"sec:{section}"
        if target_iid not in _TREE_TARGETS:
            target_iid = f"sec:{section}"
        if self.section_tree.exists(target_iid):
            self.section_tree.selection_set(target_iid)
            self.section_tree.see(target_iid)

    def load_config(self, config: ScenarioConfig) -> ValidationResult:
        """Replace active `ScenarioConfig`, sync UI, and run `validate_config`."""
        if not isinstance(config, ScenarioConfig):
            raise TypeError(f"config must be ScenarioConfig, got {type(config).__name__}")
        self._config = config
        self.inspector.set_config(config)
        if hasattr(self, "replay_panel"):
            self.replay_panel.set_config(config)
        if hasattr(self, "experiments_panel"):
            self.experiments_panel.set_config(config)
        self._scenario_label_var.set(f"Сценарий: {config.name}")
        return self.refresh_validation()

    def refresh_validation(self) -> ValidationResult:
        """Run `validate_config` on current config, update panel, and toggle `run_button`."""
        result = validate_config(self._config)
        self._validation_result = result
        self.validator_panel.set_result(result)
        self._scenario_label_var.set(f"Сценарий: {self._config.name}")
        self._redraw_pipeline_stub()

        if result.is_valid:
            self.run_button.configure(state="normal")
        else:
            self.run_button.configure(state="disabled")
        return result

    def reset_default_ozon(self) -> ValidationResult:
        """Reset active configuration to `ScenarioConfig.default_ozon()`."""
        res = self.load_config(ScenarioConfig.default_ozon())
        self._status_var.set("Конфигурация сброшена к базовому сценарию Ozon.")
        return res

    def open_json(self, path: str | Path | None = None) -> ScenarioConfig | None:
        """Load `ScenarioConfig` from JSON file path (or interactive dialog when None)."""
        interactive = path is None
        target: str | Path | None = path
        if target is None:
            chosen = filedialog.askopenfilename(
                parent=self,
                title="Открыть конфигурацию ScenarioConfig (JSON)",
                filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
            )
            if not chosen:
                return None
            target = chosen
        try:
            loaded = ScenarioConfig.from_json(Path(target))
        except Exception as exc:
            if interactive:
                messagebox.showerror("Ошибка загрузки JSON", str(exc), parent=self)
                return None
            raise
        self.load_config(loaded)
        self._status_var.set(f"Загружен сценарий из {Path(target).name}")
        return loaded

    def save_json(
        self,
        path: str | Path | None = None,
        *,
        external_units: bool = True,
    ) -> Path | None:
        """Save current `ScenarioConfig` to JSON file path (or interactive dialog when None)."""
        interactive = path is None
        target: str | Path | None = path
        if target is None:
            chosen = filedialog.asksaveasfilename(
                parent=self,
                title="Сохранить конфигурацию ScenarioConfig (JSON)",
                defaultextension=".json",
                initialfile=f"{self._config.name}.json",
                filetypes=[("JSON files", "*.json"), ("All files", "*.*")],
            )
            if not chosen:
                return None
            target = chosen
        out_path = Path(target)
        try:
            self._config.to_json(out_path, external_units=external_units)
        except Exception as exc:
            if interactive:
                messagebox.showerror("Ошибка сохранения JSON", str(exc), parent=self)
                return None
            raise
        self._status_var.set(f"Сохранено в {out_path.name}")
        return out_path

    def _on_inspector_change(self, updated: ScenarioConfig) -> None:
        self._config = updated
        if hasattr(self, "replay_panel"):
            self.replay_panel.set_config(updated)
        if hasattr(self, "experiments_panel"):
            self.experiments_panel.set_config(updated)
        res = self.refresh_validation()
        if res.is_valid:
            self._status_var.set(
                f"Изменения применены (ρ_mean={res.rho_mean:.3f}, предупреждений: {len(res.warnings)})."
            )
        else:
            self._status_var.set(
                f"Обнаружены ошибки конфигурации ({len(res.errors)}): запуск заблокирован."
            )

    def _handle_run_clicked(self) -> None:
        res = self.refresh_validation()
        if not res.is_valid:
            self._status_var.set("Запуск заблокирован: исправьте ошибки валидации.")
            return
        if self._on_run is not None:
            self._on_run(self._config, res)
            return
        self._status_var.set(
            f"Проверка пройдена: ошибок нет, ρ_mean={res.rho_mean:.3f}, "
            f"запас Литтла={res.flow_balance.expected_little_stock:.1f}/{res.flow_balance.shelf_capacity_K_s}."
        )

    def _redraw_pipeline_stub(self) -> None:
        if hasattr(self, "pipeline_view"):
            self.pipeline_view.set_config(self._config)


class PVZApp(tk.Tk):
    """Top-level Tkinter window hosting `PVZMainWindow` and the application menu."""

    def __init__(
        self,
        config: ScenarioConfig | None = None,
        *,
        on_run: Callable[[ScenarioConfig, ValidationResult], None] | None = None,
    ) -> None:
        super().__init__()
        self.title("PVZSim — Имитационная модель ПВЗ (Ozon)")
        self.geometry("1280x820")
        self.minsize(980, 660)

        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        self.main_window = PVZMainWindow(self, config=config, on_run=on_run)
        self.main_window.grid(row=0, column=0, sticky="nsew")

        self._build_menu()

    def _build_menu(self) -> None:
        menubar = tk.Menu(self)
        file_menu = tk.Menu(menubar, tearoff=False)
        file_menu.add_command(label="Открыть JSON...", command=lambda: self.open_json())
        file_menu.add_command(label="Сохранить JSON...", command=lambda: self.save_json())
        file_menu.add_separator()
        file_menu.add_command(label="Сбросить в базовый Озон", command=self.reset_default_ozon)
        file_menu.add_separator()
        file_menu.add_command(label="Выход", command=self.destroy)
        menubar.add_cascade(label="Файл", menu=file_menu)
        self.configure(menu=menubar)

    @property
    def config(self) -> ScenarioConfig:
        return self.main_window.config

    @property
    def validation_result(self) -> ValidationResult:
        return self.main_window.validation_result

    @property
    def run_button(self) -> ttk.Button:
        return self.main_window.run_button

    @property
    def inspector(self) -> ConfigInspector:
        return self.main_window.inspector

    @property
    def validator_panel(self) -> ValidatorPanel:
        return self.main_window.validator_panel

    @property
    def notebook(self) -> ttk.Notebook:
        return self.main_window.notebook

    @property
    def tab_model(self) -> ttk.Frame:
        return self.main_window.tab_model

    @property
    def tab_replay(self) -> ttk.Frame:
        return self.main_window.tab_replay

    @property
    def tab_experiments(self) -> ttk.Frame:
        return self.main_window.tab_experiments

    @property
    def pipeline_container(self) -> ttk.LabelFrame:
        return self.main_window.pipeline_container

    @property
    def pipeline_canvas(self) -> tk.Canvas:
        return self.main_window.pipeline_canvas

    @property
    def pipeline_view(self) -> PipelineView:
        return self.main_window.pipeline_view

    @property
    def replay_panel(self) -> ReplayPanel:
        return self.main_window.replay_panel

    @property
    def experiments_panel(self) -> ExperimentsPanel:
        return self.main_window.experiments_panel

    @property
    def replay_container(self) -> ttk.Frame:
        return self.main_window.replay_container

    @property
    def experiments_container(self) -> ttk.Frame:
        return self.main_window.experiments_container

    @property
    def section_tree(self) -> ttk.Treeview:
        return self.main_window.section_tree

    def load_config(self, config: ScenarioConfig) -> ValidationResult:
        return self.main_window.load_config(config)

    def open_json(self, path: str | Path | None = None) -> ScenarioConfig | None:
        return self.main_window.open_json(path)

    def save_json(
        self,
        path: str | Path | None = None,
        *,
        external_units: bool = True,
    ) -> Path | None:
        return self.main_window.save_json(path, external_units=external_units)

    def reset_default_ozon(self) -> ValidationResult:
        return self.main_window.reset_default_ozon()

    def refresh_validation(self) -> ValidationResult:
        return self.main_window.refresh_validation()

    def select_section(self, section: str, sub_key: str | None = None) -> None:
        self.main_window.select_section(section, sub_key=sub_key)


def launch_app(config: ScenarioConfig | None = None) -> None:
    """Create and run the `PVZApp` Tkinter main loop."""
    app = PVZApp(config=config)
    app.mainloop()


__all__ = [
    "PVZApp",
    "PVZMainWindow",
    "ValidatorPanel",
    "launch_app",
]
