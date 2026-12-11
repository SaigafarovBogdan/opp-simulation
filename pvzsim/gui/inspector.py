"""Scrollable scenario settings with typed fields and transactional draft validation."""

from __future__ import annotations

import copy
import math
import tkinter as tk
from collections.abc import Callable, Mapping
from dataclasses import Field, fields
from tkinter import ttk
from typing import Any

from pvzsim.gui.widgets import DistributionEditor, PriorityTable, RateCurveEditor, ShiftGantt
from pvzsim.gui.widgets._draft import Draft, number_text, parse_integer, parse_number
from pvzsim.gui.widgets._layout import error_label, note_label, wrap_label
from pvzsim.gui.widgets.structured_tables import FlightTableEditor, ValueTable
from pvzsim.model.config import (
    ArrivalsConfig, CustomerConfig, DistConfig, GeneralConfig, LogisticsConfig, OperationsConfig,
    SECONDS_PER_DAY, SECONDS_PER_HOUR, SECONDS_PER_MINUTE, ScenarioConfig,
)
from pvzsim.model.validator import validate_fields

SECTION_LABELS = {
    "general": "Сценарий", "arrivals": "Потоки", "operations": "Операции",
    "staff": "Персонал", "logistics": "Склад и рейсы", "customer": "Клиенты",
}

_TIME_SCALES = {
    "sec": 1.0, "s": 1.0, "min": SECONDS_PER_MINUTE, "hour": SECONDS_PER_HOUR,
    "hours": SECONDS_PER_HOUR, "day": SECONDS_PER_DAY, "days": SECONDS_PER_DAY,
}
_RATE_SCALES = {
    "1/sec": 1.0, "1/s": 1.0, "1/min": 1.0 / SECONDS_PER_MINUTE,
    "1/hour": 1.0 / SECONDS_PER_HOUR, "1/day": 1.0 / SECONDS_PER_DAY,
}
_UNIT_NAMES = {
    "sec": "с", "min": "мин", "hour": "ч", "days": "сут.", "customers": "чел.",
    "parcels": "посылок", "fraction": "доля 0–1", "multiplier": "×",
}
_CHOICE_LABELS = {
    "informed": "По времени прибытия", "uninformed": "По терпению клиента",
    "split_pickup": "Выдать готовое", "wait_all": "Ждать весь заказ", "leave_all": "Уйти без заказа",
    "BLOCK": "Ждать места", "PARTIAL": "Разместить часть", "OVERFLOW_ZONE": "Использовать резерв",
    "scan": "После сканирования", "shelve": "После размещения", "empty": "Пустой склад",
    "little": "По закону Литтла", "fixed": "Заданное число",
}
_FIELD_LABELS = {
    "K_q": "Вместимость очереди", "balk_gamma": "Показатель ухода γ",
    "eta_max_wait_sec": "Лимит ожидания поставки", "p_notready": "Доля неготовых заказов (A)",
    "K_s": "Ёмкость полок", "K_ret": "Ёмкость зоны возвратов", "return_uses_shelf": "Возвраты занимают полки",
    "k_ovf": "Замедление поиска в резерве", "search_beta": "Влияние заполненности β",
    "T_store_sec": "Срок хранения", "notify_at": "Момент уведомления",
}
_FIELD_NOTES = {
    "balk_gamma": "Вероятность уйти при виде очереди: (длина / вместимость)ᵞ.",
    "eta_max_wait_sec": "При выборе по времени прибытия клиент ждёт не дольше этого срока.",
    "partial_policy": "Поведение клиента, когда готова только часть заказа.",
    "p_notready": "В режиме A готовность задаётся вероятностью, а не рейсами и складом.",
    "overflow_policy": "Действие, когда на полках не хватает места.",
    "search_beta": "Поиск замедляется на заполненных полках: 1 + β·ln(1 + число посылок).",
    "notify_at": "Определяет, когда клиент получает уведомление о готовности.",
    "hot_pick": "Разрешает выдачу посылки из неразобранной партии.",
    "k_ovf": "Действует, если переполнение отправляет посылку в резерв.",
    "initial_stock_count": "Действует при выборе начального запаса «Заданное число».",
}
_B_OPERATIONS = {"unload", "scan", "shelve", "outbound_prep", "admin"}
_RATE_FIELDS = ("breaks_sec", "rates_visit_per_sec", "rates_order_per_sec", "cox_cv", "return_only_share", "p_early_visit")
_SHIFT_FIELDS = ("employees", "c_fitting", "lock_staff_on_fitting")
_PRIORITY_FIELDS = ("dispatch_policy", "aging_alpha", "class_priorities")


def internal_to_display(value: float, unit: str, display_unit: str | None = None) -> float:
    """Convert an internal numeric value from `unit` to `display_unit`."""
    target = display_unit or unit
    for scales in (_TIME_SCALES, _RATE_SCALES):
        if target != unit and unit in scales and target in scales:
            return float(value) * scales[unit] / scales[target]
    return float(value)


def display_to_internal(value: float, unit: str, display_unit: str | None = None) -> float:
    """Convert a displayed numeric value back to the model's unit."""
    return internal_to_display(value, display_unit or unit, unit)


class _ScrollableFrame(ttk.Frame):
    """Page viewport; input widgets keep keyboard focus when scrolled into view."""

    def __init__(self, master: tk.Misc) -> None:
        super().__init__(master)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self._canvas = tk.Canvas(
            self, width=418, height=340, highlightthickness=0, borderwidth=0,
            background=ttk.Style(self).lookup("TFrame", "background"),
        )
        self._canvas.grid(row=0, column=0, sticky="nsew")
        vbar = ttk.Scrollbar(self, orient="vertical", command=self._canvas.yview)
        vbar.grid(row=0, column=1, sticky="ns")
        self._canvas.configure(yscrollcommand=vbar.set)
        self.inner = ttk.Frame(self._canvas, padding=(0, 4, 8, 8))
        self._window_id = self._canvas.create_window(0, 0, window=self.inner, anchor="nw")

        self.inner.bind("<Configure>", self._on_inner_configure)
        self._canvas.bind("<Configure>", self._on_canvas_configure)
        self._windowing_system = self.tk.call("tk", "windowingsystem")
        for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.bind(sequence, self._on_wheel)
        self.bind("<FocusIn>", self._on_focus_in)

    def bind_children(self) -> None:
        tag = str(self)
        children = self.winfo_children()
        while children:
            widget = children.pop()
            widget_tag, *other_tags = widget.bindtags()
            if tag not in other_tags:
                widget.bindtags((widget_tag, tag, *other_tags))
            children.extend(widget.winfo_children())

    def _on_inner_configure(self, _event: tk.Event) -> None:
        self._canvas.configure(scrollregion=self._canvas.bbox(self._window_id))
        self.bind_children()

    def _on_canvas_configure(self, event: tk.Event) -> None:
        self._canvas.itemconfigure(self._window_id, width=max(1, event.width))

    def _on_wheel(self, event: tk.Event) -> str | None:
        if event.num in (4, 5):
            units = -1 if event.num == 4 else 1
        elif event.delta:
            steps = abs(event.delta) if self._windowing_system == "aqua" else abs(event.delta) // 120
            units = max(1, steps) * (-1 if event.delta > 0 else 1)
        else:
            return None
        if isinstance(event.widget, ttk.Treeview):
            top, bottom = event.widget.yview()
            if (units < 0 and top > 0) or (units > 0 and bottom < 1):
                return None
        self._canvas.yview_scroll(units, "units")
        return "break"

    def _on_focus_in(self, event: tk.Event) -> None:
        if isinstance(event.widget, (ttk.Entry, ttk.Button, ttk.Checkbutton, ttk.Treeview)):
            self.reveal(event.widget)

    def reveal(self, widget: tk.Misc) -> None:
        if widget in (self, self._canvas) or not widget.winfo_ismapped():
            return
        bounds = self._canvas.bbox(self._window_id)
        height = self._canvas.winfo_height()
        if bounds is None or bounds[3] <= height:
            return
        top = widget.winfo_rooty() - self._canvas.winfo_rooty()
        bottom = top + widget.winfo_height()
        if top >= 0 and bottom <= height:
            return
        offset = top if top < 0 or widget.winfo_height() > height else bottom - height
        self._canvas.yview_moveto((self._canvas.canvasy(0) + offset) / bounds[3])


class _AutoFormSection(ttk.Frame):
    """Scalar fields derived from dataclass metadata with one error per field."""

    def __init__(
        self, master: tk.Misc, target_cls: type[Any], *, skip_fields: set[str] | None = None,
        on_commit: Callable[[str, Any], None] | None = None, include_scenario_name: bool = False,
    ) -> None:
        super().__init__(master, padding=4)
        self._on_commit = on_commit
        self.vars: dict[str, tk.Variable] = {}
        self.widgets: dict[str, ttk.Widget] = {}
        self._fields = {"name": ScenarioConfig.__dataclass_fields__["name"]} if include_scenario_name else {}
        self._fields.update((f.name, f) for f in fields(target_cls) if f.name not in (skip_fields or ()))
        self._drafts: dict[str, Draft] = {}
        self._errors: dict[str, tk.StringVar] = {}
        self._error_labels: dict[str, ttk.Label] = {}
        self._containers: dict[str, ttk.Frame] = {}
        for field in self._fields.values():
            self._add_field(field)

    def _add_field(self, field: Field[Any]) -> None:
        name, meta = field.name, field.metadata
        frame = self._containers[name] = ttk.Frame(self)
        frame.pack(fill="x", pady=(0, 10))
        frame.columnconfigure(0, weight=3, uniform="scalar")
        frame.columnconfigure(1, weight=2, uniform="scalar")
        label = _FIELD_LABELS.get(name, str(meta["label"]))
        unit = _UNIT_NAMES.get(meta.get("display_unit"))
        if unit:
            label = f"{label}, {unit}"
        var: tk.Variable
        choices = meta.get("choices")
        next_row = 1
        if meta["unit"] == "bool":
            var = tk.BooleanVar(self)
            widget = ttk.Checkbutton(frame, variable=var, text=label, command=lambda: self._commit_field(name))
            widget.grid(row=0, column=0, columnspan=2, sticky="w")
        else:
            title = ttk.Label(frame, text=label, wraplength=175)
            title.grid(row=0, column=0, columnspan=2 if choices else 1, sticky="ew", padx=(0, 8))
            wrap_label(title)
            var = tk.StringVar(self)
            if choices:
                labels = tuple(_CHOICE_LABELS.get(choice, choice) for choice in choices)
                widget = ttk.Combobox(frame, textvariable=var, values=labels, width=10, state="readonly")
                widget.bind("<<ComboboxSelected>>", lambda _e: self._commit_field(name))
                widget.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(2, 0))
                next_row = 2
            else:
                font = "TkDefaultFont" if meta["unit"] == "str" else "TkFixedFont"
                widget = ttk.Entry(frame, textvariable=var, width=10, font=font)
                widget.bind("<Return>", lambda _e: self._commit_field(name))
                widget.bind("<FocusOut>", lambda _e: self._commit_field(name))
                widget.grid(row=0, column=1, sticky="ew")
        self.vars[name] = var
        self.widgets[name] = widget
        self._drafts[name] = Draft(var)
        note = _FIELD_NOTES.get(name, meta.get("description", ""))
        if note:
            note_label(frame, note).grid(row=next_row, column=0, columnspan=2, sticky="ew", pady=(2, 0))
        error = self._errors[name] = tk.StringVar(self)
        self._error_labels[name] = error_label(frame, error, row=next_row + 1, column=0, columnspan=2)

    def _format_value(self, name: str, value: Any) -> Any:
        field = self._fields[name]
        meta = field.metadata
        if meta.get("choices"):
            return _CHOICE_LABELS.get(value, value)
        if meta["unit"] == "bool":
            return bool(value)
        if field.type in ("int", int, "str", str):
            return str(value)
        return number_text(internal_to_display(value, meta["unit"], meta.get("display_unit")))

    def load_from_object(
        self, obj: Any, *, preserve_pending: bool = False, scenario_name: str | None = None
    ) -> None:
        for name in self.vars:
            value = scenario_name if name == "name" else getattr(obj, name)
            self.load_field(name, value, preserve_pending=preserve_pending)

    def load_field(self, name: str, val: Any, *, preserve_pending: bool = False) -> None:
        self._drafts[name].load((self._format_value(name, val),), preserve_pending=preserve_pending)
        if not self._drafts[name].changed():
            self._clear_error(name)

    def show_error(self, name: str, message: str) -> ttk.Label:
        self._errors[name].set(message)
        self.widgets[name].state(["invalid"])
        return self._error_labels[name]

    def _clear_error(self, name: str) -> None:
        self._errors[name].set("")
        self.widgets[name].state(["!invalid"])

    def parse_display_value(self, name: str, raw: Any, *, check_bounds: bool = True) -> Any:
        return _parse_scalar(self._fields[name], raw, check_bounds=check_bounds)

    def _read_field(self, name: str) -> Any:
        try:
            value = self.parse_display_value(name, self.vars[name].get())
        except ValueError as exc:
            self.show_error(name, str(exc))
            raise
        self._clear_error(name)
        return value

    def first_error(self) -> ttk.Label | None:
        return next((self._error_labels[name] for name, error in self._errors.items() if error.get()), None)

    def _commit_field(self, name: str) -> None:
        if not self._drafts[name].changed():
            self._clear_error(name)
            return
        try:
            val = self._read_field(name)
        except ValueError:
            return
        self._drafts[name].accept()
        if self._on_commit is not None:
            self._on_commit(name, val)

    def has_pending_changes(self) -> bool:
        return any(draft.changed() for draft in self._drafts.values())

    def read_pending(self, target: Any, *, scenario: ScenarioConfig) -> None:
        for name, draft in self._drafts.items():
            self._clear_error(name)
            if draft.changed():
                setattr(scenario if name == "name" else target, name, self._read_field(name))

    def accept(self) -> None:
        for draft in self._drafts.values():
            draft.accept()


def _parse_scalar(field: Field[Any], raw: Any, *, check_bounds: bool = True) -> Any:
    name, meta = field.name, field.metadata
    label = _FIELD_LABELS.get(name, str(meta.get("label", name)))
    unit = meta.get("unit", "")
    display_unit = meta.get("display_unit")
    if unit == "bool":
        text = str(raw).lower()
        if text in {"1", "true", "yes", "да"}:
            return True
        if text in {"0", "false", "no", "нет"}:
            return False
        raise ValueError(f"«{label}»: выберите да или нет.")
    if choices := meta.get("choices"):
        for choice in choices:
            if raw in (choice, _CHOICE_LABELS.get(choice, choice)):
                return choice
        raise ValueError(f"«{label}»: выберите значение из списка.")
    if field.type in ("str", str):
        return str(raw)
    if field.type in ("int", int):
        value = parse_integer(raw, label)
    elif name == "balk_gamma" and str(raw).strip().lower() in {"inf", "+inf", "infinity", "+infinity", "∞"}:
        value = math.inf
    else:
        value = display_to_internal(parse_number(raw, label), unit, display_unit)
        if not math.isfinite(value):
            raise ValueError(f"«{label}»: значение слишком велико.")
    if check_bounds:
        lo, hi = meta.get("min_val"), meta.get("max_val")
        if name == "horizon_days":
            if value <= 0:
                raise ValueError(f"«{label}»: введите значение больше нуля.")
            return value
        if lo is not None and value < lo:
            bound = number_text(internal_to_display(lo, unit, display_unit))
            raise ValueError(f"«{label}»: значение должно быть не меньше {bound}.")
        if hi is not None and value > hi:
            bound = number_text(internal_to_display(hi, unit, display_unit))
            raise ValueError(f"«{label}»: значение должно быть не больше {bound}.")
    return value


class ConfigInspector(ttk.Frame):
    """Edit settings independently of the scenario header and run controls."""

    def __init__(
        self, master: tk.Misc, config: ScenarioConfig | None = None, *,
        on_change: Callable[[ScenarioConfig], None] | None = None,
    ) -> None:
        super().__init__(master, padding=8)
        self._config = config if config is not None else ScenarioConfig.default_ozon()
        self._on_change = on_change
        self._current_section = "general"
        self._current_sub_key: str | None = None
        self._preferred_operation = self._selected_operation = OperationsConfig._FIELD_NAMES[0]
        self.section_frames: dict[str, ttk.Frame] = {}
        self.auto_forms: dict[str, _AutoFormSection] = {}
        self.dist_editors: dict[str, DistributionEditor] = {}
        self._operation_editors: dict[str, DistributionEditor] = {}
        self.arrival_tables: dict[str, ValueTable] = {}
        self._scroll_views: list[_ScrollableFrame] = []
        self._notebooks: dict[str, ttk.Notebook] = {}
        self._tabs: dict[str, dict[str | None, _ScrollableFrame]] = {}
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        nav = ttk.Frame(self)
        nav.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        nav.columnconfigure((0, 1, 2), weight=1, uniform="section")
        self.section_buttons: dict[str, ttk.Button] = {}
        for index, (section, label) in enumerate(SECTION_LABELS.items()):
            button = self.section_buttons[section] = ttk.Button(
                nav, text=label, width=1, style="Tab.TButton", command=lambda sec=section: self.select_section(sec)
            )
            button.grid(row=index // 3, column=index % 3, sticky="ew", padx=2, pady=2)
        self._container = ttk.Frame(self)
        self._container.grid(row=1, column=0, sticky="nsew")

        self._build_general()
        self._build_arrivals()
        self._build_operations()
        self._build_staff()
        self._build_logistics()
        self._build_customer()
        self.set_config(self._config, discard_pending=True)
        self.select_section("general")

    @property
    def config(self) -> ScenarioConfig:
        return self._config

    @property
    def current_section(self) -> str:
        return self._current_section

    @property
    def current_sub_key(self) -> str | None:
        return self._current_sub_key

    @property
    def _mode_b(self) -> bool:
        return self._config.general.mode == "endogenous_B"

    def _scroll(self, master: tk.Misc) -> _ScrollableFrame:
        page = _ScrollableFrame(master)
        self._scroll_views.append(page)
        return page

    def _new_section(self, section: str) -> ttk.Frame:
        root = self.section_frames[section] = ttk.Frame(self._container)
        return root

    def _single_page(self, section: str) -> ttk.Frame:
        page = self._scroll(self._new_section(section))
        page.pack(fill="both", expand=True)
        return page.inner

    def _tabbed_pages(self, section: str, tabs: tuple[tuple[str | None, str], ...]) -> dict[str | None, ttk.Frame]:
        root = self._new_section(section)
        nb = self._notebooks[section] = ttk.Notebook(root, style="Inspector.TNotebook")
        nb.pack(fill="both", expand=True)
        self._tabs[section] = {}
        for key, label in tabs:
            page = self._tabs[section][key] = self._scroll(nb)
            nb.add(page, text=label)
        nb.bind("<<NotebookTabChanged>>", lambda _e: self._on_tab_changed(section))
        return {key: page.inner for key, page in self._tabs[section].items()}

    def _on_tab_changed(self, section: str) -> None:
        if section == self._current_section:
            selected = self._notebooks[section].select()
            for key, page in self._tabs[section].items():
                if str(page) == selected:
                    self._current_sub_key = key
                    break

    @staticmethod
    def _heading(master: ttk.Frame, title: str, description: str = "") -> None:
        label = ttk.Label(master, text=title, style="Title.TLabel", wraplength=280)
        label.pack(fill="x", padx=4, pady=(4, 2))
        wrap_label(label)
        if description:
            note_label(master, description).pack(fill="x", padx=4, pady=(0, 4))

    def _auto_form(self, page: ttk.Frame, section: str, cls: type[Any], skip: set[str]) -> _AutoFormSection:
        form = self.auto_forms[section] = _AutoFormSection(
            page, cls, skip_fields=skip, include_scenario_name=section == "general",
            on_commit=lambda fn, val: self._update_field(section, fn, val),
        )
        form.pack(fill="x")
        return form

    def _build_general(self) -> None:
        page = self._single_page("general")
        self._heading(page, "Сценарий", "Режим A/B выбирается в общем хедере.")
        self._auto_form(page, "general", GeneralConfig, {"mode"})
        self._general_note = tk.StringVar(self)
        note_label(page, textvariable=self._general_note).pack(fill="x", padx=4, pady=(8, 4))
        note_label(page, "Выберите раздел выше или нажмите узел схемы, чтобы открыть его настройки.").pack(
            fill="x", padx=4, pady=(4, 8)
        )
        errors = ttk.Frame(page)
        errors.pack(fill="x", padx=4)
        errors.columnconfigure(0, weight=1)
        self._general_error = tk.StringVar(self)
        self._general_error_label = error_label(errors, self._general_error, row=0, column=0)

    def _build_arrivals(self) -> None:
        page = self._single_page("arrivals")
        self._heading(page, "Профиль потоков")
        self.rate_curve_editor = RateCurveEditor(page, self._config, on_change=self._on_rate_change)
        self.rate_curve_editor.pack(fill="x")
        specs = {
            "weekday_mults": ("Дни недели", "Множители базовой интенсивности. 1 — без изменений.", "День", None, ("Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс")),
            "promo_mults": ("Промо по дням", "Множители интенсивности по дням прогона. Список повторяется циклически.", "День", None, ()),
            "parcels_per_order_pmf": ("Посылок в заказе", "Вероятность каждого размера заказа. Сумма вероятностей равна 1.", "Посылок", 1, ()),
            "visit_lag_days_pmf": ("Задержка визита (B)", "Дни от уведомления до визита. Сумма вероятностей равна 1.", "Дней", 0, ()),
        }
        self._auto_form(page, "arrivals", ArrivalsConfig, {*_RATE_FIELDS, *specs})
        for field, (title, desc, key_label, min_key, row_labels) in specs.items():
            table = self.arrival_tables[field] = ValueTable(
                page, title=title, note=desc, key_label=key_label, min_key=min_key, row_labels=row_labels
            )
            table.pack(fill="x", pady=(0, 8))

    def _build_operations(self) -> None:
        page = self._single_page("operations")
        self._heading(page, "Длительность операции")
        self._op_labels = {name: str(OperationsConfig.__dataclass_fields__[name].metadata["label"])
                           for name in OperationsConfig._FIELD_NAMES}
        self._op_var = tk.StringVar(self)
        self.operation_combo = ttk.Combobox(page, textvariable=self._op_var, state="readonly", width=18)
        self.operation_combo.pack(fill="x", padx=4, pady=(4, 4))
        self.operation_combo.bind("<<ComboboxSelected>>", self._on_operation_selected)
        self._ops_notice = tk.StringVar(self)
        self._ops_error = tk.StringVar(self)
        note_label(page, textvariable=self._ops_notice).pack(fill="x", padx=4)
        errors = ttk.Frame(page)
        errors.pack(fill="x", padx=4)
        errors.columnconfigure(0, weight=1)
        self._ops_error_label = error_label(errors, self._ops_error, row=0, column=0)
        self._ops_content = ttk.Frame(page)
        self._ops_content.pack(fill="x")

    def _get_operation_editor(self, key: str) -> DistributionEditor:
        if key not in self._operation_editors:
            description = str(OperationsConfig.__dataclass_fields__[key].metadata["description"])
            self._operation_editors[key] = DistributionEditor(
                self._ops_content, getattr(self._config.operations, key), title=description,
                on_change=lambda cfg, name=key: self._update_field("operations", name, cfg),
            )
        return self._operation_editors[key]

    def _show_operation(self) -> None:
        key = self._preferred_operation
        if not self._mode_b and key in _B_OPERATIONS:
            key = "identify"
        previous = self._operation_editors.get(self._selected_operation)
        if previous is not None and self._selected_operation != key:
            previous.pack_forget()
        self._selected_operation = key
        self._op_var.set(self._op_labels[key])
        self.operation_editor = self.dist_editors["operations"] = self._get_operation_editor(key)
        self.operation_editor.pack(fill="x")

    def _on_operation_selected(self, _event: tk.Event) -> None:
        label = self._op_var.get()
        for key, text in self._op_labels.items():
            if label == text:
                self.select_section("operations", key)
                break

    def _build_staff(self) -> None:
        pages = self._tabbed_pages("staff", (("shifts", "Смены"), ("priorities", "Приоритеты")))
        self._staff_nb = self._notebooks["staff"]
        self._heading(pages["shifts"], "Покрытие сменами")
        self.shift_gantt = ShiftGantt(pages["shifts"], self._config, on_change=self._on_shift_change)
        self.shift_gantt.pack(fill="x")
        self._heading(pages["priorities"], "Очередь задач")
        self.priority_table = PriorityTable(
            pages["priorities"], self._config.staff, on_change=lambda cfg: self._copy_fields("staff", cfg, _PRIORITY_FIELDS)
        )
        self.priority_table.pack(fill="x")

    def _build_logistics(self) -> None:
        pages = self._tabbed_pages("logistics", ((None, "Склад"), ("flights", "Рейсы"), ("delay_dist", "Задержка")))
        self._logistics_nb = self._notebooks["logistics"]
        self._logistics_inactive = self._scroll(self.section_frames["logistics"])
        inactive = self._logistics_inactive.inner
        self._heading(inactive, "Склад и рейсы выключены", "Режим A не моделирует склад и поставки. Настройки сохраняются для режима B.")
        errors = ttk.Frame(inactive)
        errors.pack(fill="x", padx=4)
        errors.columnconfigure(0, weight=1)
        self._logistics_mode_error = tk.StringVar(self)
        self._logistics_mode_error_label = error_label(errors, self._logistics_mode_error, row=0, column=0)

        self._heading(pages[None], "Параметры склада")
        self._auto_form(pages[None], "logistics", LogisticsConfig, {"flights", "delay_dist"})
        self._heading(pages["flights"], "План рейсов")
        self.flight_table = FlightTableEditor(
            pages["flights"], self._config.logistics.flights,
            on_change=lambda values: self._update_field("logistics", "flights", values),
        )
        self.flight_table.pack(fill="x")
        self._add_distribution(pages["delay_dist"], "logistics", "delay_dist", "Задержка рейса")

    def _build_customer(self) -> None:
        pages = self._tabbed_pages("customer", ((None, "Поведение"), ("queue_patience", "Очередь"), ("delivery_patience", "Доставка")))
        self._customer_nb = self._notebooks["customer"]
        self._heading(pages[None], "Поведение клиентов")
        self._auto_form(pages[None], "customer", CustomerConfig, {"queue_patience", "delivery_patience"})
        self._add_distribution(pages["queue_patience"], "customer", "queue_patience", "Терпение в очереди")
        self._add_distribution(pages["delivery_patience"], "customer", "delivery_patience", "Терпение при ожидании доставки")

    def _add_distribution(self, page: ttk.Frame, section: str, key: str, title: str) -> None:
        self._heading(page, title)
        editor = self.dist_editors[key] = DistributionEditor(
            page, getattr(getattr(self._config, section), key),
            on_change=lambda cfg: self._update_field(section, key, cfg),
        )
        editor.pack(fill="x")

    def _update_mode(self) -> None:
        mode = self._config.general.mode
        self._general_note.set(
            "Режим B: готовность зависит от поставок, приёмки и полок."
            if self._mode_b else "Режим A: готовность задаётся вероятностью. Склад и рейсы не моделируются."
        )
        self._ops_notice.set("" if self._mode_b else "Складские операции доступны в режиме B.")
        if self._mode_b:
            self._logistics_inactive.pack_forget()
            self._logistics_nb.pack(fill="both", expand=True)
        else:
            self._logistics_nb.pack_forget()
            self._logistics_inactive.pack(fill="both", expand=True)
        self.operation_combo.configure(values=tuple(
            label for key, label in self._op_labels.items() if self._mode_b or key not in _B_OPERATIONS
        ))
        self._show_operation()
        self.priority_table.set_mode(mode)
        self.arrival_tables["visit_lag_days_pmf"].set_enabled(self._mode_b)
        self.auto_forms["arrivals"].widgets["p_notready"].state(["disabled"] if self._mode_b else ["!disabled"])

    def set_config(self, config: ScenarioConfig, *, discard_pending: bool = False) -> None:
        """Refresh clean fields; pass `discard_pending=True` after explicit scenario replacement."""
        if not isinstance(config, ScenarioConfig):
            raise TypeError(f"config must be ScenarioConfig, got {type(config).__name__}")
        self._config = config
        preserve = not discard_pending
        for section, form in self.auto_forms.items():
            form.load_from_object(getattr(config, section), preserve_pending=preserve, scenario_name=config.name)
        for key, table in self.arrival_tables.items():
            table.set_values(getattr(config.arrivals, key), preserve_pending=preserve)
        for section, key, editor in self._distributions():
            editor.set_config(getattr(getattr(config, section), key), preserve_pending=preserve)
        self.flight_table.set_flights(config.logistics.flights, preserve_pending=preserve)
        self.rate_curve_editor.set_config(config, preserve_pending=preserve)
        self.shift_gantt.set_config(config, preserve_pending=preserve)
        self.priority_table.set_config(config.staff, preserve_pending=preserve)
        self._general_error.set("")
        self._ops_error.set("")
        self._logistics_mode_error.set("")
        self._update_mode()

    def select_section(self, section: str, sub_key: str | None = None) -> None:
        """Select a section or jump to an operation/editor from the graph."""
        if section not in self.section_frames:
            raise ValueError(f"Unknown section {section!r}; expected one of {sorted(self.section_frames)}")
        if self._current_section != section:
            self.section_frames[self._current_section].pack_forget()
        self.section_frames[section].pack(fill="both", expand=True)
        self._current_section, self._current_sub_key = section, sub_key
        for name, button in self.section_buttons.items():
            button.configure(style="Active.Tab.TButton" if name == section else "Tab.TButton")
        if section == "operations":
            if sub_key in self._op_labels:
                self._preferred_operation = sub_key
            self._show_operation()
        elif section in self._notebooks:
            tabs = self._tabs[section]
            self._notebooks[section].select(tabs[sub_key] if sub_key in tabs else next(iter(tabs.values())))

    def _distributions(self):
        for key, editor in self._operation_editors.items():
            yield "operations", key, editor
        for key, section in (("queue_patience", "customer"), ("delivery_patience", "customer"), ("delay_dist", "logistics")):
            yield section, key, self.dist_editors[key]

    def _show_error(self, section: str, key: str | None, widget: tk.Misc | None, message: str) -> ValueError:
        self.select_section(section, key)
        if section == "logistics" and not self._mode_b:
            message = f"{message} Переключитесь в режим B, чтобы исправить настройки склада и рейсов."
            self._logistics_mode_error.set(message)
            widget = self._logistics_mode_error_label
        elif section == "operations" and not self._mode_b and key in _B_OPERATIONS:
            message = f"{self._op_labels[key]}: {message} Переключитесь в режим B для исправления."
            self._ops_error.set(message)
            widget = self._ops_error_label
        self.update_idletasks()
        if widget is not None:
            for page in self._scroll_views:
                if page.winfo_ismapped() and str(widget).startswith(f"{page.inner}."):
                    page.reveal(widget)
                    break
        return ValueError(f"{SECTION_LABELS[section]}: {message}")

    def _validate_scenario(self, config: ScenarioConfig) -> None:
        try:
            issues = validate_fields(config)
        except (ValueError, TypeError, ArithmeticError) as exc:
            self._general_error.set(str(exc))
            raise self._show_error("general", None, self._general_error_label, str(exc)) from exc
        issue = next((item for item in issues if item.level == "error"), None)
        if issue is not None:
            section, _, path = issue.field.partition(".")
            key = path.split(".")[0].split("[")[0]
            message = issue.message
            widget = None
            sub_key = None
            if section in self.auto_forms and key in self.auto_forms[section].widgets:
                widget = self.auto_forms[section].show_error(key, message)
            elif section == "operations" and key in self._op_labels:
                sub_key = key
                editor = self._get_operation_editor(key)
                editor.error_var.set(message)
                widget = editor.error_label
            elif key in self.dist_editors:
                sub_key = key
                editor = self.dist_editors[key]
                editor.error_var.set(message)
                widget = editor.error_label
            elif section == "arrivals":
                if key in self.arrival_tables:
                    table = self.arrival_tables[key]
                    table.error_var.set(message)
                    widget = table.error_label
                else:
                    self.rate_curve_editor.error_var.set(message)
                    widget = self.rate_curve_editor.error_label
            elif section == "staff":
                if key in _PRIORITY_FIELDS:
                    sub_key = "priorities"
                    self.priority_table.error_var.set(message)
                    widget = self.priority_table.error_label
                else:
                    sub_key = "shifts"
                    widget = self.shift_gantt.show_config_error(path, message)
            elif section == "logistics" and key == "flights":
                sub_key = "flights"
                self.flight_table._error_var.set(message)
                widget = self.flight_table.error_label
            else:
                section = "general"
                self._general_error.set(message)
                widget = self._general_error_label
            raise self._show_error(section, sub_key, widget, message)

    def has_pending_changes(self) -> bool:
        """Return whether a control differs from its last applied value."""
        return any(editor.has_pending_changes() for editor in (
            *self.auto_forms.values(), *self.arrival_tables.values(),
            *(editor for _, _, editor in self._distributions()),
            self.rate_curve_editor, self.shift_gantt, self.priority_table, self.flight_table,
        ))

    def commit_pending(self, *, validate: bool = True) -> ScenarioConfig:
        """Merge drafts or raise ValueError. Only mode switches may skip whole-scenario checks."""
        candidate = copy.deepcopy(self._config)
        for section, form in self.auto_forms.items():
            try:
                form.read_pending(getattr(candidate, section), scenario=candidate)
            except ValueError as exc:
                raise self._show_error(section, None, form.first_error(), str(exc)) from exc
        for field, table in self.arrival_tables.items():
            if table.has_pending_changes():
                try:
                    setattr(candidate.arrivals, field, table.read_values())
                except ValueError as exc:
                    raise self._show_error("arrivals", None, table.error_label, f"{table.title}: {exc}") from exc

        updated_distributions = []
        for section, key, editor in self._distributions():
            if editor.has_pending_changes():
                try:
                    dist = editor.get_config()
                except ValueError as exc:
                    raise self._show_error(section, key, editor.error_label, str(exc)) from exc
                setattr(getattr(candidate, section), key, dist)
                updated_distributions.append((editor, dist))

        try:
            self.rate_curve_editor.read_pending(candidate)
        except ValueError as exc:
            raise self._show_error("arrivals", None, self.rate_curve_editor.pending_error_widget, str(exc)) from exc
        try:
            self.shift_gantt.read_pending(candidate)
        except ValueError as exc:
            raise self._show_error("staff", "shifts", self.shift_gantt.pending_error_widget, str(exc)) from exc
        try:
            self.priority_table.read_pending(candidate.staff)
        except ValueError as exc:
            raise self._show_error("staff", "priorities", self.priority_table.error_label, str(exc)) from exc
        try:
            self.flight_table.read_pending()
        except ValueError as exc:
            raise self._show_error("logistics", "flights", self.flight_table.error_label, str(exc)) from exc

        if validate:
            self._validate_scenario(candidate)
        changed = candidate != self._config
        for field in fields(ScenarioConfig):
            value = getattr(candidate, field.name)
            if value != getattr(self._config, field.name):
                setattr(self._config, field.name, value)
        for form in self.auto_forms.values():
            form.accept()
        for table in self.arrival_tables.values():
            table.accept()
        for editor, dist in updated_distributions:
            editor.accept_config(dist)
        self.rate_curve_editor.accept_config(self._config)
        self.shift_gantt.accept_config(self._config)
        self.priority_table.accept_config(self._config.staff)
        self._general_error.set("")
        self._ops_error.set("")
        self._logistics_mode_error.set("")
        if changed:
            self._notify_change()
        return self._config

    def set_field_value(self, section: str, field_name: str, display_value: Any) -> None:
        """Set a committed value programmatically, using display units for scalar fields."""
        if section not in SECTION_LABELS:
            raise ValueError(f"Unknown section {section!r}")
        target = self._config if section == "general" and field_name == "name" else getattr(self._config, section)
        field = type(target).__dataclass_fields__.get(field_name)
        if field is None:
            raise ValueError(f"Section {section!r} has no field {field_name!r}")
        unit = field.metadata.get("unit")
        if unit == "DistConfig":
            if not isinstance(display_value, DistConfig):
                raise TypeError("display_value must be a DistConfig")
            value = copy.deepcopy(display_value)
        elif section == "arrivals" and field_name in self.arrival_tables:
            if unit == "pmf":
                pairs = display_value.items() if isinstance(display_value, Mapping) else (
                    pair.split(":", 1) for pair in str(display_value).replace(";", ",").split(",") if pair.strip()
                )
                value = {parse_integer(k, "Значение"): parse_number(v, "Вероятность") for k, v in pairs}
            else:
                values = (display_value.replace(";", ",").split(",") if isinstance(display_value, str) else display_value)
                value = [parse_number(v, "Множитель") for v in values]
        elif field_name in ("flights", "employees", "class_priorities", *_RATE_FIELDS[:3]):
            # Structured programmatic values retain model units.
            value = copy.deepcopy(display_value)
        else:
            value = _parse_scalar(field, display_value, check_bounds=False)

        setattr(target, field_name, value)
        form = self.auto_forms.get(section)
        if form is not None and field_name in form.vars:
            form.load_field(field_name, value)
        elif section == "general":
            self.rate_curve_editor.set_mode(self._config.general.mode)
            self._update_mode()
        elif unit == "DistConfig":
            editor = self._operation_editors.get(field_name) if section == "operations" else self.dist_editors[field_name]
            if editor is not None:
                editor.set_config(value)
        elif section == "arrivals":
            if field_name in self.arrival_tables:
                self.arrival_tables[field_name].set_values(value)
            else:
                self.rate_curve_editor.set_config(self._config, preserve_pending=True)
        elif section == "staff":
            if field_name in _SHIFT_FIELDS:
                self.shift_gantt.set_config(self._config, preserve_pending=True)
            else:
                self.priority_table.set_config(self._config.staff, preserve_pending=True)
        elif section == "logistics" and field_name == "flights":
            self.flight_table.set_flights(value, preserve_pending=True)
        self._notify_change()

    def _update_field(self, section: str, name: str, value: Any) -> None:
        target = self._config if section == "general" and name == "name" else getattr(self._config, section)
        if getattr(target, name) != value:
            setattr(target, name, value)
            self._notify_change()

    def _copy_fields(self, section: str, source: Any, names: tuple[str, ...]) -> None:
        target = getattr(self._config, section)
        changed = False
        for name in names:
            value = getattr(source, name)
            if getattr(target, name) != value:
                setattr(target, name, value)
                changed = True
        if changed:
            self._notify_change()

    def _on_rate_change(self, config: ScenarioConfig) -> None:
        self._copy_fields("arrivals", config.arrivals, _RATE_FIELDS)

    def _on_shift_change(self, config: ScenarioConfig) -> None:
        self._copy_fields("staff", config.staff, _SHIFT_FIELDS)

    def _notify_change(self) -> None:
        if self._on_change is not None:
            self._on_change(self._config)


__all__ = ["ConfigInspector", "FlightTableEditor", "SECTION_LABELS", "display_to_internal", "internal_to_display"]
