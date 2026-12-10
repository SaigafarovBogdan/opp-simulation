"""Auto-generated ScenarioConfig inspector with unit conversion and custom widgets."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import Field, fields
import tkinter as tk
from tkinter import ttk
from typing import Any

from pvzsim.gui.widgets import (
    DistributionEditor,
    PriorityTable,
    RateCurveEditor,
    ShiftGantt,
)
from pvzsim.gui.widgets._layout import wrap_label
from pvzsim.model.config import (
    ArrivalsConfig,
    CustomerConfig,
    DistConfig,
    FlightSchedule,
    GeneralConfig,
    LogisticsConfig,
    OperationsConfig,
    SECONDS_PER_DAY,
    SECONDS_PER_HOUR,
    SECONDS_PER_MINUTE,
    ScenarioConfig,
)

_TIME_UNIT_SCALES: dict[str, float] = {
    "sec": 1.0,
    "s": 1.0,
    "min": SECONDS_PER_MINUTE,
    "hour": SECONDS_PER_HOUR,
    "hours": SECONDS_PER_HOUR,
    "day": SECONDS_PER_DAY,
    "days": SECONDS_PER_DAY,
}

_RATE_UNIT_SCALES: dict[str, float] = {
    "1/sec": 1.0,
    "1/s": 1.0,
    "1/min": 1.0 / SECONDS_PER_MINUTE,
    "1/hour": 1.0 / SECONDS_PER_HOUR,
    "1/day": 1.0 / SECONDS_PER_DAY,
}

SECTION_LABELS: dict[str, str] = {
    "general": "Общие настройки",
    "arrivals": "Потоки прибытия",
    "operations": "Длительности операций",
    "customer": "Поведение клиентов",
    "staff": "Персонал и приоритеты",
    "logistics": "Логистика и склад",
}

_UNIT_DISPLAY_NAMES: dict[str, str] = {
    "sec": "сек",
    "s": "сек",
    "min": "мин",
    "hour": "ч",
    "hours": "ч",
    "day": "сут",
    "days": "сут",
    "1/sec": "1/сек",
    "1/min": "1/мин",
    "1/hour": "1/ч",
    "1/day": "1/сут",
    "customers": "чел.",
    "parcels": "посылок",
    "rooms": "кабинок",
    "fraction": "доля [0..1]",
    "dimensionless": "безразм.",
    "multiplier": "множит.",
    "pmf": "PMF",
    "enum": "выбор",
    "bool": "флаг",
    "str": "текст",
}


def internal_to_display(value: float, unit: str, display_unit: str | None = None) -> float:
    """Convert an internal numeric value from `unit` to `display_unit`."""
    target = display_unit or unit
    val = float(value)
    if target == unit:
        return val
    if unit in _TIME_UNIT_SCALES and target in _TIME_UNIT_SCALES:
        internal_sec = val * _TIME_UNIT_SCALES[unit]
        return internal_sec / _TIME_UNIT_SCALES[target]
    if unit in _RATE_UNIT_SCALES and target in _RATE_UNIT_SCALES:
        per_sec = val * _RATE_UNIT_SCALES[unit]
        return per_sec / _RATE_UNIT_SCALES[target]
    return val


def display_to_internal(value: float, unit: str, display_unit: str | None = None) -> float:
    """Convert a GUI display value from `display_unit` back to internal `unit`."""
    target = display_unit or unit
    val = float(value)
    if target == unit:
        return val
    if unit in _TIME_UNIT_SCALES and target in _TIME_UNIT_SCALES:
        internal_sec = val * _TIME_UNIT_SCALES[target]
        return internal_sec / _TIME_UNIT_SCALES[unit]
    if unit in _RATE_UNIT_SCALES and target in _RATE_UNIT_SCALES:
        per_sec = val * _RATE_UNIT_SCALES[target]
        return per_sec / _RATE_UNIT_SCALES[unit]
    return val


def _format_number(value: float) -> str:
    rounded = round(float(value), 9)
    if rounded.is_integer():
        return str(int(rounded))
    return f"{rounded:.6g}"


def _format_float_list(values: list[float]) -> str:
    return ", ".join(_format_number(v) for v in values)


def _parse_float_list(raw: Any) -> list[float]:
    if isinstance(raw, (list, tuple)):
        return [float(x) for x in raw]
    text = str(raw).strip()
    if not text:
        raise ValueError("Список не может быть пустым")
    if text.startswith("["):
        parsed = json.loads(text)
        if not isinstance(parsed, list):
            raise ValueError("Ожидается JSON-массив чисел")
        return [float(x) for x in parsed]
    parts = [p.strip() for p in text.replace(";", ",").split(",") if p.strip()]
    if not parts:
        raise ValueError("Список не может быть пустым")
    return [float(p) for p in parts]


def _format_int_pmf(pmf: Mapping[int, float]) -> str:
    return ", ".join(f"{int(k)}: {_format_number(v)}" for k, v in sorted(pmf.items()))


def _parse_int_pmf(raw: Any) -> dict[int, float]:
    if isinstance(raw, Mapping):
        return {int(k): float(v) for k, v in raw.items()}
    text = str(raw).strip()
    if not text:
        raise ValueError("PMF не может быть пустым")
    if text.startswith("{"):
        parsed = json.loads(text)
        if not isinstance(parsed, Mapping):
            raise ValueError("Ожидается JSON-объект {ключ: вероятность}")
        return {int(k): float(v) for k, v in parsed.items()}
    result: dict[int, float] = {}
    parts = [p.strip() for p in text.replace(";", ",").split(",") if p.strip()]
    for part in parts:
        if ":" not in part:
            raise ValueError(f"Ожидается формат 'ключ: вероятность', получено {part!r}")
        k_str, v_str = part.split(":", 1)
        result[int(k_str.strip())] = float(v_str.strip())
    if not result:
        raise ValueError("PMF не может быть пустым")
    return result


class _ScrollableFrame(ttk.Frame):
    """Vertically scrollable container frame for parameter forms."""

    def __init__(self, master: tk.Misc, *, padding: int = 0) -> None:
        super().__init__(master, padding=padding)
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        self._canvas = tk.Canvas(
            self,
            width=540,
            height=330,
            background=ttk.Style(self).lookup("TFrame", "background"),
            highlightthickness=0,
            borderwidth=0,
        )
        self._vbar = ttk.Scrollbar(self, orient="vertical", command=self._canvas.yview)
        self._canvas.configure(yscrollcommand=self._vbar.set)

        self._canvas.grid(row=0, column=0, sticky="nsew")
        self._vbar.grid(row=0, column=1, sticky="ns")

        self.inner = ttk.Frame(self._canvas)
        self._window_id = self._canvas.create_window((0, 0), window=self.inner, anchor="nw")

        self.inner.bind("<Configure>", self._on_inner_configure)
        self._canvas.bind("<Configure>", self._on_canvas_configure)
        self._windowing_system = self.tk.call("tk", "windowingsystem")
        for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.bind(sequence, self._on_wheel)
        self.bind("<FocusIn>", self._reveal_focus)

    def bind_children(self) -> None:
        """Route events within this page before the widget class bindings."""
        tag = str(self)
        children = self.winfo_children()
        while children:
            widget = children.pop()
            widget_tag, *other_tags = widget.bindtags()
            widget.bindtags((widget_tag, tag, *other_tags))
            children.extend(widget.winfo_children())

    def _on_inner_configure(self, _event: tk.Event[Any] | None = None) -> None:
        self._canvas.configure(scrollregion=self._canvas.bbox(self._window_id))

    def _on_canvas_configure(self, event: tk.Event[Any]) -> None:
        self._canvas.itemconfigure(self._window_id, width=max(1, event.width))

    def _on_wheel(self, event: tk.Event[Any]) -> str | None:
        if event.num in (4, 5):
            units = -1 if event.num == 4 else 1
        elif event.delta:
            steps = abs(event.delta) if self._windowing_system == "aqua" else abs(event.delta) // 120
            units = max(1, steps) * (-1 if event.delta > 0 else 1)
        else:
            return None

        if isinstance(event.widget, (tk.Text, ttk.Treeview)):
            top, bottom = event.widget.yview()
            if (units < 0 and top > 0.0) or (units > 0 and bottom < 1.0):
                return None

        if self._canvas.yview() == (0.0, 1.0):
            return None
        self._canvas.yview_scroll(units, "units")
        return "break"

    def _reveal_focus(self, event: tk.Event[Any]) -> None:
        widget = event.widget
        if widget in (self, self._canvas, self._vbar):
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


class FlightTableEditor(ttk.Frame):
    """Editable table widget for `LogisticsConfig.flights` (`FlightSchedule`)."""

    def __init__(
        self,
        master: tk.Misc,
        flights: list[FlightSchedule] | None = None,
        *,
        on_change: Callable[[list[FlightSchedule]], None] | None = None,
    ) -> None:
        super().__init__(master, padding=6)
        self._flights: list[FlightSchedule] = list(flights) if flights is not None else []
        self._on_change = on_change
        self._error_var = tk.StringVar(value="")

        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)

        columns = ("flight_id", "arrival_hour", "cutoff_hour", "is_outbound")
        self.tree = ttk.Treeview(self, columns=columns, show="headings", height=5)
        self.tree.heading("flight_id", text="ID рейса")
        self.tree.heading("arrival_hour", text="Прибытие (ч)")
        self.tree.heading("cutoff_hour", text="Cut-off (ч)")
        self.tree.heading("is_outbound", text="Обратный")
        self.tree.column("flight_id", width=90, anchor="center")
        self.tree.column("arrival_hour", width=110, anchor="center")
        self.tree.column("cutoff_hour", width=110, anchor="center")
        self.tree.column("is_outbound", width=90, anchor="center")
        self.tree.grid(row=0, column=0, sticky="nsew")
        self.tree.bind("<<TreeviewSelect>>", self._on_select_row)

        vbar = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vbar.set)
        vbar.grid(row=0, column=1, sticky="ns")

        form = ttk.Frame(self, padding=(0, 6, 0, 0))
        form.grid(row=1, column=0, columnspan=2, sticky="ew")

        self._id_var = tk.StringVar(value="F3")
        self._arr_var = tk.StringVar(value="14.0")
        self._cut_var = tk.StringVar(value="12.0")
        self._out_var = tk.BooleanVar(value=False)

        for col, (label, var) in enumerate(
            (("ID:", self._id_var), ("Прибытие (ч):", self._arr_var), ("Cut-off (ч):", self._cut_var))
        ):
            form.columnconfigure(col, weight=1)
            ttk.Label(form, text=label).grid(row=0, column=col, sticky="w")
            ttk.Entry(form, textvariable=var, width=8).grid(
                row=1, column=col, padx=(0, 8), sticky="ew"
            )
        ttk.Checkbutton(form, text="Обратный", variable=self._out_var).grid(
            row=1, column=3, sticky="w"
        )

        btns = ttk.Frame(self, padding=(0, 6, 0, 0))
        btns.grid(row=2, column=0, columnspan=2, sticky="ew")
        self.add_btn = ttk.Button(btns, text="Добавить рейс", command=self._handle_add)
        self.add_btn.pack(side="left", padx=(0, 6))
        self.update_btn = ttk.Button(btns, text="Обновить выбранный", command=self._handle_update)
        self.update_btn.pack(side="left", padx=(0, 6))
        self.delete_btn = ttk.Button(btns, text="Удалить выбранный", command=self._handle_delete)
        self.delete_btn.pack(side="left")

        error = ttk.Label(self, textvariable=self._error_var, foreground="#b91c1c", wraplength=360)
        error.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        wrap_label(error)

        self._refresh_tree()

    def set_flights(self, flights: list[FlightSchedule]) -> None:
        self._flights = list(flights)
        self._error_var.set("")
        self._refresh_tree()

    def get_flights(self) -> list[FlightSchedule]:
        return list(self._flights)

    def add_flight(self, flight: FlightSchedule) -> None:
        self._flights.append(flight)
        self._refresh_tree()
        self._emit()

    def remove_flight(self, index: int) -> None:
        if 0 <= index < len(self._flights):
            del self._flights[index]
            self._refresh_tree()
            self._emit()

    def _refresh_tree(self) -> None:
        for item in self.tree.get_children():
            self.tree.delete(item)
        for idx, fl in enumerate(self._flights):
            self.tree.insert(
                "",
                "end",
                iid=str(idx),
                values=(
                    fl.flight_id,
                    _format_number(fl.arrival_sec / SECONDS_PER_HOUR),
                    _format_number(fl.cutoff_sec / SECONDS_PER_HOUR),
                    "Да" if fl.is_outbound else "Нет",
                ),
            )

    def _on_select_row(self, _event: tk.Event[Any] | None = None) -> None:
        sel = self.tree.selection()
        if not sel:
            return
        idx = int(sel[0])
        if 0 <= idx < len(self._flights):
            fl = self._flights[idx]
            self._id_var.set(fl.flight_id)
            self._arr_var.set(_format_number(fl.arrival_sec / SECONDS_PER_HOUR))
            self._cut_var.set(_format_number(fl.cutoff_sec / SECONDS_PER_HOUR))
            self._out_var.set(bool(fl.is_outbound))

    def _parse_inputs(self) -> FlightSchedule | None:
        try:
            flight_id = self._id_var.get().strip()
            if not flight_id:
                raise ValueError("ID рейса не может быть пустым")
            arrival_hour = float(self._arr_var.get().strip().replace(",", "."))
            cutoff_hour = float(self._cut_var.get().strip().replace(",", "."))
            is_outbound = bool(self._out_var.get())
            self._error_var.set("")
            return FlightSchedule(
                flight_id=flight_id,
                arrival_sec=arrival_hour * SECONDS_PER_HOUR,
                cutoff_sec=cutoff_hour * SECONDS_PER_HOUR,
                is_outbound=is_outbound,
            )
        except ValueError as exc:
            self._error_var.set(f"Ошибка ввода рейса: {exc}")
            return None

    def _handle_add(self) -> None:
        fl = self._parse_inputs()
        if fl is not None:
            self.add_flight(fl)

    def _handle_update(self) -> None:
        sel = self.tree.selection()
        if not sel:
            self._error_var.set("Выберите рейс в таблице для обновления.")
            return
        fl = self._parse_inputs()
        if fl is None:
            return
        idx = int(sel[0])
        if 0 <= idx < len(self._flights):
            self._flights[idx] = fl
            self._refresh_tree()
            self.tree.selection_set(str(idx))
            self._emit()

    def _handle_delete(self) -> None:
        sel = self.tree.selection()
        if not sel:
            self._error_var.set("Выберите рейс в таблице для удаления.")
            return
        idx = int(sel[0])
        self._error_var.set("")
        self.remove_flight(idx)

    def _emit(self) -> None:
        if self._on_change is not None:
            self._on_change(list(self._flights))


class _AutoFormSection(ttk.Frame):
    """Auto-generated form rows from dataclass fields and `field_meta`."""

    def __init__(
        self,
        master: tk.Misc,
        target_cls: type[Any],
        *,
        skip_fields: set[str] | None = None,
        on_field_commit: Callable[[str, Any], None] | None = None,
        include_scenario_name: bool = False,
    ) -> None:
        super().__init__(master, padding=6)
        self._target_cls = target_cls
        self._skip_fields = set(skip_fields or ())
        self._on_field_commit = on_field_commit
        self._include_scenario_name = include_scenario_name

        self.vars: dict[str, tk.Variable] = {}
        self.field_meta_map: dict[str, dict[str, Any]] = {}
        self.field_types: dict[str, str] = {}
        self.widgets: dict[str, tk.Widget] = {}
        self._suppress = False

        self._status_var = tk.StringVar(value="")
        self.columnconfigure(1, weight=1)

        row = 0
        if self._include_scenario_name:
            name_meta = ScenarioConfig.__dataclass_fields__["name"].metadata
            row = self._add_field_row(
                row,
                field_name="name",
                meta=dict(name_meta),
                kind="str",
            )

        for dc_field in fields(target_cls):
            if dc_field.name in self._skip_fields:
                continue
            meta = dict(dc_field.metadata)
            unit = str(meta.get("unit", ""))
            if unit == "DistConfig" or dc_field.name == "flights":
                continue
            kind = self._infer_kind(dc_field, meta)
            row = self._add_field_row(row, field_name=dc_field.name, meta=meta, kind=kind)

        status = ttk.Label(
            self, textvariable=self._status_var, foreground="#b91c1c", wraplength=360
        )
        status.grid(row=row, column=0, columnspan=3, sticky="ew", pady=(6, 0))
        wrap_label(status)

    @staticmethod
    def _infer_kind(dc_field: Field[Any], meta: Mapping[str, Any]) -> str:
        unit = str(meta.get("unit", ""))
        if meta.get("choices"):
            return "enum"
        if unit == "bool" or dc_field.type in ("bool", bool):
            return "bool"
        if unit == "pmf" or "pmf" in dc_field.name:
            return "pmf"
        if unit == "list" or "mults" in dc_field.name:
            return "float_list"
        if unit in ("customers", "parcels", "rooms") or dc_field.type in ("int", int):
            return "int"
        if unit == "str" or dc_field.type in ("str", str):
            return "str"
        return "float"

    def _add_field_row(
        self,
        row: int,
        *,
        field_name: str,
        meta: dict[str, Any],
        kind: str,
    ) -> int:
        self.field_meta_map[field_name] = meta
        self.field_types[field_name] = kind

        label_text = str(meta.get("label", field_name))
        unit = str(meta.get("unit", ""))
        display_unit = str(meta.get("display_unit") or unit)
        unit_label = _UNIT_DISPLAY_NAMES.get(display_unit, display_unit)

        ttk.Label(self, text=label_text).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=3)

        if kind == "bool":
            var: tk.Variable = tk.BooleanVar(value=False)
            widget: tk.Widget = ttk.Checkbutton(
                self,
                variable=var,
                command=lambda fn=field_name: self._commit_field(fn),
            )
            widget.grid(row=row, column=1, sticky="w", pady=3)
        elif kind == "enum":
            var = tk.StringVar(value="")
            choices = [str(c) for c in (meta.get("choices") or ())]
            widget = ttk.Combobox(self, textvariable=var, values=choices, state="readonly", width=16)
            widget.grid(row=row, column=1, sticky="ew", pady=3)
            widget.bind("<<ComboboxSelected>>", lambda _e, fn=field_name: self._commit_field(fn))
        else:
            var = tk.StringVar(value="")
            widget = ttk.Entry(self, textvariable=var, width=16)
            widget.grid(row=row, column=1, sticky="ew", pady=3)
            widget.bind("<Return>", lambda _e, fn=field_name: self._commit_field(fn))
            widget.bind("<FocusOut>", lambda _e, fn=field_name: self._commit_field(fn))

        self.vars[field_name] = var
        self.widgets[field_name] = widget

        hint_parts: list[str] = []
        if unit_label and kind not in ("bool", "enum", "str"):
            hint_parts.append(unit_label)
        min_v = meta.get("min_val")
        max_v = meta.get("max_val")
        if min_v is not None or max_v is not None:
            lo = (
                _format_number(internal_to_display(float(min_v), unit, display_unit))
                if min_v is not None
                else "-inf"
            )
            hi = (
                _format_number(internal_to_display(float(max_v), unit, display_unit))
                if max_v is not None
                else "+inf"
            )
            hint_parts.append(f"[{lo} .. {hi}]")
        hint_text = " ".join(hint_parts)
        ttk.Label(self, text=hint_text, foreground="#475569").grid(
            row=row, column=2, sticky="w", padx=(8, 0), pady=3
        )

        desc = str(meta.get("description", ""))
        if desc:
            row += 1
            note = ttk.Label(self, text=desc, foreground="#64748b", wraplength=360)
            note.grid(row=row, column=0, columnspan=3, sticky="ew", pady=(0, 6))
            wrap_label(note)

        return row + 1

    def load_from_object(self, obj: Any, *, scenario_name: str | None = None) -> None:
        self._suppress = True
        try:
            self._status_var.set("")
            for field_name, var in self.vars.items():
                if field_name == "name" and self._include_scenario_name and scenario_name is not None:
                    var.set(scenario_name)
                    continue
                val = getattr(obj, field_name)
                kind = self.field_types[field_name]
                meta = self.field_meta_map[field_name]
                unit = str(meta.get("unit", ""))
                display_unit = str(meta.get("display_unit") or unit)
                if kind == "bool":
                    var.set(bool(val))
                elif kind == "enum" or kind == "str":
                    var.set(str(val))
                elif kind == "int":
                    var.set(str(int(val)))
                elif kind == "float":
                    disp = internal_to_display(float(val), unit, display_unit)
                    var.set(_format_number(disp))
                elif kind == "float_list":
                    var.set(_format_float_list(list(val)))
                elif kind == "pmf":
                    var.set(_format_int_pmf(dict(val)))
        finally:
            self._suppress = False

    def parse_display_value(self, field_name: str, raw_value: Any) -> Any:
        kind = self.field_types[field_name]
        meta = self.field_meta_map[field_name]
        unit = str(meta.get("unit", ""))
        display_unit = str(meta.get("display_unit") or unit)

        if kind == "bool":
            if isinstance(raw_value, bool):
                return raw_value
            s = str(raw_value).strip().lower()
            if s in {"1", "true", "yes", "да"}:
                return True
            if s in {"0", "false", "no", "нет"}:
                return False
            raise ValueError(f"Некорректное булево значение: {raw_value!r}")
        if kind in ("enum", "str"):
            return str(raw_value)
        if kind == "int":
            if isinstance(raw_value, int) and not isinstance(raw_value, bool):
                return int(raw_value)
            text = str(raw_value).strip()
            return int(text)
        if kind == "float":
            num = float(str(raw_value).strip().replace(",", "."))
            return display_to_internal(num, unit, display_unit)
        if kind == "float_list":
            return _parse_float_list(raw_value)
        if kind == "pmf":
            return _parse_int_pmf(raw_value)
        return raw_value

    def set_display_value_text(self, field_name: str, display_value: Any) -> None:
        if field_name not in self.vars:
            return
        self._suppress = True
        try:
            kind = self.field_types[field_name]
            var = self.vars[field_name]
            if kind == "bool":
                var.set(bool(display_value))
            elif kind == "float_list" and isinstance(display_value, (list, tuple)):
                var.set(_format_float_list([float(x) for x in display_value]))
            elif kind == "pmf" and isinstance(display_value, Mapping):
                var.set(_format_int_pmf({int(k): float(v) for k, v in display_value.items()}))
            else:
                var.set(str(display_value))
        finally:
            self._suppress = False

    def _commit_field(self, field_name: str) -> None:
        if self._suppress:
            return
        raw = self.vars[field_name].get()
        try:
            internal_value = self.parse_display_value(field_name, raw)
            self._status_var.set("")
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            label = self.field_meta_map[field_name].get("label", field_name)
            self._status_var.set(f"Ошибка в поле «{label}»: {exc}")
            return
        if self._on_field_commit is not None:
            self._on_field_commit(field_name, internal_value)

    def commit_all(self) -> None:
        for field_name in self.vars:
            self._commit_field(field_name)


class ConfigInspector(ttk.Frame):
    """Section-based inspector for `ScenarioConfig` with unit conversion and custom editors."""

    def __init__(
        self,
        master: tk.Misc,
        config: ScenarioConfig | None = None,
        *,
        on_change: Callable[[ScenarioConfig], None] | None = None,
    ) -> None:
        super().__init__(master, padding=6)
        self._config: ScenarioConfig = config if config is not None else ScenarioConfig.default_ozon()
        self._on_change = on_change
        self._current_section: str = "general"
        self._current_sub_key: str | None = None
        self._selected_operation: str = OperationsConfig._FIELD_NAMES[0]
        self._suppress_callbacks = False

        self.section_frames: dict[str, ttk.Frame] = {}
        self.auto_forms: dict[str, _AutoFormSection] = {}
        self.dist_editors: dict[str, DistributionEditor] = {}
        self._scroll_views: list[_ScrollableFrame] = []

        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        header = ttk.Frame(self, padding=(0, 0, 0, 6))
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(0, weight=1)

        self._section_title_var = tk.StringVar(value=SECTION_LABELS["general"])
        ttk.Label(
            header,
            textvariable=self._section_title_var,
            font=("TkDefaultFont", 11, "bold"),
        ).grid(row=0, column=0, sticky="w")

        self.apply_button = ttk.Button(
            header,
            text="Применить поля",
            command=self._apply_active_form,
        )
        self.apply_button.grid(row=0, column=1, sticky="e")

        self._container = ttk.Frame(self)
        self._container.grid(row=1, column=0, sticky="nsew")

        self._build_general_section()
        self._build_customer_section()
        self._build_logistics_section()
        self._build_operations_section()
        self._build_arrivals_section()
        self._build_staff_section()
        for scroll in self._scroll_views:
            scroll.bind_children()

        self.set_config(self._config)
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

    def _make_scroll_view(self, master: tk.Misc, *, padding: int = 0) -> _ScrollableFrame:
        scroll = _ScrollableFrame(master, padding=padding)
        self._scroll_views.append(scroll)
        return scroll

    def _add_scroll_section(self, name: str) -> ttk.Frame:
        scroll = self._make_scroll_view(self._container)
        self.section_frames[name] = scroll
        return scroll.inner

    def _add_section_notebook(self, name: str) -> ttk.Notebook:
        frame = ttk.Frame(self._container)
        self.section_frames[name] = frame
        notebook = ttk.Notebook(frame)
        notebook.pack(fill="both", expand=True)
        return notebook

    def _add_scroll_tab(self, notebook: ttk.Notebook, title: str) -> ttk.Frame:
        scroll = self._make_scroll_view(notebook, padding=4)
        notebook.add(scroll, text=title)
        return scroll.inner

    def _build_general_section(self) -> None:
        form = _AutoFormSection(
            self._add_scroll_section("general"),
            GeneralConfig,
            include_scenario_name=True,
            on_field_commit=lambda fn, val: self._on_auto_field_commit("general", fn, val),
        )
        form.pack(fill="x")
        self.auto_forms["general"] = form

    def _build_customer_section(self) -> None:
        nb = self._customer_nb = self._add_section_notebook("customer")

        form = _AutoFormSection(
            self._add_scroll_tab(nb, "Параметры"),
            CustomerConfig,
            on_field_commit=lambda fn, val: self._on_auto_field_commit("customer", fn, val),
        )
        form.pack(fill="x")
        self.auto_forms["customer"] = form

        q_editor = DistributionEditor(
            self._add_scroll_tab(nb, "Терпение в очереди"),
            dist_cfg=self._config.customer.queue_patience,
            title="queue_patience",
            on_change=lambda d: self._on_customer_dist_change("queue_patience", d),
        )
        q_editor.pack(fill="x")

        d_editor = DistributionEditor(
            self._add_scroll_tab(nb, "Ожидание доставки"),
            dist_cfg=self._config.customer.delivery_patience,
            title="delivery_patience",
            on_change=lambda d: self._on_customer_dist_change("delivery_patience", d),
        )
        d_editor.pack(fill="x")

        self.dist_editors["queue_patience"] = q_editor
        self.dist_editors["delivery_patience"] = d_editor

    def _build_logistics_section(self) -> None:
        nb = self._logistics_nb = self._add_section_notebook("logistics")

        form = _AutoFormSection(
            self._add_scroll_tab(nb, "Параметры"),
            LogisticsConfig,
            on_field_commit=lambda fn, val: self._on_auto_field_commit("logistics", fn, val),
        )
        form.pack(fill="x")
        self.auto_forms["logistics"] = form

        self.flight_table = FlightTableEditor(
            self._add_scroll_tab(nb, "Расписание рейсов"),
            flights=self._config.logistics.flights,
            on_change=self._on_flights_change,
        )
        self.flight_table.pack(fill="x")

        delay_editor = DistributionEditor(
            self._add_scroll_tab(nb, "Задержка рейса"),
            dist_cfg=self._config.logistics.delay_dist,
            title="delay_dist",
            on_change=self._on_delay_dist_change,
        )
        delay_editor.pack(fill="x")

        self.dist_editors["delay_dist"] = delay_editor

    def _build_operations_section(self) -> None:
        frame = ttk.Frame(self._container)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(1, weight=1)

        selector_bar = ttk.Frame(frame, padding=(0, 0, 0, 6))
        selector_bar.grid(row=0, column=0, sticky="ew")
        ttk.Label(selector_bar, text="Операция:").pack(side="left", padx=(0, 8))

        self._op_labels: dict[str, str] = {}
        self._label_to_op: dict[str, str] = {}
        display_values: list[str] = []
        for op_name in OperationsConfig._FIELD_NAMES:
            meta = OperationsConfig.__dataclass_fields__[op_name].metadata
            label = f"{op_name} — {meta.get('label', op_name)}"
            self._op_labels[op_name] = label
            self._label_to_op[label] = op_name
            display_values.append(label)

        self._op_var = tk.StringVar(value=display_values[0])
        self.operation_combo = ttk.Combobox(
            selector_bar,
            textvariable=self._op_var,
            values=display_values,
            state="readonly",
            width=44,
        )
        self.operation_combo.pack(side="left", fill="x", expand=True)
        self.operation_combo.bind("<<ComboboxSelected>>", self._on_operation_selected)

        scroll = self._make_scroll_view(frame)
        scroll.grid(row=1, column=0, sticky="nsew")
        self.operation_editor = DistributionEditor(
            scroll.inner,
            dist_cfg=getattr(self._config.operations, self._selected_operation),
            title=self._op_labels[self._selected_operation],
            on_change=self._on_operation_dist_change,
        )
        self.operation_editor.pack(fill="x")
        self.dist_editors["operations"] = self.operation_editor
        self.section_frames["operations"] = frame

    def _build_arrivals_section(self) -> None:
        frame = self._add_scroll_section("arrivals")
        frame.columnconfigure(0, weight=1)

        self.rate_curve_editor = RateCurveEditor(
            frame,
            config=self._config,
            on_change=self._on_rate_curve_change,
        )
        self.rate_curve_editor.grid(row=0, column=0, sticky="ew")

        scalar_box = ttk.LabelFrame(frame, text="Параметры потоков и дискретные распределения", padding=4)
        scalar_box.grid(row=1, column=0, sticky="ew", pady=(6, 0))
        scalar_box.columnconfigure(0, weight=1)

        form = _AutoFormSection(
            scalar_box,
            ArrivalsConfig,
            skip_fields={
                "breaks_sec",
                "rates_visit_per_sec",
                "rates_order_per_sec",
                "cox_cv",
                "return_only_share",
                "p_early_visit",
            },
            on_field_commit=lambda fn, val: self._on_auto_field_commit("arrivals", fn, val),
        )
        form.pack(fill="x")
        self.auto_forms["arrivals"] = form

    def _build_staff_section(self) -> None:
        nb = self._staff_nb = self._add_section_notebook("staff")

        self.shift_gantt = ShiftGantt(
            self._add_scroll_tab(nb, "Смены и ресурсы"),
            config=self._config,
            on_change=self._on_shift_gantt_change,
        )
        self.shift_gantt.pack(fill="x")

        self.priority_table = PriorityTable(
            self._add_scroll_tab(nb, "Приоритеты и диспетчер"),
            staff_cfg=self._config.staff,
            on_change=self._on_priority_table_change,
        )
        self.priority_table.pack(fill="x")

    def set_config(self, config: ScenarioConfig) -> None:
        """Load a `ScenarioConfig` into all inspector forms and widgets."""
        if not isinstance(config, ScenarioConfig):
            raise TypeError(f"config must be ScenarioConfig, got {type(config).__name__}")
        self._config = config
        self._suppress_callbacks = True
        try:
            self.auto_forms["general"].load_from_object(config.general, scenario_name=config.name)
            self.auto_forms["customer"].load_from_object(config.customer)
            self.auto_forms["logistics"].load_from_object(config.logistics)
            self.auto_forms["arrivals"].load_from_object(config.arrivals)

            self.dist_editors["queue_patience"].set_config(config.customer.queue_patience)
            self.dist_editors["delivery_patience"].set_config(config.customer.delivery_patience)
            self.dist_editors["delay_dist"].set_config(config.logistics.delay_dist)
            self.flight_table.set_flights(config.logistics.flights)

            op_dist = getattr(config.operations, self._selected_operation)
            self.operation_editor.set_config(op_dist)

            self.rate_curve_editor.set_config(config)
            self.shift_gantt.set_config(config)
            self.priority_table.set_config(config.staff)
        finally:
            self._suppress_callbacks = False

    def select_section(self, section_name: str, sub_key: str | None = None) -> None:
        """Switch active inspector section and optionally select a sub-item/sub-tab."""
        if section_name not in self.section_frames:
            raise ValueError(
                f"Unknown section {section_name!r}; expected one of {sorted(self.section_frames)}"
            )
        for name, frame in self.section_frames.items():
            if name == section_name:
                frame.pack(fill="both", expand=True)
            else:
                frame.pack_forget()

        self._current_section = section_name
        self._current_sub_key = sub_key
        title = SECTION_LABELS.get(section_name, section_name)

        if section_name == "operations":
            target_op = sub_key if sub_key in OperationsConfig._FIELD_NAMES else self._selected_operation
            self._selected_operation = target_op
            self._op_var.set(self._op_labels[target_op])
            self._suppress_callbacks = True
            try:
                self.operation_editor.set_config(getattr(self._config.operations, target_op))
            finally:
                self._suppress_callbacks = False
            title = f"{title}: {target_op}"
        elif section_name == "customer":
            self._customer_nb.select({"queue_patience": 1, "delivery_patience": 2}.get(sub_key or "", 0))
        elif section_name == "logistics":
            self._logistics_nb.select({"flights": 1, "delay_dist": 2}.get(sub_key or "", 0))
        elif section_name == "staff":
            if sub_key == "shifts":
                self._staff_nb.select(0)
            elif sub_key == "priorities":
                self._staff_nb.select(1)
        elif section_name == "arrivals":
            self._suppress_callbacks = True
            try:
                self.rate_curve_editor.set_config(self._config)
            finally:
                self._suppress_callbacks = False

        self._section_title_var.set(title)

    def set_field_value(self, section: str, field_name: str, display_value: Any) -> None:
        """Programmatically set a field in display units, sync `ScenarioConfig`, and notify."""
        if section == "operations":
            if not isinstance(display_value, DistConfig):
                raise TypeError("For 'operations' section, display_value must be a DistConfig")
            if field_name not in OperationsConfig._FIELD_NAMES:
                raise ValueError(f"Unknown operation {field_name!r}")
            setattr(self._config.operations, field_name, display_value)
            if self._selected_operation == field_name:
                self._suppress_callbacks = True
                try:
                    self.operation_editor.set_config(display_value)
                finally:
                    self._suppress_callbacks = False
            self._notify_change()
            return

        if section == "general" and field_name == "name":
            self._config.name = str(display_value)
            self.auto_forms["general"].set_display_value_text("name", self._config.name)
            self._notify_change()
            return

        section_map: dict[str, Any] = {
            "general": self._config.general,
            "customer": self._config.customer,
            "logistics": self._config.logistics,
            "arrivals": self._config.arrivals,
            "staff": self._config.staff,
        }
        if section not in section_map:
            raise ValueError(f"Unknown section {section!r}")
        target_obj = section_map[section]
        if not hasattr(target_obj, field_name):
            raise ValueError(f"Section {section!r} has no field {field_name!r}")

        if isinstance(display_value, DistConfig):
            setattr(target_obj, field_name, display_value)
            if field_name in self.dist_editors:
                self._suppress_callbacks = True
                try:
                    self.dist_editors[field_name].set_config(display_value)
                finally:
                    self._suppress_callbacks = False
            self._notify_change()
            return

        if section in self.auto_forms and field_name in self.auto_forms[section].vars:
            form = self.auto_forms[section]
            internal_value = form.parse_display_value(field_name, display_value)
            setattr(target_obj, field_name, internal_value)
            form.set_display_value_text(field_name, display_value)
            if section == "arrivals":
                self._suppress_callbacks = True
                try:
                    self.rate_curve_editor.set_config(self._config)
                finally:
                    self._suppress_callbacks = False
            self._notify_change()
            return

        # Fallback for fields managed inside specialized widgets (arrivals/staff).
        dc_field = type(target_obj).__dataclass_fields__[field_name]
        meta = dict(dc_field.metadata)
        unit = str(meta.get("unit", ""))
        display_unit = str(meta.get("display_unit") or unit)
        if isinstance(display_value, (int, float)) and not isinstance(display_value, bool):
            if dc_field.type in ("int", int) or unit in ("customers", "parcels", "rooms"):
                converted: Any = int(display_value)
            else:
                converted = display_to_internal(float(display_value), unit, display_unit)
        else:
            converted = display_value
        setattr(target_obj, field_name, converted)

        self._suppress_callbacks = True
        try:
            if section == "arrivals":
                self.rate_curve_editor.set_config(self._config)
            elif section == "staff":
                self.shift_gantt.set_config(self._config)
                self.priority_table.set_config(self._config.staff)
        finally:
            self._suppress_callbacks = False
        self._notify_change()

    def _apply_active_form(self) -> None:
        if self._current_section in self.auto_forms:
            self.auto_forms[self._current_section].commit_all()

    def _on_auto_field_commit(self, section: str, field_name: str, internal_value: Any) -> None:
        if self._suppress_callbacks:
            return
        if section == "general" and field_name == "name":
            self._config.name = str(internal_value)
        else:
            target = getattr(self._config, section)
            setattr(target, field_name, internal_value)
        if section == "arrivals":
            self._suppress_callbacks = True
            try:
                self.rate_curve_editor.set_config(self._config)
            finally:
                self._suppress_callbacks = False
        self._notify_change()

    def _on_customer_dist_change(self, field_name: str, dist_cfg: DistConfig) -> None:
        if self._suppress_callbacks:
            return
        setattr(self._config.customer, field_name, dist_cfg)
        self._notify_change()

    def _on_delay_dist_change(self, dist_cfg: DistConfig) -> None:
        if self._suppress_callbacks:
            return
        self._config.logistics.delay_dist = dist_cfg
        self._notify_change()

    def _on_flights_change(self, flights: list[FlightSchedule]) -> None:
        if self._suppress_callbacks:
            return
        self._config.logistics.flights = list(flights)
        self._notify_change()

    def _on_operation_selected(self, _event: tk.Event[Any] | None = None) -> None:
        label = self._op_var.get()
        op_name = self._label_to_op.get(label)
        if op_name is None:
            return
        self.select_section("operations", sub_key=op_name)

    def _on_operation_dist_change(self, dist_cfg: DistConfig) -> None:
        if self._suppress_callbacks:
            return
        setattr(self._config.operations, self._selected_operation, dist_cfg)
        self._notify_change()

    def _on_rate_curve_change(self, updated_cfg: ScenarioConfig) -> None:
        if self._suppress_callbacks:
            return
        if updated_cfg is not self._config:
            src = updated_cfg.arrivals
            dst = self._config.arrivals
            dst.breaks_sec = list(src.breaks_sec)
            dst.rates_visit_per_sec = list(src.rates_visit_per_sec)
            dst.rates_order_per_sec = list(src.rates_order_per_sec)
            dst.cox_cv = float(src.cox_cv)
            dst.return_only_share = float(src.return_only_share)
            dst.p_early_visit = float(src.p_early_visit)
        self._suppress_callbacks = True
        try:
            self.auto_forms["arrivals"].load_from_object(self._config.arrivals)
        finally:
            self._suppress_callbacks = False
        self._notify_change()

    def _on_shift_gantt_change(self, updated_cfg: ScenarioConfig) -> None:
        if self._suppress_callbacks:
            return
        if updated_cfg is not self._config:
            src = updated_cfg.staff
            dst = self._config.staff
            dst.employees = list(src.employees)
            dst.break_policy = str(src.break_policy)
            dst.c_fitting = int(src.c_fitting)
            dst.lock_staff_on_fitting = bool(src.lock_staff_on_fitting)
        self._suppress_callbacks = True
        try:
            self.priority_table.set_config(self._config.staff)
            self.rate_curve_editor.set_config(self._config)
        finally:
            self._suppress_callbacks = False
        self._notify_change()

    def _on_priority_table_change(self, updated_staff: Any) -> None:
        if self._suppress_callbacks:
            return
        if updated_staff is not self._config.staff:
            self._config.staff.dispatch_policy = updated_staff.dispatch_policy
            self._config.staff.aging_alpha = updated_staff.aging_alpha
            self._config.staff.class_priorities = dict(updated_staff.class_priorities)
        self._suppress_callbacks = True
        try:
            self.shift_gantt.set_config(self._config)
            self.rate_curve_editor.set_config(self._config)
        finally:
            self._suppress_callbacks = False
        self._notify_change()

    def _notify_change(self) -> None:
        if self._suppress_callbacks:
            return
        if self._on_change is not None:
            self._on_change(self._config)


__all__ = [
    "ConfigInspector",
    "FlightTableEditor",
    "SECTION_LABELS",
    "display_to_internal",
    "internal_to_display",
]
