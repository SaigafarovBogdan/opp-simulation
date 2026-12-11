"""Structured probability, multiplier, and flight tables for scenario settings."""

from __future__ import annotations

import copy
import math
import tkinter as tk
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from tkinter import ttk

from pvzsim.gui.widgets._draft import Draft, number_text, parse_integer, parse_number
from pvzsim.gui.widgets._layout import error_label, note_label, number_fields, wrap_label
from pvzsim.model.config import SECONDS_PER_DAY, SECONDS_PER_HOUR, FlightSchedule


@dataclass
class _ValueRow:
    widgets: tuple[ttk.Widget, ...]
    key: tk.StringVar
    value: tk.StringVar


class ValueTable(ttk.Frame):
    """Edit a sequence of multipliers or an integer probability distribution."""

    def __init__(
        self, master: tk.Misc, *, title: str, note: str, key_label: str,
        min_key: int | None = None, row_labels: tuple[str, ...] = (),
    ) -> None:
        super().__init__(master, padding=(4, 8, 4, 4))
        self.title = title
        self._min_key = min_key
        self._row_labels = row_labels
        self._enabled = True
        self.rows: list[_ValueRow] = []
        self._baseline: tuple[tuple[str, str], ...] = ()
        self.error_var = tk.StringVar(self)

        self.columnconfigure(0, weight=1)
        label = ttk.Label(self, text=title, style="Title.TLabel", wraplength=260)
        label.grid(row=0, column=0, sticky="ew")
        wrap_label(label)
        note_label(self, note).grid(row=1, column=0, sticky="ew", pady=(0, 4))
        self._grid = ttk.Frame(self)
        self._grid.grid(row=2, column=0, sticky="ew")
        self._grid.columnconfigure((0, 1), weight=1, uniform="values")
        for col, label in enumerate((key_label, "Вероятность" if min_key is not None else "Множитель")):
            ttk.Label(self._grid, text=label, style="Caption.TLabel").grid(row=0, column=col, sticky="w")
        self._add_button = ttk.Button(self, text="Добавить строку", command=self._add_row)
        self._add_button.grid(row=3, column=0, sticky="w", pady=(4, 0))
        self.error_label = error_label(self, self.error_var, row=4, column=0, pady=(4, 0))

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = enabled
        state = ["!disabled" if enabled else "disabled"]
        self._add_button.state(state)
        for row in self.rows:
            for widget in row.widgets:
                widget.state(state)

    def _insert_row(self, key: str, value: str) -> None:
        key_var = tk.StringVar(self, value=key)
        val_var = tk.StringVar(self, value=value)
        if self._min_key is None:
            key_widget: ttk.Widget = ttk.Label(self._grid, textvariable=key_var)
        else:
            key_widget = ttk.Entry(self._grid, textvariable=key_var, width=7, font="TkFixedFont")
        val_entry = ttk.Entry(self._grid, textvariable=val_var, width=7, font="TkFixedFont")
        remove = ttk.Button(self._grid, text="Удалить", width=8)
        row = _ValueRow((key_widget, val_entry, remove), key_var, val_var)
        remove.configure(command=lambda: self._delete_row(row))
        self.rows.append(row)
        self._layout_row(len(self.rows), row)
        if not self._enabled:
            for widget in row.widgets:
                widget.state(["disabled"])

    def _row_name(self, index: int) -> str:
        return self._row_labels[index - 1] if index <= len(self._row_labels) else str(index)

    def _layout_row(self, index: int, row: _ValueRow) -> None:
        if self._min_key is None:
            row.key.set(self._row_name(index))
        for col, widget in enumerate(row.widgets):
            widget.grid(row=index, column=col, padx=(0, 4) if col < 2 else 0,
                        pady=(2, 0), sticky="ew")

    def _add_row(self) -> None:
        if self._min_key is None:
            self._insert_row("", "1")
        else:
            key = self._min_key
            used = set()
            for row in self.rows:
                try:
                    used.add(int(row.key.get()))
                except ValueError:
                    continue
            while key in used:
                key += 1
            self._insert_row(str(key), "0")

    def _delete_row(self, row: _ValueRow) -> None:
        self.rows.remove(row)
        for widget in row.widgets:
            widget.destroy()
        for index, current in enumerate(self.rows, 1):
            self._layout_row(index, current)

    def set_values(
        self, values: Sequence[float] | Mapping[int, float], *, preserve_pending: bool = False
    ) -> None:
        if isinstance(values, Mapping):
            incoming = tuple((str(key), number_text(value)) for key, value in values.items())
        else:
            incoming = tuple((self._row_name(index), number_text(value)) for index, value in enumerate(values, 1))
        if preserve_pending and (self.has_pending_changes() or incoming == self._baseline):
            return
        for row in self.rows:
            for widget in row.widgets:
                widget.destroy()
        self.rows.clear()
        for key, value in incoming:
            self._insert_row(key, value)
        self.accept()

    def _raw_rows(self) -> tuple[tuple[str, str], ...]:
        return tuple((row.key.get(), row.value.get()) for row in self.rows)

    def has_pending_changes(self) -> bool:
        return self._raw_rows() != self._baseline

    def accept(self) -> None:
        self._baseline = self._raw_rows()
        self.error_var.set("")

    def read_values(self) -> list[float] | dict[int, float]:
        try:
            if not self.rows:
                raise ValueError("Добавьте хотя бы одну строку.")
            if self._min_key is None:
                values = [parse_number(row.value.get(), f"Множитель, строка {i}")
                          for i, row in enumerate(self.rows, 1)]
                if any(value < 0 for value in values):
                    raise ValueError("Множители не могут быть отрицательными.")
                return values

            result = {}
            for i, row in enumerate(self.rows, 1):
                key = parse_integer(row.key.get(), f"Значение, строка {i}")
                p = parse_number(row.value.get(), f"Вероятность, строка {i}")
                if key < self._min_key:
                    raise ValueError(f"Строка {i}: значение должно быть не меньше {self._min_key}.")
                if key in result:
                    raise ValueError(f"Строка {i}: значение {key} уже есть в таблице.")
                if not 0 <= p <= 1:
                    raise ValueError(f"Строка {i}: вероятность должна быть от 0 до 1.")
                result[key] = p
            total = math.fsum(result.values())
            if abs(total - 1.0) > 1e-6:
                raise ValueError(f"Сумма вероятностей должна быть 1. Сейчас {total:.6g}.")
            return result
        except ValueError as exc:
            self.error_var.set(str(exc))
            raise


class FlightTableEditor(ttk.Frame):
    """Edit flight rows with explicit add, update and undo actions."""

    def __init__(
        self, master: tk.Misc, flights: list[FlightSchedule] | None = None, *,
        on_change: Callable[[list[FlightSchedule]], None] | None = None,
    ) -> None:
        super().__init__(master, padding=4)
        self._on_change = on_change
        self._flights: list[FlightSchedule] = []
        self._selected_idx: int | None = None
        self._id_var = tk.StringVar(self)
        self._arr_var = tk.StringVar(self)
        self._cut_var = tk.StringVar(self)
        self._out_var = tk.BooleanVar(self)
        self._error_var = tk.StringVar(self)
        self._draft = Draft(self._id_var, self._arr_var, self._cut_var, self._out_var)
        self._build_ui()
        self.set_flights(flights or [])

    def _build_ui(self) -> None:
        self.columnconfigure(0, weight=1)
        columns = ("flight_id", "arrival_hour", "cutoff_hour", "is_outbound")
        self.tree = ttk.Treeview(self, columns=columns, show="headings", height=5, selectmode="browse")
        for key, title, width in zip(columns, ("ID", "Прибытие, ч", "Порог, ч", "Обратный"), (50, 92, 72, 80)):
            self.tree.heading(key, text=title)
            self.tree.column(key, width=width, minwidth=width - 8, anchor="center")
        self.tree.grid(row=0, column=0, sticky="ew")
        self.tree.bind("<<TreeviewSelect>>", self._on_select_row)
        scroll = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=scroll.set)

        fields = ttk.Frame(self)
        fields.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        number_fields(fields, (("ID рейса", self._id_var), ("Прибытие, ч", self._arr_var), ("Порог, ч", self._cut_var)))
        ttk.Checkbutton(fields, text="Обратный рейс", variable=self._out_var).grid(
            row=2, column=0, columnspan=3, sticky="w", pady=(4, 0)
        )
        buttons = ttk.Frame(self)
        buttons.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        self.add_btn = ttk.Button(buttons, text="Добавить рейс", command=self._handle_add)
        self.update_btn = ttk.Button(buttons, text="Обновить рейс", command=self._handle_update)
        self.delete_btn = ttk.Button(buttons, text="Удалить рейс", command=self._handle_delete)
        cancel = ttk.Button(buttons, text="Отменить ввод", command=self._discard_row)
        for i, button in enumerate((self.update_btn, self.add_btn, self.delete_btn, cancel)):
            button.grid(row=i // 2, column=i % 2, sticky="ew", padx=(0, 4), pady=(0, 4))
        self.error_label = error_label(self, self._error_var, row=3, column=0, columnspan=2)
        note_label(self, "Порог — предельное время оформления заказа для этого рейса.").grid(
            row=4, column=0, columnspan=2, sticky="ew"
        )

    def set_flights(self, flights: list[FlightSchedule], *, preserve_pending: bool = False) -> None:
        if preserve_pending and flights == self._flights:
            return
        self._flights = copy.deepcopy(flights)
        self._refresh_tree(preserve_pending=preserve_pending)

    def get_flights(self) -> list[FlightSchedule]:
        return copy.deepcopy(self._flights)

    def has_pending_changes(self) -> bool:
        return self._draft.changed()

    def read_pending(self) -> None:
        action = "Обновить рейс" if self._selected_idx is not None else "Добавить рейс"
        self._draft.require_applied(self._error_var, f"Строка рейса не применена. Нажмите «{action}» или «Отменить ввод».")
        self._error_var.set("")

    def add_flight(self, flight: FlightSchedule) -> None:
        self._flights.append(copy.deepcopy(flight))
        if not self._draft.changed():
            self._selected_idx = len(self._flights) - 1
        self._refresh_tree(preserve_pending=True)
        self._emit()

    def remove_flight(self, index: int) -> None:
        if 0 <= index < len(self._flights):
            self._flights.pop(index)
            self._refresh_tree(preserve_pending=True)
            self._emit()

    def _refresh_tree(self, *, preserve_pending: bool = False) -> None:
        self.tree.delete(*self.tree.get_children())
        for idx, fl in enumerate(self._flights):
            self.tree.insert("", "end", iid=str(idx), values=(
                fl.flight_id, f"{fl.arrival_sec / SECONDS_PER_HOUR:.6g}",
                f"{fl.cutoff_sec / SECONDS_PER_HOUR:.6g}", "Да" if fl.is_outbound else "Нет",
            ))
        index = min(self._selected_idx or 0, len(self._flights) - 1) if self._flights else None
        self._select(index, preserve_pending=preserve_pending)

    def _select(self, index: int | None, *, preserve_pending: bool = False) -> None:
        self._selected_idx = index
        if index is None:
            values = "F1", "10", "8", False
        else:
            fl = self._flights[index]
            values = (fl.flight_id, number_text(fl.arrival_sec / SECONDS_PER_HOUR),
                      number_text(fl.cutoff_sec / SECONDS_PER_HOUR), fl.is_outbound)
            self.tree.selection_set(str(index))
            self.tree.see(str(index))
        self._draft.load(values, preserve_pending=preserve_pending)
        if not self._draft.changed():
            self._error_var.set("")

    def _on_select_row(self, _event: tk.Event | None = None) -> None:
        sel = self.tree.selection()
        if not sel or int(sel[0]) == self._selected_idx:
            return
        try:
            self.read_pending()
        except ValueError:
            if self._selected_idx is not None:
                self.tree.selection_set(str(self._selected_idx))
                self.tree.focus(str(self._selected_idx))
            return
        self._select(int(sel[0]))

    def _discard_row(self) -> None:
        self._draft.reset()
        self._error_var.set("")

    def _read_row(self, existing: FlightSchedule | None = None) -> FlightSchedule:
        def time(variable: tk.StringVar, original: float | None, label: str) -> float:
            value = original if original is not None and not self._draft.changed(variable) else (
                parse_number(variable.get(), label) * SECONDS_PER_HOUR
            )
            if not 0 <= value <= SECONDS_PER_DAY:
                raise ValueError(f"«{label}»: введите время от 0 до 24 ч.")
            return value

        flight_id = self._id_var.get().strip()
        if not flight_id:
            raise ValueError("Введите ID рейса.")
        if existing is not None and not self._draft.changed(self._id_var):
            flight_id = existing.flight_id
        return FlightSchedule(
            flight_id, time(self._arr_var, None if existing is None else existing.arrival_sec, "Прибытие"),
            time(self._cut_var, None if existing is None else existing.cutoff_sec, "Порог"), self._out_var.get(),
        )

    def _handle_add(self) -> None:
        try:
            new = self._read_row()
        except ValueError as exc:
            self._error_var.set(str(exc))
            return
        self._draft.accept()
        self.add_flight(new)

    def _handle_update(self) -> None:
        idx = self._selected_idx
        if idx is None:
            self._error_var.set("Выберите рейс или нажмите «Добавить рейс».")
            return
        try:
            row = self._read_row(self._flights[idx])
        except ValueError as exc:
            self._error_var.set(str(exc))
            return
        self._flights[idx] = row
        self._refresh_tree()
        self._emit()

    def _handle_delete(self) -> None:
        if self._selected_idx is None:
            return
        try:
            self.read_pending()
        except ValueError:
            return
        self.remove_flight(self._selected_idx)

    def _emit(self) -> None:
        if self._on_change is not None:
            self._on_change(self.get_flights())
