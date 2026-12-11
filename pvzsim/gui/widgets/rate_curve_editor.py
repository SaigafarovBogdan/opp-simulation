"""Editor for the daily piecewise-constant arrival intensity λ(t)."""

from __future__ import annotations

import copy
import tkinter as tk
from collections.abc import Callable
from tkinter import ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from pvzsim.gui.widgets._draft import Draft, number_text, parse_number
from pvzsim.gui.widgets._layout import error_label, note_label, number_fields
from pvzsim.model.config import SECONDS_PER_DAY, SECONDS_PER_HOUR, ScenarioConfig

_RateRow = tuple[float, float, float | None, float | None]
_ROW_PENDING = "Интервал не применён. Нажмите «Обновить» или «Отменить ввод»."


class RateCurveEditor(ttk.Frame):
    """Edit visit and order rates in 1/hour, keeping model values in seconds."""

    def __init__(
        self,
        master: tk.Misc,
        config: ScenarioConfig | None = None,
        *,
        on_change: Callable[[ScenarioConfig], None] | None = None,
    ) -> None:
        super().__init__(master, padding=4)
        self._on_change = on_change
        self._config = copy.deepcopy(config) if config is not None else ScenarioConfig.default_ozon()
        self._rows: list[_RateRow] = []
        self._selected_idx: int | None = None

        self.start_h_var = tk.StringVar(self, value="9")
        self.end_h_var = tk.StringVar(self, value="10")
        self.visit_h_var = tk.StringVar(self, value="6")
        self.order_h_var = tk.StringVar(self, value="6")
        self._row_draft = Draft(self.start_h_var, self.end_h_var, self.visit_h_var, self.order_h_var)

        self.cox_cv_var = tk.StringVar(self)
        self.return_only_share_var = tk.StringVar(self)
        self.p_early_visit_var = tk.StringVar(self)
        self._scalar_draft = Draft(self.cox_cv_var, self.return_only_share_var, self.p_early_visit_var)
        self._scalar_error = tk.StringVar(self)
        self._mode_note = tk.StringVar(self)
        self.summary_var = tk.StringVar(self)
        self.error_var = tk.StringVar(self)

        self._build_ui()
        self.refresh_from_config()

    @property
    def _mode_b(self) -> bool:
        return self._config.general.mode == "endogenous_B"

    def _build_ui(self) -> None:
        self.columnconfigure(0, weight=1)
        plot = ttk.Frame(self, height=224)
        plot.grid(row=0, column=0, sticky="ew")
        plot.grid_propagate(False)
        plot.columnconfigure(0, weight=1)
        plot.rowconfigure(0, weight=1)
        self.figure = Figure(figsize=(3.6, 2.3), dpi=96, facecolor="#FFFFFF")
        self.ax = self.figure.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.figure, master=plot)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        note_label(self, textvariable=self.summary_var).grid(row=1, column=0, sticky="ew", pady=(4, 0))
        note_label(self, textvariable=self._mode_note).grid(row=2, column=0, sticky="ew", pady=(0, 8))

        table = ttk.Frame(self)
        table.grid(row=3, column=0, sticky="ew")
        table.columnconfigure(0, weight=1)
        self.tree = ttk.Treeview(table, columns=("interval", "visit", "order"),
                                 show="headings", selectmode="browse", height=6)
        for key, title in (("interval", "Интервал, ч"), ("visit", "Визиты, 1/ч"), ("order", "Заказы, 1/ч")):
            self.tree.heading(key, text=title)
            self.tree.column(key, width=90, minwidth=70, anchor="center")
        self.tree.grid(row=0, column=0, sticky="ew")
        scrollbar = ttk.Scrollbar(table, orient="vertical", command=self.tree.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=scrollbar.set)
        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)

        row = ttk.Frame(self)
        row.grid(row=4, column=0, sticky="ew", pady=(4, 0))
        self.start_h_entry, self.end_h_entry, self.visit_h_entry, self.order_h_entry = number_fields(row, (
            ("Начало, ч", self.start_h_var), ("Конец, ч", self.end_h_var),
            ("Визиты, 1/ч", self.visit_h_var), ("Заказы, 1/ч", self.order_h_var),
        ))
        for entry in (self.start_h_entry, self.end_h_entry, self.visit_h_entry, self.order_h_entry):
            entry.bind("<Return>", lambda _e: self._update_selected_interval())

        buttons = ttk.Frame(self)
        buttons.grid(row=5, column=0, sticky="ew", pady=(4, 0))
        for col, (label, command) in enumerate((
            ("Обновить", self._update_selected_interval), ("Добавить", self._add_interval),
            ("Удалить", self._delete_selected_interval), ("Отменить ввод", self._cancel_interval),
        )):
            ttk.Button(buttons, text=label, command=command).grid(
                row=col // 2, column=col % 2, sticky="ew", padx=(0, 4), pady=(0, 4)
            )
        self.error_label = error_label(self, self.error_var, row=6, column=0, pady=(0, 4))
        note_label(self, "Новый интервал продлевает профиль до 24 ч или делит выбранный интервал.").grid(
            row=7, column=0, sticky="ew", pady=(0, 8)
        )

        scalars = ttk.Frame(self)
        scalars.grid(row=8, column=0, sticky="ew")
        self.cox_entry, self.return_share_entry, self.early_visit_entry = number_fields(scalars, (
            ("Дневной CV", self.cox_cv_var), ("Доля возвратов", self.return_only_share_var),
            ("Ранний визит (B)", self.p_early_visit_var),
        ))
        for entry in (self.cox_entry, self.return_share_entry, self.early_visit_entry):
            entry.bind("<Return>", lambda _e: self._commit_changes())
            entry.bind("<FocusOut>", lambda _e: self._commit_changes())
        self._scalar_error_label = error_label(self, self._scalar_error, row=9, column=0, pady=(4, 0))
        note_label(self, "Дневной CV задаёт случайный разброс интенсивности между днями. 0 — без разброса.").grid(
            row=10, column=0, sticky="ew", pady=(4, 0)
        )

    def set_config(self, config: ScenarioConfig, *, preserve_pending: bool = False) -> None:
        """Load the committed profile and optionally keep edited entries."""
        if not isinstance(config, ScenarioConfig):
            raise TypeError(f"config must be ScenarioConfig, got {type(config).__name__}")
        same_profile = all(getattr(config.arrivals, field) == getattr(self._config.arrivals, field) for field in (
            "breaks_sec", "rates_visit_per_sec", "rates_order_per_sec"
        ))
        self._config = copy.deepcopy(config)
        self._load_scalars(preserve_pending)
        if not (preserve_pending and same_profile):
            self._reload_profile(preserve_pending)
        self._set_mode_ui()
        self._refresh_plot()

    def refresh_from_config(self) -> None:
        self.set_config(self._config)

    def set_mode(self, mode: str) -> None:
        if mode != self._config.general.mode:
            self._config.general.mode = mode
            self._set_mode_ui()
            self._refresh_plot()

    def _load_scalars(self, preserve_pending: bool) -> None:
        arr = self._config.arrivals
        self._scalar_draft.load(tuple(number_text(x) for x in (
            arr.cox_cv, arr.return_only_share, arr.p_early_visit
        )), preserve_pending=preserve_pending)
        if not self._scalar_draft.changed():
            self._scalar_error.set("")

    def _reload_profile(self, preserve_pending: bool) -> None:
        arr = self._config.arrivals
        self._rows = [
            (start, end,
             arr.rates_visit_per_sec[idx] if idx < len(arr.rates_visit_per_sec) else None,
             arr.rates_order_per_sec[idx] if idx < len(arr.rates_order_per_sec) else None)
            for idx, (start, end) in enumerate(zip(arr.breaks_sec, arr.breaks_sec[1:]))
        ]
        self._populate_tree(preserve_pending=preserve_pending)
        if not self._row_draft.changed():
            self.error_var.set("")

    def _set_mode_ui(self) -> None:
        self.tree.configure(displaycolumns=("interval", "visit", "order") if self._mode_b else ("interval", "visit"))
        for entry in (self.order_h_entry, self.early_visit_entry):
            entry.state(["!disabled"] if self._mode_b else ["disabled"])
        self._mode_note.set("λ(t) — базовое число событий в час." if self._mode_b else
                            "λ(t) — базовые визиты в час. Заказы и ранние визиты действуют только в B.")

    def _populate_tree(self, *, preserve_pending: bool = False) -> None:
        self.tree.delete(*self.tree.get_children())
        for idx, (start, end, visit, order) in enumerate(self._rows):
            self.tree.insert("", "end", iid=str(idx), values=(
                f"{start / SECONDS_PER_HOUR:.6g}–{end / SECONDS_PER_HOUR:.6g}",
                "—" if visit is None else f"{visit * SECONDS_PER_HOUR:.6g}",
                "—" if order is None else f"{order * SECONDS_PER_HOUR:.6g}",
            ))
        if self._rows:
            idx = min(len(self._rows) - 1, self._selected_idx or 0)
            self._select_row(idx, preserve_pending=preserve_pending)
        else:
            self._selected_idx = None
            self._row_draft.load(("9", "10", "0", "0"), preserve_pending=preserve_pending)

    def _select_row(self, idx: int, *, preserve_pending: bool = False) -> None:
        self._selected_idx = idx
        s, e, v, o = self._rows[idx]
        self._row_draft.load((
            number_text(s / SECONDS_PER_HOUR), number_text(e / SECONDS_PER_HOUR),
            number_text(None if v is None else v * SECONDS_PER_HOUR),
            number_text(None if o is None else o * SECONDS_PER_HOUR),
        ), preserve_pending=preserve_pending)
        self.tree.selection_set(str(idx))
        self.tree.see(str(idx))

    def _on_tree_select(self, _event: tk.Event | None = None) -> None:
        selection = self.tree.selection()
        if not selection:
            return
        idx = int(selection[0])
        if idx == self._selected_idx:
            return
        if self._row_draft.changed() and self._selected_idx is not None:
            self.error_var.set(_ROW_PENDING)
            self.tree.selection_set(str(self._selected_idx))
            self.tree.focus(str(self._selected_idx))
            return
        self._select_row(idx)
        self.error_var.set("")

    def _cancel_interval(self) -> None:
        self._row_draft.reset()
        self.error_var.set("")

    def _read_row(self, existing: _RateRow | None) -> _RateRow:
        s, e, v, o = existing if existing is not None else (None, None, None, None)
        if s is None or self._row_draft.changed(self.start_h_var):
            s = parse_number(self.start_h_var.get(), "Начало, ч") * SECONDS_PER_HOUR
        if e is None or self._row_draft.changed(self.end_h_var):
            e = parse_number(self.end_h_var.get(), "Конец, ч") * SECONDS_PER_HOUR
        if v is None or self._row_draft.changed(self.visit_h_var):
            v = parse_number(self.visit_h_var.get(), "Визиты, 1/ч") / SECONDS_PER_HOUR
        if self._row_draft.changed(self.order_h_var) or ((self._mode_b or existing is None) and o is None):
            o = parse_number(self.order_h_var.get(), "Заказы, 1/ч") / SECONDS_PER_HOUR
        if not 0 <= s < e <= SECONDS_PER_DAY:
            raise ValueError("Границы интервала: 0 ≤ начало < конец ≤ 24 ч.")
        if v < 0 or (o is not None and o < 0):
            raise ValueError("Интенсивность не может быть отрицательной.")
        return s, e, v, o

    def set_interval_rates(self, index: int, visit_per_hour: float, order_per_hour: float) -> None:
        """Programmatically set rates (1/hour) for one interval."""
        if not 0 <= index < len(self._rows):
            raise IndexError(f"Interval index {index} out of range 0..{len(self._rows) - 1}")
        start, end, _, _ = self._rows[index]
        v = parse_number(visit_per_hour, "Визиты, 1/ч") / SECONDS_PER_HOUR
        o = parse_number(order_per_hour, "Заказы, 1/ч") / SECONDS_PER_HOUR
        if min(v, o) < 0:
            raise ValueError("Интенсивность не может быть отрицательной.")
        self._rows[index] = (start, end, v, o)
        if not self._row_draft.changed():
            self._selected_idx = index
        self._apply_rows(preserve_pending=True)

    def _update_selected_interval(self) -> None:
        idx = self._selected_idx
        if idx is None:
            self.error_var.set("Нажмите «Добавить», чтобы задать первый интервал.")
            return
        try:
            row = self._read_row(self._rows[idx])
            s, e, _, _ = row
            if idx > 0 and s <= self._rows[idx - 1][0]:
                raise ValueError("Начало пересекает предыдущий интервал.")
            if idx + 1 < len(self._rows) and e >= self._rows[idx + 1][1]:
                raise ValueError("Конец пересекает следующий интервал.")
            if idx > 0:
                prev_s, _, v, o = self._rows[idx - 1]
                self._rows[idx - 1] = prev_s, s, v, o
            if idx + 1 < len(self._rows):
                _, next_e, v, o = self._rows[idx + 1]
                self._rows[idx + 1] = e, next_e, v, o
            self._rows[idx] = row
            self._apply_rows()
        except ValueError as exc:
            self.error_var.set(str(exc))

    def _add_interval(self) -> None:
        try:
            if not self._rows:
                self._rows.append(self._read_row(None))
                self._selected_idx = 0
            else:
                self._row_draft.require_applied(self.error_var, _ROW_PENDING)
                _, end, v, o = self._rows[-1]
                if end < SECONDS_PER_DAY:
                    self._rows.append((end, min(SECONDS_PER_DAY, end + SECONDS_PER_HOUR), v, o))
                    self._selected_idx = len(self._rows) - 1
                else:
                    idx = self._selected_idx or 0
                    start, end, v, o = self._rows[idx]
                    mid = (start + end) / 2.0
                    if not start < mid < end:
                        raise ValueError("Интервал слишком короткий для разделения.")
                    self._rows[idx:idx + 1] = [(start, mid, v, o), (mid, end, v, o)]
                    self._selected_idx = idx + 1
            self._apply_rows()
        except ValueError as exc:
            self.error_var.set(str(exc))

    def _delete_selected_interval(self) -> None:
        try:
            self._row_draft.require_applied(self.error_var, _ROW_PENDING)
        except ValueError:
            return
        if len(self._rows) <= 1 or self._selected_idx is None:
            self.error_var.set("Оставьте в профиле хотя бы один интервал.")
            return
        idx = self._selected_idx
        start, _, _, _ = self._rows.pop(idx)
        if 0 < idx < len(self._rows):
            _, end, v, o = self._rows[idx]
            self._rows[idx] = start, end, v, o
        self._selected_idx = min(idx, len(self._rows) - 1)
        self._apply_rows()

    def _apply_rows(self, *, preserve_pending: bool = False) -> None:
        arr = self._config.arrivals
        arr.breaks_sec = [self._rows[0][0], *(row[1] for row in self._rows)]
        arr.rates_visit_per_sec = [row[2] for row in self._rows if row[2] is not None]
        arr.rates_order_per_sec = [row[3] for row in self._rows if row[3] is not None]
        self._populate_tree(preserve_pending=preserve_pending)
        if not self._row_draft.changed():
            self.error_var.set("")
        self._refresh_plot()
        if not self._commit_changes():
            self._emit()

    def _read_scalars(self, target: ScenarioConfig) -> None:
        changes = {}
        try:
            for field, variable, label in (
                ("cox_cv", self.cox_cv_var, "Дневной CV"),
                ("return_only_share", self.return_only_share_var, "Доля возвратов"),
                ("p_early_visit", self.p_early_visit_var, "Ранний визит (B)"),
            ):
                if not self._scalar_draft.changed(variable):
                    continue
                value = parse_number(variable.get(), label)
                if value < 0 or (field != "cox_cv" and value > 1):
                    bounds = "от 0 до 1" if field != "cox_cv" else "не меньше 0"
                    raise ValueError(f"«{label}»: введите значение {bounds}.")
                changes[field] = value
        except ValueError as exc:
            self._scalar_error.set(str(exc))
            raise
        self._scalar_error.set("")
        for field, value in changes.items():
            setattr(target.arrivals, field, value)

    def has_pending_changes(self) -> bool:
        return self._row_draft.changed() or self._scalar_draft.changed()

    def read_pending(self, target: ScenarioConfig) -> None:
        message = _ROW_PENDING if self._selected_idx is not None else "Интервал не применён. Нажмите «Добавить» или «Отменить ввод»."
        self.error_var.set("")
        self._row_draft.require_applied(self.error_var, message)
        self._read_scalars(target)

    @property
    def pending_error_widget(self) -> ttk.Label:
        return self.error_label if self.error_var.get() else self._scalar_error_label

    def accept_config(self, target: ScenarioConfig) -> None:
        self._config = copy.deepcopy(target)
        self._scalar_draft.accept()
        self._scalar_error.set("")
        self.error_var.set("")

    def apply_to_config(self) -> ScenarioConfig:
        self.read_pending(self._config)
        self._scalar_draft.accept()
        return self._config

    def _commit_changes(self) -> bool:
        if not self._scalar_draft.changed():
            return False
        try:
            self._read_scalars(self._config)
        except ValueError:
            return False
        self._scalar_draft.accept()
        self._emit()
        return True

    def _emit(self) -> None:
        if self._on_change is not None:
            self._on_change(copy.deepcopy(self._config))

    def _refresh_plot(self) -> None:
        self.ax.clear()
        for offset, color, linestyle, label in (
            (2, "#2563EB", "-", "Визиты"), (3, "#0D9488", "--", "Заказы")
        ):
            if not self._rows or (offset == 3 and not self._mode_b):
                continue
            bounds = [0, self._rows[0][0], *(row[1] for row in self._rows), SECONDS_PER_DAY]
            x = [t / SECONDS_PER_HOUR for t in bounds]
            y = [0, *((row[offset] * SECONDS_PER_HOUR) if row[offset] is not None else float("nan") for row in self._rows), 0, 0]
            self.ax.step(x, y, where="post", color=color, linewidth=1.8, linestyle=linestyle, label=label)
        visits = sum((end - start) * v for start, end, v, _ in self._rows if v is not None)
        orders = sum((end - start) * o for start, end, _, o in self._rows if o is not None)
        summary = f"Базовый профиль за сутки: визитов {visits:.1f}"
        self.summary_var.set(f"{summary} · заказов {orders:.1f}" if self._mode_b else summary)
        self.ax.set(xlim=(0.0, 24.0), xlabel="Время суток, ч", ylabel="λ(t), 1/ч")
        self.ax.set_xticks(range(0, 25, 4))
        self.ax.set_ylim(bottom=0.0)
        self.ax.tick_params(axis="both", labelsize=8, colors="#475569", length=2)
        self.ax.grid(axis="y", color="#E2E8F0", linewidth=0.7)
        self.ax.set_axisbelow(True)
        for side in ("top", "right"):
            self.ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            self.ax.spines[side].set_color("#E2E8F0")
        if self.ax.lines:
            self.ax.legend(loc="upper left", fontsize=8, ncols=2, frameon=False)
        self.figure.subplots_adjust(left=0.17, right=0.96, bottom=0.22, top=0.94)
        self.canvas.draw_idle()


__all__ = ["RateCurveEditor"]
