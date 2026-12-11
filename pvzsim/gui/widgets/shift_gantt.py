"""Interactive Tkinter widget for editing employee shifts and visualizing a Gantt chart."""

from __future__ import annotations

import copy
import tkinter as tk
from collections.abc import Callable
from tkinter import ttk

from pvzsim.gui.widgets._draft import Draft, number_text, parse_integer, parse_number
from pvzsim.gui.widgets._layout import error_label, note_label, number_fields
from pvzsim.model.config import (
    SECONDS_PER_HOUR,
    EmployeeConfig,
    ScenarioConfig,
    ShiftInterval,
    StaffConfig,
)

_EMPLOYEE_PENDING = "Строка сотрудника не применена. Нажмите «Обновить сотрудника» или «Отменить ввод»."
_SHIFT_PENDING = "Строка смены не применена. Нажмите «Обновить смену» или «Отменить ввод»."


def _parse_weekdays(raw: str) -> list[int] | None:
    text = raw.strip()
    if not text or text.lower() in ("all", "none", "ежедневно", "все"):
        return None
    if text.lower() in ("нет", "нет дней"):
        return []
    parts = [p.strip() for p in text.replace(";", ",").replace(" ", ",").split(",") if p.strip()]
    if not parts:
        return None
    days: list[int] = []
    for part in parts:
        try:
            d = int(part)
        except ValueError as exc:
            raise ValueError(f"Некорректный день недели {part!r}; ожидаются числа 0..6.") from exc
        if not (0 <= d <= 6):
            raise ValueError(f"День недели {d} должен быть в диапазоне 0..6 (Пн=0..Вс=6).")
        if d not in days:
            days.append(d)
    return sorted(days)


def _format_weekdays_input(weekdays: list[int] | None) -> str:
    if weekdays is None:
        return ""
    if not weekdays:
        return "нет"
    return ",".join(str(d) for d in weekdays)


def _format_weekdays_display(weekdays: list[int] | None) -> str:
    if weekdays is None:
        return "Ежедневно"
    if not weekdays:
        return "Нет дней"
    return ",".join(str(d) for d in weekdays)


def compute_daily_staff_hours(staff_cfg: StaffConfig) -> float:
    """Compute average planned daily staff-hours, excluding breaks."""
    total = 0.0
    for emp in staff_cfg.employees:
        if emp.weekdays is None:
            weight = 1.0
        else:
            valid = {int(d) for d in emp.weekdays if 0 <= int(d) <= 6}
            weight = len(valid) / 7.0
        if weight <= 0.0:
            continue
        emp_hours = 0.0
        for sh in emp.shifts:
            dur = max(0.0, float(sh.end_sec) - float(sh.start_sec)) / SECONDS_PER_HOUR
            if sh.break_start_sec is not None and sh.break_end_sec is not None:
                overlap = max(
                    0.0,
                    min(float(sh.end_sec), float(sh.break_end_sec))
                    - max(float(sh.start_sec), float(sh.break_start_sec)),
                )
                dur = max(0.0, dur - overlap / SECONDS_PER_HOUR)
            emp_hours += dur
        total += emp_hours * weight
    return float(total)


class ShiftGantt(ttk.Frame):
    """Widget for editing employees, shifts, breaks, and viewing a `tk.Canvas` Gantt chart."""

    def __init__(
        self,
        master: tk.Misc,
        config: ScenarioConfig | None = None,
        *,
        on_change: Callable[[ScenarioConfig], None] | None = None,
    ) -> None:
        super().__init__(master, padding=6)
        self._on_change = on_change
        self._config: ScenarioConfig = (
            copy.deepcopy(config) if config is not None else ScenarioConfig.default_ozon()
        )
        self._syncing = False
        self._selected_emp_idx: int | None = None
        self._selected_shift_idx: int | None = None

        self.c_fitting_var = tk.StringVar(self, value=str(self._config.staff.c_fitting))
        self.lock_fitting_var = tk.BooleanVar(self, value=bool(self._config.staff.lock_staff_on_fitting))
        self._scalar_draft = Draft(self.c_fitting_var, self.lock_fitting_var)

        self.emp_id_var = tk.StringVar(self, value="E1")
        self.emp_name_var = tk.StringVar(self, value="Оператор 1")
        self.weekdays_var = tk.StringVar(self, value="")
        self._employee_draft = Draft(self.emp_id_var, self.emp_name_var, self.weekdays_var)

        self.start_hour_var = tk.StringVar(self, value="9")
        self.end_hour_var = tk.StringVar(self, value="21")
        self.break_start_hour_var = tk.StringVar(self, value="")
        self.break_end_hour_var = tk.StringVar(self, value="")
        self._shift_draft = Draft(self.start_hour_var, self.end_hour_var, self.break_start_hour_var, self.break_end_hour_var)

        self.staff_hours_var = tk.StringVar(self, value="Человеко-часы/сут: 0.0 ч")
        self.error_var = tk.StringVar(self)
        self.employee_error_var = tk.StringVar(self)
        self.shift_error_var = tk.StringVar(self)

        self._build_ui()
        self.refresh_from_config()

    @property
    def daily_staff_hours(self) -> float:
        """Return total daily staff-hours for the current configuration."""
        return compute_daily_staff_hours(self._config.staff)

    def _build_ui(self) -> None:
        self.columnconfigure(0, weight=1)

        # Top staff options
        top_frame = ttk.Frame(self, padding=4)
        top_frame.grid(row=1, column=0, sticky="ew", pady=(0, 4))
        top_frame.columnconfigure(1, weight=1)

        note_label(
            top_frame,
            "При общем перерыве вход закрывается по графику. Перерыв начинается после обслуживания клиентов внутри.",
        ).grid(
            row=0, column=0, columnspan=2, sticky="ew", pady=(0, 4)
        )
        ttk.Label(top_frame, text="Кабинки, шт.").grid(row=1, column=0, sticky="w", padx=(0, 4), pady=(4, 0))
        self.c_fitting_entry = ttk.Entry(top_frame, textvariable=self.c_fitting_var, width=6, font="TkFixedFont")
        self.c_fitting_entry.grid(row=1, column=1, sticky="ew", pady=(4, 0))

        self.lock_chk = ttk.Checkbutton(
            top_frame,
            text="Сотрудник ждёт окончания примерки",
            variable=self.lock_fitting_var,
            command=self._commit_changes,
        )
        self.lock_chk.grid(row=2, column=0, columnspan=2, sticky="w", pady=(4, 0))
        self._scalar_error_label = error_label(top_frame, self.error_var, row=3, column=0, columnspan=2)

        # Stack the employee and shift forms to fit the settings column.
        mid_frame = ttk.Frame(self)
        mid_frame.grid(row=2, column=0, sticky="ew", pady=(0, 4))
        mid_frame.columnconfigure(0, weight=1)

        # Employees pane
        emp_box = ttk.LabelFrame(mid_frame, text="Сотрудники", padding=4)
        emp_box.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        emp_box.columnconfigure(0, weight=1)

        self.emp_tree = ttk.Treeview(
            emp_box,
            columns=("emp_id", "name", "weekdays", "shifts"),
            show="headings",
            height=4,
            selectmode="browse",
        )
        self.emp_tree.heading("emp_id", text="ID")
        self.emp_tree.heading("name", text="Имя")
        self.emp_tree.heading("weekdays", text="Дни (0..6)")
        self.emp_tree.heading("shifts", text="Смен")
        self.emp_tree.column("emp_id", width=52, anchor="center")
        self.emp_tree.column("name", width=110, anchor="w")
        self.emp_tree.column("weekdays", width=85, anchor="center")
        self.emp_tree.column("shifts", width=45, anchor="center")
        self.emp_tree.grid(row=0, column=0, sticky="ew")
        emp_vbar = ttk.Scrollbar(emp_box, orient="vertical", command=self.emp_tree.yview)
        emp_vbar.grid(row=0, column=1, sticky="ns")
        self.emp_tree.configure(yscrollcommand=emp_vbar.set)
        self.emp_tree.bind("<<TreeviewSelect>>", self._on_emp_select)

        emp_fields = ttk.Frame(emp_box, padding=(0, 4, 0, 0))
        emp_fields.grid(row=1, column=0, columnspan=2, sticky="ew")
        number_fields(emp_fields, (("ID", self.emp_id_var), ("Имя", self.emp_name_var), ("Дни (0–6)", self.weekdays_var)))

        emp_btns = ttk.Frame(emp_box, padding=(0, 4, 0, 0))
        emp_btns.grid(row=2, column=0, columnspan=2, sticky="ew")
        self._row_buttons(emp_btns, (
            ("Обновить сотрудника", self._update_employee), ("Добавить сотрудника", self._add_employee),
            ("Удалить сотрудника", self._delete_employee), ("Отменить ввод", self._discard_employee),
        ))
        self._employee_error_label = error_label(emp_box, self.employee_error_var, row=3, column=0, columnspan=2)
        note_label(emp_box, "Пн = 0, Вс = 6. Пустое поле означает ежедневно, «нет» — ни одного дня.").grid(
            row=4, column=0, columnspan=2, sticky="ew"
        )

        # Shifts pane
        shift_box = ttk.LabelFrame(mid_frame, text="Смены выбранного сотрудника (ч)", padding=4)
        shift_box.grid(row=1, column=0, sticky="ew")
        shift_box.columnconfigure(0, weight=1)

        self.shift_tree = ttk.Treeview(
            shift_box,
            columns=("idx", "start", "end", "brk"),
            show="headings",
            height=4,
            selectmode="browse",
        )
        self.shift_tree.heading("idx", text="#")
        self.shift_tree.heading("start", text="Начало")
        self.shift_tree.heading("end", text="Конец")
        self.shift_tree.heading("brk", text="Перерыв")
        self.shift_tree.column("idx", width=35, anchor="center")
        self.shift_tree.column("start", width=65, anchor="e")
        self.shift_tree.column("end", width=65, anchor="e")
        self.shift_tree.column("brk", width=95, anchor="center")
        self.shift_tree.grid(row=0, column=0, sticky="ew")
        shift_vbar = ttk.Scrollbar(shift_box, orient="vertical", command=self.shift_tree.yview)
        shift_vbar.grid(row=0, column=1, sticky="ns")
        self.shift_tree.configure(yscrollcommand=shift_vbar.set)
        self.shift_tree.bind("<<TreeviewSelect>>", self._on_shift_select)

        sh_fields = ttk.Frame(shift_box, padding=(0, 4, 0, 0))
        sh_fields.grid(row=1, column=0, columnspan=2, sticky="ew")
        number_fields(sh_fields, (
            ("Начало, ч", self.start_hour_var), ("Конец, ч", self.end_hour_var),
            ("Перерыв с, ч", self.break_start_hour_var), ("Перерыв до, ч", self.break_end_hour_var),
        ))

        sh_btns = ttk.Frame(shift_box, padding=(0, 4, 0, 0))
        sh_btns.grid(row=2, column=0, columnspan=2, sticky="ew")
        self._row_buttons(sh_btns, (
            ("Обновить смену", self._update_shift), ("Добавить смену", self._add_shift),
            ("Удалить смену", self._delete_shift), ("Отменить ввод", self._discard_shift),
        ))
        self._shift_error_label = error_label(shift_box, self.shift_error_var, row=3, column=0, columnspan=2)

        # Visual Gantt chart on tk.Canvas
        gantt_frame = ttk.Frame(self, padding=4)
        gantt_frame.grid(row=0, column=0, sticky="nsew")
        gantt_frame.columnconfigure(0, weight=1)
        gantt_frame.rowconfigure(0, weight=1)

        self.gantt_canvas = tk.Canvas(
            gantt_frame,
            width=320,
            height=208,
            background="#FFFFFF",
            highlightthickness=0,
        )
        self.gantt_canvas.grid(row=0, column=0, sticky="nsew")
        self.gantt_canvas.bind("<Configure>", lambda _e: self._draw_gantt())
        note_label(gantt_frame, "Синяя полоса — смена; штриховка — плановый перерыв. Дни работы указаны в таблице.").grid(
            row=1, column=0, sticky="ew", pady=(4, 0)
        )
        note_label(gantt_frame, textvariable=self.staff_hours_var).grid(row=2, column=0, sticky="ew")

        self.c_fitting_entry.bind("<Return>", lambda _e: self._commit_changes())
        self.c_fitting_entry.bind("<FocusOut>", lambda _e: self._commit_changes())

    @staticmethod
    def _row_buttons(master: ttk.Frame, buttons: tuple[tuple[str, Callable[[], None]], ...]) -> None:
        for i, (text, command) in enumerate(buttons):
            ttk.Button(master, text=text, command=command).grid(
                row=i // 2, column=i % 2, sticky="ew", padx=(0, 4), pady=(0, 4)
            )

    def set_config(self, config: ScenarioConfig, *, preserve_pending: bool = False) -> None:
        """Bind a new `ScenarioConfig` and refresh UI without firing `on_change`."""
        if not isinstance(config, ScenarioConfig):
            raise TypeError(f"config must be ScenarioConfig, got {type(config).__name__}")
        same_employees = config.staff.employees == self._config.staff.employees
        self._config = copy.deepcopy(config)
        self._syncing = True
        try:
            staff = config.staff
            self._scalar_draft.load(
                (str(staff.c_fitting), staff.lock_staff_on_fitting),
                preserve_pending=preserve_pending,
            )
            if not (preserve_pending and same_employees):
                self._populate_employees(preserve_employee=preserve_pending, preserve_shift=preserve_pending)
            if not self._scalar_draft.changed():
                self.error_var.set("")
        finally:
            self._syncing = False
        self._update_summary_and_gantt()

    def refresh_from_config(self) -> None:
        """Sync UI tables, inputs, staff-hours summary, and Gantt chart from `self._config`."""
        self.set_config(self._config)

    def _populate_employees(self, *, preserve_employee: bool = False, preserve_shift: bool = False) -> None:
        emps = self._config.staff.employees
        prev_idx = self._selected_emp_idx
        self.emp_tree.delete(*self.emp_tree.get_children())
        for idx, emp in enumerate(emps):
            self.emp_tree.insert(
                "",
                "end",
                iid=str(idx),
                values=(
                    emp.emp_id,
                    emp.name,
                    _format_weekdays_display(emp.weekdays),
                    len(emp.shifts),
                ),
            )
        if emps:
            target = 0 if prev_idx is None or prev_idx >= len(emps) else prev_idx
            self._selected_emp_idx = target
            self.emp_tree.selection_set(str(target))
            self.emp_tree.see(str(target))
            self._load_employee_inputs(target, preserve_employee=preserve_employee, preserve_shift=preserve_shift)
        else:
            self._selected_emp_idx = None
            self._employee_draft.load(("E1", "Оператор 1", ""), preserve_pending=preserve_employee)
            self._populate_shifts([], preserve_pending=preserve_shift)
        if not self._employee_draft.changed():
            self.employee_error_var.set("")

    def _load_employee_inputs(self, emp_idx: int, *, preserve_employee: bool = False, preserve_shift: bool = False) -> None:
        emps = self._config.staff.employees
        if not (0 <= emp_idx < len(emps)):
            return
        emp = emps[emp_idx]
        self._selected_emp_idx = emp_idx
        self._employee_draft.load((emp.emp_id, emp.name, _format_weekdays_input(emp.weekdays)),
                                  preserve_pending=preserve_employee)
        self._populate_shifts(emp.shifts, preserve_pending=preserve_shift)

    def _populate_shifts(self, shifts: list[ShiftInterval], *, preserve_pending: bool = False) -> None:
        prev_sh = self._selected_shift_idx
        self.shift_tree.delete(*self.shift_tree.get_children())
        for idx, sh in enumerate(shifts):
            if sh.break_start_sec is not None and sh.break_end_sec is not None:
                brk_txt = (
                    f"{sh.break_start_sec / SECONDS_PER_HOUR:g}–"
                    f"{sh.break_end_sec / SECONDS_PER_HOUR:g}"
                )
            else:
                brk_txt = "—"
            self.shift_tree.insert(
                "",
                "end",
                iid=str(idx),
                values=(
                    idx + 1,
                    f"{sh.start_sec / SECONDS_PER_HOUR:g}",
                    f"{sh.end_sec / SECONDS_PER_HOUR:g}",
                    brk_txt,
                ),
            )
        if shifts:
            target = 0 if prev_sh is None or prev_sh >= len(shifts) else prev_sh
            self._selected_shift_idx = target
            self.shift_tree.selection_set(str(target))
            self.shift_tree.see(str(target))
            self._load_shift_inputs(shifts[target], preserve_pending=preserve_pending)
        else:
            self._selected_shift_idx = None
            self._shift_draft.load(("9", "21", "", ""), preserve_pending=preserve_pending)
        if not self._shift_draft.changed():
            self.shift_error_var.set("")

    def _load_shift_inputs(self, sh: ShiftInterval, *, preserve_pending: bool = False) -> None:
        self._shift_draft.load(tuple(number_text(None if value is None else value / SECONDS_PER_HOUR)
                                     for value in (sh.start_sec, sh.end_sec, sh.break_start_sec, sh.break_end_sec)),
                               preserve_pending=preserve_pending)

    def _on_emp_select(self, _event: tk.Event[tk.Misc] | None = None) -> None:
        sel = self.emp_tree.selection()
        if sel and int(sel[0]) != self._selected_emp_idx:
            try:
                self._require_employee_applied()
                self._require_shift_applied()
            except ValueError:
                if self._selected_emp_idx is not None:
                    self.emp_tree.selection_set(str(self._selected_emp_idx))
                    self.emp_tree.focus(str(self._selected_emp_idx))
                return
            self._selected_shift_idx = None
            self._load_employee_inputs(int(sel[0]))

    def _on_shift_select(self, _event: tk.Event[tk.Misc] | None = None) -> None:
        if self._selected_emp_idx is None:
            return
        sel = self.shift_tree.selection()
        if not sel:
            return
        idx = int(sel[0])
        emp = self._config.staff.employees[self._selected_emp_idx]
        if idx != self._selected_shift_idx and 0 <= idx < len(emp.shifts):
            try:
                self._require_shift_applied()
            except ValueError:
                if self._selected_shift_idx is not None:
                    self.shift_tree.selection_set(str(self._selected_shift_idx))
                    self.shift_tree.focus(str(self._selected_shift_idx))
                return
            self._selected_shift_idx = idx
            self._load_shift_inputs(emp.shifts[idx])

    def _require_employee_applied(self) -> None:
        message = _EMPLOYEE_PENDING if self._selected_emp_idx is not None else (
            "Строка сотрудника не применена. Нажмите «Добавить сотрудника» или «Отменить ввод»."
        )
        self._employee_draft.require_applied(self.employee_error_var, message)

    def _require_shift_applied(self) -> None:
        message = _SHIFT_PENDING if self._selected_shift_idx is not None else (
            "Строка смены не применена. Нажмите «Добавить смену» или «Отменить ввод»."
        )
        self._shift_draft.require_applied(self.shift_error_var, message)

    def _discard_employee(self) -> None:
        self._employee_draft.reset()
        self.employee_error_var.set("")

    def _discard_shift(self) -> None:
        self._shift_draft.reset()
        self.shift_error_var.set("")

    def _build_shift_from_inputs(self, existing: ShiftInterval | None = None) -> ShiftInterval:
        def seconds(variable: tk.StringVar, field: str, label: str, optional: bool = False) -> float | None:
            if existing is not None and not self._shift_draft.changed(variable):
                return getattr(existing, field)
            raw = variable.get()
            return None if optional and not raw.strip() else parse_number(raw, label) * SECONDS_PER_HOUR

        start = seconds(self.start_hour_var, "start_sec", "Начало смены, ч")
        end = seconds(self.end_hour_var, "end_sec", "Конец смены, ч")
        assert start is not None and end is not None
        if not (0.0 <= start < end <= 24.0 * SECONDS_PER_HOUR):
            raise ValueError("Интервал смены должен удовлетворять 0 <= Начало < Конец <= 24.")

        b_start_sec = seconds(self.break_start_hour_var, "break_start_sec", "Начало перерыва, ч", True)
        b_end_sec = seconds(self.break_end_hour_var, "break_end_sec", "Конец перерыва, ч", True)
        if b_start_sec is not None and b_end_sec is not None:
            if not (start <= b_start_sec < b_end_sec <= end):
                raise ValueError(
                    "Перерыв должен находиться внутри смены: Начало <= Пер. с < Пер. по <= Конец."
                )
        elif (b_start_sec is None) != (b_end_sec is None):
            raise ValueError("Укажите обе границы перерыва или оставьте обе пустыми.")

        return ShiftInterval(
            start_sec=start,
            end_sec=end,
            break_start_sec=b_start_sec,
            break_end_sec=b_end_sec,
        )

    def _add_employee(self) -> None:
        try:
            if self._selected_emp_idx is not None:
                self._require_shift_applied()
            emp_id = self.emp_id_var.get().strip()
            if not emp_id:
                raise ValueError("Введите ID сотрудника.")
            name = self.emp_name_var.get().strip() or emp_id
            weekdays = _parse_weekdays(self.weekdays_var.get())
            shift = self._build_shift_from_inputs()
            new_emp = EmployeeConfig(
                emp_id=emp_id,
                name=name,
                shifts=[shift],
                weekdays=weekdays,
            )
            self._config.staff.employees.append(new_emp)
            self._selected_emp_idx = len(self._config.staff.employees) - 1
            self._selected_shift_idx = 0
            self._populate_employees()
            self._commit_row_change()
        except ValueError as exc:
            self.employee_error_var.set(str(exc))

    def _update_employee(self) -> None:
        emps = self._config.staff.employees
        if self._selected_emp_idx is None or not (0 <= self._selected_emp_idx < len(emps)):
            self.employee_error_var.set("Выберите сотрудника для обновления.")
            return
        try:
            emp_id = self.emp_id_var.get().strip()
            if not emp_id:
                raise ValueError("Введите ID сотрудника.")
            name = self.emp_name_var.get().strip() or emp_id
            weekdays = _parse_weekdays(self.weekdays_var.get())
            emp = emps[self._selected_emp_idx]
            if self._employee_draft.changed(self.emp_id_var):
                emp.emp_id = emp_id
            if self._employee_draft.changed(self.emp_name_var):
                emp.name = name
            if self._employee_draft.changed(self.weekdays_var):
                emp.weekdays = weekdays
            self._populate_employees(preserve_shift=True)
            self._commit_row_change()
        except ValueError as exc:
            self.employee_error_var.set(str(exc))

    def _delete_employee(self) -> None:
        emps = self._config.staff.employees
        if self._selected_emp_idx is None or not (0 <= self._selected_emp_idx < len(emps)):
            return
        try:
            self._require_employee_applied()
            self._require_shift_applied()
        except ValueError:
            return
        emps.pop(self._selected_emp_idx)
        if emps:
            self._selected_emp_idx = min(self._selected_emp_idx, len(emps) - 1)
        else:
            self._selected_emp_idx = None
        self._selected_shift_idx = 0
        self._populate_employees()
        self._commit_row_change()

    def _add_shift(self) -> None:
        emps = self._config.staff.employees
        if self._selected_emp_idx is None or not (0 <= self._selected_emp_idx < len(emps)):
            self.shift_error_var.set("Сначала выберите сотрудника.")
            return
        try:
            shift = self._build_shift_from_inputs()
            emp = emps[self._selected_emp_idx]
            emp.shifts.append(shift)
            self._selected_shift_idx = len(emp.shifts) - 1
            self._populate_employees(preserve_employee=True)
            self._commit_row_change()
        except ValueError as exc:
            self.shift_error_var.set(str(exc))

    def _update_shift(self) -> None:
        emps = self._config.staff.employees
        if self._selected_emp_idx is None or not (0 <= self._selected_emp_idx < len(emps)):
            self.shift_error_var.set("Сначала выберите сотрудника.")
            return
        emp = emps[self._selected_emp_idx]
        if self._selected_shift_idx is None or not (0 <= self._selected_shift_idx < len(emp.shifts)):
            self.shift_error_var.set("Выберите смену для обновления.")
            return
        try:
            shift = self._build_shift_from_inputs(emp.shifts[self._selected_shift_idx])
            emp.shifts[self._selected_shift_idx] = shift
            self._populate_employees(preserve_employee=True)
            self._commit_row_change()
        except ValueError as exc:
            self.shift_error_var.set(str(exc))

    def _delete_shift(self) -> None:
        emps = self._config.staff.employees
        if self._selected_emp_idx is None or not (0 <= self._selected_emp_idx < len(emps)):
            return
        emp = emps[self._selected_emp_idx]
        if self._selected_shift_idx is None or not (0 <= self._selected_shift_idx < len(emp.shifts)):
            return
        try:
            self._require_shift_applied()
        except ValueError:
            return
        emp.shifts.pop(self._selected_shift_idx)
        self._selected_shift_idx = (
            min(self._selected_shift_idx, len(emp.shifts) - 1) if emp.shifts else None
        )
        self._populate_employees(preserve_employee=True)
        self._commit_row_change()

    def _read_scalars(self, target: ScenarioConfig) -> None:
        if not self._scalar_draft.changed():
            return
        try:
            c_fit = parse_integer(self.c_fitting_var.get(), "Число кабинок")
            if c_fit < 0:
                raise ValueError("Число кабинок не может быть отрицательным.")
        except ValueError as exc:
            self.error_var.set(str(exc))
            raise
        target.staff.c_fitting = c_fit
        target.staff.lock_staff_on_fitting = self.lock_fitting_var.get()
        self.error_var.set("")

    def has_pending_changes(self) -> bool:
        return any(draft.changed() for draft in (self._scalar_draft, self._employee_draft, self._shift_draft))

    def read_pending(self, target: ScenarioConfig) -> None:
        self.employee_error_var.set("")
        self.shift_error_var.set("")
        self._require_employee_applied()
        self._require_shift_applied()
        self._read_scalars(target)

    @property
    def pending_error_widget(self) -> ttk.Label:
        if self.employee_error_var.get():
            return self._employee_error_label
        if self.shift_error_var.get():
            return self._shift_error_label
        return self._scalar_error_label

    def show_config_error(self, field: str, message: str) -> ttk.Label:
        if ".shifts" in field:
            self.shift_error_var.set(message)
            return self._shift_error_label
        if field.startswith("employees"):
            self.employee_error_var.set(message)
            return self._employee_error_label
        self.error_var.set(message)
        return self._scalar_error_label

    def accept_config(self, config: ScenarioConfig) -> None:
        self._config = copy.deepcopy(config)
        self._scalar_draft.accept()
        self.error_var.set("")
        self._update_summary_and_gantt()

    def apply_to_config(self) -> ScenarioConfig:
        """Apply the staff draft after confirming the edit rows are applied."""
        self.read_pending(self._config)
        self.accept_config(self._config)
        return self._config

    def _commit_row_change(self) -> None:
        if not self._commit_changes():
            self._update_summary_and_gantt()
            self._emit()

    def _commit_changes(self) -> bool:
        if self._syncing or not self._scalar_draft.changed():
            return False
        try:
            self._read_scalars(self._config)
        except ValueError:
            return False
        self.accept_config(self._config)
        self._emit()
        return True

    def _emit(self) -> None:
        if self._on_change is not None:
            self._on_change(copy.deepcopy(self._config))

    def _update_summary_and_gantt(self) -> None:
        hours = compute_daily_staff_hours(self._config.staff)
        n_emps = len(self._config.staff.employees)
        n_shifts = sum(len(e.shifts) for e in self._config.staff.employees)
        self.staff_hours_var.set(
            f"Человеко-часы/сут: {hours:.2f} ч | Сотрудников: {n_emps} | Смен: {n_shifts}"
        )
        self.gantt_canvas.configure(height=max(208, 46 + 22 * n_emps))
        self._draw_gantt()

    def _draw_gantt(self) -> None:
        canvas = self.gantt_canvas
        canvas.delete("all")

        w = canvas.winfo_width()
        h = canvas.winfo_height()
        if w <= 1:
            w = 320
        if h <= 1:
            h = 208

        left_pad = 58
        right_pad = 24
        top_pad = 12
        bottom_pad = 24
        plot_w = max(80, w - left_pad - right_pad)
        plot_h = max(40, h - top_pad - bottom_pad)

        def x_for_hour(hour: float) -> float:
            return left_pad + (max(0.0, min(24.0, hour)) / 24.0) * plot_w

        # Background grid & hour axis (0..24)
        for hr in range(0, 25, 4):
            x = x_for_hour(float(hr))
            canvas.create_line(x, top_pad, x, top_pad + plot_h, fill="#E2E8F0", width=1)
            canvas.create_text(
                x,
                top_pad + plot_h + 11,
                text=f"{hr:02d}:00",
                fill="#475569",
                font="TkFixedFont",
            )

        emps = self._config.staff.employees
        if not emps:
            canvas.create_text(
                left_pad + plot_w / 2,
                top_pad + plot_h / 2,
                text="Нет сотрудников в расписании",
                fill="#475569",
                font="TkDefaultFont",
            )
            return

        row_h = max(20.0, min(40.0, plot_h / max(1, len(emps))))
        bar_pad = max(3.0, row_h * 0.18)
        break_fill = "#D97706"

        for idx, emp in enumerate(emps):
            y0 = top_pad + idx * row_h
            y1 = y0 + row_h
            ymid = 0.5 * (y0 + y1)

            if idx % 2 == 1:
                canvas.create_rectangle(
                    left_pad, y0, left_pad + plot_w, y1, fill="#F8FAFC", outline=""
                )
            label_text = emp.emp_id if len(emp.emp_id) < 6 else f"{emp.emp_id[:5]}…"
            canvas.create_text(
                left_pad - 6,
                ymid,
                text=label_text,
                anchor="e",
                fill="#0F172A",
                font="TkFixedFont",
            )

            for sh in emp.shifts:
                s_h = float(sh.start_sec) / SECONDS_PER_HOUR
                e_h = float(sh.end_sec) / SECONDS_PER_HOUR
                if e_h <= s_h:
                    continue
                sx0 = x_for_hour(s_h)
                sx1 = x_for_hour(e_h)
                canvas.create_rectangle(
                    sx0,
                    y0 + bar_pad,
                    sx1,
                    y1 - bar_pad,
                    fill="#2563EB",
                    outline="",
                    width=1,
                )
                if sh.break_start_sec is not None and sh.break_end_sec is not None:
                    bs_h = float(sh.break_start_sec) / SECONDS_PER_HOUR
                    be_h = float(sh.break_end_sec) / SECONDS_PER_HOUR
                    if be_h > bs_h:
                        bx0 = x_for_hour(bs_h)
                        bx1 = x_for_hour(be_h)
                        canvas.create_rectangle(
                            bx0,
                            y0 + bar_pad + 1,
                            max(bx0 + 2, bx1),
                            y1 - bar_pad - 1,
                            fill=break_fill,
                            outline=break_fill,
                            stipple="gray50",
                        )

        canvas.create_rectangle(
            left_pad, top_pad, left_pad + plot_w, top_pad + plot_h, outline="#E2E8F0"
        )


__all__ = ["ShiftGantt", "compute_daily_staff_hours"]
