"""Interactive Tkinter widget for editing employee shifts and visualizing a Gantt chart."""

from __future__ import annotations

import copy
import math
import tkinter as tk
from collections.abc import Callable
from tkinter import ttk

from pvzsim.model.config import (
    SECONDS_PER_HOUR,
    EmployeeConfig,
    ScenarioConfig,
    ShiftInterval,
    StaffConfig,
)

BREAK_POLICIES: tuple[str, ...] = ("ignore", "zero_cap")


def _parse_float(raw: str, label: str) -> float:
    text = raw.strip().replace(",", ".")
    if not text:
        raise ValueError(f"Поле «{label}» не должно быть пустым.")
    try:
        val = float(text)
    except ValueError as exc:
        raise ValueError(f"Поле «{label}»: ожидается число, получено {raw!r}.") from exc
    if not math.isfinite(val):
        raise ValueError(f"Поле «{label}» должно быть конечным числом.")
    return val


def _parse_int(raw: str, label: str) -> int:
    text = raw.strip()
    if not text:
        raise ValueError(f"Поле «{label}» не должно быть пустым.")
    try:
        return int(text)
    except ValueError as exc:
        raise ValueError(f"Поле «{label}»: ожидается целое число, получено {raw!r}.") from exc


def _parse_weekdays(raw: str) -> list[int] | None:
    text = raw.strip()
    if not text or text.lower() in ("all", "none", "ежедневно", "все"):
        return None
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
    return ",".join(str(d) for d in weekdays)


def _format_weekdays_display(weekdays: list[int] | None) -> str:
    if weekdays is None:
        return "Ежедневно"
    if not weekdays:
        return "Нет дней"
    return ",".join(str(d) for d in weekdays)


def compute_daily_staff_hours(staff_cfg: StaffConfig) -> float:
    """Compute average daily paid/effective staff-hours across `staff_cfg.employees`."""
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
            if (
                staff_cfg.break_policy == "zero_cap"
                and sh.break_start_sec is not None
                and sh.break_end_sec is not None
            ):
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

        self.break_policy_var = tk.StringVar(value=self._config.staff.break_policy)
        self.c_fitting_var = tk.StringVar(value=str(self._config.staff.c_fitting))
        self.lock_fitting_var = tk.BooleanVar(value=bool(self._config.staff.lock_staff_on_fitting))

        self.emp_id_var = tk.StringVar(value="E1")
        self.emp_name_var = tk.StringVar(value="Оператор 1")
        self.weekdays_var = tk.StringVar(value="")

        self.start_hour_var = tk.StringVar(value="9")
        self.end_hour_var = tk.StringVar(value="21")
        self.break_start_hour_var = tk.StringVar(value="")
        self.break_end_hour_var = tk.StringVar(value="")

        self.staff_hours_var = tk.StringVar(value="Человеко-часы/сут: 0.0 ч")
        self.error_var = tk.StringVar(value="")

        self._build_ui()
        self.refresh_from_config()

    @property
    def daily_staff_hours(self) -> float:
        """Return total daily staff-hours for the current configuration."""
        return compute_daily_staff_hours(self._config.staff)

    def _build_ui(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(3, weight=1)

        # Top staff options
        top_frame = ttk.LabelFrame(self, text="Параметры персонала и примерки", padding=4)
        top_frame.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        top_frame.columnconfigure(1, weight=1)

        ttk.Label(
            top_frame,
            text="ПВЗ открыт в интервалы смен по дням работы сотрудников.",
            foreground="#475569",
            wraplength=440,
        ).grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 4))
        ttk.Label(top_frame, text="Политика перерывов:").grid(row=1, column=0, sticky="w", padx=(0, 4))
        self.break_policy_combo = ttk.Combobox(
            top_frame,
            textvariable=self.break_policy_var,
            values=BREAK_POLICIES,
            state="readonly",
            width=12,
        )
        self.break_policy_combo.grid(row=1, column=1, sticky="w", padx=(0, 10))
        self.break_policy_combo.bind("<<ComboboxSelected>>", lambda _e: self._commit_changes())

        ttk.Label(top_frame, text="Кабинок (c_fitting):").grid(row=1, column=2, sticky="w", padx=(0, 4))
        self.c_fitting_entry = ttk.Entry(top_frame, textvariable=self.c_fitting_var, width=6)
        self.c_fitting_entry.grid(row=1, column=3, sticky="w")

        self.lock_chk = ttk.Checkbutton(
            top_frame,
            text="Блокировать сотрудника на примерке",
            variable=self.lock_fitting_var,
            command=self._commit_changes,
        )
        self.lock_chk.grid(row=2, column=0, columnspan=3, sticky="w", pady=(4, 0))

        ttk.Button(top_frame, text="Применить", command=self._commit_changes).grid(
            row=2, column=3, sticky="e", pady=(4, 0)
        )

        # Middle split: Employees and Shifts, stacked when space is limited.
        mid_frame = ttk.Frame(self)
        mid_frame.grid(row=1, column=0, sticky="ew", pady=(0, 4))
        mid_frame.columnconfigure(0, weight=1)
        mid_frame.columnconfigure(1, weight=1)

        # Employees pane
        emp_box = ttk.LabelFrame(mid_frame, text="Сотрудники", padding=4)
        emp_box.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 4))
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
        emp_fields.columnconfigure(1, weight=1)
        emp_fields.columnconfigure(3, weight=1)
        emp_fields.columnconfigure(5, weight=1)

        ttk.Label(emp_fields, text="ID:").grid(row=0, column=0, sticky="w", padx=(0, 2))
        ttk.Entry(emp_fields, textvariable=self.emp_id_var, width=6).grid(
            row=0, column=1, sticky="ew", padx=(0, 6)
        )
        ttk.Label(emp_fields, text="Имя:").grid(row=0, column=2, sticky="w", padx=(0, 2))
        ttk.Entry(emp_fields, textvariable=self.emp_name_var, width=12).grid(
            row=0, column=3, sticky="ew", padx=(0, 6)
        )
        ttk.Label(emp_fields, text="Дни:").grid(row=0, column=4, sticky="w", padx=(0, 2))
        ttk.Entry(emp_fields, textvariable=self.weekdays_var, width=10).grid(
            row=0, column=5, sticky="ew"
        )

        emp_btns = ttk.Frame(emp_box, padding=(0, 4, 0, 0))
        emp_btns.grid(row=2, column=0, columnspan=2, sticky="ew")
        ttk.Button(emp_btns, text="Добавить сотрудника", command=self._add_employee).pack(
            side="left", padx=(0, 4)
        )
        ttk.Button(emp_btns, text="Обновить сотрудника", command=self._update_employee).pack(
            side="left", padx=(0, 4)
        )
        ttk.Button(emp_btns, text="Удалить сотрудника", command=self._delete_employee).pack(
            side="left"
        )

        # Shifts pane
        shift_box = ttk.LabelFrame(mid_frame, text="Смены выбранного сотрудника (ч)", padding=4)
        shift_box.grid(row=1, column=0, columnspan=2, sticky="ew")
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
        for col in (1, 3, 5, 7):
            sh_fields.columnconfigure(col, weight=1)

        ttk.Label(sh_fields, text="С:").grid(row=0, column=0, sticky="w", padx=(0, 2))
        ttk.Entry(sh_fields, textvariable=self.start_hour_var, width=5).grid(
            row=0, column=1, sticky="ew", padx=(0, 4)
        )
        ttk.Label(sh_fields, text="По:").grid(row=0, column=2, sticky="w", padx=(0, 2))
        ttk.Entry(sh_fields, textvariable=self.end_hour_var, width=5).grid(
            row=0, column=3, sticky="ew", padx=(0, 4)
        )
        ttk.Label(sh_fields, text="Пер. с:").grid(row=0, column=4, sticky="w", padx=(0, 2))
        ttk.Entry(sh_fields, textvariable=self.break_start_hour_var, width=5).grid(
            row=0, column=5, sticky="ew", padx=(0, 4)
        )
        ttk.Label(sh_fields, text="по:").grid(row=0, column=6, sticky="w", padx=(0, 2))
        ttk.Entry(sh_fields, textvariable=self.break_end_hour_var, width=5).grid(
            row=0, column=7, sticky="ew"
        )

        sh_btns = ttk.Frame(shift_box, padding=(0, 4, 0, 0))
        sh_btns.grid(row=2, column=0, columnspan=2, sticky="ew")
        ttk.Button(sh_btns, text="Добавить смену", command=self._add_shift).pack(
            side="left", padx=(0, 4)
        )
        ttk.Button(sh_btns, text="Обновить смену", command=self._update_shift).pack(
            side="left", padx=(0, 4)
        )
        ttk.Button(sh_btns, text="Удалить смену", command=self._delete_shift).pack(side="left")

        def arrange_editors(event: tk.Event[tk.Misc]) -> None:
            side_by_side = event.width >= emp_box.winfo_reqwidth() + shift_box.winfo_reqwidth() + 8
            if side_by_side and int(shift_box.grid_info()["column"]) == 0:
                emp_box.grid_configure(columnspan=1, padx=(0, 4), pady=0, sticky="nsew")
                shift_box.grid_configure(row=0, column=1, columnspan=1, padx=(4, 0), sticky="nsew")
            elif not side_by_side and int(shift_box.grid_info()["column"]) == 1:
                emp_box.grid_configure(columnspan=2, padx=0, pady=(0, 4), sticky="ew")
                shift_box.grid_configure(row=1, column=0, columnspan=2, padx=0, sticky="ew")

        mid_frame.bind("<Configure>", arrange_editors)

        # Summary & Error
        status_frame = ttk.Frame(self)
        status_frame.grid(row=2, column=0, sticky="ew", pady=(0, 4))
        status_frame.columnconfigure(0, weight=1)
        ttk.Label(
            status_frame, textvariable=self.staff_hours_var, font=("TkDefaultFont", 9, "bold")
        ).grid(row=0, column=0, sticky="w")
        ttk.Label(
            status_frame, textvariable=self.error_var, foreground="#b00020", wraplength=440
        ).grid(row=1, column=0, sticky="w")

        # Visual Gantt chart on tk.Canvas
        gantt_frame = ttk.LabelFrame(self, text="Настроенные смены и перерывы (0..24 ч)", padding=4)
        gantt_frame.grid(row=3, column=0, sticky="nsew")
        gantt_frame.columnconfigure(0, weight=1)
        gantt_frame.rowconfigure(0, weight=1)

        self.gantt_canvas = tk.Canvas(
            gantt_frame,
            width=560,
            height=170,
            background="#ffffff",
            highlightthickness=1,
            highlightbackground="#cccccc",
        )
        self.gantt_canvas.grid(row=0, column=0, sticky="nsew")
        self.gantt_canvas.bind("<Configure>", lambda _e: self._draw_gantt())

        self.c_fitting_entry.bind("<Return>", lambda _e: self._commit_changes())
        self.c_fitting_entry.bind("<FocusOut>", lambda _e: self._commit_changes())

    def set_config(self, config: ScenarioConfig) -> None:
        """Bind a new `ScenarioConfig` and refresh UI without firing `on_change`."""
        if not isinstance(config, ScenarioConfig):
            raise TypeError(f"config must be ScenarioConfig, got {type(config).__name__}")
        self._config = copy.deepcopy(config)
        self.refresh_from_config()

    def refresh_from_config(self) -> None:
        """Sync UI tables, inputs, staff-hours summary, and Gantt chart from `self._config`."""
        self._syncing = True
        try:
            staff = self._config.staff
            self.break_policy_var.set(staff.break_policy)
            self.c_fitting_var.set(str(int(staff.c_fitting)))
            self.lock_fitting_var.set(bool(staff.lock_staff_on_fitting))
            self._populate_employees()
        finally:
            self._syncing = False
        self._update_summary_and_gantt()

    def _populate_employees(self) -> None:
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
            self._load_employee_inputs(target)
        else:
            self._selected_emp_idx = None
            self.shift_tree.delete(*self.shift_tree.get_children())

    def _load_employee_inputs(self, emp_idx: int) -> None:
        emps = self._config.staff.employees
        if not (0 <= emp_idx < len(emps)):
            return
        emp = emps[emp_idx]
        self._selected_emp_idx = emp_idx
        self.emp_id_var.set(emp.emp_id)
        self.emp_name_var.set(emp.name)
        self.weekdays_var.set(_format_weekdays_input(emp.weekdays))
        self._populate_shifts(emp)

    def _populate_shifts(self, emp: EmployeeConfig) -> None:
        prev_sh = self._selected_shift_idx
        self.shift_tree.delete(*self.shift_tree.get_children())
        for idx, sh in enumerate(emp.shifts):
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
        if emp.shifts:
            target = 0 if prev_sh is None or prev_sh >= len(emp.shifts) else prev_sh
            self._selected_shift_idx = target
            self.shift_tree.selection_set(str(target))
            self.shift_tree.see(str(target))
            self._load_shift_inputs(emp.shifts[target])
        else:
            self._selected_shift_idx = None

    def _load_shift_inputs(self, sh: ShiftInterval) -> None:
        self.start_hour_var.set(f"{sh.start_sec / SECONDS_PER_HOUR:g}")
        self.end_hour_var.set(f"{sh.end_sec / SECONDS_PER_HOUR:g}")
        self.break_start_hour_var.set(
            "" if sh.break_start_sec is None else f"{sh.break_start_sec / SECONDS_PER_HOUR:g}"
        )
        self.break_end_hour_var.set(
            "" if sh.break_end_sec is None else f"{sh.break_end_sec / SECONDS_PER_HOUR:g}"
        )

    def _on_emp_select(self, _event: tk.Event[tk.Misc] | None = None) -> None:
        sel = self.emp_tree.selection()
        if sel and int(sel[0]) != self._selected_emp_idx:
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
            self._selected_shift_idx = idx
            self._load_shift_inputs(emp.shifts[idx])

    def _build_shift_from_inputs(self) -> ShiftInterval:
        s_h = _parse_float(self.start_hour_var.get(), "Начало смены (ч)")
        e_h = _parse_float(self.end_hour_var.get(), "Конец смены (ч)")
        if not (0.0 <= s_h < e_h <= 24.0):
            raise ValueError("Интервал смены должен удовлетворять 0 <= Начало < Конец <= 24.")

        bs_raw = self.break_start_hour_var.get().strip()
        be_raw = self.break_end_hour_var.get().strip()
        if not bs_raw and not be_raw:
            b_start_sec = None
            b_end_sec = None
        elif bs_raw and be_raw:
            bs_h = _parse_float(bs_raw, "Начало перерыва (ч)")
            be_h = _parse_float(be_raw, "Конец перерыва (ч)")
            if not (s_h <= bs_h < be_h <= e_h):
                raise ValueError(
                    "Перерыв должен находиться внутри смены: Начало <= Пер. с < Пер. по <= Конец."
                )
            b_start_sec = bs_h * SECONDS_PER_HOUR
            b_end_sec = be_h * SECONDS_PER_HOUR
        else:
            raise ValueError("Укажите обе границы перерыва или оставьте обе пустыми.")

        return ShiftInterval(
            start_sec=s_h * SECONDS_PER_HOUR,
            end_sec=e_h * SECONDS_PER_HOUR,
            break_start_sec=b_start_sec,
            break_end_sec=b_end_sec,
        )

    def _add_employee(self) -> None:
        try:
            emp_id = self.emp_id_var.get().strip()
            if not emp_id:
                raise ValueError("emp_id сотрудника не должен быть пустым.")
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
            self._commit_changes()
        except ValueError as exc:
            self.error_var.set(str(exc))

    def _update_employee(self) -> None:
        emps = self._config.staff.employees
        if self._selected_emp_idx is None or not (0 <= self._selected_emp_idx < len(emps)):
            self.error_var.set("Выберите сотрудника для обновления.")
            return
        try:
            emp_id = self.emp_id_var.get().strip()
            if not emp_id:
                raise ValueError("emp_id сотрудника не должен быть пустым.")
            name = self.emp_name_var.get().strip() or emp_id
            weekdays = _parse_weekdays(self.weekdays_var.get())
            emp = emps[self._selected_emp_idx]
            emp.emp_id = emp_id
            emp.name = name
            emp.weekdays = weekdays
            self._populate_employees()
            self._commit_changes()
        except ValueError as exc:
            self.error_var.set(str(exc))

    def _delete_employee(self) -> None:
        emps = self._config.staff.employees
        if self._selected_emp_idx is None or not (0 <= self._selected_emp_idx < len(emps)):
            return
        emps.pop(self._selected_emp_idx)
        if emps:
            self._selected_emp_idx = min(self._selected_emp_idx, len(emps) - 1)
        else:
            self._selected_emp_idx = None
        self._selected_shift_idx = 0
        self._populate_employees()
        self._commit_changes()

    def _add_shift(self) -> None:
        emps = self._config.staff.employees
        if self._selected_emp_idx is None or not (0 <= self._selected_emp_idx < len(emps)):
            self.error_var.set("Сначала выберите сотрудника.")
            return
        try:
            shift = self._build_shift_from_inputs()
            emp = emps[self._selected_emp_idx]
            emp.shifts.append(shift)
            self._selected_shift_idx = len(emp.shifts) - 1
            self._populate_employees()
            self._commit_changes()
        except ValueError as exc:
            self.error_var.set(str(exc))

    def _update_shift(self) -> None:
        emps = self._config.staff.employees
        if self._selected_emp_idx is None or not (0 <= self._selected_emp_idx < len(emps)):
            self.error_var.set("Сначала выберите сотрудника.")
            return
        emp = emps[self._selected_emp_idx]
        if self._selected_shift_idx is None or not (0 <= self._selected_shift_idx < len(emp.shifts)):
            self.error_var.set("Выберите смену для обновления.")
            return
        try:
            shift = self._build_shift_from_inputs()
            emp.shifts[self._selected_shift_idx] = shift
            self._populate_employees()
            self._commit_changes()
        except ValueError as exc:
            self.error_var.set(str(exc))

    def _delete_shift(self) -> None:
        emps = self._config.staff.employees
        if self._selected_emp_idx is None or not (0 <= self._selected_emp_idx < len(emps)):
            return
        emp = emps[self._selected_emp_idx]
        if self._selected_shift_idx is None or not (0 <= self._selected_shift_idx < len(emp.shifts)):
            return
        emp.shifts.pop(self._selected_shift_idx)
        self._selected_shift_idx = (
            min(self._selected_shift_idx, len(emp.shifts) - 1) if emp.shifts else None
        )
        self._populate_employees()
        self._commit_changes()

    def apply_to_config(self) -> ScenarioConfig:
        """Apply scalar staff fields and return updated `ScenarioConfig`."""
        bp = self.break_policy_var.get().strip()
        if bp not in BREAK_POLICIES:
            raise ValueError(f"Политика перерывов должна быть одной из {BREAK_POLICIES}.")
        c_fit = _parse_int(self.c_fitting_var.get(), "c_fitting")
        if c_fit < 0:
            raise ValueError("Число кабинок c_fitting должно быть >= 0.")

        staff = self._config.staff
        staff.break_policy = bp
        staff.c_fitting = c_fit
        staff.lock_staff_on_fitting = bool(self.lock_fitting_var.get())
        self.error_var.set("")
        self._update_summary_and_gantt()
        return self._config

    def _commit_changes(self) -> None:
        if self._syncing:
            return
        try:
            cfg = self.apply_to_config()
        except ValueError as exc:
            self.error_var.set(str(exc))
            return
        if self._on_change is not None:
            self._on_change(copy.deepcopy(cfg))

    def _update_summary_and_gantt(self) -> None:
        hours = compute_daily_staff_hours(self._config.staff)
        n_emps = len(self._config.staff.employees)
        n_shifts = sum(len(e.shifts) for e in self._config.staff.employees)
        self.staff_hours_var.set(
            f"Человеко-часы/сут: {hours:.2f} ч | Сотрудников: {n_emps} | Смен: {n_shifts}"
        )
        self.gantt_canvas.configure(height=max(170, 46 + 18 * n_emps))
        self._draw_gantt()

    def _draw_gantt(self) -> None:
        canvas = self.gantt_canvas
        canvas.delete("all")

        w = canvas.winfo_width()
        h = canvas.winfo_height()
        if w <= 1:
            w = 560
        if h <= 1:
            h = 170

        left_pad = 92
        right_pad = 16
        top_pad = 22
        bottom_pad = 24
        plot_w = max(80, w - left_pad - right_pad)
        plot_h = max(40, h - top_pad - bottom_pad)

        def x_for_hour(hour: float) -> float:
            return left_pad + (max(0.0, min(24.0, hour)) / 24.0) * plot_w

        # Background grid & hour axis (0..24)
        for hr in range(0, 25, 3):
            x = x_for_hour(float(hr))
            canvas.create_line(x, top_pad, x, top_pad + plot_h, fill="#e5e7eb", width=1)
            canvas.create_text(
                x,
                top_pad + plot_h + 11,
                text=f"{hr:02d}:00",
                fill="#4b5563",
                font=("TkDefaultFont", 8),
            )

        emps = self._config.staff.employees
        if not emps:
            canvas.create_text(
                left_pad + plot_w / 2,
                top_pad + plot_h / 2,
                text="Нет сотрудников в расписании",
                fill="#b00020",
                font=("TkDefaultFont", 9),
            )
            return

        row_h = max(18.0, min(36.0, plot_h / max(1, len(emps))))
        bar_pad = max(3.0, row_h * 0.18)
        break_fill = "#ef4444" if self._config.staff.break_policy == "zero_cap" else "#f59e0b"

        for idx, emp in enumerate(emps):
            y0 = top_pad + idx * row_h
            y1 = y0 + row_h
            ymid = 0.5 * (y0 + y1)

            if idx % 2 == 1:
                canvas.create_rectangle(
                    left_pad, y0, left_pad + plot_w, y1, fill="#f9fafb", outline=""
                )
            label_text = f"{emp.emp_id}: {emp.name}"
            if len(label_text) > 13:
                label_text = label_text[:12] + "…"
            canvas.create_text(
                left_pad - 6,
                ymid,
                text=label_text,
                anchor="e",
                fill="#111827",
                font=("TkDefaultFont", 8),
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
                    fill="#3b82f6",
                    outline="#1d4ed8",
                    width=1,
                )
                if sx1 - sx0 >= 38:
                    canvas.create_text(
                        0.5 * (sx0 + sx1),
                        ymid,
                        text=f"{s_h:g}–{e_h:g}",
                        fill="#ffffff",
                        font=("TkDefaultFont", 7, "bold"),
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
                            outline="#7f1d1d" if break_fill == "#ef4444" else "#92400e",
                            stipple="gray50",
                        )

        canvas.create_rectangle(
            left_pad, top_pad, left_pad + plot_w, top_pad + plot_h, outline="#d1d5db"
        )


__all__ = ["ShiftGantt", "compute_daily_staff_hours"]
