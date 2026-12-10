"""Interactive Tkinter widget for editing task class priorities and dispatch policy."""

from __future__ import annotations

import copy
import math
import tkinter as tk
from collections.abc import Callable
from tkinter import ttk

from pvzsim.gui.widgets._layout import wrap_label
from pvzsim.model.config import StaffConfig

DISPATCH_POLICIES: tuple[str, ...] = (
    "non_preemptive_steps",
    "aging",
    "preemptive_resume",
)

TASK_CLASS_DESCRIPTIONS: dict[int, tuple[str, str]] = {
    0: ("Выдача 2-й сессии (session_2)", "После примерки или ожидания доставки"),
    1: ("Первичная выдача (session_1)", "Основной поток клиентов на входе"),
    2: ("Клиентский возврат (return_only)", "Приём возврата от клиента"),
    3: ("Приёмка партии (UNLOAD / SCAN)", "Прерываема по шагам (safe_point_after)"),
    4: ("Размещение на полки (SHELVE)", "Раскладка принятых посылок"),
    5: ("Возвраты / просрочка / админ", "Подготовка к вывозу и прочие задачи"),
}

POLICY_HINTS: dict[str, str] = {
    "non_preemptive_steps": "Невытесняющий приоритет между шагами (переключение на safe_point_after).",
    "aging": "Линейное старение: p_eff(t) = p_base - alpha · (t - t_enq).",
    "preemptive_resume": "Абсолютный приоритет с вытеснением (simpy.Interrupt) и доработкой остатка.",
}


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


class PriorityTable(ttk.Frame):
    """Editor for task classes `0..5` priorities, dispatch policy, and `aging_alpha`."""

    def __init__(
        self,
        master: tk.Misc,
        staff_cfg: StaffConfig | None = None,
        *,
        on_change: Callable[[StaffConfig], None] | None = None,
    ) -> None:
        super().__init__(master, padding=6)
        self._on_change = on_change
        self._staff_cfg: StaffConfig = (
            copy.deepcopy(staff_cfg) if staff_cfg is not None else StaffConfig()
        )
        self._syncing = False

        self.dispatch_policy_var = tk.StringVar(value=self._staff_cfg.dispatch_policy)
        self.aging_alpha_var = tk.StringVar(value=f"{float(self._staff_cfg.aging_alpha):g}")
        self.priority_vars: dict[int, tk.StringVar] = {
            cls_id: tk.StringVar(value=str(self._staff_cfg.class_priorities.get(cls_id, cls_id)))
            for cls_id in range(6)
        }
        self.policy_hint_var = tk.StringVar(value="")
        self.error_var = tk.StringVar(value="")

        self._build_ui()
        self.set_config(self._staff_cfg)

    def _build_ui(self) -> None:
        self.columnconfigure(0, weight=1)

        policy_frame = ttk.LabelFrame(self, text="Политика диспетчера задач", padding=4)
        policy_frame.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        policy_frame.columnconfigure(1, weight=1)

        ttk.Label(policy_frame, text="Дисциплина:").grid(row=0, column=0, sticky="w", padx=(0, 6))
        self.policy_combo = ttk.Combobox(
            policy_frame,
            textvariable=self.dispatch_policy_var,
            values=DISPATCH_POLICIES,
            state="readonly",
            width=22,
        )
        self.policy_combo.grid(row=0, column=1, sticky="w", padx=(0, 10))
        self.policy_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_policy_changed())

        ttk.Label(policy_frame, text="aging_alpha (1/сек):").grid(
            row=1, column=0, sticky="w", padx=(0, 6), pady=(4, 0)
        )
        self.alpha_entry = ttk.Entry(policy_frame, textvariable=self.aging_alpha_var, width=10)
        self.alpha_entry.grid(row=1, column=1, sticky="w", pady=(4, 0))
        self.alpha_entry.bind("<Return>", lambda _e: self._commit_changes())
        self.alpha_entry.bind("<FocusOut>", lambda _e: self._commit_changes())

        ttk.Button(policy_frame, text="Применить", command=self._commit_changes).grid(
            row=1, column=2, sticky="e", pady=(4, 0)
        )

        policy_hint = ttk.Label(
            policy_frame,
            textvariable=self.policy_hint_var,
            foreground="#374151",
            wraplength=400,
        )
        policy_hint.grid(row=2, column=0, columnspan=3, sticky="ew", pady=(4, 0))
        wrap_label(policy_hint)

        # Class 0..5 priorities table
        table_frame = ttk.LabelFrame(
            self, text="Классы задач 0..5 (меньше значение = выше приоритет)", padding=4
        )
        table_frame.grid(row=1, column=0, sticky="ew", pady=(0, 4))
        table_frame.columnconfigure(1, weight=1, uniform="details")
        table_frame.columnconfigure(2, weight=1, uniform="details")

        ttk.Label(table_frame, text="Класс", font=("TkDefaultFont", 9, "bold")).grid(
            row=0, column=0, sticky="w", padx=(0, 8), pady=(0, 4)
        )
        ttk.Label(table_frame, text="Задача", font=("TkDefaultFont", 9, "bold")).grid(
            row=0, column=1, sticky="w", padx=(0, 8), pady=(0, 4)
        )
        ttk.Label(table_frame, text="Примечание", font=("TkDefaultFont", 9, "bold")).grid(
            row=0, column=2, sticky="w", padx=(0, 8), pady=(0, 4)
        )
        ttk.Label(table_frame, text="Приоритет", font=("TkDefaultFont", 9, "bold")).grid(
            row=0, column=3, sticky="e", pady=(0, 4)
        )

        self.priority_spinboxes: dict[int, ttk.Spinbox] = {}
        for cls_id in range(6):
            row = cls_id + 1
            title, note = TASK_CLASS_DESCRIPTIONS[cls_id]
            ttk.Label(table_frame, text=str(cls_id), width=5, anchor="center").grid(
                row=row, column=0, sticky="w", padx=(0, 8), pady=2
            )
            task_label = ttk.Label(table_frame, text=title, wraplength=180)
            task_label.grid(row=row, column=1, sticky="ew", padx=(0, 8), pady=2)
            wrap_label(task_label)
            note_label = ttk.Label(table_frame, text=note, foreground="#4b5563", wraplength=180)
            note_label.grid(row=row, column=2, sticky="ew", padx=(0, 8), pady=2)
            wrap_label(note_label)
            sb = ttk.Spinbox(
                table_frame,
                from_=0,
                to=99,
                width=6,
                textvariable=self.priority_vars[cls_id],
                command=self._commit_changes,
            )
            sb.grid(row=row, column=3, sticky="e", pady=2)
            sb.bind("<Return>", lambda _e: self._commit_changes())
            sb.bind("<FocusOut>", lambda _e: self._commit_changes())
            self.priority_spinboxes[cls_id] = sb

        footer = ttk.Frame(self)
        footer.grid(row=2, column=0, sticky="ew")
        footer.columnconfigure(0, weight=1)
        ttk.Button(footer, text="Сбросить 0..5", command=self._reset_defaults).grid(
            row=0, column=0, sticky="e"
        )
        error = ttk.Label(footer, textvariable=self.error_var, foreground="#b00020", wraplength=400)
        error.grid(row=1, column=0, sticky="ew")
        wrap_label(error)

    def _update_policy_hint(self) -> None:
        policy = self.dispatch_policy_var.get()
        self.policy_hint_var.set(POLICY_HINTS.get(policy, ""))

    def _on_policy_changed(self) -> None:
        self._update_policy_hint()
        self._commit_changes()

    def _reset_defaults(self) -> None:
        for cls_id in range(6):
            self.priority_vars[cls_id].set(str(cls_id))
        self.dispatch_policy_var.set("non_preemptive_steps")
        self.aging_alpha_var.set("0")
        self._update_policy_hint()
        self._commit_changes()

    def set_config(self, staff_cfg: StaffConfig) -> None:
        """Populate UI from `staff_cfg` without firing `on_change`."""
        if not isinstance(staff_cfg, StaffConfig):
            raise TypeError(f"staff_cfg must be StaffConfig, got {type(staff_cfg).__name__}")
        self._syncing = True
        try:
            self._staff_cfg = copy.deepcopy(staff_cfg)
            self.dispatch_policy_var.set(self._staff_cfg.dispatch_policy)
            self.aging_alpha_var.set(f"{float(self._staff_cfg.aging_alpha):g}")
            for cls_id in range(6):
                prio = self._staff_cfg.class_priorities.get(cls_id, cls_id)
                self.priority_vars[cls_id].set(str(int(prio)))
            self._update_policy_hint()
            self.error_var.set("")
        finally:
            self._syncing = False

    def _read_fields_into_staff(self, target: StaffConfig) -> StaffConfig:
        policy = self.dispatch_policy_var.get().strip()
        if policy not in DISPATCH_POLICIES:
            raise ValueError(f"Недопустимая дисциплина диспетчера {policy!r}.")

        alpha = _parse_float(self.aging_alpha_var.get(), "aging_alpha")
        if alpha < 0.0:
            raise ValueError("Скорость старения aging_alpha должна быть >= 0.")

        new_prios: dict[int, int] = dict(target.class_priorities)
        for cls_id in range(6):
            new_prios[cls_id] = _parse_int(self.priority_vars[cls_id].get(), f"Приоритет класса {cls_id}")

        target.dispatch_policy = policy
        target.aging_alpha = alpha
        target.class_priorities = new_prios
        return target

    def apply_to_config(self) -> StaffConfig:
        """Write UI values into `self._staff_cfg` and return it."""
        self._read_fields_into_staff(self._staff_cfg)
        self.error_var.set("")
        return self._staff_cfg

    def get_config(self) -> StaffConfig:
        """Return a copy of the current `StaffConfig` reflecting UI values."""
        cfg = self._read_fields_into_staff(copy.deepcopy(self._staff_cfg))
        self._staff_cfg = copy.deepcopy(cfg)
        self.error_var.set("")
        return cfg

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


__all__ = ["PriorityTable", "TASK_CLASS_DESCRIPTIONS"]
