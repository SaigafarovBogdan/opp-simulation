"""Interactive Tkinter widget for editing task class priorities and dispatch policy."""

from __future__ import annotations

import copy
import tkinter as tk
from collections.abc import Callable
from tkinter import ttk

from pvzsim.gui.widgets._draft import Draft, number_text, parse_integer, parse_number
from pvzsim.gui.widgets._layout import error_label, note_label, wrap_label
from pvzsim.model.config import StaffConfig

DISPATCH_POLICIES: tuple[str, ...] = (
    "non_preemptive_steps",
    "aging",
    "preemptive_resume",
)

TASK_CLASS_DESCRIPTIONS: dict[int, tuple[str, str]] = {
    0: ("Повторная выдача", "После примерки или ожидания доставки"),
    1: ("Первичная выдача", "Основной поток клиентов на входе"),
    2: ("Клиентский возврат", "Возврат от клиента без получения заказа"),
    3: ("Приёмка партии (B)", "Разгрузка и сканирование"),
    4: ("Размещение на полки (B)", "Раскладка принятых посылок"),
    5: ("Подготовка к вывозу (B)", "Возвраты, просрочка и прочие задачи"),
}

POLICY_HINTS: dict[str, str] = {
    "non_preemptive_steps": "Новая задача может обойти текущую только на границе шага.",
    "aging": "Приоритет p(t) = p₀ − α · время ожидания. Долгое ожидание повышает срочность.",
    "preemptive_resume": "Более срочная задача вытесняет текущую. Прерванная задача потом продолжается.",
}

_POLICY_LABELS = {
    "non_preemptive_steps": "Переключение между шагами",
    "aging": "Старение приоритета",
    "preemptive_resume": "Вытеснение и продолжение",
}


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

        self.dispatch_policy_var = tk.StringVar(self, value=self._staff_cfg.dispatch_policy)
        self._policy_label = tk.StringVar(self)
        self.aging_alpha_var = tk.StringVar(self, value=number_text(self._staff_cfg.aging_alpha))
        self.priority_vars: dict[int, tk.StringVar] = {
            cls_id: tk.StringVar(self, value=str(self._staff_cfg.class_priorities.get(cls_id, cls_id)))
            for cls_id in range(6)
        }
        self.policy_hint_var = tk.StringVar(self)
        self.error_var = tk.StringVar(self)
        self._draft = Draft(self.dispatch_policy_var, self.aging_alpha_var, *self.priority_vars.values())
        self._mode_b = True

        self._build_ui()
        self.set_config(self._staff_cfg)

    def _build_ui(self) -> None:
        self.columnconfigure(0, weight=1)

        policy_frame = ttk.LabelFrame(self, text="Политика диспетчера задач", padding=4)
        policy_frame.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        policy_frame.columnconfigure(1, weight=1)

        ttk.Label(policy_frame, text="Дисциплина").grid(row=0, column=0, sticky="w", padx=(0, 6))
        self.policy_combo = ttk.Combobox(
            policy_frame,
            textvariable=self._policy_label,
            values=tuple(_POLICY_LABELS.values()),
            state="readonly",
            width=14,
        )
        self.policy_combo.grid(row=0, column=1, sticky="ew")
        self.policy_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_policy_changed())

        ttk.Label(policy_frame, text="Старение α, 1/с").grid(
            row=1, column=0, sticky="w", padx=(0, 6), pady=(4, 0)
        )
        self.alpha_entry = ttk.Entry(policy_frame, textvariable=self.aging_alpha_var, width=9, font="TkFixedFont")
        self.alpha_entry.grid(row=1, column=1, sticky="ew", pady=(4, 0))
        self.alpha_entry.bind("<Return>", lambda _e: self._commit_changes())
        self.alpha_entry.bind("<FocusOut>", lambda _e: self._commit_changes())

        note_label(policy_frame, textvariable=self.policy_hint_var).grid(
            row=2, column=0, columnspan=2, sticky="ew", pady=(4, 0)
        )

        # Class 0..5 priorities table
        table_frame = ttk.Frame(self, padding=4)
        table_frame.grid(row=1, column=0, sticky="ew", pady=(0, 4))
        table_frame.columnconfigure(1, weight=1)

        ttk.Label(table_frame, text="№", style="Caption.TLabel").grid(
            row=0, column=0, sticky="w", padx=(0, 8), pady=(0, 4)
        )
        ttk.Label(table_frame, text="Задача", style="Caption.TLabel").grid(
            row=0, column=1, sticky="w", padx=(0, 8), pady=(0, 4)
        )
        ttk.Label(table_frame, text="Приоритет", style="Caption.TLabel").grid(
            row=0, column=2, sticky="e", pady=(0, 4)
        )

        self.priority_spinboxes: dict[int, ttk.Spinbox] = {}
        for cls_id in range(6):
            row = cls_id * 2 + 1
            title, note = TASK_CLASS_DESCRIPTIONS[cls_id]
            ttk.Label(table_frame, text=str(cls_id), width=3, anchor="center").grid(
                row=row, column=0, sticky="w", padx=(0, 8), pady=2
            )
            task_label = ttk.Label(table_frame, text=title, wraplength=180)
            task_label.grid(row=row, column=1, sticky="ew", padx=(0, 8), pady=2)
            wrap_label(task_label)
            note_label(table_frame, note).grid(row=row + 1, column=1, columnspan=2, sticky="ew", pady=(0, 4))
            sb = ttk.Spinbox(
                table_frame,
                from_=-99,
                to=99,
                width=6,
                textvariable=self.priority_vars[cls_id],
                font="TkFixedFont",
                command=self._commit_changes,
            )
            sb.grid(row=row, column=2, sticky="e", pady=2)
            sb.bind("<Return>", lambda _e: self._commit_changes())
            sb.bind("<FocusOut>", lambda _e: self._commit_changes())
            self.priority_spinboxes[cls_id] = sb

        footer = ttk.Frame(self)
        footer.grid(row=2, column=0, sticky="ew")
        footer.columnconfigure(0, weight=1)
        note_label(footer, "Меньше число — выше приоритет задачи.").grid(
            row=0, column=0, sticky="ew"
        )
        ttk.Button(footer, text="Сбросить приоритеты", command=self._reset_defaults).grid(
            row=1, column=0, sticky="w", pady=(4, 0)
        )
        self.error_label = error_label(footer, self.error_var, row=2, column=0)

    def _update_policy_hint(self) -> None:
        policy = self.dispatch_policy_var.get()
        self._policy_label.set(_POLICY_LABELS.get(policy, policy))
        self.policy_hint_var.set(POLICY_HINTS.get(policy, ""))

    def _on_policy_changed(self) -> None:
        label = self._policy_label.get()
        self.dispatch_policy_var.set(next((key for key, text in _POLICY_LABELS.items() if text == label), label))
        self._commit_changes()

    def _reset_defaults(self) -> None:
        for cls_id in range(6 if self._mode_b else 3):
            self.priority_vars[cls_id].set(str(cls_id))
        self.dispatch_policy_var.set("non_preemptive_steps")
        self.aging_alpha_var.set("0")
        self._update_policy_hint()
        self._commit_changes()

    def set_config(self, staff_cfg: StaffConfig, *, preserve_pending: bool = False) -> None:
        """Populate UI from `staff_cfg` without firing `on_change`."""
        if not isinstance(staff_cfg, StaffConfig):
            raise TypeError(f"staff_cfg must be StaffConfig, got {type(staff_cfg).__name__}")
        self._syncing = True
        try:
            self._staff_cfg = copy.deepcopy(staff_cfg)
            self._draft.load((
                staff_cfg.dispatch_policy, number_text(staff_cfg.aging_alpha),
                *(str(staff_cfg.class_priorities.get(i, i)) for i in range(6)),
            ), preserve_pending=preserve_pending)
            self._update_policy_hint()
            if not self.has_pending_changes():
                self.error_var.set("")
        finally:
            self._syncing = False

    def set_mode(self, mode: str) -> None:
        self._mode_b = mode == "endogenous_B"
        for i in range(3, 6):
            self.priority_spinboxes[i].state(["!disabled"] if self._mode_b else ["disabled"])

    def has_pending_changes(self) -> bool:
        return self._draft.changed()

    def _read_fields_into_staff(self, target: StaffConfig) -> StaffConfig:
        policy = self.dispatch_policy_var.get().strip()
        if policy not in DISPATCH_POLICIES:
            raise ValueError(f"Недопустимая дисциплина диспетчера {policy!r}.")

        alpha = parse_number(self.aging_alpha_var.get(), "Старение α")
        if alpha < 0.0:
            raise ValueError("Скорость старения не может быть отрицательной.")

        new_prios: dict[int, int] = dict(target.class_priorities)
        for cls_id, variable in self.priority_vars.items():
            if self._draft.changed(variable):
                new_prios[cls_id] = parse_integer(variable.get(), f"Приоритет класса {cls_id}")

        target.dispatch_policy = policy
        target.aging_alpha = alpha
        target.class_priorities = new_prios
        return target

    def apply_to_config(self) -> StaffConfig:
        """Write UI values into `self._staff_cfg` and return it."""
        self.read_pending(self._staff_cfg)
        self._draft.accept()
        return self._staff_cfg

    def get_config(self) -> StaffConfig:
        """Return a copy of the current `StaffConfig` reflecting UI values."""
        cfg = copy.deepcopy(self._staff_cfg)
        self.read_pending(cfg)
        return cfg

    def read_pending(self, target: StaffConfig) -> None:
        try:
            if self.has_pending_changes():
                self._read_fields_into_staff(target)
        except ValueError as exc:
            self.error_var.set(str(exc))
            raise
        self.error_var.set("")

    def accept_config(self, target: StaffConfig) -> None:
        self._staff_cfg = copy.deepcopy(target)
        self._draft.accept()
        self._update_policy_hint()
        self.error_var.set("")

    def _commit_changes(self) -> None:
        self._update_policy_hint()
        if self._syncing or not self.has_pending_changes():
            return
        try:
            cfg = self.apply_to_config()
        except ValueError as exc:
            self.error_var.set(str(exc))
            return
        if self._on_change is not None:
            self._on_change(copy.deepcopy(cfg))


__all__ = ["PriorityTable", "TASK_CLASS_DESCRIPTIONS"]
