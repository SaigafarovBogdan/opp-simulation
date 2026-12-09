"""Interactive Tkinter widget for editing piecewise-constant NHPP rates and viewing rho(t)."""

from __future__ import annotations

import copy
import math
import tkinter as tk
from collections.abc import Callable
from tkinter import ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from pvzsim.model.config import SECONDS_PER_HOUR, ScenarioConfig
from pvzsim.model.validator import ValidationResult, validate_config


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


class RateCurveEditor(ttk.Frame):
    """Editor for hourly arrival/order rates (`1/hour`) with c(t) and rho(t) overlay plot."""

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
        self._rows: list[tuple[float, float, float, float]] = []
        self._selected_idx: int | None = None

        self.start_h_var = tk.StringVar(value="9")
        self.end_h_var = tk.StringVar(value="10")
        self.visit_h_var = tk.StringVar(value="6")
        self.order_h_var = tk.StringVar(value="6")

        self.cox_cv_var = tk.StringVar(value="0")
        self.return_only_share_var = tk.StringVar(value="0.05")
        self.p_early_visit_var = tk.StringVar(value="0.05")

        self.summary_var = tk.StringVar(value="")
        self.error_var = tk.StringVar(value="")

        self._build_ui()
        self.refresh_from_config()

    def _build_ui(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(3, weight=1)

        # Scalar arrival parameters
        scalars_frame = ttk.LabelFrame(self, text="Параметры потоков", padding=4)
        scalars_frame.grid(row=0, column=0, sticky="ew", pady=(0, 4))
        for col in (1, 3, 5):
            scalars_frame.columnconfigure(col, weight=1)

        ttk.Label(scalars_frame, text="cox_cv:").grid(row=0, column=0, sticky="w", padx=(0, 4))
        self.cox_entry = ttk.Entry(scalars_frame, textvariable=self.cox_cv_var, width=8)
        self.cox_entry.grid(row=0, column=1, sticky="ew", padx=(0, 8))

        ttk.Label(scalars_frame, text="return_only_share:").grid(
            row=0, column=2, sticky="w", padx=(0, 4)
        )
        self.return_share_entry = ttk.Entry(
            scalars_frame, textvariable=self.return_only_share_var, width=8
        )
        self.return_share_entry.grid(row=0, column=3, sticky="ew", padx=(0, 8))

        ttk.Label(scalars_frame, text="p_early_visit:").grid(
            row=0, column=4, sticky="w", padx=(0, 4)
        )
        self.early_visit_entry = ttk.Entry(
            scalars_frame, textvariable=self.p_early_visit_var, width=8
        )
        self.early_visit_entry.grid(row=0, column=5, sticky="ew", padx=(0, 8))

        self.apply_scalars_btn = ttk.Button(
            scalars_frame, text="Применить", command=self._commit_changes
        )
        self.apply_scalars_btn.grid(row=0, column=6, sticky="e")

        # Interval table + inline row editor
        table_frame = ttk.LabelFrame(self, text="Кусочно-постоянная λ(t) (1/час)", padding=4)
        table_frame.grid(row=1, column=0, sticky="ew", pady=(0, 4))
        table_frame.columnconfigure(0, weight=1)

        columns = ("interval", "visit", "order")
        self.tree = ttk.Treeview(
            table_frame, columns=columns, show="headings", height=6, selectmode="browse"
        )
        self.tree.heading("interval", text="Интервал (ч)")
        self.tree.heading("visit", text="Визиты (1/ч)")
        self.tree.heading("order", text="Заказы (1/ч)")
        self.tree.column("interval", width=110, anchor="center")
        self.tree.column("visit", width=105, anchor="e")
        self.tree.column("order", width=105, anchor="e")
        self.tree.grid(row=0, column=0, sticky="ew")

        scroll = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.bind("<<TreeviewSelect>>", self._on_tree_select)

        row_edit = ttk.Frame(table_frame, padding=(0, 4, 0, 0))
        row_edit.grid(row=1, column=0, columnspan=2, sticky="ew")
        for col in (1, 3, 5, 7):
            row_edit.columnconfigure(col, weight=1)

        ttk.Label(row_edit, text="От (ч):").grid(row=0, column=0, sticky="w", padx=(0, 2))
        self.start_h_entry = ttk.Entry(row_edit, textvariable=self.start_h_var, width=6)
        self.start_h_entry.grid(row=0, column=1, sticky="ew", padx=(0, 6))

        ttk.Label(row_edit, text="До (ч):").grid(row=0, column=2, sticky="w", padx=(0, 2))
        self.end_h_entry = ttk.Entry(row_edit, textvariable=self.end_h_var, width=6)
        self.end_h_entry.grid(row=0, column=3, sticky="ew", padx=(0, 6))

        ttk.Label(row_edit, text="Визиты:").grid(row=0, column=4, sticky="w", padx=(0, 2))
        self.visit_h_entry = ttk.Entry(row_edit, textvariable=self.visit_h_var, width=7)
        self.visit_h_entry.grid(row=0, column=5, sticky="ew", padx=(0, 6))

        ttk.Label(row_edit, text="Заказы:").grid(row=0, column=6, sticky="w", padx=(0, 2))
        self.order_h_entry = ttk.Entry(row_edit, textvariable=self.order_h_var, width=7)
        self.order_h_entry.grid(row=0, column=7, sticky="ew")

        btns = ttk.Frame(table_frame, padding=(0, 4, 0, 0))
        btns.grid(row=2, column=0, columnspan=2, sticky="ew")
        ttk.Button(btns, text="Обновить интервал", command=self._update_selected_interval).pack(
            side="left", padx=(0, 6)
        )
        ttk.Button(btns, text="Добавить интервал", command=self._add_interval).pack(
            side="left", padx=(0, 6)
        )
        ttk.Button(btns, text="Удалить интервал", command=self._delete_selected_interval).pack(
            side="left"
        )

        # Summary & Error labels
        info_frame = ttk.Frame(self)
        info_frame.grid(row=2, column=0, sticky="ew", pady=(0, 2))
        info_frame.columnconfigure(0, weight=1)
        ttk.Label(info_frame, textvariable=self.summary_var, font=("TkDefaultFont", 9, "bold")).grid(
            row=0, column=0, sticky="w"
        )
        ttk.Label(
            info_frame, textvariable=self.error_var, foreground="#b00020", wraplength=520
        ).grid(row=1, column=0, sticky="w")

        # Matplotlib overlay plot: lambda(t), c(t), rho(t)
        plot_frame = ttk.Frame(self)
        plot_frame.grid(row=3, column=0, sticky="nsew")
        plot_frame.columnconfigure(0, weight=1)
        plot_frame.rowconfigure(0, weight=1)

        self.figure = Figure(figsize=(5.2, 2.7), dpi=96)
        self.ax = self.figure.add_subplot(111)
        self.ax2 = self.ax.twinx()
        self.canvas = FigureCanvasTkAgg(self.figure, master=plot_frame)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")

        for entry in (self.cox_entry, self.return_share_entry, self.early_visit_entry):
            entry.bind("<Return>", lambda _e: self._commit_changes())
            entry.bind("<FocusOut>", lambda _e: self._commit_changes())
        for entry in (self.visit_h_entry, self.order_h_entry, self.start_h_entry, self.end_h_entry):
            entry.bind("<Return>", lambda _e: self._update_selected_interval())

    def set_config(self, config: ScenarioConfig) -> None:
        """Bind a new `ScenarioConfig` and reload widget without firing `on_change`."""
        if not isinstance(config, ScenarioConfig):
            raise TypeError(f"config must be ScenarioConfig, got {type(config).__name__}")
        self._config = copy.deepcopy(config)
        self.refresh_from_config()

    def refresh_from_config(self) -> None:
        """Sync UI table, scalar fields, and matplotlib plot from `self._config`."""
        self._syncing = True
        try:
            arr = self._config.arrivals
            self.cox_cv_var.set(f"{float(arr.cox_cv):g}")
            self.return_only_share_var.set(f"{float(arr.return_only_share):g}")
            self.p_early_visit_var.set(f"{float(arr.p_early_visit):g}")

            breaks = [float(b) / SECONDS_PER_HOUR for b in arr.breaks_sec]
            n = min(
                max(0, len(breaks) - 1),
                len(arr.rates_visit_per_sec),
                len(arr.rates_order_per_sec),
            )
            self._rows = [
                (
                    breaks[i],
                    breaks[i + 1],
                    float(arr.rates_visit_per_sec[i]) * SECONDS_PER_HOUR,
                    float(arr.rates_order_per_sec[i]) * SECONDS_PER_HOUR,
                )
                for i in range(n)
            ]
            self._populate_tree()
        finally:
            self._syncing = False
        self._refresh_plot()

    def _populate_tree(self) -> None:
        selected = self._selected_idx
        self.tree.delete(*self.tree.get_children())
        for idx, (s_h, e_h, v_h, o_h) in enumerate(self._rows):
            self.tree.insert(
                "",
                "end",
                iid=str(idx),
                values=(f"{s_h:g}–{e_h:g}", f"{v_h:.2f}", f"{o_h:.2f}"),
            )
        if self._rows:
            target = 0 if selected is None or selected >= len(self._rows) else selected
            self.tree.selection_set(str(target))
            self._load_row_into_inputs(target)
        else:
            self._selected_idx = None

    def _load_row_into_inputs(self, idx: int) -> None:
        if 0 <= idx < len(self._rows):
            s_h, e_h, v_h, o_h = self._rows[idx]
            self._selected_idx = idx
            self.start_h_var.set(f"{s_h:g}")
            self.end_h_var.set(f"{e_h:g}")
            self.visit_h_var.set(f"{v_h:g}")
            self.order_h_var.set(f"{o_h:g}")

    def _on_tree_select(self, _event: tk.Event[tk.Misc] | None = None) -> None:
        sel = self.tree.selection()
        if not sel:
            return
        idx = int(sel[0])
        self._load_row_into_inputs(idx)

    def set_interval_rates(self, index: int, visit_per_hour: float, order_per_hour: float) -> None:
        """Programmatically set rates (`1/hour`) for interval `index` and update plot."""
        if not (0 <= index < len(self._rows)):
            raise IndexError(f"Interval index {index} out of range 0..{len(self._rows) - 1}")
        s_h, e_h, _, _ = self._rows[index]
        self._rows[index] = (s_h, e_h, float(visit_per_hour), float(order_per_hour))
        self._selected_idx = index
        self._populate_tree()
        self._commit_changes()

    def _update_selected_interval(self) -> None:
        if not self._rows:
            return
        idx = 0 if self._selected_idx is None else self._selected_idx
        if idx >= len(self._rows):
            idx = len(self._rows) - 1
        try:
            s_h = _parse_float(self.start_h_var.get(), "От (ч)")
            e_h = _parse_float(self.end_h_var.get(), "До (ч)")
            v_h = _parse_float(self.visit_h_var.get(), "Визиты (1/ч)")
            o_h = _parse_float(self.order_h_var.get(), "Заказы (1/ч)")
            if not (0.0 <= s_h < e_h <= 24.0):
                raise ValueError("Границы интервала должны удовлетворять 0 <= От < До <= 24.")
            if v_h < 0.0 or o_h < 0.0:
                raise ValueError("Интенсивности не могут быть отрицательными.")

            # Keep adjacent boundaries contiguous
            if idx > 0 and abs(s_h - self._rows[idx - 1][1]) > 1e-9:
                prev_s, _, prev_v, prev_o = self._rows[idx - 1]
                if s_h <= prev_s:
                    raise ValueError("Начало интервала пересекает предыдущий интервал.")
                self._rows[idx - 1] = (prev_s, s_h, prev_v, prev_o)
            if idx + 1 < len(self._rows) and abs(e_h - self._rows[idx + 1][0]) > 1e-9:
                _, next_e, next_v, next_o = self._rows[idx + 1]
                if e_h >= next_e:
                    raise ValueError("Конец интервала пересекает следующий интервал.")
                self._rows[idx + 1] = (e_h, next_e, next_v, next_o)

            self._rows[idx] = (s_h, e_h, v_h, o_h)
            self._selected_idx = idx
            self._populate_tree()
            self._commit_changes()
        except ValueError as exc:
            self.error_var.set(str(exc))

    def _add_interval(self) -> None:
        try:
            v_h = _parse_float(self.visit_h_var.get(), "Визиты (1/ч)")
            o_h = _parse_float(self.order_h_var.get(), "Заказы (1/ч)")
            if v_h < 0.0 or o_h < 0.0:
                raise ValueError("Интенсивности не могут быть отрицательными.")
            if not self._rows:
                s_h = _parse_float(self.start_h_var.get(), "От (ч)")
                e_h = _parse_float(self.end_h_var.get(), "До (ч)")
                if not (0.0 <= s_h < e_h <= 24.0):
                    raise ValueError("Границы интервала должны удовлетворять 0 <= От < До <= 24.")
                self._rows.append((s_h, e_h, v_h, o_h))
                self._selected_idx = 0
            else:
                last_e = self._rows[-1][1]
                if last_e < 24.0:
                    new_e = min(24.0, last_e + 1.0)
                    self._rows.append((last_e, new_e, v_h, o_h))
                    self._selected_idx = len(self._rows) - 1
                else:
                    # Split selected interval in half
                    idx = 0 if self._selected_idx is None else self._selected_idx
                    s_h, e_h, old_v, old_o = self._rows[idx]
                    mid = 0.5 * (s_h + e_h)
                    if mid <= s_h + 1e-6 or mid >= e_h - 1e-6:
                        raise ValueError("Невозможно разделить интервал: слишком малая длина.")
                    self._rows[idx] = (s_h, mid, old_v, old_o)
                    self._rows.insert(idx + 1, (mid, e_h, v_h, o_h))
                    self._selected_idx = idx + 1
            self._populate_tree()
            self._commit_changes()
        except ValueError as exc:
            self.error_var.set(str(exc))

    def _delete_selected_interval(self) -> None:
        if len(self._rows) <= 1:
            self.error_var.set("Должен оставаться хотя бы один интервал профиля.")
            return
        idx = 0 if self._selected_idx is None else self._selected_idx
        if idx >= len(self._rows):
            return
        removed = self._rows.pop(idx)
        if 0 < idx < len(self._rows):
            # Merge gap into following interval to keep breaks contiguous
            _, next_e, next_v, next_o = self._rows[idx]
            self._rows[idx] = (removed[0], next_e, next_v, next_o)
        self._selected_idx = min(idx, len(self._rows) - 1)
        self._populate_tree()
        self._commit_changes()

    def apply_to_config(self) -> ScenarioConfig:
        """Write current table and scalar inputs into `self._config` and return it."""
        cox_cv = _parse_float(self.cox_cv_var.get(), "cox_cv")
        return_share = _parse_float(self.return_only_share_var.get(), "return_only_share")
        p_early = _parse_float(self.p_early_visit_var.get(), "p_early_visit")

        if self._rows:
            breaks_sec = [self._rows[0][0] * SECONDS_PER_HOUR] + [
                row[1] * SECONDS_PER_HOUR for row in self._rows
            ]
            rates_visit = [row[2] / SECONDS_PER_HOUR for row in self._rows]
            rates_order = [row[3] / SECONDS_PER_HOUR for row in self._rows]
        else:
            breaks_sec = []
            rates_visit = []
            rates_order = []

        arr = self._config.arrivals
        arr.breaks_sec = breaks_sec
        arr.rates_visit_per_sec = rates_visit
        arr.rates_order_per_sec = rates_order
        arr.cox_cv = cox_cv
        arr.return_only_share = return_share
        arr.p_early_visit = p_early

        self._refresh_plot()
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

    def _refresh_plot(self) -> None:
        self.ax.clear()
        self.ax2.clear()
        self.ax2.yaxis.set_label_position("right")
        self.ax2.yaxis.tick_right()

        try:
            val_res: ValidationResult = validate_config(self._config)
        except Exception as exc:  # noqa: BLE001 — keep Tkinter alive on invalid inputs
            self.error_var.set(f"Ошибка расчёта профиля: {exc}")
            self.summary_var.set("")
            self.canvas.draw_idle()
            return

        errors = [iss.message for iss in val_res.errors if iss.field.startswith("arrivals")]
        self.error_var.set(errors[0] if errors else "")

        arr = self._config.arrivals
        handles = []
        labels = []

        if len(arr.breaks_sec) == len(arr.rates_visit_per_sec) + 1 and arr.rates_visit_per_sec:
            x_h = [b / SECONDS_PER_HOUR for b in arr.breaks_sec]
            y_v = [r * SECONDS_PER_HOUR for r in arr.rates_visit_per_sec]
            y_o = [r * SECONDS_PER_HOUR for r in arr.rates_order_per_sec]
            (line_v,) = self.ax.step(
                x_h, [*y_v, y_v[-1]], where="post", color="#1f77b4", linewidth=1.8, label="Визиты λ_v (1/ч)"
            )
            (line_o,) = self.ax.step(
                x_h,
                [*y_o, y_o[-1]],
                where="post",
                color="#ff7f0e",
                linestyle="--",
                linewidth=1.6,
                label="Заказы λ_o (1/ч)",
            )
            handles.extend([line_v, line_o])
            labels.extend(["Визиты λ_v (1/ч)", "Заказы λ_o (1/ч)"])

        rho_prof = val_res.rho_profile
        if rho_prof:
            rx = [iv.start_sec / SECONDS_PER_HOUR for iv in rho_prof] + [
                rho_prof[-1].end_sec / SECONDS_PER_HOUR
            ]
            c_vals = [iv.staff_count for iv in rho_prof]
            rho_vals = [float("nan") if math.isinf(iv.rho) else iv.rho for iv in rho_prof]

            (line_c,) = self.ax2.step(
                rx,
                [*c_vals, c_vals[-1]],
                where="post",
                color="#2ca02c",
                linestyle="-.",
                linewidth=1.5,
                label="Сотрудники c(t)",
            )
            (line_r,) = self.ax2.step(
                rx,
                [*rho_vals, rho_vals[-1]],
                where="post",
                color="#d62728",
                linewidth=1.8,
                label="Нагрузка ρ(t)",
            )
            self.ax2.axhline(1.0, color="#d62728", linestyle=":", linewidth=1.0, alpha=0.6)
            handles.extend([line_c, line_r])
            labels.extend(["Сотрудники c(t)", "Нагрузка ρ(t)"])

            finite_rho = [r for r in rho_vals if not math.isnan(r)]
            top_y2 = max([1.2, *c_vals, *finite_rho]) * 1.15
            self.ax2.set_ylim(0.0, top_y2)

        self.ax.set_xlabel("Время суток, ч")
        self.ax.set_ylabel("Интенсивность, 1/час")
        self.ax2.set_ylabel("c(t) / ρ(t)")
        self.ax.grid(True, linestyle=":", alpha=0.5)
        if handles:
            self.ax.legend(handles, labels, loc="upper left", fontsize=7.5, frameon=True)

        fb = val_res.flow_balance
        rho_max_txt = "∞" if math.isinf(val_res.rho_max) else f"{val_res.rho_max:.2f}"
        rho_mean_txt = "∞" if math.isinf(val_res.rho_mean) else f"{val_res.rho_mean:.2f}"
        self.summary_var.set(
            f"Заказов/сут: {fb.daily_orders:.1f} | ρ_mean: {rho_mean_txt} | ρ_max: {rho_max_txt}"
        )

        self.figure.tight_layout()
        self.canvas.draw_idle()


__all__ = ["RateCurveEditor"]
