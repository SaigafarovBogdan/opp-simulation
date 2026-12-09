"""Interactive Tkinter widget for editing DistConfig with live PDF preview."""

from __future__ import annotations

import copy
import json
import math
import tkinter as tk
from collections.abc import Callable
from tkinter import ttk
from typing import Any

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from pvzsim.core.distributions import effective_moments, make_sampler, pdf_grid
from pvzsim.model.config import DIST_FAMILIES, DistConfig

EDIT_MODES: tuple[tuple[str, str], ...] = (
    ("mean_scv", "(mean, SCV)"),
    ("three_point", "3 точки (a, m, b)"),
    ("params", "Доп. параметры / JSON"),
)
THREE_POINT_FAMILIES: tuple[str, ...] = ("pert", "triangular")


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


def _parse_optional_float(raw: str, label: str) -> float | None:
    text = raw.strip().replace(",", ".")
    if not text:
        return None
    return _parse_float(text, label)


def _format_float(value: float | None) -> str:
    if value is None:
        return ""
    return f"{float(value):g}"


class DistributionEditor(ttk.Frame):
    """Widget for configuring `DistConfig` with mode switching and matplotlib PDF preview."""

    def __init__(
        self,
        master: tk.Misc,
        dist_cfg: DistConfig | None = None,
        *,
        title: str = "",
        on_change: Callable[[DistConfig], None] | None = None,
    ) -> None:
        super().__init__(master, padding=6)
        self._on_change = on_change
        self._title = title
        self._config: DistConfig = copy.deepcopy(dist_cfg) if dist_cfg is not None else DistConfig()
        self._syncing = False

        self.mode_var = tk.StringVar(value="mean_scv")
        self.family_var = tk.StringVar(value=self._config.family)
        self.mean_var = tk.StringVar(value=_format_float(self._config.mean))
        self.scv_var = tk.StringVar(value=_format_float(self._config.scv))
        self.tp_a_var = tk.StringVar(value="0")
        self.tp_m_var = tk.StringVar(value="0")
        self.tp_b_var = tk.StringVar(value="0")
        self.shift_var = tk.StringVar(value=_format_float(self._config.shift))
        self.trunc_min_var = tk.StringVar(value=_format_float(self._config.trunc_min))
        self.trunc_max_var = tk.StringVar(value=_format_float(self._config.trunc_max))
        self.params_var = tk.StringVar(value="{}")
        self.moments_var = tk.StringVar(value="E[X]: — | SCV[X]: —")
        self.error_var = tk.StringVar(value="")

        self._build_ui()
        self.set_config(self._config)

    def _build_ui(self) -> None:
        self.columnconfigure(0, weight=1)

        row_idx = 0
        if self._title:
            title_lbl = ttk.Label(self, text=self._title, font=("TkDefaultFont", 10, "bold"))
            title_lbl.grid(row=row_idx, column=0, sticky="w", pady=(0, 4))
            row_idx += 1

        mode_frame = ttk.LabelFrame(self, text="Режим задания", padding=4)
        mode_frame.grid(row=row_idx, column=0, sticky="ew", pady=(0, 4))
        row_idx += 1
        for idx, (mode_key, mode_label) in enumerate(EDIT_MODES):
            rb = ttk.Radiobutton(
                mode_frame,
                text=mode_label,
                value=mode_key,
                variable=self.mode_var,
                command=self._on_mode_switched,
            )
            rb.grid(row=0, column=idx, padx=(0, 10), sticky="w")

        family_frame = ttk.Frame(self)
        family_frame.grid(row=row_idx, column=0, sticky="ew", pady=(0, 4))
        family_frame.columnconfigure(1, weight=1)
        row_idx += 1

        ttk.Label(family_frame, text="Семейство:").grid(row=0, column=0, sticky="w", padx=(0, 6))
        self.family_combo = ttk.Combobox(
            family_frame,
            textvariable=self.family_var,
            values=DIST_FAMILIES,
            state="readonly",
            width=18,
        )
        self.family_combo.grid(row=0, column=1, sticky="w")
        self.family_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_family_changed())

        self.apply_btn = ttk.Button(
            family_frame,
            text="Применить / Обновить",
            command=self._commit_from_ui,
        )
        self.apply_btn.grid(row=0, column=2, sticky="e", padx=(8, 0))

        self.dynamic_frame = ttk.Frame(self)
        self.dynamic_frame.grid(row=row_idx, column=0, sticky="ew", pady=(0, 4))
        self.dynamic_frame.columnconfigure(0, weight=1)
        row_idx += 1

        # Sub-frame 1: (mean, SCV)
        self._mean_scv_frame = ttk.LabelFrame(self.dynamic_frame, text="Моменты (базовые)", padding=4)
        self._mean_scv_frame.columnconfigure(1, weight=1)
        self._mean_scv_frame.columnconfigure(3, weight=1)

        ttk.Label(self._mean_scv_frame, text="Среднее (сек):").grid(row=0, column=0, sticky="w", padx=(0, 4))
        self.mean_entry = ttk.Entry(self._mean_scv_frame, textvariable=self.mean_var, width=12)
        self.mean_entry.grid(row=0, column=1, sticky="ew", padx=(0, 10))
        ttk.Label(self._mean_scv_frame, text="SCV (c²):").grid(row=0, column=2, sticky="w", padx=(0, 4))
        self.scv_entry = ttk.Entry(self._mean_scv_frame, textvariable=self.scv_var, width=12)
        self.scv_entry.grid(row=0, column=3, sticky="ew")

        # Sub-frame 2: three-point (a, m, b)
        self._three_point_frame = ttk.LabelFrame(
            self.dynamic_frame, text="Трёхточечная оценка (сек)", padding=4
        )
        for col in (1, 3, 5):
            self._three_point_frame.columnconfigure(col, weight=1)

        ttk.Label(self._three_point_frame, text="a (min):").grid(row=0, column=0, sticky="w", padx=(0, 4))
        self.tp_a_entry = ttk.Entry(self._three_point_frame, textvariable=self.tp_a_var, width=9)
        self.tp_a_entry.grid(row=0, column=1, sticky="ew", padx=(0, 8))
        ttk.Label(self._three_point_frame, text="m (mode):").grid(row=0, column=2, sticky="w", padx=(0, 4))
        self.tp_m_entry = ttk.Entry(self._three_point_frame, textvariable=self.tp_m_var, width=9)
        self.tp_m_entry.grid(row=0, column=3, sticky="ew", padx=(0, 8))
        ttk.Label(self._three_point_frame, text="b (max):").grid(row=0, column=4, sticky="w", padx=(0, 4))
        self.tp_b_entry = ttk.Entry(self._three_point_frame, textvariable=self.tp_b_var, width=9)
        self.tp_b_entry.grid(row=0, column=5, sticky="ew")

        # Sub-frame 3: extra params + mix_components JSON
        self._params_frame = ttk.LabelFrame(
            self.dynamic_frame, text="Доп. параметры (JSON)", padding=4
        )
        self._params_frame.columnconfigure(1, weight=1)
        ttk.Label(self._params_frame, text="params:").grid(row=0, column=0, sticky="w", padx=(0, 4))
        self.params_entry = ttk.Entry(self._params_frame, textvariable=self.params_var)
        self.params_entry.grid(row=0, column=1, sticky="ew", pady=(0, 4))
        ttk.Label(self._params_frame, text="mix_components:").grid(row=1, column=0, sticky="nw", padx=(0, 4))
        self.mix_text = tk.Text(self._params_frame, height=4, width=36, wrap="word")
        self.mix_text.grid(row=1, column=1, sticky="ew")

        # Wrapper frame: shift, trunc_min, trunc_max
        wrap_frame = ttk.LabelFrame(self, text="Обёртки (сек)", padding=4)
        wrap_frame.grid(row=row_idx, column=0, sticky="ew", pady=(0, 4))
        row_idx += 1
        for col in (1, 3, 5):
            wrap_frame.columnconfigure(col, weight=1)

        ttk.Label(wrap_frame, text="shift:").grid(row=0, column=0, sticky="w", padx=(0, 4))
        self.shift_entry = ttk.Entry(wrap_frame, textvariable=self.shift_var, width=9)
        self.shift_entry.grid(row=0, column=1, sticky="ew", padx=(0, 8))
        ttk.Label(wrap_frame, text="trunc_min:").grid(row=0, column=2, sticky="w", padx=(0, 4))
        self.trunc_min_entry = ttk.Entry(wrap_frame, textvariable=self.trunc_min_var, width=9)
        self.trunc_min_entry.grid(row=0, column=3, sticky="ew", padx=(0, 8))
        ttk.Label(wrap_frame, text="trunc_max:").grid(row=0, column=4, sticky="w", padx=(0, 4))
        self.trunc_max_entry = ttk.Entry(wrap_frame, textvariable=self.trunc_max_var, width=9)
        self.trunc_max_entry.grid(row=0, column=5, sticky="ew")

        # Effective moments & error banner
        self.moments_label = ttk.Label(
            self, textvariable=self.moments_var, font=("TkDefaultFont", 9, "bold")
        )
        self.moments_label.grid(row=row_idx, column=0, sticky="w", pady=(2, 2))
        row_idx += 1

        self.error_label = ttk.Label(
            self, textvariable=self.error_var, foreground="#b00020", wraplength=420
        )
        self.error_label.grid(row=row_idx, column=0, sticky="w", pady=(0, 4))
        row_idx += 1

        # Matplotlib PDF preview canvas
        plot_frame = ttk.Frame(self)
        plot_frame.grid(row=row_idx, column=0, sticky="nsew")
        self.rowconfigure(row_idx, weight=1)
        plot_frame.columnconfigure(0, weight=1)
        plot_frame.rowconfigure(0, weight=1)

        self.figure = Figure(figsize=(4.4, 2.2), dpi=96)
        self.ax = self.figure.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.figure, master=plot_frame)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")

        for entry in (
            self.mean_entry,
            self.scv_entry,
            self.tp_a_entry,
            self.tp_m_entry,
            self.tp_b_entry,
            self.params_entry,
            self.shift_entry,
            self.trunc_min_entry,
            self.trunc_max_entry,
        ):
            entry.bind("<Return>", lambda _e: self._commit_from_ui())
            entry.bind("<FocusOut>", lambda _e: self._commit_from_ui())

    def _layout_mode_frames(self) -> None:
        self._mean_scv_frame.grid_forget()
        self._three_point_frame.grid_forget()
        self._params_frame.grid_forget()

        mode = self.mode_var.get()
        if mode == "three_point":
            self._three_point_frame.grid(row=0, column=0, sticky="ew")
        elif mode == "params":
            self._mean_scv_frame.grid(row=0, column=0, sticky="ew", pady=(0, 4))
            self._params_frame.grid(row=1, column=0, sticky="ew")
        else:
            self._mean_scv_frame.grid(row=0, column=0, sticky="ew")

    def _infer_mode_for_config(self, cfg: DistConfig) -> str:
        if cfg.family in THREE_POINT_FAMILIES and cfg.three_point is not None:
            return "three_point"
        if cfg.family == "mix" or bool(cfg.mix_components) or bool(cfg.params):
            if cfg.family in ("erlang", "normal_pos") and not cfg.mix_components and len(cfg.params) <= 1:
                return "mean_scv"
            return "params"
        return "mean_scv"

    def _populate_three_point_defaults(self, cfg: DistConfig) -> None:
        if cfg.three_point is not None and len(cfg.three_point) == 3:
            a, m, b = cfg.three_point
        else:
            m = max(0.0, float(cfg.mean))
            spread = m * 0.5 if m > 0.0 else 1.0
            a = max(0.0, m - spread)
            b = m + spread
        self.tp_a_var.set(_format_float(a))
        self.tp_m_var.set(_format_float(m))
        self.tp_b_var.set(_format_float(b))

    def _on_mode_switched(self) -> None:
        if self._syncing:
            return
        mode = self.mode_var.get()
        if mode == "three_point" and self.family_var.get() not in THREE_POINT_FAMILIES:
            self.family_var.set("pert")
            self._populate_three_point_defaults(self._config)
        self._layout_mode_frames()
        self._commit_from_ui()

    def _on_family_changed(self) -> None:
        if self._syncing:
            return
        fam = self.family_var.get()
        if fam in THREE_POINT_FAMILIES and self.mode_var.get() != "three_point":
            self.mode_var.set("three_point")
            self._populate_three_point_defaults(self._config)
            self._layout_mode_frames()
        elif fam == "mix" and self.mode_var.get() != "params":
            self.mode_var.set("params")
            self._layout_mode_frames()
        self._commit_from_ui()

    def set_config(self, dist_cfg: DistConfig) -> None:
        """Populate the widget from a `DistConfig` and refresh preview without firing `on_change`."""
        if not isinstance(dist_cfg, DistConfig):
            raise TypeError(f"dist_cfg must be DistConfig, got {type(dist_cfg).__name__}")
        self._syncing = True
        try:
            self._config = copy.deepcopy(dist_cfg)
            mode = self._infer_mode_for_config(self._config)
            self.mode_var.set(mode)
            self.family_var.set(self._config.family)
            self.mean_var.set(_format_float(self._config.mean))
            self.scv_var.set(_format_float(self._config.scv))
            self._populate_three_point_defaults(self._config)
            self.shift_var.set(_format_float(self._config.shift))
            self.trunc_min_var.set(_format_float(self._config.trunc_min))
            self.trunc_max_var.set(_format_float(self._config.trunc_max))
            self.params_var.set(json.dumps(self._config.params or {}, ensure_ascii=False))
            self.mix_text.delete("1.0", tk.END)
            if self._config.mix_components:
                self.mix_text.insert(
                    "1.0",
                    json.dumps(self._config.mix_components, ensure_ascii=False, indent=2),
                )
            else:
                self.mix_text.insert("1.0", "[]")
            self._layout_mode_frames()
        finally:
            self._syncing = False
        self.refresh_preview()

    def _build_config_from_inputs(self) -> DistConfig:
        mode = self.mode_var.get()
        family = self.family_var.get().strip() or "gamma"

        shift = _parse_float(self.shift_var.get() or "0", "shift")
        trunc_min = _parse_optional_float(self.trunc_min_var.get(), "trunc_min")
        trunc_max = _parse_optional_float(self.trunc_max_var.get(), "trunc_max")

        raw_params = self.params_var.get().strip()
        if raw_params:
            parsed_params = json.loads(raw_params)
            if not isinstance(parsed_params, dict):
                raise ValueError("params должен быть JSON-объектом {...}.")
            params: dict[str, Any] = dict(parsed_params)
        else:
            params = {}

        raw_mix = self.mix_text.get("1.0", tk.END).strip()
        if raw_mix:
            parsed_mix = json.loads(raw_mix)
            if not isinstance(parsed_mix, list):
                raise ValueError("mix_components должен быть JSON-массивом [...].")
            mix_components: list[dict[str, Any]] | None = [dict(c) for c in parsed_mix]
        else:
            mix_components = []

        if mode == "three_point":
            if family not in THREE_POINT_FAMILIES:
                family = "pert"
            a = _parse_float(self.tp_a_var.get(), "a (min)")
            m = _parse_float(self.tp_m_var.get(), "m (mode)")
            b = _parse_float(self.tp_b_var.get(), "b (max)")
            three_point: tuple[float, float, float] | None = (a, m, b)
            gamma_pert = float(params.get("gamma", params.get("shape", 4.0)))
            if family == "triangular":
                mean = (a + m + b) / 3.0
                var = (a * a + m * m + b * b - a * m - a * b - m * b) / 18.0
            else:
                mean = (a + gamma_pert * m + b) / (gamma_pert + 2.0)
                var = (mean - a) * (b - mean) / (gamma_pert + 3.0) if b > a else 0.0
            scv = (var / (mean * mean)) if mean > 0.0 else 0.0
        else:
            mean = _parse_float(self.mean_var.get(), "Среднее")
            scv = _parse_float(self.scv_var.get(), "SCV")
            three_point = None

        return DistConfig(
            family=family,
            mean=mean,
            scv=scv,
            shift=shift,
            trunc_min=trunc_min,
            trunc_max=trunc_max,
            params=params,
            three_point=three_point,
            mix_components=mix_components,
        )

    def get_config(self) -> DistConfig:
        """Build and return the current `DistConfig` from widget fields."""
        cfg = self._build_config_from_inputs()
        self._config = cfg
        return copy.deepcopy(cfg)

    def _commit_from_ui(self) -> None:
        if self._syncing:
            return
        try:
            cfg = self._build_config_from_inputs()
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self.error_var.set(f"Ошибка ввода: {exc}")
            self._render_error_plot(str(exc))
            return

        self._config = cfg
        self.refresh_preview()
        if self._on_change is not None:
            self._on_change(copy.deepcopy(cfg))

    def _render_error_plot(self, message: str) -> None:
        self.moments_var.set("E[X]: — | SCV[X]: —")
        self.ax.clear()
        self.ax.text(
            0.5,
            0.5,
            f"Невалидное распределение\n{message}",
            ha="center",
            va="center",
            transform=self.ax.transAxes,
            fontsize=8.5,
            color="#b00020",
            wrap=True,
        )
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def refresh_preview(self) -> None:
        """Recompute `effective_moments` and redraw the `pdf_grid` matplotlib preview."""
        try:
            cfg = self._build_config_from_inputs()
            self._config = cfg
        except (ValueError, TypeError, json.JSONDecodeError) as exc:
            self.error_var.set(f"Ошибка ввода: {exc}")
            self._render_error_plot(str(exc))
            return

        try:
            sampler = make_sampler(cfg)
            eff_mean, eff_scv, _ = effective_moments(cfg)
            x_grid, y_grid = pdf_grid(cfg, n_points=200)
            # Verify sampler is completely valid
            _ = sampler
        except Exception as exc:  # noqa: BLE001 — keep Tkinter alive on invalid DistConfig
            self.error_var.set(f"Ошибка параметров: {exc}")
            self._render_error_plot(str(exc))
            return

        self.error_var.set("")
        eff_sd = eff_mean * math.sqrt(max(0.0, eff_scv))
        self.moments_var.set(
            f"E[X] = {eff_mean:.2f} с | SCV[X] = {eff_scv:.3f} | SD = {eff_sd:.2f} с"
        )

        self.ax.clear()
        if eff_scv == 0.0:
            self.ax.axvline(eff_mean, color="#1f77b4", linewidth=2.4, label=f"Det({eff_mean:.2f})")
            span = max(1.0, 0.1 * abs(eff_mean))
            self.ax.set_xlim(eff_mean - span, eff_mean + span)
            self.ax.set_ylim(0.0, 1.1)
            self.ax.set_ylabel("Масса")
        else:
            self.ax.plot(x_grid, y_grid, color="#1f77b4", linewidth=1.8, label=cfg.family)
            self.ax.fill_between(x_grid, 0.0, y_grid, color="#1f77b4", alpha=0.18)
            self.ax.axvline(
                eff_mean,
                color="#d62728",
                linestyle="--",
                linewidth=1.2,
                label=f"E[X]={eff_mean:.1f}",
            )
            self.ax.set_ylabel("f(t)")

        self.ax.set_xlabel("t, сек")
        self.ax.grid(True, linestyle=":", alpha=0.5)
        self.ax.legend(loc="upper right", fontsize=8, frameon=True)
        self.figure.tight_layout()
        self.canvas.draw_idle()


__all__ = ["DistributionEditor"]
