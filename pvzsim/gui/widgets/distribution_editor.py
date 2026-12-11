"""Structured editor for duration distributions and their density preview."""

from __future__ import annotations

import copy
import math
import tkinter as tk
from collections.abc import Callable, Mapping
from numbers import Real
from tkinter import ttk
from typing import Any

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from pvzsim.core.distributions import make_sampler
from pvzsim.gui.widgets._draft import Draft, number_text, parse_integer, parse_number
from pvzsim.gui.widgets._layout import error_label, note_label, number_fields
from pvzsim.model.config import DIST_FAMILIES, DistConfig

_FAMILY_LABELS = {
    "det": "Постоянное время", "exp": "Экспоненциальное", "gamma": "Гамма",
    "erlang": "Эрланг", "lognormal": "Логнормальное", "h2": "Гиперэкспоненциальное H₂",
    "weibull": "Вейбулл", "pert": "PERT", "triangular": "Треугольное",
    "normal_pos": "Неотрицательное нормальное", "mix": "Смесь распределений",
}
_FAMILY_KEYS = {label: key for key, label in _FAMILY_LABELS.items()}
_MODES = {"mean_scv": "По среднему и SCV", "three_point": "По трём точкам"}
_THREE_POINT_FAMILIES = {"pert", "triangular"}
_POINT_KEYS = (("a", "m", "b"), ("min", "mode", "max"), ("low", "mode", "high"))
_KNOWN_PARAMS = {
    "erlang": {"k"}, "weibull": {"k"}, "pert": {"gamma", "shape"},
    "normal_pos": {"mu", "sd", "sigma", "mode"},
}
_NORMAL_MODES = ("Заменять отрицательные нулём", "Перевыбирать отрицательные")
_PREVIEW_DELAY_MS = 200


def _explicit_points(cfg: DistConfig) -> tuple[float, float, float] | None:
    if cfg.three_point is not None:
        return cfg.three_point
    for a, m, b in _POINT_KEYS:
        if all(key in cfg.params for key in (a, m, b)):
            return cfg.params[a], cfg.params[m], cfg.params[b]
    return None


def _base_moments(family: str, points: tuple[float, float, float], gamma: float) -> tuple[float, float]:
    a, m, b = points
    if family == "triangular":
        mean = (a + m + b) / 3.0
        var = ((a - m)**2 + (a - b)**2 + (m - b)**2) / 36.0
    else:
        mean = (a + gamma * m + b) / (gamma + 2.0)
        var = (mean - a) * (b - mean) / (gamma + 3.0)
    return max(0.0, mean), max(0.0, var / mean**2) if mean > 0 else 0.0


def _component_data(raw: Any) -> tuple[Any, DistConfig]:
    if isinstance(raw, DistConfig):
        return 1, raw
    dist = raw.get("dist")
    if isinstance(dist, DistConfig):
        cfg = dist
    elif isinstance(dist, Mapping):
        cfg = DistConfig.from_dict(dist)
    else:
        cfg = DistConfig.from_dict(raw)
    return raw.get("weight", 1), cfg


class _DistFields(ttk.Frame):
    """Distribution inputs; mixture rows reuse the same inputs without additional plots."""

    def __init__(
        self, master: tk.Misc, *, title: str = "", top_level: bool = False,
        on_edit: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(master, padding=4 if top_level else (4, 4, 0, 4))
        self._top_level = top_level
        self._on_edit = on_edit
        self._write_traces: list[tuple[tk.Variable, str]] = []
        self._syncing = False
        self._config = DistConfig()
        self._components: list[_ComponentRow] = []
        self._mix_changed = False

        self.family_var = tk.StringVar(self)
        self.mode_var = tk.StringVar(self, value="mean_scv")
        self.mean_var = tk.StringVar(self)
        self.scv_var = tk.StringVar(self)
        self.tp_a_var = tk.StringVar(self)
        self.tp_m_var = tk.StringVar(self)
        self.tp_b_var = tk.StringVar(self)
        self.shift_var = tk.StringVar(self)
        self.trunc_min_var = tk.StringVar(self)
        self.trunc_max_var = tk.StringVar(self)
        self.erlang_k_var = tk.StringVar(self)
        self.weibull_k_var = tk.StringVar(self)
        self.pert_gamma_var = tk.StringVar(self)
        self.normal_mu_var = tk.StringVar(self)
        self.normal_sd_var = tk.StringVar(self)
        self.normal_mode_var = tk.StringVar(self)
        self.error_var = tk.StringVar(self)
        self._point_vars = (self.tp_a_var, self.tp_m_var, self.tp_b_var)
        self._bounds_vars = (self.shift_var, self.trunc_min_var, self.trunc_max_var)
        self._params_vars = {
            "erlang": (self.erlang_k_var,), "weibull": (self.weibull_k_var,),
            "pert": (self.pert_gamma_var,),
            "normal_pos": (self.normal_mu_var, self.normal_sd_var, self.normal_mode_var),
        }
        self._draft = Draft(
            self.family_var, self.mode_var, self.mean_var, self.scv_var,
            *self._point_vars, *self._bounds_vars,
            *(v for variables in self._params_vars.values() for v in variables),
        )
        self._build_fields(title)
        for variable in self._draft.variables:
            self._watch_edit(variable)

    def _trace_write(self, variable: tk.Variable, callback: Callable[..., None]) -> None:
        self._write_traces.append((variable, variable.trace_add("write", callback)))

    def _watch_edit(self, variable: tk.Variable) -> None:
        if self._on_edit is not None:
            self._trace_write(variable, self._notify_edit)

    def _notify_edit(self, *_args: str) -> None:
        if not self._syncing and self._on_edit is not None:
            self._on_edit()

    def destroy(self) -> None:
        for variable, trace in self._write_traces:
            variable.trace_remove("write", trace)
        self._write_traces.clear()
        super().destroy()

    def _build_fields(self, title: str) -> None:
        self.columnconfigure(0, weight=1)
        if title:
            note_label(self, title, anchor="w").grid(row=0, column=0, sticky="ew", pady=(0, 4))
        self._family_label = tk.StringVar(self)
        family_frame = ttk.Frame(self)
        family_frame.columnconfigure(1, weight=1)
        family_frame.grid(row=1, column=0, sticky="ew", pady=(0, 4))
        ttk.Label(family_frame, text="Семейство").grid(row=0, column=0, sticky="w", padx=(0, 8))
        self.family_combo = ttk.Combobox(
            family_frame, textvariable=self._family_label, values=list(_FAMILY_KEYS),
            state="readonly", width=16,
        )
        self.family_combo.grid(row=0, column=1, sticky="ew")
        self.family_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_family_changed())

        self._method_label = tk.StringVar(self)
        self._method_combo = ttk.Combobox(
            self, textvariable=self._method_label, values=list(_MODES.values()),
            state="readonly", width=16,
        )
        self._method_combo.bind("<<ComboboxSelected>>", self._on_method_changed)
        self._method_combo.grid(row=2, column=0, sticky="ew", pady=(0, 4))

        self._mean_frame = ttk.Frame(self)
        self._mean_frame.grid(row=3, column=0, sticky="ew", pady=(0, 4))
        self.mean_entry, self.scv_entry = number_fields(
            self._mean_frame, (("Среднее, с", self.mean_var), ("SCV", self.scv_var))
        )
        self._points_frame = ttk.Frame(self)
        self._points_frame.grid(row=3, column=0, sticky="ew", pady=(0, 4))
        self.tp_a_entry, self.tp_m_entry, self.tp_b_entry = number_fields(self._points_frame, (
            ("Минимум, с", self.tp_a_var), ("Мода, с", self.tp_m_var), ("Максимум, с", self.tp_b_var),
        ))

        parameter_specs = {
            "erlang": (("Число фаз k (необяз.)", self.erlang_k_var),),
            "weibull": (("Форма k (необяз.)", self.weibull_k_var),),
            "pert": (("Концентрация γ (по умолчанию 4)", self.pert_gamma_var),),
            "normal_pos": (("Параметр μ, с", self.normal_mu_var), ("Отклонение σ, с", self.normal_sd_var)),
        }
        self._param_frames = {}
        for family, specs in parameter_specs.items():
            frame = self._param_frames[family] = ttk.Frame(self)
            frame.grid(row=4, column=0, sticky="ew", pady=(0, 4))
            number_fields(frame, specs)
        ttk.Combobox(
            self._param_frames["normal_pos"], textvariable=self.normal_mode_var,
            values=_NORMAL_MODES, state="readonly", width=20,
        ).grid(row=2, column=0, columnspan=2, sticky="ew", pady=(4, 0))
        self._hint = tk.StringVar(self)
        self._hint_label = note_label(self, textvariable=self._hint)
        self._hint_label.grid(row=5, column=0, sticky="ew", pady=(0, 4))

        self._mix_frame = ttk.Frame(self)
        self._mix_frame.columnconfigure(0, weight=1)
        self._mix_frame.grid(row=6, column=0, sticky="ew", pady=(0, 8))
        note_label(self._mix_frame, "Вес задаёт относительную частоту выбора компонента.").grid(
            row=0, column=0, sticky="ew"
        )
        self._rows_frame = ttk.Frame(self._mix_frame)
        self._rows_frame.columnconfigure(0, weight=1)
        self._rows_frame.grid(row=1, column=0, sticky="ew")
        ttk.Button(self._mix_frame, text="Добавить компонент", command=self.add_component).grid(
            row=2, column=0, sticky="w", pady=(4, 0)
        )

        bounds = ttk.Frame(self)
        bounds.grid(row=7, column=0, sticky="ew")
        self.shift_entry, self.trunc_min_entry, self.trunc_max_entry = number_fields(bounds, (
            ("Сдвиг, с", self.shift_var), ("Отсечь ниже, с", self.trunc_min_var),
            ("Отсечь выше, с", self.trunc_max_var),
        ))
        self.error_label = error_label(self, self.error_var, row=8, column=0, pady=(4, 0))
        self._trace_write(self.family_var, self._family_changed)
        self._trace_write(self.mode_var, self._mode_changed)

    def _on_family_changed(self) -> None:
        label = self._family_label.get()
        self.family_var.set(_FAMILY_KEYS.get(label, label))

    def _family_changed(self, *_args: str) -> None:
        if self._syncing:
            return
        family = self.family_var.get()
        if family in _THREE_POINT_FAMILIES:
            if family == self._config.family:
                self.mode_var.set(self._draft.baseline[1])
            elif self.mode_var.get() == "mean_scv":
                self.mode_var.set("three_point")
        else:
            self.mode_var.set("mean_scv")
        self._layout_fields()

    def _on_method_changed(self, _event: tk.Event) -> None:
        self.mode_var.set(next(key for key, label in _MODES.items() if label == self._method_label.get()))

    def _mode_changed(self, *_args: str) -> None:
        if not self._syncing:
            self._layout_fields()

    def _layout_fields(self) -> None:
        family = self.family_var.get()
        self._family_label.set(_FAMILY_LABELS.get(family, family))
        mode = self.mode_var.get()
        self._method_label.set(_MODES.get(mode, _MODES["mean_scv"]))
        for frame, show in (
            (self._method_combo, family in _THREE_POINT_FAMILIES),
            (self._points_frame, family in _THREE_POINT_FAMILIES and mode == "three_point"),
            (self._mean_frame, family != "mix" and not (family in _THREE_POINT_FAMILIES and mode == "three_point")),
            (self._mix_frame, family == "mix"),
            *((frame, family == key) for key, frame in self._param_frames.items()),
        ):
            frame.grid() if show else frame.grid_remove()
        hint = {
            "det": "Время постоянно, разброс отсутствует.",
            "exp": "У экспоненциального распределения SCV равен 1.",
            "erlang": "Если задано число фаз k, оно определяет SCV = 1/k.",
            "weibull": "Если задана форма k, она определяет разброс.",
            "h2": "Для H₂ требуется SCV ≥ 1.",
            "normal_pos": "Если μ или σ не заданы, ядро вычисляет их по среднему и SCV.",
        }.get(family, "")
        if not hint and family != "mix" and mode != "three_point":
            hint = "SCV = σ²/μ² — относительный разброс длительности."
        self._hint.set(hint)
        self._hint_label.grid() if hint else self._hint_label.grid_remove()
        self.scv_entry.state(["disabled"] if family in ("det", "exp") else ["!disabled"])

    def _set_fields(self, cfg: DistConfig) -> None:
        self._syncing = True
        try:
            self._config = copy.deepcopy(cfg)
            params = cfg.params
            points = _explicit_points(cfg) if cfg.family in _THREE_POINT_FAMILIES else None
            explicit = points is not None
            if points is None:
                mean = max(0.0, cfg.mean)
                spread = mean * 0.5
                points = (mean - spread, mean, mean + spread)
            self._draft.load((
                cfg.family, "three_point" if explicit else "mean_scv",
                number_text(cfg.mean), number_text(cfg.scv), *(str(v) if v is not None else "" for v in points),
                number_text(cfg.shift), number_text(cfg.trunc_min), number_text(cfg.trunc_max),
                str(params.get("k")) if cfg.family == "erlang" and params.get("k") is not None else "",
                str(params.get("k")) if cfg.family == "weibull" and params.get("k") is not None else "",
                str(params.get("gamma", params.get("shape"))) if cfg.family == "pert" and ("gamma" in params or "shape" in params) else "",
                str(params["mu"]) if cfg.family == "normal_pos" and params.get("mu") is not None else "",
                str(params.get("sd") if params.get("sd") is not None else params["sigma"])
                if cfg.family == "normal_pos" and any(params.get(k) is not None for k in ("sd", "sigma")) else "",
                _NORMAL_MODES[cfg.family == "normal_pos" and params.get("mode") == "truncated"],
            ))
            for row in self._components:
                row.destroy()
            self._components.clear()
            for raw in cfg.mix_components or ():
                self._append_component(raw)
            self._mix_changed = False
            self.error_var.set("")
        finally:
            self._syncing = False
        self._layout_fields()

    def _append_component(self, raw: Any) -> None:
        row = _ComponentRow(
            self._rows_frame, raw, self._remove_component,
            on_edit=self._notify_edit if self._on_edit is not None else None,
        )
        self._components.append(row)
        row.grid(row=len(self._components) - 1, column=0, sticky="ew", pady=(4, 0))
        row.number = len(self._components)
        row.update_title()

    def add_component(self) -> None:
        self._append_component({"weight": 1.0, "family": "gamma", "mean": 30.0, "scv": 0.5})
        self._mix_changed = True
        self._notify_edit()

    def _remove_component(self, row: _ComponentRow) -> None:
        self._components.remove(row)
        row.destroy()
        for index, row in enumerate(self._components, 1):
            row.number = index
            row.grid_configure(row=index - 1)
            row.update_title()
        self._mix_changed = True
        self._notify_edit()

    def _clear_component_errors(self) -> None:
        for row in self._components:
            fields = row._fields
            if fields.error_var.get():
                fields.error_var.set("")
            fields._clear_component_errors()

    def _active_variables(self) -> tuple[tk.Variable, ...]:
        family = self.family_var.get()
        variables = (self.family_var, *self._bounds_vars, *self._params_vars.get(family, ()))
        if family in _THREE_POINT_FAMILIES and self.mode_var.get() == "three_point":
            return (*variables, self.mode_var, *self._point_vars)
        if family != "mix":
            return (*variables, self.mode_var, self.mean_var, self.scv_var)
        return variables

    def has_pending_changes(self) -> bool:
        return any(self._draft.changed(v) for v in self._active_variables()) or (
            self.family_var.get() == "mix"
            and (self._mix_changed or any(row.has_pending_changes() for row in self._components))
        )

    def _read_fields(self) -> DistConfig:
        cfg = copy.deepcopy(self._config)
        family = self.family_var.get()
        if family not in DIST_FAMILIES:
            raise ValueError(f"Неизвестное семейство: {family!r}.")

        family_changed = family != cfg.family
        if family_changed:
            inactive = _KNOWN_PARAMS.get(family, set()) | _KNOWN_PARAMS.get(cfg.family, set())
            if cfg.family in _THREE_POINT_FAMILIES:
                inactive |= {name for keys in _POINT_KEYS for name in keys}
            for key in inactive:
                cfg.params.pop(key, None)
            cfg.three_point = None
        cfg.family = family

        def optional_param(keys: tuple[str, ...], var: tk.StringVar, label: str, *, integer: bool = False) -> None:
            if family_changed or self._draft.changed(var):
                for key in keys:
                    cfg.params.pop(key, None)
                if var.get().strip():
                    parser = parse_integer if integer else parse_number
                    cfg.params[keys[0]] = parser(var.get(), label)

        if family == "erlang":
            optional_param(("k",), self.erlang_k_var, "Число фаз k", integer=True)
            if cfg.params.get("k") is not None and (
                isinstance(cfg.params["k"], bool) or not isinstance(cfg.params["k"], Real)
                or not float(cfg.params["k"]).is_integer() or cfg.params["k"] < 1
            ):
                raise ValueError("Число фаз k должно быть целым и не меньше 1.")
        elif family == "weibull":
            optional_param(("k",), self.weibull_k_var, "Форма k")
            if cfg.params.get("k") is not None and parse_number(cfg.params["k"], "Форма k") <= 0:
                raise ValueError("Форма k должна быть больше нуля.")
        elif family == "pert":
            optional_param(("gamma", "shape"), self.pert_gamma_var, "Концентрация γ")
        elif family == "normal_pos":
            optional_param(("mu",), self.normal_mu_var, "Параметр μ")
            optional_param(("sd", "sigma"), self.normal_sd_var, "Отклонение σ")
            if family_changed or self._draft.changed(self.normal_mode_var):
                if self.normal_mode_var.get() == _NORMAL_MODES[1]:
                    cfg.params["mode"] = "truncated"
                else:
                    cfg.params.pop("mode", None)

        for name, var, label in (
            ("shift", self.shift_var, "Сдвиг"), ("trunc_min", self.trunc_min_var, "Отсечь ниже"),
            ("trunc_max", self.trunc_max_var, "Отсечь выше"),
        ):
            if self._draft.changed(var):
                setattr(cfg, name, parse_number(var.get(), label) if var.get().strip() else (0.0 if name == "shift" else None))
            val = getattr(cfg, name)
            if self._top_level and val is not None and val < 0:
                raise ValueError(f"«{label}»: значение не может быть отрицательным.")

        if family == "mix":
            if not self._components:
                raise ValueError("Добавьте хотя бы один компонент смеси.")
            cfg.mix_components = [row.read() for row in self._components]
            return cfg

        if family in _THREE_POINT_FAMILIES and self.mode_var.get() == "three_point":
            if (family_changed or self._draft.changed(self.mode_var) or any(
                self._draft.changed(v) for v in (*self._point_vars, self.pert_gamma_var)
            )):
                a, m, b = (
                    parse_number(v.get(), label)
                    for v, label in zip(self._point_vars, ("Минимум", "Мода", "Максимум"))
                )
                if not a <= m <= b:
                    raise ValueError("Требуется минимум ≤ мода ≤ максимум.")
                cfg.three_point = a, m, b
                gamma = parse_number(cfg.params.get("gamma", cfg.params.get("shape", 4)), "Концентрация γ")
                if gamma <= 0:
                    raise ValueError("Концентрация γ должна быть больше нуля.")
                cfg.mean, cfg.scv = _base_moments(family, cfg.three_point, gamma)
        else:
            mode_changed = self._draft.changed(self.mode_var)
            if family in _THREE_POINT_FAMILIES and mode_changed:
                cfg.three_point = None
                for keys in _POINT_KEYS:
                    for key in keys:
                        cfg.params.pop(key, None)
            if family_changed or mode_changed or self._draft.changed(self.mean_var):
                cfg.mean = parse_number(self.mean_var.get(), "Среднее")
            if family in ("exp", "det") and family_changed:
                cfg.scv = float(family == "exp")
            elif family not in ("exp", "det") and (family_changed or mode_changed or self._draft.changed(self.scv_var)):
                cfg.scv = parse_number(self.scv_var.get(), "SCV")
        if cfg.mean < 0 or cfg.scv < 0:
            raise ValueError("Среднее и SCV не могут быть отрицательными.")
        return cfg

    def _accept_fields(self, cfg: DistConfig) -> None:
        self._config = copy.deepcopy(cfg)
        self._draft.accept()
        if cfg.family == "mix":
            for row, raw in zip(self._components, cfg.mix_components or ()):
                row.accept(raw)
            self._mix_changed = False
        self.error_var.set("")


class _ComponentRow(ttk.Frame):
    def __init__(
        self, master: tk.Misc, raw: Any, on_remove: Callable[[_ComponentRow], None], *,
        on_edit: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(master, padding=(0, 4, 0, 0), style="Surface.TFrame")
        self.columnconfigure(0, weight=1)
        self.original = copy.deepcopy(raw)
        self.number = 0
        weight, cfg = _component_data(raw)
        header = ttk.Frame(self)
        header.columnconfigure(0, weight=1)
        header.grid(row=0, column=0, sticky="ew")
        self._title = tk.StringVar(self)
        note_label(header, textvariable=self._title).grid(row=0, column=0, columnspan=3, sticky="ew")
        self.weight_var = tk.StringVar(self, value="" if weight is None else str(weight))
        self._draft = Draft(self.weight_var)
        ttk.Label(header, text="Вес").grid(row=1, column=0, sticky="w")
        ttk.Entry(header, textvariable=self.weight_var, width=7, font="TkFixedFont").grid(
            row=1, column=0, sticky="e", padx=(32, 4)
        )
        self._toggle_button = ttk.Button(header, text="Настроить", command=self._toggle)
        self._toggle_button.grid(row=1, column=1, padx=(0, 4))
        ttk.Button(header, text="Удалить", command=lambda: on_remove(self)).grid(row=1, column=2)
        self._fields = _DistFields(self, on_edit=on_edit)
        self._fields.grid(row=1, column=0, sticky="ew", pady=(4, 0))
        self._fields._set_fields(cfg)
        self._fields.grid_remove()
        self._fields._trace_write(self._fields.family_var, self.update_title)
        self._fields._watch_edit(self.weight_var)

    def _toggle(self) -> None:
        if self._fields.winfo_manager():
            self._fields.grid_remove()
            self._toggle_button.configure(text="Настроить")
        else:
            self._fields.grid()
            self._toggle_button.configure(text="Свернуть")

    def update_title(self, *_args: str) -> None:
        family = self._fields.family_var.get()
        self._title.set(f"{self.number}. {_FAMILY_LABELS.get(family, family)}")

    def has_pending_changes(self) -> bool:
        return self._draft.changed() or self._fields.has_pending_changes()

    def read(self) -> Any:
        if not self.has_pending_changes():
            return copy.deepcopy(self.original)
        try:
            weight = parse_number(self.weight_var.get(), "Вес")
            if weight < 0:
                raise ValueError("Вес не может быть отрицательным.")
            if not self._fields.has_pending_changes() and isinstance(self.original, Mapping):
                return {**copy.deepcopy(self.original), "weight": weight}
            cfg = self._fields._read_fields()
            if isinstance(self.original, Mapping):
                source = copy.deepcopy(dict(self.original))
                if source.get("dist") is None:
                    source.update(cfg.to_dict())
                    source.pop("unit", None)
                else:
                    source["dist"] = cfg.to_dict(external_units=True)
                    source.pop("unit", None)
                return {**source, "weight": weight}
            return {"weight": weight, "dist": cfg.to_dict()}
        except (ValueError, TypeError, OverflowError) as exc:
            self._fields.error_var.set(str(exc))
            if not self._fields.winfo_manager():
                self._toggle()
            raise ValueError(f"Компонент {self.number}: {exc}") from exc

    def accept(self, raw: Any) -> None:
        self.original = copy.deepcopy(raw)
        self._draft.accept()
        _, cfg = _component_data(raw)
        self._fields._accept_fields(cfg)


class DistributionEditor(_DistFields):
    """Preview and apply valid distribution edits after a short pause."""

    def __init__(
        self,
        master: tk.Misc,
        dist_cfg: DistConfig | None = None,
        *,
        title: str = "",
        on_change: Callable[[DistConfig], None] | None = None,
    ) -> None:
        self._preview_after_id: str | None = None
        super().__init__(master, title=title, top_level=True, on_edit=self._schedule_preview)
        self._on_change = on_change
        self.moments_var = tk.StringVar(self)
        self.moments_label = note_label(self, textvariable=self.moments_var)
        self.moments_label.grid(row=9, column=0, sticky="ew", pady=(4, 0))

        plot = ttk.Frame(self, height=220)
        plot.grid(row=10, column=0, sticky="nsew", pady=(4, 0))
        plot.grid_propagate(False)
        plot.columnconfigure(0, weight=1)
        plot.rowconfigure(0, weight=1)
        self.figure = Figure(figsize=(3.6, 2.3), dpi=96, facecolor="#FFFFFF")
        self.ax = self.figure.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.figure, master=plot)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        for entry in (
            self.mean_entry, self.scv_entry, self.tp_a_entry, self.tp_m_entry, self.tp_b_entry,
            self.shift_entry, self.trunc_min_entry, self.trunc_max_entry,
        ):
            entry.bind("<Return>", lambda _e: self._commit_from_ui())
        self.set_config(dist_cfg if dist_cfg is not None else DistConfig())

    def _schedule_preview(self) -> None:
        self._cancel_preview()
        self._preview_after_id = self.after(_PREVIEW_DELAY_MS, self._apply_scheduled_edit)

    def _cancel_preview(self) -> None:
        if self._preview_after_id is not None:
            self.after_cancel(self._preview_after_id)
            self._preview_after_id = None

    def _apply_scheduled_edit(self) -> None:
        self._preview_after_id = None
        self._commit_from_ui()

    def destroy(self) -> None:
        self._cancel_preview()
        # Matplotlib queues its own idle draw on the embedded Tk canvas.
        if self.canvas._idle_draw_id is not None:
            self.canvas.get_tk_widget().after_cancel(self.canvas._idle_draw_id)
            self.canvas._idle_draw_id = None
        super().destroy()

    def set_config(self, dist_cfg: DistConfig, *, preserve_pending: bool = False) -> None:
        if not isinstance(dist_cfg, DistConfig):
            raise TypeError(f"dist_cfg must be DistConfig, got {type(dist_cfg).__name__}")
        if preserve_pending and (self.has_pending_changes() or dist_cfg == self._config):
            return
        self._cancel_preview()
        self._set_fields(dist_cfg)
        self.refresh_preview()

    def get_config(self) -> DistConfig:
        """Validate and return the displayed distribution without accepting the draft."""
        # Rows restored to their baseline can be reused without re-reading their fields.
        self._clear_component_errors()
        try:
            cfg = self._read_fields()
            moments = make_sampler(cfg).effective_moments()
            if not all(math.isfinite(v) for v in moments) or moments[0] < 0:
                raise ValueError("Моменты длительности должны быть конечными, среднее — неотрицательным.")
        except (ValueError, TypeError, ArithmeticError, RuntimeError) as exc:
            self.error_var.set(str(exc))
            self._render_error_plot()
            raise ValueError(str(exc)) from exc
        self.error_var.set("")
        return cfg

    def accept_config(self, cfg: DistConfig) -> None:
        self._cancel_preview()
        self._accept_fields(cfg)
        self._draw_preview(cfg)

    def _commit_from_ui(self) -> None:
        if self._syncing:
            return
        self._cancel_preview()
        cfg = self.refresh_preview()
        if cfg is None:
            return
        changed = self._config != cfg
        self._accept_fields(cfg)
        if changed and self._on_change is not None:
            self._on_change(cfg)

    def _render_error_plot(self) -> None:
        self.moments_var.set("")
        self.ax.clear()
        self.ax.set_axis_off()
        self.ax.text(0.5, 0.5, "График недоступен", ha="center", va="center",
                     transform=self.ax.transAxes, color="#475569", fontsize=9)
        self.canvas.draw_idle()

    def refresh_preview(self) -> DistConfig | None:
        """Redraw the current draft and return it if the preview succeeds."""
        try:
            cfg = self.get_config()
        except ValueError:
            return None
        return cfg if self._draw_preview(cfg) else None

    def _draw_preview(self, cfg: DistConfig) -> bool:
        try:
            sampler = make_sampler(cfg)
            mean, scv, _ = sampler.effective_moments()
            grid_x, grid_y = sampler.pdf_grid(n_points=175)
        except (ValueError, TypeError, ArithmeticError, RuntimeError) as exc:
            self.error_var.set(f"Не удалось построить плотность: {exc}")
            self._render_error_plot()
            return False

        self.moments_var.set(f"Среднее {mean:.2f} с · SCV {scv:.3g} · σ {mean * math.sqrt(max(0.0, scv)):.2f} с")
        self.ax.clear()
        self.ax.set_axis_on()
        if scv == 0.0:
            self.ax.axvline(mean, color="#2563EB", linewidth=2)
            self.ax.set_xlim(grid_x[0], grid_x[-1])
            self.ax.set_ylim(0.0, 1.05)
            self.ax.set_ylabel("Вероятность")
        else:
            self.ax.plot(grid_x, grid_y, color="#2563EB", linewidth=1.8)
            self.ax.fill_between(grid_x, 0, grid_y, color="#2563EB", alpha=0.12)
            self.ax.axvline(mean, color="#475569", linestyle="--", linewidth=1)
            self.ax.set_ylabel("Плотность, 1/с")

        self.ax.set_xlabel("Длительность, с")
        self.ax.tick_params(axis="both", labelsize=8, colors="#475569", length=2)
        self.ax.grid(axis="y", color="#E2E8F0", linewidth=0.7)
        self.ax.set_axisbelow(True)
        for side in ("top", "right"):
            self.ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            self.ax.spines[side].set_color("#E2E8F0")
        self.figure.subplots_adjust(left=0.20, right=0.97, bottom=0.22, top=0.96)
        self.canvas.draw_idle()
        return True


__all__ = ["DistributionEditor"]
