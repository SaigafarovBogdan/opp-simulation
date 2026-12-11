"""Shared parsing and draft tracking for the settings editors."""

from __future__ import annotations

import math
import tkinter as tk
from typing import Any


def number_text(value: float | None) -> str:
    if value is None:
        return ""
    return repr(float(value)).removesuffix(".0")


def parse_number(raw: Any, label: str) -> float:
    try:
        value = float(str(raw).strip().replace(",", "."))
    except ValueError as exc:
        raise ValueError(f"«{label}»: введите число.") from exc
    if not math.isfinite(value):
        raise ValueError(f"«{label}»: число должно быть конечным.")
    return value


def parse_integer(raw: Any, label: str) -> int:
    try:
        return int(str(raw).strip())
    except ValueError as exc:
        raise ValueError(f"«{label}»: введите целое число.") from exc


class Draft:
    """Keep a baseline for Tk variables without treating a focus change as an edit."""

    def __init__(self, *variables: tk.Variable) -> None:
        self.variables = variables
        self.accept()

    def changed(self, variable: tk.Variable | None = None) -> bool:
        return any(
            var.get() != initial
            for var, initial in zip(self.variables, self.baseline)
            if variable is None or var is variable
        )

    def load(self, values: tuple[Any, ...], *, preserve_pending: bool = False) -> None:
        for var, value, initial in zip(self.variables, values, self.baseline):
            if not preserve_pending or var.get() == initial:
                var.set(value)
        self.baseline = values

    def accept(self) -> None:
        self.baseline = tuple(var.get() for var in self.variables)

    def reset(self) -> None:
        self.load(self.baseline)

    def require_applied(self, error: tk.StringVar, message: str) -> None:
        if self.changed():
            error.set(message)
            raise ValueError(message)
