"""Layout helpers for Tkinter editors."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk


def wrap_label(label: ttk.Label) -> None:
    """Wrap text to the width allocated to a stretchable label."""

    def update_wrap(event: tk.Event[ttk.Label]) -> None:
        width = max(1, event.width - 6)  # Leave room for themed label margins.
        if int(label.cget("wraplength")) != width:
            label.configure(wraplength=width)

    label.bind("<Configure>", update_wrap, add="+")


def error_label(master: tk.Misc, variable: tk.StringVar, **grid: object) -> ttk.Label:
    """Show a wrapped inline message without reserving room for an empty line."""
    label = ttk.Label(
        master, textvariable=variable, style="Error.TLabel", foreground="#DC2626", wraplength=280
    )
    label.grid(sticky="ew", **grid)
    wrap_label(label)

    def update(*_args: str) -> None:
        if variable.get():
            label.grid()
        else:
            label.grid_remove()

    trace = variable.trace_add("write", update)
    label.bind("<Destroy>", lambda _event: variable.trace_remove("write", trace), add="+")
    update()
    return label


def note_label(master: tk.Misc, text: str = "", **options: object) -> ttk.Label:
    label = ttk.Label(master, text=text, style="Muted.TLabel", wraplength=280, **options)
    wrap_label(label)
    return label


def number_fields(
    master: ttk.Frame, fields: tuple[tuple[str, tk.StringVar], ...], *, start_row: int = 0
) -> list[ttk.Entry]:
    """Lay out compact numeric fields with their labels above the values."""
    entries = []
    for col, (text, variable) in enumerate(fields):
        master.columnconfigure(col, weight=1, uniform="fields")
        padding = (0, 4) if col + 1 < len(fields) else 0
        label = ttk.Label(master, text=text, wraplength=72)
        label.grid(row=start_row, column=col, sticky="sew", padx=padding)
        wrap_label(label)
        entry = ttk.Entry(master, textvariable=variable, width=7, font="TkFixedFont")
        entry.grid(row=start_row + 1, column=col, sticky="ew", padx=padding)
        entries.append(entry)
    return entries
