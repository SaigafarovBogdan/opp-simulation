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
