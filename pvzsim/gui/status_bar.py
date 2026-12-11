"""Compact application status and its bounded, expandable technical journal."""

from __future__ import annotations

from collections import deque
from datetime import datetime
import tkinter as tk
from tkinter import ttk

from pvzsim.gui.theme import COLORS, rule


class StatusBar(ttk.Frame):
    def __init__(self, master: tk.Misc) -> None:
        super().__init__(master, style="Surface.TFrame")
        self.history: deque[tuple[str, str, str]] = deque(maxlen=100)
        self.message = tk.StringVar(self)
        self.context = tk.StringVar(self)
        self.expanded = False
        rule(self).pack(fill="x")

        # A sibling placed above the strip does not shrink the model or its timeline.
        self._journal = ttk.Frame(master, padding=(16, 6))
        self._text = tk.Text(self._journal, height=6, wrap="word", state="disabled", font="TkFixedFont",
                             background=COLORS["page"], foreground=COLORS["muted"], relief="flat",
                             padx=8, pady=4, highlightthickness=0)
        self._text.tag_configure("error", foreground="#B91C1C")
        scrollbar = ttk.Scrollbar(self._journal, orient="vertical", command=self._text.yview)
        self._text.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        self._text.pack(fill="both", expand=True)

        self._row = ttk.Frame(self, padding=(16, 4))
        self._row.pack(fill="x")
        self._button = ttk.Button(self._row, text="Журнал ▴", style="Compact.TButton", command=self.toggle)
        self._button.pack(side="right")
        ttk.Label(self._row, textvariable=self.context, style="Caption.TLabel").pack(side="right", padx=12)
        self._indicator = tk.Canvas(self._row, width=8, height=8, highlightthickness=0, background=COLORS["surface"])
        self._dot = self._indicator.create_oval(0, 0, 7, 7, fill=COLORS["green"], outline="")
        self._indicator.pack(side="left", padx=(0, 8))
        # The single line may clip long diagnostics; their full text is always in the journal.
        self._label = ttk.Label(self._row, textvariable=self.message, style="Caption.TLabel")
        self._label.pack(side="left", fill="x", expand=True)

    def publish(self, message: str, level: str = "info") -> None:
        text = str(message).strip()
        self.history.append((datetime.now().strftime("%H:%M:%S"), level, text))
        self.message.set(text.splitlines()[0] if text else "")
        self._indicator.itemconfigure(self._dot, fill=COLORS[{"error": "red", "busy": "blue"}.get(level, "green")])
        if self.expanded:
            self._draw_journal()

    def toggle(self) -> None:
        self.expanded = not self.expanded
        if self.expanded:
            self._journal.place(in_=self, relwidth=1.0, anchor="sw")
            self._journal.lift()
            self._button.configure(text="Журнал ▾")
            self._draw_journal()
        else:
            self._journal.place_forget()
            self._button.configure(text="Журнал ▴")

    def _draw_journal(self) -> None:
        self._text.configure(state="normal")
        self._text.delete("1.0", "end")
        for timestamp, level, message in self.history:
            self._text.insert("end", f"{timestamp}  {message}\n", level)
        self._text.configure(state="disabled")
        self._text.see("end")
