"""Scroll through one run's post-warmup results without a playback cursor."""

from __future__ import annotations

import tkinter as tk
from tkinter import font, ttk

from pvzsim.gui.result_data import BarSegment, DashboardData, MetricTile, TrendSeries, WaitRow
from pvzsim.gui.theme import COLORS, rule, surface, typeface
from pvzsim.gui.widgets._layout import wrap_label


def _number(value: float) -> str:
    return f"{value:,.3f}".rstrip("0").rstrip(".").replace(",", "\u00a0").replace(".", ",")


def _time_scale(span: float) -> tuple[int, str]:
    for seconds, unit in ((86400, "сут"), (3600, "ч"), (60, "мин")):
        if span >= 2 * seconds:
            return seconds, unit
    return 1, "с"


def _label(master: tk.Misc, text: str, *, style: str = "TLabel", pady: int | tuple[int, int] = 0) -> None:
    label = ttk.Label(master, text=text, style=style, wraplength=220, anchor="w", justify="left")
    label.pack(fill="x", pady=pady)
    wrap_label(label)


def _marked_row(master: tk.Misc, text: str, accent: str) -> ttk.Frame:
    row = ttk.Frame(master, style="Surface.TFrame")
    row.pack(fill="x", pady=(3, 0))
    tk.Frame(row, width=8, height=8, background=COLORS[accent]).pack(side="left", anchor="n", padx=(0, 7), pady=(5, 0))
    _label(row, text)
    return row


class ResultsDashboard(ttk.Frame):
    """A width-fitting presentation of an already computed DashboardData snapshot."""

    def __init__(self, master: tk.Misc, data: DashboardData) -> None:
        super().__init__(master, style="Page.TFrame")
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self._canvas = tk.Canvas(self, width=392, height=430, background=COLORS["page"],
                                 highlightthickness=0, borderwidth=0)
        self._canvas.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(self, orient="vertical", command=self._canvas.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self._canvas.configure(yscrollcommand=scrollbar.set)

        self._body = ttk.Frame(self._canvas, style="Page.TFrame", padding=(12, 10, 12, 12))
        self._body_id = self._canvas.create_window(0, 0, anchor="nw", window=self._body, width=self._canvas.cget("width"))
        self._canvas.bind("<Configure>", self._fit_width)
        self._body.bind("<Configure>", self._sync_scrollregion)

        _label(self._body, "Итоги прогона", style="Page.Title.TLabel")
        if data.metadata:
            _label(self._body, data.metadata, style="Page.TLabel", pady=(4, 0))
        scale, unit = _time_scale(data.end_sec - data.start_sec)
        start, end = _number(data.start_sec / scale), _number(data.end_sec / scale)
        _label(self._body, f"Весь прогон после прогрева · {start}–{end} {unit}", style="Page.TLabel", pady=(2, 4))

        self._build_tiles(data.tiles)
        self._build_waits(data.waits)
        self._build_breakdown("Исходы и причины потерь", data.outcome_summary, data.outcomes)
        self._build_breakdown("Состав занятости", data.staff_summary, data.staff)
        for series in data.series:
            self._build_trend(series, data.start_sec, data.end_sec)
        if not data.series:
            _label(self._section("Динамика"), "Нет временных рядов.", style="Muted.TLabel")

        if data.diagnostics is not None:
            card = self._section("Диагностика модели")
            for row in data.diagnostics:
                entry = _marked_row(card, row.label, row.accent)
                if row.detail:
                    _label(entry, row.detail, style="Caption.TLabel")
            if not data.diagnostics:
                _label(card, "Нет диагностических данных.", style="Muted.TLabel")

        # Widgets here are static; an instance bind tag keeps wheel handling out of other panes.
        self._windowing_system = self.tk.call("tk", "windowingsystem")
        for sequence in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
            self.bind(sequence, self._on_wheel)
        widgets = self.winfo_children()
        while widgets:
            widget = widgets.pop()
            own, *other_tags = widget.bindtags()
            widget.bindtags((own, str(self), *other_tags))
            widgets.extend(widget.winfo_children())

    def _fit_width(self, event: tk.Event) -> None:
        self._canvas.itemconfigure(self._body_id, width=event.width)

    def _sync_scrollregion(self, _event: tk.Event) -> None:
        self._canvas.configure(scrollregion=self._canvas.bbox(self._body_id))

    def _on_wheel(self, event: tk.Event) -> str | None:
        if event.num in (4, 5):
            units = -1 if event.num == 4 else 1
        elif event.delta:
            steps = abs(event.delta) if self._windowing_system == "aqua" else abs(event.delta) // 120
            units = max(1, steps) * (-1 if event.delta > 0 else 1)
        else:
            return None
        self._canvas.yview_scroll(units, "units")
        return "break"

    def _section(self, title: str) -> ttk.Frame:
        outline = surface(self._body)
        outline.pack(fill="x", pady=(8, 0))
        card = ttk.Frame(outline, style="Surface.TFrame", padding=(10, 7))
        card.pack(fill="x")
        _label(card, title, style="Heading.TLabel", pady=(0, 4))
        return card

    def _build_tiles(self, tiles: tuple[MetricTile, ...]) -> None:
        if not tiles:
            _label(self._body, "Нет итоговых показателей.", style="Page.TLabel", pady=(6, 0))
            return
        grid = ttk.Frame(self._body, style="Page.TFrame")
        grid.pack(fill="x")
        value_font = typeface(grid, 16, mono=True, bold=True)
        for column in range(2):
            grid.columnconfigure(column, weight=1, uniform="metric")
        for index, tile in enumerate(tiles):
            row, column = divmod(index, 2)
            card = surface(grid)
            card.grid(row=row, column=column, sticky="nsew", padx=(4, 0) if column else (0, 4), pady=(6, 0))
            tk.Frame(card, width=3, background=COLORS[tile.accent]).pack(side="left", fill="y")
            content = ttk.Frame(card, style="Surface.TFrame", padding=(7, 5))
            content.pack(fill="both", expand=True)
            _label(content, tile.label, style="Muted.TLabel")
            ttk.Label(content, text=tile.value, font=value_font, anchor="w").pack(fill="x")
            if tile.detail:
                _label(content, tile.detail, style="Caption.TLabel")

    def _build_waits(self, waits: tuple[WaitRow, ...]) -> None:
        card = self._section("Длительности визитов")
        if not waits:
            _label(card, "Нет наблюдений.", style="Muted.TLabel")
            return
        table = ttk.Frame(card, style="Surface.TFrame")
        table.pack(fill="x")
        table.columnconfigure(0, weight=1)
        for column, heading in enumerate(("Компонент", "Среднее", "P95", "n")):
            ttk.Label(table, text=heading, style="Caption.TLabel").grid(
                row=0, column=column, padx=(8, 0) if column else 0, pady=(0, 3), sticky="e" if column else "w",
            )
        rule(table).grid(row=1, column=0, columnspan=4, sticky="ew")
        for row, wait in enumerate(waits, 2):
            name = ttk.Label(table, text=wait.label, wraplength=140, justify="left")
            name.grid(row=row, column=0, sticky="ew", pady=(3, 0))
            wrap_label(name)
            for column, value in enumerate((wait.mean, wait.p95, f"{wait.samples:,}".replace(",", "\u00a0")), 1):
                ttk.Label(table, text=value, font="TkFixedFont").grid(
                    row=row, column=column, sticky="e", padx=(8, 0), pady=(3, 0),
                )
        _label(card, "Доставка и время в ПВЗ: только завершённые визиты.", style="Caption.TLabel", pady=(5, 0))

    def _build_breakdown(self, title: str, summary: str, segments: tuple[BarSegment, ...]) -> None:
        card = self._section(title)
        if summary or not segments:
            _label(card, summary or "Нет наблюдений.", style="Muted.TLabel")
        positive = tuple(segment for segment in segments if segment.value > 0)
        if positive:
            _StackBar(card, positive).pack(fill="x", pady=(7, 2))
        for segment in segments:
            text = f"{segment.label} · {segment.detail}" if segment.detail else segment.label
            _marked_row(card, text, segment.accent)

    def _build_trend(self, series: TrendSeries, start: float, end: float) -> None:
        card = self._section(series.label)
        if series.detail:
            _label(card, series.detail, style="Caption.TLabel")
        if not series.points or end <= start:
            _label(card, "Нет данных для графика.", style="Muted.TLabel")
            return
        _StepChart(card, series, start, end).pack(fill="x", pady=(4, 0))


class _StackBar(tk.Canvas):
    def __init__(self, master: tk.Misc, segments: tuple[BarSegment, ...]) -> None:
        super().__init__(master, width=1, height=12, background=COLORS["surface"], highlightthickness=0, borderwidth=0)
        self._segments = segments
        self._total = sum(segment.value for segment in segments)
        self.bind("<Configure>", self._draw)

    def _draw(self, event: tk.Event) -> None:
        self.delete("all")
        left = subtotal = 0.0
        for segment in self._segments:
            subtotal += segment.value
            right = event.width * (subtotal / self._total)
            self.create_rectangle(left, 0, right, event.height, fill=COLORS[segment.accent], outline="",
                                  tags="dashboard-segment")
            left = right


class _StepChart(tk.Canvas):
    def __init__(self, master: tk.Misc, series: TrendSeries, start: float, end: float) -> None:
        super().__init__(master, width=1, height=170, background=COLORS["surface"], highlightthickness=0, borderwidth=0)
        self._series = series
        self._start = start
        self._span = end - start
        self._scale, self._time_unit = _time_scale(self._span)
        self._font = font.Font(root=self, font=typeface(self, 9))
        self._line_h = self._font.metrics("linespace")
        self._maximum = max(1.0, max(value for _, value in series.points))
        self.bind("<Configure>", self._draw)

    def _draw(self, event: tk.Event) -> None:
        self.delete("all")
        top = self._line_h * 3 // 2 + 5
        bottom = event.height - 2 * self._line_h - 8
        middle = self._maximum / 2
        if self._maximum == int(self._maximum):
            middle = int(middle)
        values = (0, middle, self._maximum) if middle else (0, self._maximum)
        left = 9 + max(self._font.measure(_number(value)) for value in values)
        right = event.width - 6
        if right <= left or bottom <= top:
            return

        def y(value: float) -> float:
            return bottom - (bottom - top) * value / self._maximum

        def x(time: float) -> float:
            return left + (right - left) * (time - self._start) / self._span

        self.create_text(2, 1, anchor="nw", text=self._series.unit, font=self._font, fill=COLORS["muted"],
                         tags="dashboard-value-unit")
        for value in values:
            self.create_line(left, y(value), right, y(value), fill=COLORS["border"])
            self.create_text(left - 5, y(value), anchor="e", text=_number(value), font=self._font,
                             fill=COLORS["muted"], tags="dashboard-value-tick")
        self.create_line(left, top, left, bottom, fill=COLORS["faint"])
        self.create_line(left, bottom, right, bottom, fill=COLORS["faint"])

        tick_labels = tuple(_number((self._start + fraction * self._span) / self._scale) for fraction in (0, 0.5, 1))
        center = (left + right) / 2
        half_label = self._font.measure(tick_labels[1]) / 2 + 4
        ticks = [(left, "nw", tick_labels[0]), (right, "ne", tick_labels[2])]
        if (center - half_label > left + self._font.measure(tick_labels[0])
                and center + half_label < right - self._font.measure(tick_labels[2])):
            ticks.insert(1, (center, "n", tick_labels[1]))
        for pos, anchor, text in ticks:
            self.create_line(pos, bottom, pos, bottom + 4, fill=COLORS["faint"])
            self.create_text(pos, bottom + 5, anchor=anchor, text=text, font=self._font, fill=COLORS["muted"],
                             tags="dashboard-time-tick")
        self.create_text(center, event.height - 1, anchor="s", text=f"Модельное время, {self._time_unit}",
                         font=self._font, fill=COLORS["muted"], tags="dashboard-time-unit")

        first_t, first_value = self._series.points[0]
        previous_y = y(first_value)
        coords = [x(first_t), previous_y]
        # Each level holds until the next timestamp, then changes vertically.
        for time, value in self._series.points[1:]:
            at = x(time)
            coords.extend((at, previous_y))
            previous_y = y(value)
            coords.extend((at, previous_y))
        coords.extend((right, previous_y))
        self.create_line(coords, width=2, fill=COLORS[self._series.accent], tags="dashboard-curve")
