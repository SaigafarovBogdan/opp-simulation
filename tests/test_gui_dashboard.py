"""Layout, scrolling, and truthful chart geometry of the results dashboard."""

from __future__ import annotations

from collections.abc import Iterator
import tkinter as tk
from tkinter import ttk

import pytest

from pvzsim.gui.dashboard import ResultsDashboard
from pvzsim.gui.result_data import BarSegment, DashboardData, DiagnosticRow, MetricTile, TrendSeries, WaitRow
from pvzsim.gui.theme import COLORS, install_theme


@pytest.fixture
def root() -> Iterator[tk.Tk]:
    try:
        window = tk.Tk()
    except tk.TclError:
        pytest.skip("Tk display unavailable")
    window.withdraw()
    window.geometry("420x400")
    try:
        install_theme(window)
        yield window
    finally:
        window.destroy()


@pytest.fixture
def data() -> DashboardData:
    start = 86400.0
    return DashboardData(
        metadata="Сценарий с длинным названием и дополнительной нагрузкой · Seed 23 · Горизонт 3 сут · Прогрев 1 сут",
        tiles=(
            MetricTile("Уровень сервиса", "83,2%", "Доля визитов с первым ожиданием до порога 5 минут", "blue"),
            MetricTile("Готовность в первый визит", "90,0%", "Среди первых визитов за заказом", "teal"),
            MetricTile("Потери визитов", "16,8%", "Среди всех прибывших визитов", "red"),
            MetricTile("Заполненность полок", "46,4%", "Среднее по времени", "amber"),
        ),
        waits=(WaitRow("Первая очередь к общему пулу сотрудников", "1,2 мин", "4,6 мин", 321),
               WaitRow("Ожидание поставки", "—", "—", 0)),
        outcomes=(BarSegment("Обслужены", 8, "8 визитов", "green"),
                  BarSegment("Ушли из очереди", 2, "2 визита", "red"),
                  BarSegment("Не вошли в очередь", 0, "0 визитов", "orange")),
        staff=(BarSegment("Обслуживание", 3, "3 ч", "blue"), BarSegment("Простой", 1, "1 ч", "faint")),
        outcome_summary="10 визитов за окно наблюдений",
        staff_summary="4 человеко-часа на смене",
        series=(
            TrendSeries("Очередь", "задач", "Длина общей очереди", "blue", ((start, 0), (1.5 * start, 3), (2 * start, 1))),
            TrendSeries("Полки", "посылок", "Занятые места", "teal", ((2 * start, 250),)),
        ),
        start_sec=start,
        end_sec=3 * start,
        diagnostics=(DiagnosticRow("Закон Литтла", "Проверка разности для очереди за выбранное окно наблюдений.", "green"),),
    )


def _widgets(parent: tk.Misc) -> Iterator[tk.Misc]:
    for widget in parent.winfo_children():
        yield widget
        yield from _widgets(widget)


def _labels(parent: tk.Misc) -> dict[str, ttk.Label]:
    return {widget.cget("text"): widget for widget in _widgets(parent) if isinstance(widget, ttk.Label)}


def _wheel(widget: tk.Misc, down: bool) -> None:
    system = widget.tk.call("tk", "windowingsystem")
    if system == "x11":
        widget.event_generate("<Button-5>" if down else "<Button-4>")
    else:
        notch = 1 if system == "aqua" else 120
        widget.event_generate("<MouseWheel>", delta=-notch if down else notch)


def test_dashboard_fits_and_scrolls_inside_its_column(root: tk.Tk, data: DashboardData) -> None:
    outside = ttk.Label(root, text="Соседняя панель")
    outside.pack(fill="x")
    dashboard = ResultsDashboard(root, data)
    dashboard.pack(fill="both", expand=True)
    root.deiconify()

    canvas, body = dashboard._canvas, dashboard._body
    labels = _labels(body)
    assert {"Итоги прогона", data.metadata, "Весь прогон после прогрева · 1–3 сут",
            "Среднее", "P95", "n", "1,2 мин", "4,6 мин", "321", "—", "0",
            "Ушли из очереди · 2 визита", "Обслуживание · 3 ч", "Диагностика модели"} <= labels.keys()

    for width in (500, 420):
        root.geometry(f"{width}x400")
        root.update()
        left = canvas.winfo_rootx()
        right = left + canvas.winfo_width()
        assert dashboard.winfo_width() == width
        assert body.winfo_width() == canvas.winfo_width()
        assert canvas.xview() == (0.0, 1.0)
        for widget in _widgets(body):
            assert left <= widget.winfo_rootx()
            assert widget.winfo_rootx() + widget.winfo_width() <= right
            if isinstance(widget, ttk.Label):
                assert widget.winfo_reqwidth() <= widget.winfo_width(), widget.cget("text")

        top_left, top_right, lower_left, lower_right = (labels[tile.value].master.master for tile in data.tiles)
        assert top_left.winfo_rooty() == top_right.winfo_rooty() < lower_left.winfo_rooty() == lower_right.winfo_rooty()
        assert top_left.winfo_rootx() == lower_left.winfo_rootx() < top_right.winfo_rootx() == lower_right.winfo_rootx()

    assert canvas.yview()[0] == 0 and canvas.yview()[1] < 1
    _wheel(outside, down=True)
    root.update()
    assert canvas.yview()[0] == 0
    _wheel(labels["Итоги прогона"], down=True)
    root.update()
    assert canvas.yview()[0] > 0

    scrollbar, = (widget for widget in dashboard.winfo_children() if isinstance(widget, ttk.Scrollbar))
    root.tk.call(scrollbar.cget("command"), "moveto", 1)
    root.update()
    assert canvas.yview()[1] == 1
    last = labels[data.diagnostics[-1].detail]
    offset = last.winfo_rooty() - canvas.winfo_rooty()
    assert 0 <= offset <= canvas.winfo_height() - last.winfo_height()
    at_bottom = canvas.yview()[0]
    _wheel(last, down=False)
    root.update()
    assert canvas.yview()[0] < at_bottom


def test_trends_use_step_changes_and_absolute_model_time(root: tk.Tk, data: DashboardData) -> None:
    dashboard = ResultsDashboard(root, data)
    dashboard.pack(fill="both", expand=True)
    root.deiconify()
    root.update()
    canvases = [widget for widget in _widgets(dashboard._body) if isinstance(widget, tk.Canvas)]
    plots = [canvas for canvas in canvases if canvas.find_withtag("dashboard-curve")]
    assert len(plots) == 2
    for plot, series in zip(plots, data.series, strict=True):
        assert 150 <= plot.winfo_height() <= 200
        x0, y0, x1, y1 = plot.bbox("all")
        assert 0 <= x0 < x1 <= plot.winfo_width()
        assert 0 <= y0 < y1 <= plot.winfo_height()
        assert plot.itemcget("dashboard-time-unit", "text") == "Модельное время, сут"
        assert plot.itemcget("dashboard-value-unit", "text") == series.unit
        assert plot.bbox("dashboard-value-unit")[3] <= plot.bbox("dashboard-value-tick")[1]
        assert plot.bbox("dashboard-time-tick")[3] <= plot.bbox("dashboard-time-unit")[1]
        assert [plot.itemcget(tick, "text") for tick in plot.find_withtag("dashboard-time-tick")] == ["1", "2", "3"]
        assert plot.itemcget("dashboard-curve", "fill") == COLORS[series.accent]

    queue, shelf = plots
    x_left, x_right = [queue.coords(tick)[0] for tick in queue.find_withtag("dashboard-time-tick")[::2]]
    coords = queue.coords("dashboard-curve")
    vertices = list(zip(coords[::2], coords[1::2], strict=True))
    assert vertices[0][0] == x_left and vertices[-1][0] == x_right
    assert all(a[0] == b[0] or a[1] == b[1] for a, b in zip(vertices, vertices[1:]))
    assert vertices[1][0] == pytest.approx(x_left + (x_right - x_left) * 0.25)
    assert vertices[1][1] > vertices[2][1]
    shelf_mid = shelf.find_withtag("dashboard-time-tick")[1]
    assert shelf.coords("dashboard-curve")[0] == shelf.coords(shelf_mid)[0]  # No made-up leading level.

    stacks = [canvas for canvas in canvases if canvas.find_withtag("dashboard-segment")]
    assert len(stacks) == 2
    first, second = stacks[0].find_withtag("dashboard-segment")
    boundary = stacks[0].winfo_width() * 0.8
    assert stacks[0].coords(first)[::2] == pytest.approx((0, boundary))
    assert stacks[0].coords(second)[::2] == pytest.approx((boundary, stacks[0].winfo_width()))


@pytest.mark.parametrize("with_empty_trend", [False, True])
def test_empty_dashboard_shows_no_invented_observations(root: tk.Tk, with_empty_trend: bool) -> None:
    data = DashboardData(
        metadata="", tiles=(), waits=(), outcomes=(), staff=(), outcome_summary="", staff_summary="",
        series=(TrendSeries("Полки", "посылок", "", "teal", ()),) if with_empty_trend else (),
        start_sec=0, end_sec=60,
        diagnostics=() if with_empty_trend else None,
    )
    dashboard = ResultsDashboard(root, data)
    dashboard.pack(fill="both", expand=True)
    root.deiconify()
    root.update()

    labels = _labels(dashboard._body)
    assert {"Итоги прогона", "Нет итоговых показателей.", "Нет наблюдений."} <= labels.keys()
    if with_empty_trend:
        assert {"Полки", "Нет данных для графика.", "Диагностика модели", "Нет диагностических данных."} <= labels.keys()
    else:
        assert "Диагностика модели" not in labels
        assert "Нет временных рядов." in labels
    assert not any(isinstance(widget, tk.Canvas) for widget in _widgets(dashboard._body))
    assert dashboard._canvas.xview() == (0.0, 1.0)
