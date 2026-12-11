"""Canvas layout and pooled drawing for the PVZ pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, floor, isfinite, sqrt
import tkinter as tk
from tkinter import font
from typing import TYPE_CHECKING

from pvzsim.core.distributions import effective_moments
from pvzsim.gui.theme import COLORS as C, typeface
from pvzsim.model.config import SECONDS_PER_HOUR, DistConfig, ScenarioConfig

if TYPE_CHECKING:
    from pvzsim.gui.pipeline_view import ReplayState


Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class _Node:
    title: str
    accent: str
    section: str
    sub_key: str | None = None


NODES = {
    "entrance": _Node("Вход", C["blue"], "arrivals"),
    "queue": _Node("Очередь задач", C["blue"], "customer"),
    "counter": _Node("Стойка", C["blue"], "operations", "identify"),
    "fitting": _Node("Примерка", C["amber"], "staff", "shifts"),
    "waiting_room": _Node("Ожидание", C["amber"], "customer", "delivery_patience"),
    "exit": _Node("Выход", C["green"], "customer"),
    "staff": _Node("Пул сотрудников", C["violet"], "staff", "shifts"),
    "flights": _Node("Рейсы", C["teal"], "logistics", "flights"),
    "dock": _Node("Док и приёмка", C["teal"], "logistics", "flights"),
    "shelves": _Node("Полки", C["teal"], "logistics"),
    "returns": _Node("Возвраты", C["orange"], "logistics"),
}
_WAREHOUSE = ("flights", "dock", "shelves", "returns")
_B_ONLY = frozenset((*_WAREHOUSE, "waiting_room"))
_SINGLE_TOKEN_ROW = ("counter", "fitting", "waiting_room")
_QUEUE_LABELS = {"queue": "Клиент.", "queue_logistics": "Логист."}
_TOKEN_SIZE = 7
_TOKEN_PITCH = 10
_GRID_POOL_SIZE = 256
_MAX_STAFF_CARDS = 6
_GOOD_TEXT = "#166534"
_LOSS_TEXT = "#B91C1C"

_STATUS = {
    "OFF_SHIFT": ("Вне смены", C["faint"], C["page"]),
    "ON_SHIFT": ("На смене", C["green"], C["green_soft"]),
    "ON_BREAK": ("Перерыв", C["amber"], C["amber_soft"]),
    "IDLE": ("Простой", C["green"], C["green_soft"]),
    "SUSPENDED": ("Пауза задачи", C["amber"], C["amber_soft"]),
    "SERVING_SESSION": ("Обслуживание", C["blue"], C["blue_soft"]),
    "RECEIVING_SHIPMENT": ("Приёмка", C["teal"], C["teal_soft"]),
    "SHELVING": ("Раскладка", C["teal"], C["teal_soft"]),
    "PREPARING_RETURNS": ("Подг. вывоза", C["orange"], C["orange_soft"]),
    "ADMIN": ("Админ. задача", C["faint"], C["page"]),
}
_TASK_LABELS = {
    "session_1": "Сессия 1",
    "session_2": "Сессия 2",
    "return_only": "Возврат клиента",
    "receive": "Приёмка",
    "shelve": "Раскладка",
    "outbound": "Подг. вывоза",
    "admin": "Админ. задача",
}
_DISPATCH_LABELS = {
    "non_preemptive_steps": "Между шагами",
    "aging": "Старение приоритета",
    "preemptive_resume": "С вытеснением",
}


@dataclass
class _Card:
    background: int
    mark: int
    title: int
    rows: tuple[int, ...]


def _clock(sec: float) -> str:
    minutes = int(sec // 60)
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _duration(sec: float) -> str:
    return (f"{sec:.3g} с" if sec < 60 else f"{sec / 60:.3g} мин").replace(".", ",")


def _mean(dist: DistConfig) -> str:
    try:
        mean, _, _ = effective_moments(dist)
    except (ArithmeticError, TypeError, ValueError):
        return "—"
    return f"≈{_duration(mean)}" if isfinite(mean) else "—"


def _queue_counts(state: ReplayState) -> tuple[int, int]:
    """Count tasks, not distinct entities: one shipment can have multiple tasks."""
    client = logistics = 0
    for i, entity in enumerate(state.queue_items):
        task = state._queue_task_ids[i] if i < len(state._queue_task_ids) else entity
        if entity.startswith("C:") or task.startswith(("T:", "FITLOCK:")):
            client += 1
        elif task.startswith("L:") or entity.startswith(("S:", "O:", "P:")):
            logistics += 1
        elif state.entity_classes.get(entity) in (3, 4, 5):
            logistics += 1
    return client, logistics


def _token_columns(left: float, right: float) -> int:
    return max(0, 1 + floor((right - left - _TOKEN_SIZE) / _TOKEN_PITCH))


def _rounded_box(box: Box, radius: float = 6) -> tuple[float, ...]:
    # Snap only the painted outline, not the layout used by links and hit tests.
    x1, y1, x2, y2 = (floor(coord + .5) for coord in box)
    r = min(radius, (x2 - x1) / 2, (y2 - y1) / 2)
    k = r * (1 - 4 / 3 * (sqrt(2) - 1))  # Control point inset for a quarter circle.
    top_l, top_r = (x1 + r, y1), (x2 - r, y1)
    right_t, right_b = (x2, y1 + r), (x2, y2 - r)
    bottom_r, bottom_l = (x2 - r, y2), (x1 + r, y2)
    left_b, left_t = (x1, y2 - r), (x1, y1 + r)
    # Duplicate each straight edge's endpoints as raw Bézier controls. Tk then
    # draws one segment instead of rounding interpolated points along the edge.
    return (
        *top_l, *top_l, *top_r, *top_r,
        x2 - k, y1, x2, y1 + k, *right_t,
        *right_t, *right_b, *right_b,
        x2, y2 - k, x2 - k, y2, *bottom_r,
        *bottom_r, *bottom_l, *bottom_l,
        x1 + k, y2, x1, y2 - k, *left_b,
        *left_b, *left_t, *left_t,
        x1, y1 + k, x1 + k, y1, *top_l,
    )


class PipelineRenderer:
    """One set of Canvas items shared by preview, replay, and resize."""

    def __init__(self, canvas: tk.Canvas, max_tokens: int | None, compact: bool, busy_states: frozenset[str]) -> None:
        self.canvas = c = canvas
        self._busy_states = busy_states
        self._compact = compact
        self._heading = font.Font(root=c, font=typeface(c, -12 if compact else -13, bold=True))
        self._body = font.Font(root=c, font=typeface(c, -11 if compact else -12))
        self._small = font.Font(root=c, font=typeface(c, -11))
        self._mono = font.Font(root=c, font=typeface(c, -11, mono=True))
        self._token_row_h = max(11, self._mono.metrics("linespace"))
        self._title_h = self._heading.metrics("linespace")
        self._body_h = self._body.metrics("linespace")
        self._boxes: dict[str, Box] = {}
        self.block_bboxes: dict[str, Box] = {}
        self.overflow_badges: dict[str, int] = {}
        self._tokens: dict[str, list[int]] = {}
        self._token_layouts: dict[str, tuple[tuple[float, ...], int, int]] = {}
        self.staff_slots: list[dict[str, int]] = []
        self._focus: str | None = None
        self._preview_rows: dict[str, tuple[str, ...]] = {}

        # Paint links below the cards so arrowheads stop neatly at node borders.
        self._links = {
            key: c.create_line(0, 0, 1, 1, fill=color, width=1, dash=dash,
                               arrow=tk.LAST, arrowshape=(5, 7, 3), state="hidden", tags=(f"flow:{key}",))
            for key, color, dash in (
                ("entry", C["blue"], ()), ("dispatch", C["blue"], ()), ("exit", C["blue"], ()),
                ("fitting", C["amber"], ()), ("waiting_room", C["amber"], ()),
                ("fit-return", C["violet"], ()), ("wait-return", C["violet"], ()),
                ("flights", C["teal"], ()), ("store", C["teal"], ()),
                ("returns", C["orange"], ()), ("stock-match", C["teal"], (3, 3)),
            )
        }
        self._cards = {key: self._create_card(key) for key in NODES}
        for key, shape, color in (
            ("queue", c.create_oval, C["blue"]), ("queue_logistics", c.create_rectangle, C["teal"]),
            ("counter", c.create_oval, C["blue"]), ("fitting", c.create_oval, C["amber"]),
            ("waiting_room", c.create_oval, C["amber"]), ("dock", c.create_rectangle, C["teal"]),
            ("shelves", c.create_rectangle, C["teal"]), ("returns", c.create_rectangle, C["orange"]),
        ):
            tag = f"tokens:{key}"
            limit = max_tokens if max_tokens is not None else (8 if key in _SINGLE_TOKEN_ROW else _GRID_POOL_SIZE)
            self._tokens[key] = [shape(0, 0, 1, 1, fill=color, outline="", state="hidden", tags=(tag,))
                                 for _ in range(limit)]
            self.overflow_badges[key] = c.create_text(
                0, 0, anchor="w", font=self._mono, fill=C["muted"], state="hidden", tags=(tag,),
            )
        self._queue_labels = {key: self._text(f"queue:{key}") for key in _QUEUE_LABELS}
        for _ in range(_MAX_STAFF_CARDS):
            slot = {
                "line_id": c.create_line(0, 0, 1, 1, width=1, dash=(4, 3), arrow=tk.LAST,
                                         arrowshape=(5, 7, 3), state="hidden", tags=("staff-binding",)),
                "background": c.create_polygon(0, 0, 1, 1, 0, 1, smooth="raw", outline=C["border"],
                                                state="hidden", tags=("staff-card",)),
                "lamp_id": c.create_oval(0, 0, 1, 1, outline="", state="hidden", tags=("staff-card",)),
                "employee_id": self._text("staff-card", typeface_=self._mono, color=C["ink"]),
                "label_id": self._text("staff-card", color=C["ink"]),
                "detail_id": self._text("staff-card", typeface_=self._mono),
            }
            # Raise the link just above the staff background, not above any staff cards.
            c.tag_raise(slot["line_id"], self._cards["staff"].background)
            self.staff_slots.append(slot)

        self._client_caption = self._text("lane:customers", color=C["blue"], typeface_=self._heading)
        self._warehouse_caption = self._text("lane:warehouse", color="#0F766E", typeface_=self._heading)
        self._return_note_bg = c.create_rectangle(0, 0, 1, 1, fill=C["page"], outline="", state="hidden")
        self._return_note = self._text("second-session", anchor="center", color=C["violet"])
        self._inactive_rule = c.create_line(0, 0, 1, 1, fill=C["border"], dash=(3, 4), state="hidden")
        self._inactive_note = self._text("lane:warehouse-off", anchor="center")
        self._legend = self._create_legend()

    def _text(self, tag: str, *, anchor: str = "nw", color: str = C["muted"],
              typeface_: font.Font | None = None) -> int:
        return self.canvas.create_text(0, 0, anchor=anchor, fill=color, font=typeface_ or self._body,
                                       state="hidden", tags=(tag,))

    def _create_card(self, key: str) -> _Card:
        c, tag = self.canvas, f"block:{key}"
        background = c.create_polygon(0, 0, 1, 1, 0, 1, smooth="raw", fill=C["surface"],
                                      outline=C["border"], state="hidden", tags=(tag,))
        mark = c.create_line(0, 0, 0, 1, width=2, capstyle=tk.ROUND, state="hidden", tags=(tag,))
        title = self._text(tag, typeface_=self._heading, color=C["ink"])
        rows = tuple(self._text(tag) for _ in range(4))
        return _Card(background, mark, title, rows)

    def _create_legend(self) -> list[tuple[int, int, str, bool]]:
        c = self.canvas
        shapes = (
            (c.create_oval, C["blue"], "Клиентские задачи", False),
            (c.create_rectangle, C["teal"], "Логистика", True),
            (c.create_oval, C["amber"], "Примерка / ожидание", False),
            (c.create_rectangle, C["orange"], "Возвраты", True),
            (None, C["faint"], "Связь с узлом", False),
        )
        legend = []
        for shape, color, label, b_only in shapes:
            mark = (shape(0, 0, 1, 1, fill=color, outline="", state="hidden", tags=("legend",)) if shape
                    else c.create_line(0, 0, 1, 1, fill=color, dash=(3, 2), state="hidden", tags=("legend",)))
            legend.append((mark, self._text("legend", anchor="w", typeface_=self._small), label, b_only))
        return legend

    @staticmethod
    def _fit(text: str, limit: float, face: font.Font) -> str:
        if face.measure(text) <= limit:
            return text
        if limit < face.measure("…"):
            return ""
        lo, hi = 0, len(text)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if face.measure(text[:mid] + "…") <= limit:
                lo = mid
            else:
                hi = mid - 1
        return text[:lo].rstrip() + "…"

    def _label(self, item: int, x: float, y: float, text: str, width: float,
               *, face: font.Font | None = None, color: str | None = None) -> None:
        if text:
            text = self._fit(text, width - 2, face or self._body)
        if not text:
            self.canvas.itemconfigure(item, state="hidden")
            return
        self.canvas.coords(item, x, y)
        options = {} if color is None else {"fill": color}
        self.canvas.itemconfigure(item, text=text, state="normal", **options)

    def layout(self, width: int, height: int) -> None:
        """Lay out the plot at pixel sizes that keep labels readable when shortened."""
        self._width, self._height = width, height
        pad = 12 if width >= 580 else 8
        gap = 18 if width >= 600 else 14
        self._pad = pad
        plot_h = min(max(height, 225), 620)
        y0 = max(0, (height - plot_h) / 2)
        short, grow = max(0, 330 - plot_h) / 95, max(0, plot_h - 330)
        self._tight = height < 300
        self._heading.configure(size=-12 if self._tight or self._compact else -13)
        self._body.configure(size=-11 if self._tight or self._compact else -12)
        self._title_h = self._heading.metrics("linespace")
        self._body_h = self._body.metrics("linespace")

        client_top = y0 + 32 - 5 * short + 0.035 * grow
        branch_h = 54 - 17 * short + 0.10 * grow
        branch_gap = 12 - 2 * short + 0.035 * grow
        client_bottom = client_top + 2 * branch_h + branch_gap
        mid = (client_top + client_bottom) / 2
        main_h = min(2 * branch_h + branch_gap, 104 - 22 * short + 0.12 * grow)
        staff_top = client_bottom + 13 + 0.25 * grow
        staff_bottom = staff_top + 52 - 9 * short + 0.06 * grow
        warehouse_bottom = y0 + plot_h - 22
        warehouse_top = warehouse_bottom - max(35, 70 - 34 * short + 0.12 * grow)
        # Use the gap above the warehouse for another row without covering its caption or the staff pool.
        lane_gap = warehouse_top - staff_bottom
        caption_gap = self._title_h + 3
        clearance = caption_gap if not self._tight and lane_gap >= caption_gap else 8
        warehouse_top -= min(self._token_row_h, max(0, lane_gap - clearance))
        self._legend_y = y0 + plot_h - 11
        self._warehouse_mid = (warehouse_top + warehouse_bottom) / 2

        x = float(pad)
        available = width - 2 * pad - 4 * gap
        for key, share in (("entrance", .16), ("queue", .29), ("counter", .18),
                           ("fitting", .20), ("exit", .17)):
            right = x + share * available
            if key == "fitting":
                self._boxes[key] = (x, client_top, right, client_top + branch_h)
                self._boxes["waiting_room"] = (x, client_bottom - branch_h, right, client_bottom)
            else:
                self._boxes[key] = (x, mid - main_h / 2, right, mid + main_h / 2)
            x = right + gap

        staff_left = max(pad, width * .10)
        self._boxes["staff"] = (staff_left, staff_top, width - staff_left, staff_bottom)
        warehouse_w = (width - 2 * pad - 3 * gap) / 4
        for i, key in enumerate(_WAREHOUSE):
            left = pad + i * (warehouse_w + gap)
            self._boxes[key] = (left, warehouse_top, left + warehouse_w, warehouse_bottom)

        min_token_row = 4 + self._title_h + 1 + self._body_h + 14
        self._inline_tokens = {
            key for key in _SINGLE_TOKEN_ROW
            if self._tight or self._boxes[key][3] - self._boxes[key][1] < min_token_row
        }
        for key, card in self._cards.items():
            box = self._boxes[key]
            self.canvas.coords(card.background, *_rounded_box(box))
            self.canvas.coords(card.mark, box[0] + 1, box[1] + 9, box[0] + 1, box[1] + 20)

        self._layout_links(mid, client_top, client_bottom)
        self._label(self._client_caption, pad, y0 + 6, "КЛИЕНТЫ", width / 3, face=self._heading)

    def _layout_links(self, mid: float, top: float, bottom: float) -> None:
        c, b, links = self.canvas, self._boxes, self._links
        for name, src, dst, y in (
            ("entry", "entrance", "queue", mid), ("dispatch", "queue", "counter", mid),
            ("exit", "counter", "exit", mid), ("flights", "flights", "dock", self._warehouse_mid),
            ("store", "dock", "shelves", self._warehouse_mid),
            ("returns", "shelves", "returns", self._warehouse_mid),
        ):
            c.coords(links[name], b[src][2], y, b[dst][0], y)
        counter_right = b["counter"][2]
        for key in ("fitting", "waiting_room"):
            x1, y1, _, y2 = b[key]
            y = (y1 + y2) / 2
            elbow = (counter_right + x1) / 2
            c.coords(links[key], counter_right, mid, elbow, mid, elbow, y, x1, y)

        qx = (b["queue"][0] + b["queue"][2]) / 2
        fx = (b["fitting"][0] + b["fitting"][2]) / 2
        c.coords(links["fit-return"], fx, top, fx, top - 8, qx, top - 8, qx, b["queue"][1])
        c.coords(links["wait-return"], fx, bottom, fx, bottom + 7, qx, bottom + 7, qx, b["queue"][3])
        self._return_note_x = (qx + fx) / 2
        self._return_note_top = top - 8
        self._return_note_bottom = bottom + 7

        # Use the side of the staff pool for the warehouse/serving relationship.
        cx = b["counter"][2] - 13
        sx = (b["shelves"][0] + b["shelves"][2]) / 2
        route_x = b["staff"][2] + 10
        route_y = b["shelves"][1] - 8
        c.coords(links["stock-match"], sx, b["shelves"][1], sx, route_y, route_x, route_y,
                 route_x, bottom + 11, cx, bottom + 11, cx, b["counter"][3])

    def focus(self, key: str | None) -> None:
        if key != self._focus:
            if self._focus is not None:
                self.canvas.itemconfigure(self._cards[self._focus].background, outline=C["border"])
            if key is not None:
                self.canvas.itemconfigure(self._cards[key].background, outline=NODES[key].accent)
            self._focus = key

    def prepare_preview(self, config: ScenarioConfig) -> None:
        """Resolve effective operation means only when the preview parameters change."""
        staff, cust, arr, ops, log = config.staff, config.customer, config.arrivals, config.operations, config.logistics
        mode_b = config.general.mode == "endogenous_B"
        peak = max(arr.rates_visit_per_sec, default=0.0) * SECONDS_PER_HOUR
        self._preview_rows = {
            "entrance": ("Визиты", f"λmax {peak:.4g}/ч"),
            "queue": (f"K_q = {cust.K_q}", "Порог отказа", f"γ = {cust.balk_gamma:g}"),
            "counter": ("Сессии 1/2", f"Код {_mean(ops.identify)}", f"Поиск {_mean(ops.search)}",
                        f"Выдача {_mean(ops.handover)}"),
            "fitting": (f"Кабинок: {staff.c_fitting}", f"{_mean(ops.fitting)} · {100 * cust.p_fitting:.3g}%"),
            "exit": ("Обслужен", "или ушёл"),
        }
        if mode_b:
            wait = ((f"ETA ≤ {_duration(cust.eta_max_wait_sec)}", "Порог ожидания") if cust.wait_policy == "informed"
                    else (f"Терп. {_mean(cust.delivery_patience)}", "Ждут поставку"))
            self._preview_rows.update({
                "waiting_room": wait,
                "dock": (f"Разгрузка {_mean(ops.unload)}", f"Скан {_mean(ops.scan)}/шт"),
                "shelves": (f"K_s = {log.K_s}", f"Раскладка {_mean(ops.shelve)}/шт"),
                "returns": ("Общие полки K_s" if log.return_uses_shelf else f"K_ret = {log.K_ret}",
                            f"Вывоз (план) {_clock(log.outbound_arrival_sec)}"),
            })

    def render(self, config: ScenarioConfig, state: ReplayState | None) -> None:
        c = self.canvas
        mode_b = config.general.mode == "endogenous_B"
        can_fit = config.staff.c_fitting > 0 and config.customer.p_fitting > 0
        self.block_bboxes.clear()
        self.block_bboxes.update((key, box) for key, box in self._boxes.items() if mode_b or key not in _B_ONLY)

        for name, item in self._links.items():
            visible = ((name in ("entry", "dispatch", "exit"))
                       or (can_fit and name in ("fitting", "fit-return"))
                       or (mode_b and name not in ("fitting", "fit-return")
                           and (name != "stock-match" or self._height >= 350)))
            c.itemconfigure(item, state="normal" if visible else "hidden")
        x = self._return_note_x
        y = self._return_note_top if can_fit else self._return_note_bottom
        note = "Сессия 2" if can_fit or mode_b else ""
        w = self._body.measure(note) + 8
        c.coords(self._return_note_bg, x - w / 2, y - 7, x + w / 2, y + 7)
        c.itemconfigure(self._return_note_bg, state="normal" if note else "hidden")
        self._label(self._return_note, x, y, note, w)

        self._render_nodes(config, state, mode_b, can_fit)
        self._render_staff(config, state)
        self._render_legend(mode_b, can_fit)

    def _render_nodes(self, config: ScenarioConfig, state: ReplayState | None, mode_b: bool, can_fit: bool) -> None:
        c = self.canvas
        if state is None:
            rows = self._preview_rows.copy()
            counts: dict[str, int] = {}
        else:
            departed = (state.balked_count + state.reneged_count + state.abandoned_wait_count
                        + state.left_not_ready_count + state.left_at_close_count)
            client, logistics = _queue_counts(state)
            unknown = max(0, state.queue_len - client - logistics)
            cap = config.logistics.K_s
            shelf_count = (f"{state.shelf_count} шт." if config.logistics.return_uses_shelf
                           else f"{state.shelf_count}/{cap} шт.")
            returns = (f"{state.return_count} шт." if config.logistics.return_uses_shelf
                       else f"{state.return_count}/{config.logistics.K_ret} шт.")
            rows = {
                "entrance": ("Открыто" if state.is_open else "Закрыто", f"Виз. {state.arrivals_total}",
                             f"Отказ {state.balked_count}"),
                "queue": (f"L_q = {state.queue_len}" + (f" · без типа {unknown}" if unknown else " · всего"),
                          f"K_q = {config.customer.K_q} · порог"),
                "counter": (f"У стойки: {len(state.counter_items)}", f"Резерв: {state.reserved_count}" if mode_b else ""),
                "fitting": (f"В зоне: {len(state.fitting_items)}", "Вкл. ожидание" if mode_b else ""),
                "waiting_room": (f"Ждут: {len(state.waiting_delivery_items)}", f"Ушли: {state.abandoned_wait_count}"),
                "exit": (f"Завершено {state.served_count}", f"Ушли {departed}"),
                "dock": (f"{state.dock_count} шт.",),
                "shelves": (shelf_count, f"Переполн.: {state.overflow_count}" if state.overflow_count else "",
                            f"Общая ёмкость: {cap}" if config.logistics.return_uses_shelf else ""),
                "returns": (returns, "Общие полки K_s" if config.logistics.return_uses_shelf else ""),
            }
            counts = {"queue": client, "queue_logistics": logistics, "counter": len(state.counter_items),
                      "fitting": len(state.fitting_items) if can_fit else 0,
                      "waiting_room": len(state.waiting_delivery_items), "dock": state.dock_count,
                      "shelves": state.shelf_count, "returns": state.return_count}
            if not mode_b:
                counts.pop("queue_logistics")

        if mode_b:
            arrivals = sorted(fl.arrival_sec for fl in config.logistics.flights if not fl.is_outbound)
            schedule = " · ".join(_clock(sec) for sec in arrivals[:2])
            if len(arrivals) > 2:
                schedule += f" +{len(arrivals) - 2}"
            rows["flights"] = (f"План: {len(arrivals)}/сут", schedule)
        if not can_fit:
            rows["fitting"] = ("Нет кабинок" if config.staff.c_fitting <= 0 else "Не используется",)

        for key, node in NODES.items():
            if key == "staff":
                continue
            if key not in self.block_bboxes:
                c.itemconfigure(f"block:{key}", state="hidden")
                if key in self._tokens:
                    self._render_tokens(key, 0)
                continue
            count = counts.get(key, 0)
            reserve = 13 if count and key in _SINGLE_TOKEN_ROW and key not in self._inline_tokens else 0
            title = "Зал ожидания" if key == "waiting_room" and self._width >= 690 else node.title
            colors: tuple[str, ...] = ()
            if state is not None:
                if key == "entrance":
                    colors = (_GOOD_TEXT if state.is_open else C["faint"],)
                elif key == "exit":
                    colors = (_GOOD_TEXT, _LOSS_TEXT if departed else C["muted"])
            content_y = self._render_card(key, title, rows.get(key, ()), reserve=reserve,
                                          inactive=key == "fitting" and not can_fit, colors=colors)
            if key == "queue":
                self._render_queue_tokens(counts, content_y)
            elif key in self._tokens:
                self._render_card_tokens(key, count, content_y)

        x = self._pad
        caption_y = self._boxes["dock"][1] - self._title_h - 3
        caption = "СКЛАД И РЕЙСЫ" if mode_b and not self._tight and caption_y >= self._boxes["staff"][3] else ""
        self._label(self._warehouse_caption, x, caption_y, caption, self._width / 2, face=self._heading)
        note = "" if mode_b else "Режим A · склад и рейсы отключены"
        self._label(self._inactive_note, self._width / 2, self._warehouse_mid, note, self._width - 2 * x)
        c.coords(self._inactive_rule, x, self._boxes["dock"][1], self._width - x, self._boxes["dock"][1])
        c.itemconfigure(self._inactive_rule, state="hidden" if mode_b else "normal")

    def _render_card(self, key: str, title: str, rows: tuple[str, ...], *, reserve: int = 0,
                     inactive: bool = False, colors: tuple[str, ...] = (), width: float | None = None) -> float:
        c, card = self.canvas, self._cards[key]
        left, top, right, bottom = self._boxes[key]
        color = C["faint"] if inactive else NODES[key].accent
        width = right - left - 18 if width is None else width
        c.itemconfigure(card.background, fill=C["page"] if inactive else C["surface"],
                        outline=color if self._focus == key else C["border"], state="normal")
        c.itemconfigure(card.mark, fill=color, state="normal")
        y = top + (3 if self._tight else 4)
        self._label(card.title, left + 9, y, title, width, face=self._heading,
                    color=C["muted"] if inactive else C["ink"])
        y += self._title_h + 1
        for i, item in enumerate(card.rows):
            text = rows[i] if i < len(rows) and y + self._body_h <= bottom - reserve - 1 else ""
            self._label(item, left + 9, y, text, width, color=colors[i] if i < len(colors) else C["muted"])
            if text:
                y += self._body_h + 1
        return y

    def _render_queue_tokens(self, counts: dict[str, int], content_y: float) -> None:
        left, _, right, bottom = self._boxes["queue"]
        left, right, top = ceil(left + 9), floor(right - 7), ceil(content_y)
        pitch = max(self._body_h, self._token_row_h)
        available = max(0, floor((bottom - 3 - top) / pitch))
        columns = _token_columns(left, right)
        groups: list[tuple[str, str, float, int]] = []
        for key, name in _QUEUE_LABELS.items():
            if key not in counts or len(groups) >= available:
                self.canvas.itemconfigure(self._queue_labels[key], state="hidden")
                self._render_tokens(key, 0)
                continue
            count = counts[key]
            label = f"{name} {count}"
            first = left + _TOKEN_PITCH * ceil((self._body.measure(label) + 6) / _TOKEN_PITCH)
            needed = min(count, len(self._tokens[key]))
            if needed < count:
                needed += ceil((self._mono.measure(f"+{count - needed}") + 2) / _TOKEN_PITCH)
            extra = max(0, needed - _token_columns(first, right))
            groups.append((key, label, first, 1 + (ceil(extra / columns) if columns else 0)))

        # Keep one labelled row per class, then share the remaining rows among classes that need them.
        allocated = [1] * len(groups)
        spare = available - len(groups)
        while spare and (unfilled := [i for i, (_, _, _, need) in enumerate(groups) if allocated[i] < need]):
            for i in unfilled[:spare]:
                allocated[i] += 1
                spare -= 1

        center = top + pitch / 2
        for (key, label, first, _), rows in zip(groups, allocated):
            self._label(self._queue_labels[key], left, center - self._body_h / 2, label, right - left)
            self._render_tokens(key, counts[key], left, center, right, rows=rows, first=first, pitch=pitch)
            center += rows * pitch

    def _render_card_tokens(self, key: str, count: int, content_y: float) -> None:
        if not count:
            self._render_tokens(key, 0)
            return
        left, _, right, bottom = self._boxes[key]
        left, right = ceil(left + 9), floor(right - 7)
        if key in _WAREHOUSE:
            top = ceil(content_y)
            rows = floor((bottom - 3 - top) / self._token_row_h)
            if rows > 0:
                self._render_tokens(key, count, left, top + self._token_row_h / 2, right, rows=rows)
                return
        elif key not in self._inline_tokens:
            self._render_tokens(key, count, left, bottom - 8, right)
            return

        # On shallow cards, leave the exact count in place and use any space beside it.
        label = self.canvas.bbox(self._cards[key].rows[0])
        if label is None:
            self._render_tokens(key, 0)
        else:
            self._render_tokens(key, count, label[2] + 4, (label[1] + label[3]) / 2, right)

    def _render_tokens(self, key: str, count: int, left: float = 0, y: float = 0, right: float = 0, *,
                       rows: int = 1, first: float | None = None, pitch: int | None = None) -> None:
        c, pool = self.canvas, self._tokens[key]
        badge = self.overflow_badges[key]
        first = left if first is None else first
        pitch = self._token_row_h if pitch is None else pitch
        area = (left, y, right, rows, first, pitch)
        old_area, old_count, old_visible = self._token_layouts.get(key, ((), 0, 0))
        if area == old_area and count == old_count:
            return

        columns, first_columns = _token_columns(left, right), _token_columns(first, right)

        def slot(index: int) -> tuple[int, float]:
            if index < first_columns:
                return 0, first + index * _TOKEN_PITCH
            row, column = divmod(index - first_columns, columns)
            return row + 1, left + column * _TOKEN_PITCH

        visible = min(max(0, count), len(pool), first_columns + (rows - 1) * columns)
        remainder: tuple[float, float, str] | None = None
        if columns and count > visible:
            # Reserve room for the remainder only if not all tokens fit.
            for shown in range(visible, -1, -1):
                text = f"+{count - shown}"
                badge_width = self._mono.measure(text) + 2
                if badge_width > right - left:
                    break
                row, x = slot(shown)
                if row < rows and x + badge_width <= right:
                    visible, remainder = shown, (x, y + row * pitch, text)
                    break
            if remainder is None:
                visible = 0  # On very narrow cards, prefer the exact count to a misleading partial grid.

        for i in range(0 if area != old_area else old_visible, visible):
            row, x = slot(i)
            top = ceil(y + row * pitch - _TOKEN_SIZE / 2)
            c.coords(pool[i], x, top, x + _TOKEN_SIZE, top + _TOKEN_SIZE)
        for item in pool[old_visible:visible]:
            c.itemconfigure(item, state="normal")
        for item in pool[visible:old_visible]:
            c.itemconfigure(item, state="hidden")
        if remainder is not None:
            x, center, text = remainder
            c.coords(badge, x, center)
            c.itemconfigure(badge, text=text, state="normal")
        else:
            c.itemconfigure(badge, state="hidden")
        self._token_layouts[key] = (area, count, visible)

    def _render_staff(self, config: ScenarioConfig, state: ReplayState | None) -> None:
        c = self.canvas
        left, top, right, bottom = self._boxes["staff"]
        employees = config.staff.employees
        sidebar = min(143, (right - left) * .32)
        area_left, area_right = left + sidebar, right - 6
        available = area_right - area_left
        n_show = min(len(employees), _MAX_STAFF_CARDS, max(1, int((available + 6) / 113)))
        n_extra = len(employees) - n_show
        cell_w = min(220, (available - 6 * (n_show - 1)) / max(1, n_show))
        offset = (available - (cell_w + 6) * n_show + 6) / 2
        statuses = []
        for employee in employees:
            raw = employee.emp_id
            entity = raw if raw.startswith("E:") else f"E:{raw}"
            status = state.staff_states.get(entity, state.staff_states.get(raw, "OFF_SHIFT")) if state else ""
            statuses.append((entity, status))

        if state is None:
            first = f"По плану: {len(employees)}"
            second = _DISPATCH_LABELS.get(config.staff.dispatch_policy, "")
        else:
            busy = sum(status in self._busy_states for _, status in statuses)
            first, second = f"Занято: {busy}/{len(employees)}", ""
        if n_extra:
            first += f" · +{n_extra}"
        self._render_card("staff", NODES["staff"].title, (first, second), width=sidebar - 15)

        for i, slot in enumerate(self.staff_slots):
            if i >= n_show:
                for item in slot.values():
                    c.itemconfigure(item, state="hidden")
                continue
            employee = employees[i]
            entity, status = statuses[i]
            x1 = area_left + offset + i * (cell_w + 6)
            box = x1, top + 5, x1 + cell_w, bottom - 5
            station = ""
            if state is None:
                label, accent, bg = "План смен", C["violet"], C["page"]
                if employee.shifts and employee.weekdays != []:
                    shift = employee.shifts[0]
                    detail = f"{_clock(shift.start_sec)}–{_clock(shift.end_sec)}"
                    if len(employee.shifts) > 1:
                        detail += f" +{len(employee.shifts) - 1}"
                else:
                    detail = "Нет смен"
            else:
                label, accent, bg = _STATUS.get(status, (status, C["faint"], C["page"]))
                detail = ""
                binding = state.staff_bindings.get(entity) or state.staff_bindings.get(employee.emp_id)
                if binding and status in self._busy_states:
                    kind = str(binding.get("kind", ""))
                    label = _TASK_LABELS.get(kind, label)
                    if kind == "return_only":
                        accent, bg = C["orange"], C["orange_soft"]
                    station = str(binding.get("station", ""))
                    task = str(binding.get("task_id") or "")
                    target = str(binding.get("target") or "")
                    detail = task or target
                    if task and target and task != target:
                        both = f"{task} · {target}"
                        if self._mono.measure(both) <= cell_w - 17:
                            detail = both
                    # These dedicated tasks have a constant operation despite the generic bind station.
                    if task.startswith("FITLOCK:"):
                        label, station = "Блок. примерки", "fitting"
                        accent, bg = C["amber"], C["amber_soft"]
                    elif task.startswith("L:EXP:"):
                        label, station = "В зону возврата", "returns"

            c.coords(slot["background"], *_rounded_box(box, 4))
            c.itemconfigure(slot["background"], fill=bg, state="normal")
            row_y = top + (7 if self._tight else 9)
            if not detail:
                row_y = (top + bottom - self._body_h) / 2
            c.coords(slot["lamp_id"], x1 + 7, row_y + 4, x1 + 13, row_y + 10)
            c.itemconfigure(slot["lamp_id"], fill=accent, state="normal")
            name = self._fit(employee.emp_id, (cell_w - 20) * .43, self._mono)
            name_w = self._mono.measure(name)
            self._label(slot["employee_id"], x1 + 17, row_y, name, name_w + 2, face=self._mono)
            self._label(slot["label_id"], x1 + 23 + name_w, row_y, label, cell_w - 30 - name_w)
            self._label(slot["detail_id"], x1 + 8, row_y + self._body_h + 1, detail, cell_w - 16, face=self._mono)
            self._staff_link(slot["line_id"], box, station, accent, i)

    def _staff_link(self, item: int, box: Box, station: str, color: str, index: int) -> None:
        c = self.canvas
        target = self.block_bboxes.get(station)
        if target is None or station == "staff":
            c.itemconfigure(item, state="hidden")
            return
        x = (box[0] + box[2]) / 2
        staff = self._boxes["staff"]
        spread = .32 + .10 * (index % 4)
        tx = target[0] + (target[2] - target[0]) * spread
        if station in _WAREHOUSE:
            y = min(staff[3] + 4 + index % 2 * 3, target[1] - 3)
            coords = (x, box[3], x, y, tx, y, tx, target[1])
        else:
            y = staff[1] - 4 - index % 2 * 3
            if station == "fitting":
                tx = target[2] + 5 + index % 2 * 3  # The waiting-room card occupies the bottom port.
                ty = (target[1] + target[3]) / 2 + index % 3 * 5
                coords = (x, box[1], x, y, tx, y, tx, ty, target[2], ty)
            else:
                coords = (x, box[1], x, y, tx, y, tx, target[3])
        c.coords(item, *coords)
        c.itemconfigure(item, fill=color, state="normal")

    def _render_legend(self, mode_b: bool, can_fit: bool) -> None:
        c = self.canvas
        x = self._pad
        for mark, item, label, b_only in self._legend:
            size = self._small.measure(label) + 26
            if label == "Примерка / ожидание":
                label = label if mode_b else "Примерка" if can_fit else ""
                size = self._small.measure(label) + 26
            if not label or (b_only and not mode_b) or x + size > self._width - self._pad + 10:
                c.itemconfigure(mark, state="hidden")
                c.itemconfigure(item, state="hidden")
                continue
            y = self._legend_y
            if c.type(mark) == "line":
                c.coords(mark, x, y, x + 12, y)
            else:
                c.coords(mark, x + 2, y - 3, x + 8, y + 3)
            c.itemconfigure(mark, state="normal")
            self._label(item, x + 15, y, label, size - 17, face=self._small)
            x += size
