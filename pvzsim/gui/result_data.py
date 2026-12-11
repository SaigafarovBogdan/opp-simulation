"""Dashboard summaries from a single run, independent of Tk and the replay cursor."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isinf
from statistics import fmean, quantiles

from pvzsim.core.stats import AVAILABLE_SHIFT_STATES, RunResult
from pvzsim.gui.run_workflow import RunSession
from pvzsim.model.config import SECONDS_PER_DAY, SECONDS_PER_HOUR, SECONDS_PER_MINUTE
from pvzsim.runtime.trace import AGGREGATE_KINDS

_EMPTY = "—"
Point = tuple[float, float]


@dataclass(frozen=True)
class MetricTile:
    label: str
    value: str
    detail: str
    accent: str


@dataclass(frozen=True)
class WaitRow:
    label: str
    mean: str
    p95: str
    samples: int


@dataclass(frozen=True)
class BarSegment:
    label: str
    value: float
    detail: str
    accent: str


@dataclass(frozen=True)
class TrendSeries:
    label: str
    unit: str
    detail: str
    accent: str
    points: tuple[Point, ...]


@dataclass(frozen=True)
class DiagnosticRow:
    label: str
    detail: str
    accent: str


@dataclass(frozen=True)
class DashboardData:
    metadata: str
    tiles: tuple[MetricTile, ...]
    waits: tuple[WaitRow, ...]
    outcomes: tuple[BarSegment, ...]
    staff: tuple[BarSegment, ...]
    outcome_summary: str
    staff_summary: str
    series: tuple[TrendSeries, ...]
    start_sec: float
    end_sec: float
    diagnostics: tuple[DiagnosticRow, ...] | None


def _number(value: float, digits: int = 1) -> str:
    if isinf(value):
        return "∞" if value > 0 else "−∞"
    text = f"{value:.{digits}f}"
    return (text.rstrip("0").rstrip(".") if digits else text).replace(".", ",")


def _percent(value: float) -> str:
    return f"{_number(100 * value)} %"


def _duration(seconds: float) -> str:
    if seconds < 59.95:
        return f"{_number(seconds)} с"
    hours, rem = divmod(round(seconds), int(SECONDS_PER_HOUR))
    minutes, remainder = divmod(rem, int(SECONDS_PER_MINUTE))
    return f"{hours} ч {minutes:02d} мин" if hours else f"{minutes} мин {remainder:02d} с"


def _wait(label: str, values: Sequence[float]) -> WaitRow:
    if not values:
        return WaitRow(label, _EMPTY, _EMPTY, 0)
    p95 = quantiles(values, n=100, method="inclusive")[94] if len(values) > 1 else values[0]
    return WaitRow(label, _duration(fmean(values)), _duration(p95), len(values))


def _outcomes(result: RunResult, observed: bool) -> tuple[BarSegment, ...]:
    if not observed or not result.arrivals_total:
        return ()
    residual = max(0, result.arrivals_total - result.served_count - result.lost_count)
    # Only exits without a retry count as losses. Infer such exits from the loss total.
    known_losses = result.balked_count + result.reneged_count + result.abandoned_wait_count + result.left_at_close_count
    no_retry = max(0, result.lost_count - known_losses)
    reason_counts = (
        ("вход", result.balked_count), ("очередь", result.reneged_count),
        ("доставка", result.abandoned_wait_count + no_retry), ("закрытие", result.left_at_close_count),
    )
    reasons = ", ".join(f"{name} {count}" for name, count in reason_counts if count)
    return (
        BarSegment("Обслужено", result.served_count, f"{result.served_count} виз.", "blue"),
        BarSegment("Потери", result.lost_count, f"{result.lost_count} виз." + (f" · {reasons}" if reasons else ""), "red"),
        BarSegment("Другие", residual, f"{residual} виз. · незавершённые или с назначенным повторным визитом", "faint"),
    )


def _staff(result: RunResult, observed: bool) -> tuple[tuple[BarSegment, ...], str]:
    times = result.staff_time_by_state
    available = sum(times.get(state, 0.0) for state in AVAILABLE_SHIFT_STATES)
    if not observed or available <= 0:
        return (), "Нет рабочего времени в окне наблюдения."
    by_group = (
        ("Обслуживание", times.get("SERVING_SESSION", 0.0), "blue"),
        ("Приёмка и полки", times.get("RECEIVING_SHIPMENT", 0.0) + times.get("SHELVING", 0.0), "teal"),
        ("Возвраты на склад", times.get("PREPARING_RETURNS", 0.0), "orange"),
        ("Администрирование", times.get("ADMIN", 0.0), "violet"),
        ("Без обслуживания", sum(times.get(key, 0.0) for key in ("ON_SHIFT", "IDLE", "SUSPENDED")), "faint"),
    )
    segments = tuple(
        BarSegment(label, duration, f"{_percent(duration / available)} · {_duration(duration)}", color)
        for label, duration, color in by_group if duration > 0
    )
    summary = f"Загрузка {_percent(result.staff_utilization)} · {_number(available / SECONDS_PER_HOUR)} чел.-ч"
    if result.overtime_sec > 0:
        summary += f" · сверхурочно: {_duration(result.overtime_sec)}"
    return segments, summary


def _record_level(points: list[Point], start: float, t: float, value: float) -> None:
    t = max(t, start)
    if points[-1][0] == t:
        points[-1] = (t, value)
    elif points[-1][1] != value:
        points.append((t, value))


def _reduce_points(points: list[Point], start: float, end: float, buckets: int = 160) -> tuple[Point, ...]:
    """Keep both transitions around the low and high levels in each bucket."""
    if len(points) <= 4 * buckets:
        return tuple(points)
    keep: set[int] = set()
    index = 0
    scale = buckets / (end - start)
    while index < len(points):
        bucket = int((points[index][0] - start) * scale)
        left = low = high = index
        index += 1
        while index < len(points) and int((points[index][0] - start) * scale) == bucket:
            if points[index][1] < points[low][1]:
                low = index
            if points[index][1] > points[high][1]:
                high = index
            index += 1
        keep.update((left, low, high, index - 1))
        keep.update(i + 1 for i in (low, high) if i + 1 < len(points))
    return tuple(points[i] for i in sorted(keep))


def _series(result: RunResult, start: float, end: float, mode_b: bool, shared_shelves: bool) -> tuple[TrendSeries, ...]:
    queue: list[Point] = [(start, 0.0)]
    shelves: list[Point] = [(start, 0.0)]
    has_detail = has_shelves = False
    if start < end:
        # TraceLogger stores events in emission order, including ties.
        for event in result.trace_events or ():
            if event.t > end:
                break
            has_detail = has_detail or event.kind not in AGGREGATE_KINDS
            if event.kind in {"queue_enq", "queue_deq"} and "queue_len" in event.data:
                _record_level(queue, start, event.t, float(event.data["queue_len"]))
            if mode_b and event.kind == "stock":
                stock = event.data.get("stock_count")
                if stock is None and event.data.get("action") == "initial_stock":
                    stock = event.data.get("count")
                if stock is not None:
                    _record_level(shelves, start, event.t, float(stock))
                    has_shelves = True

    has_shelves = has_shelves or (mode_b and has_detail and result.shelf_max == 0)
    curves = []
    for known, label, unit, accent, points, mean, peak in (
        (has_detail, "Очередь сотрудников", "задач", "blue", queue, result.lq_mean, result.lq_max),
        (has_shelves, "Запас на полках", "посылок", "teal", shelves, result.shelf_mean, result.shelf_max),
    ):
        if not mode_b and accent == "teal":
            continue
        summary = f"В среднем {_number(mean)} · пик {_number(peak)}" if start < end else "Нет окна наблюдения."
        if shared_shelves and accent == "teal" and start < end:
            summary += " · без возвратов"
        if known and points[-1][0] < end:
            points.append((end, points[-1][1]))
        curves.append(TrendSeries(label, unit, summary, accent, _reduce_points(points, start, end) if known else ()))
    return tuple(curves)


def _diagnostics(session: RunSession, mode_b: bool, observed: bool) -> tuple[DiagnosticRow, ...] | None:
    validation = session.validation
    if validation is None:
        return None
    result = session.result
    rho = f"Средняя {_number(validation.rho_mean, 2)} · пик {_number(validation.rho_max, 2)}. Оценка по параметрам."
    rows = [DiagnosticRow("Расчётная нагрузка ρ", rho, "amber" if validation.rho_max > 1 else "blue")]
    gap = f"{result.little_queue_diff:.2g}".replace(".", ",")
    rows.append(DiagnosticRow(
        "Закон Литтла · очередь",
        f"Разность площади и суммы ожиданий: {gap} задач·с." if observed else "Нет окна наблюдения.",
        "green" if observed else "muted",
    ))
    if mode_b:
        balance = validation.flow_balance
        rows.append(DiagnosticRow(
            "Оценка запаса",
            f"{_number(balance.expected_little_stock)} посылок при {balance.shelf_capacity_K_s} ячейках.",
            "teal",
        ))
        rows.append(DiagnosticRow(
            "Учёт посылок",
            f"Ожидалось {result.order_conservation_expected} · учтено {result.order_conservation_observed}.",
            "green" if result.order_conservation_ok else "red",
        ))
    rows.extend(DiagnosticRow("Предупреждение модели", issue.message, "amber") for issue in validation.warnings)
    return tuple(rows)


def build_dashboard(session: RunSession) -> DashboardData:
    """Project run statistics without changing the run or mixing in pre-warmup visits."""
    r = session.result
    end = max(r.t_start, r.t_end)
    start = min(end, max(r.t_start, r.warmup_end))
    observed = start < end
    has_visits = observed and r.arrivals_total > 0
    mode_b = session.config.general.mode == "endogenous_B"
    shared_shelves = mode_b and session.config.logistics.return_uses_shelf
    threshold = _number(r.sl_threshold_sec / SECONDS_PER_MINUTE, 2)
    staff, staff_summary = _staff(r, observed)
    sl = MetricTile("Уровень сервиса", _percent(r.sl()) if has_visits else _EMPTY,
                    f"Завершены с ожиданием в первой очереди ≤ {threshold} мин · из всех визитов", "blue")
    lost = MetricTile("Потери визитов", _percent(r.p_lost) if has_visits else _EMPTY,
                      f"{r.lost_count} из {r.arrivals_total} визитов" if has_visits else "Нет визитов", "red")
    if mode_b:
        ready = observed and r.primary_pickup_visits > 0
        second = MetricTile("Мгновенная готовность", _percent(r.instant_fill_rate_visit) if ready else _EMPTY,
                            f"{r.instant_ready_visits} из {r.primary_pickup_visits} первых визитов с проверкой заказа"
                            if ready else "Нет первых визитов с проверкой заказа", "teal")
        shelf_scope = " · без возвратов" if shared_shelves else ""
        fourth = MetricTile("Заполненность полок", _percent(r.shelf_fill_ratio) if observed else _EMPTY,
                            f"В среднем {_number(r.shelf_mean)} из {session.config.logistics.K_s} ячеек{shelf_scope}"
                            if observed else "Нет окна наблюдения", "teal")
    else:
        second = MetricTile("Обслужено", str(r.served_count) if has_visits else _EMPTY,
                            f"Из {r.arrivals_total} визитов" if has_visits else "Нет визитов", "blue")
        fourth = MetricTile("Загрузка персонала", _percent(r.staff_utilization) if staff else _EMPTY,
                            "Доля занятого времени на смене", "teal")

    waits = tuple(_wait(label, values if observed else ()) for label, values in (
        ("Первая очередь", r.wq1_list),
        ("Повторная очередь", r.wq2_list),
        ("Ожидание доставки", r.w_deliv_list),
        ("Время в ПВЗ", r.t_sys_list),
    ))
    metadata = (f"{_number((end - r.t_start) / SECONDS_PER_DAY, 3)} сут"
                f" · прогрев {_number((start - r.t_start) / SECONDS_PER_DAY, 3)} сут · seed {r.seed}")
    return DashboardData(
        metadata, (sl, second, lost, fourth), waits, _outcomes(r, observed), staff,
        f"{r.arrivals_total} визитов после прогрева" if has_visits else "Нет визитов после прогрева.",
        staff_summary, _series(r, start, end, mode_b, shared_shelves), start, end,
        _diagnostics(session, mode_b, observed),
    )
