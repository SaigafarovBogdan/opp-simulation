"""Opening hours derived from the planned employee shifts."""

from __future__ import annotations

import math
from collections.abc import Iterator

from pvzsim.model.config import SECONDS_PER_DAY, EmployeeConfig, ShiftInterval, StaffConfig


def employee_shifts_on_day(employee: EmployeeConfig, day_idx: int) -> list[ShiftInterval]:
    """Return valid shifts in start order. Simulation day zero is Monday."""
    if employee.weekdays is not None and day_idx % 7 not in employee.weekdays:
        return []

    shifts = []
    for shift in employee.shifts:
        if isinstance(shift.start_sec, bool) or isinstance(shift.end_sec, bool):
            continue
        try:
            start, end = float(shift.start_sec), float(shift.end_sec)
        except (TypeError, ValueError):
            continue
        if 0.0 <= start < end <= SECONDS_PER_DAY:
            shifts.append(shift)
    return sorted(shifts, key=lambda shift: float(shift.start_sec))


def daily_open_windows(staff: StaffConfig, day_idx: int) -> list[tuple[float, float]]:
    """Merge overlapping or touching shifts into local half-open windows.

    Breaks affect service capacity, not the planned opening hours.
    """
    intervals = sorted(
        (float(shift.start_sec), float(shift.end_sec))
        for employee in staff.employees
        for shift in employee_shifts_on_day(employee, day_idx)
    )
    windows: list[tuple[float, float]] = []
    for start, end in intervals:
        if windows and start <= windows[-1][1]:
            prev_start, prev_end = windows[-1]
            windows[-1] = (prev_start, max(prev_end, end))
        else:
            windows.append((start, end))
    return windows


def iter_open_windows(staff: StaffConfig, horizon_sec: float) -> Iterator[tuple[float, float]]:
    """Yield absolute opening windows, joining shifts that meet at midnight."""
    if not math.isfinite(horizon_sec) or horizon_sec <= 0.0:
        return

    n_days = math.ceil(horizon_sec / SECONDS_PER_DAY)
    week = [daily_open_windows(staff, day_idx) for day_idx in range(min(n_days, 7))]
    if not any(week):
        return

    current: tuple[float, float] | None = None
    for day_idx in range(n_days):
        base = day_idx * SECONDS_PER_DAY
        for start, end in week[day_idx % 7]:
            lo = base + start
            if lo >= horizon_sec:
                break
            hi = min(horizon_sec, base + end)
            if current is not None and lo <= current[1]:
                current = current[0], max(current[1], hi)
            else:
                if current is not None:
                    yield current
                current = lo, hi
    if current is not None:
        yield current
