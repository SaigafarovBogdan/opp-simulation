"""Opening windows use shifts, weekday rules, and the simulation horizon."""

from pvzsim.model.config import SECONDS_PER_DAY, EmployeeConfig, ShiftInterval, StaffConfig
from pvzsim.model.schedule import daily_open_windows, employee_shifts_on_day, iter_open_windows


def test_daily_windows_join_overlap_and_handoff_without_filling_gaps() -> None:
    staff = StaffConfig(
        employees=[
            EmployeeConfig(
                emp_id="A",
                weekdays=[0, 2],
                shifts=[ShiftInterval(500, 600), ShiftInterval(100, 250, 130, 150)],
            ),
            EmployeeConfig(emp_id="B", weekdays=[0, 1], shifts=[ShiftInterval(220, 300)]),
            EmployeeConfig(emp_id="C", weekdays=[0], shifts=[ShiftInterval(300, 400)]),
        ]
    )

    assert [shift.start_sec for shift in employee_shifts_on_day(staff.employees[0], 0)] == [100, 500]
    assert daily_open_windows(staff, 0) == [(100, 400), (500, 600)]
    assert daily_open_windows(staff, 1) == [(220, 300)]
    # The sole employee's break does not split planned opening hours.
    assert daily_open_windows(staff, 2) == [(100, 250), (500, 600)]
    assert daily_open_windows(staff, 3) == []
    assert daily_open_windows(staff, 7) == daily_open_windows(staff, 0)


def test_midnight_handoff_is_one_window_and_last_shift_is_clipped() -> None:
    day = SECONDS_PER_DAY
    staff = StaffConfig(
        employees=[
            EmployeeConfig(emp_id="A", weekdays=[0], shifts=[ShiftInterval(day - 10, day)]),
            EmployeeConfig(emp_id="B", weekdays=[1], shifts=[ShiftInterval(0, 20), ShiftInterval(40, 60)]),
        ]
    )

    assert list(iter_open_windows(staff, day - 10)) == []
    assert list(iter_open_windows(staff, day + 45)) == [(day - 10, day + 20), (day + 40, day + 45)]
    assert list(iter_open_windows(staff, 3 * day)) == [(day - 10, day + 20), (day + 40, day + 60)]
