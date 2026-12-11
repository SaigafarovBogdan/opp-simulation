"""Unit tests for `pvzsim.model.validator`."""

from __future__ import annotations

import math

import pytest

from pvzsim.model import validator
from pvzsim.model.config import (
    SECONDS_PER_DAY,
    SECONDS_PER_HOUR,
    DistConfig,
    EmployeeConfig,
    FlightSchedule,
    ScenarioConfig,
    ShiftInterval,
)
from pvzsim.model.validator import (
    FlowBalanceSummary,
    RhoInterval,
    ValidationIssue,
    ValidationResult,
    validate_config,
    validate_fields,
)
from pvzsim.runtime.engine import run


def _has_code(issues: list[ValidationIssue], code: str) -> bool:
    return any(issue.code == code for issue in issues)


def _healthy_two_staff_config() -> ScenarioConfig:
    """Return a lightly loaded two-employee config with no overload warnings."""
    cfg = ScenarioConfig.default_ozon()
    cfg.staff.employees = [
        EmployeeConfig(
            emp_id="E1",
            name="Оператор 1",
            shifts=[ShiftInterval(start_sec=9.0 * SECONDS_PER_HOUR, end_sec=21.0 * SECONDS_PER_HOUR)],
        ),
        EmployeeConfig(
            emp_id="E2",
            name="Оператор 2",
            shifts=[ShiftInterval(start_sec=9.0 * SECONDS_PER_HOUR, end_sec=21.0 * SECONDS_PER_HOUR)],
        ),
    ]
    return cfg


def test_default_ozon_passes_without_errors() -> None:
    cfg = ScenarioConfig.default_ozon()
    res = validate_config(cfg)

    assert isinstance(res, ValidationResult)
    assert res.is_valid is True
    assert res.errors == []
    assert len(res.rho_profile) > 0
    assert 0.0 < res.rho_mean < 0.9
    assert isinstance(res.flow_balance, FlowBalanceSummary)
    assert res.flow_balance.daily_orders == pytest.approx(165.0)
    assert res.flow_balance.expected_parcels_per_order == pytest.approx(1.3)
    assert res.flow_balance.daily_parcels == pytest.approx(214.5)
    assert res.flow_balance.expected_little_stock == pytest.approx(
        res.flow_balance.daily_parcels * res.flow_balance.expected_dwell_days
    )
    assert res.flow_balance.expected_little_stock < cfg.logistics.K_s
    assert not _has_code(res.warnings, "A1_SHELF_CAPACITY_LOW")
    assert not _has_code(res.warnings, "A1_THROUGHPUT_IMBALANCE")


def test_healthy_two_staff_config_has_no_warnings() -> None:
    cfg = _healthy_two_staff_config()
    res = validate_config(cfg)

    assert res.is_valid is True
    assert res.has_warnings is False
    assert res.warnings == []
    assert res.sustained_overload_sec == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("mutator", "expected_code"),
    [
        (lambda c: setattr(c.operations.identify, "scv", -0.1), "DIST_INVALID_SCV"),
        (
            lambda c: setattr(
                c.staff.employees[0].shifts[0], "start_sec", 22.0 * SECONDS_PER_HOUR
            ),
            "STAFF_INVALID_SHIFT_INTERVAL",
        ),
        (lambda c: setattr(c.staff, "employees", []), "STAFF_EMPTY_SCHEDULE"),
        (
            lambda c: setattr(
                c.staff,
                "employees",
                [EmployeeConfig(emp_id="E1", name="Empty", shifts=[])],
            ),
            "STAFF_EMPTY_SCHEDULE",
        ),
        (
            lambda c: (
                setattr(c.customer, "p_fitting", 0.2),
                setattr(c.staff, "c_fitting", 0),
            ),
            "STAFF_ZERO_FITTING_ROOMS",
        ),
        (lambda c: setattr(c.logistics, "K_s", 0), "LOGISTICS_INVALID_KS"),
        (
            lambda c: (
                setattr(c.operations.search, "trunc_min", 60.0),
                setattr(c.operations.search, "trunc_max", 20.0),
            ),
            "DIST_TRUNC_ORDER_INVALID",
        ),
    ],
)
def test_mandatory_error_detection(mutator, expected_code: str) -> None:
    cfg = ScenarioConfig.default_ozon()
    mutator(cfg)
    res = validate_config(cfg)

    assert res.is_valid is False
    assert len(res.errors) >= 1
    assert _has_code(res.errors, expected_code)
    assert [issue for issue in validate_fields(cfg) if issue.level == "error"] == res.errors


def test_validate_fields_skips_load_and_flow_diagnostics(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = ScenarioConfig.default_ozon()
    cfg.general.warmup_days = cfg.general.horizon_days
    cfg.staff.class_priorities = {0: 0}

    def unexpected_diagnostics(*args, **kwargs) -> None:
        pytest.fail("Field checks must not compute load or flow estimates")

    monkeypatch.setattr(validator, "_build_rho_profile", unexpected_diagnostics)
    monkeypatch.setattr(validator, "_evaluate_flow_balance_a1", unexpected_diagnostics)
    assert {issue.code for issue in validate_fields(cfg)} == {
        "GENERAL_ZERO_MEASUREMENT_WINDOW",
        "STAFF_MISSING_CLASS_PRIORITY",
    }


@pytest.mark.parametrize(("gamma", "blocked"), [(math.inf, False), (-math.inf, True), (math.nan, True)])
def test_validate_fields_preserves_runtime_gamma_exception(gamma: float, blocked: bool) -> None:
    cfg = ScenarioConfig.default_ozon()
    cfg.customer.balk_gamma = gamma
    cfg.logistics.K_s = 0

    issues = validate_fields(cfg)
    assert _has_code(issues, "CUSTOMER_INVALID_BALK_GAMMA") is blocked
    assert _has_code(issues, "LOGISTICS_INVALID_KS")
    assert _has_code(validate_config(cfg).errors, "CUSTOMER_INVALID_BALK_GAMMA")


def test_engine_preserves_failure_from_flow_diagnostics() -> None:
    cfg = ScenarioConfig.default_ozon()
    cfg.general.mode = "exogenous_A"
    cfg.arrivals.visit_lag_days_pmf = {10**309: 1.0}

    assert not any(issue.level == "error" for issue in validate_fields(cfg))
    with pytest.raises(OverflowError):
        run(cfg)


def test_evening_flight_at_18_triggers_overload_warning() -> None:
    cfg = _healthy_two_staff_config()
    # Single daily flight arriving at 18:00 brings the whole day's ~214.5 parcels
    # right into the evening peak (26 visits/hour -> rho(18..19) > 1 even with c=2).
    cfg.logistics.flights = [
        FlightSchedule(
            flight_id="F_EVENING",
            arrival_sec=18.0 * SECONDS_PER_HOUR,
            cutoff_sec=17.0 * SECONDS_PER_HOUR,
            is_outbound=False,
        )
    ]

    res = validate_config(cfg)
    assert res.is_valid is True
    assert res.has_warnings is True
    assert _has_code(res.warnings, "RHO_OVERLOAD")
    assert res.sustained_overload_sec >= 1800.0

    evening_intervals = [
        iv
        for iv in res.rho_profile
        if iv.start_sec >= 18.0 * SECONDS_PER_HOUR and iv.end_sec <= 19.0 * SECONDS_PER_HOUR
    ]
    assert len(evening_intervals) >= 1
    assert all(iv.rho > 1.0 for iv in evening_intervals)
    assert all(iv.logistics_work_rate > 0.0 for iv in evening_intervals)


def test_a1_shelf_capacity_low_warning() -> None:
    cfg = _healthy_two_staff_config()
    baseline = validate_config(cfg)
    little_stock = baseline.flow_balance.expected_little_stock
    assert little_stock > 100.0

    cfg.logistics.K_s = max(1, int(little_stock) - 50)
    res = validate_config(cfg)

    assert res.is_valid is True
    assert res.has_warnings is True
    assert _has_code(res.warnings, "A1_SHELF_CAPACITY_LOW")


def test_a1_throughput_imbalance_and_rho_mean_high_warnings() -> None:
    cfg = ScenarioConfig.default_ozon()
    # Scale arrival rates up 3x with 1 employee only -> daily inflow > service capacity and rho_mean >= 0.9
    cfg.arrivals.promo_mults = [3.0]
    cfg.staff.employees = [
        EmployeeConfig(
            emp_id="E1",
            name="Solo",
            shifts=[ShiftInterval(start_sec=9.0 * SECONDS_PER_HOUR, end_sec=21.0 * SECONDS_PER_HOUR)],
        )
    ]

    res = validate_config(cfg)
    assert res.is_valid is True
    assert res.rho_mean >= 0.9
    assert res.flow_balance.net_daily_surplus > 0.0
    assert _has_code(res.warnings, "RHO_MEAN_HIGH")
    assert _has_code(res.warnings, "RHO_OVERLOAD")
    assert _has_code(res.warnings, "A1_THROUGHPUT_IMBALANCE")


def test_invalid_sampler_specification_returns_error_without_raising() -> None:
    cfg = ScenarioConfig.default_ozon()
    # H2 requires scv >= 1.0
    cfg.operations.handover = DistConfig(family="h2", mean=20.0, scv=0.4)
    # Zero-mass truncation interval
    cfg.customer.queue_patience = DistConfig(
        family="det", mean=540.0, scv=0.0, trunc_min=10.0, trunc_max=20.0
    )

    res = validate_config(cfg)
    assert res.is_valid is False
    dist_error_fields = {issue.field for issue in res.errors if issue.code == "DIST_SAMPLER_ERROR"}
    assert "operations.handover" in dist_error_fields
    assert "customer.queue_patience" in dist_error_fields
    assert [issue for issue in validate_fields(cfg) if issue.level == "error"] == res.errors


def test_general_and_arrivals_validation_errors() -> None:
    cfg = ScenarioConfig.default_ozon()
    cfg.general.mode = "invalid_mode"
    cfg.general.horizon_days = 2.0
    cfg.general.warmup_days = 5.0
    cfg.arrivals.breaks_sec = [36000.0, 32400.0, 40000.0]  # non-monotonic & length mismatch
    cfg.arrivals.rates_visit_per_sec = [-0.1]
    cfg.arrivals.cox_cv = -1.0
    cfg.arrivals.return_only_share = 1.5
    cfg.arrivals.parcels_per_order_pmf = {1: 0.5, 2: 0.2}  # sum != 1.0
    cfg.arrivals.visit_lag_days_pmf = {-1: 1.0}  # key < 0

    res = validate_config(cfg)
    assert not res.is_valid
    for expected in (
        "GENERAL_INVALID_MODE",
        "GENERAL_WARMUP_EXCEEDS_HORIZON",
        "ARRIVALS_BREAKS_NOT_MONOTONIC",
        "ARRIVALS_VISIT_LENGTH_MISMATCH",
        "ARRIVALS_INVALID_VISIT_RATE",
        "ARRIVALS_INVALID_COX_CV",
        "ARRIVALS_PROB_OUT_OF_RANGE",
        "ARRIVALS_PMF_SUM_NOT_ONE",
        "ARRIVALS_PMF_INVALID_KEY",
    ):
        assert _has_code(res.errors, expected)

    cfg_order = ScenarioConfig.default_ozon()
    cfg_order.arrivals.rates_order_per_sec = [0.001]
    res_order = validate_config(cfg_order)
    assert not res_order.is_valid
    assert _has_code(res_order.errors, "ARRIVALS_ORDER_LENGTH_MISMATCH")


def test_customer_staff_logistics_validation_errors() -> None:
    cfg = ScenarioConfig.default_ozon()
    cfg.customer.K_q = -1
    cfg.customer.balk_gamma = -0.5
    cfg.customer.eta_max_wait_sec = -10.0
    cfg.customer.wait_policy = "bad_wait"
    cfg.customer.partial_policy = "bad_partial"
    cfg.customer.p_refusal = 1.2

    cfg.staff.dispatch_policy = "bad_dispatch"
    cfg.staff.aging_alpha = -0.01
    cfg.staff.class_priorities = {0: 0, 9: 9}
    cfg.staff.employees[0].weekdays = [0, 7]
    cfg.staff.employees[0].shifts[0] = ShiftInterval(
        start_sec=10.0 * SECONDS_PER_HOUR,
        end_sec=8.0 * SECONDS_PER_HOUR,
    )

    cfg.logistics.K_ret = -2
    cfg.logistics.T_store_sec = -1.0
    cfg.logistics.p_cancel = 1.5
    cfg.logistics.k_ovf = 0.8
    cfg.logistics.search_beta = -0.1
    cfg.logistics.overflow_policy = "BAD"
    cfg.logistics.notify_at = "never"
    cfg.logistics.initial_stock_mode = "random"
    cfg.logistics.flights[0].arrival_sec = 90000.0

    res = validate_config(cfg)
    assert not res.is_valid
    for expected in (
        "CUSTOMER_INVALID_KQ",
        "CUSTOMER_INVALID_BALK_GAMMA",
        "CUSTOMER_INVALID_ETA_MAX_WAIT",
        "CUSTOMER_INVALID_WAIT_POLICY",
        "CUSTOMER_INVALID_PARTIAL_POLICY",
        "CUSTOMER_PROB_OUT_OF_RANGE",
        "STAFF_INVALID_DISPATCH_POLICY",
        "STAFF_INVALID_AGING_ALPHA",
        "STAFF_INVALID_CLASS_PRIORITIES",
        "STAFF_INVALID_WEEKDAYS",
        "STAFF_INVALID_SHIFT_INTERVAL",
        "LOGISTICS_INVALID_KRET",
        "LOGISTICS_INVALID_T_STORE",
        "LOGISTICS_INVALID_PCANCEL",
        "LOGISTICS_INVALID_KOVF",
        "LOGISTICS_INVALID_SEARCH_BETA",
        "LOGISTICS_INVALID_OVERFLOW_POLICY",
        "LOGISTICS_INVALID_NOTIFY_AT",
        "LOGISTICS_INVALID_INITIAL_STOCK_MODE",
        "LOGISTICS_INVALID_FLIGHT_TIME",
    ):
        assert _has_code(res.errors, expected)


def test_load_profile_distinguishes_shift_gaps_and_scheduled_breaks() -> None:
    cfg = _healthy_two_staff_config()
    # The PVZ is closed in the gap between shifts from 12:00 to 14:00.
    cfg.staff.employees = [
        EmployeeConfig(
            emp_id="E1",
            name="Split",
            shifts=[
                ShiftInterval(start_sec=9.0 * SECONDS_PER_HOUR, end_sec=12.0 * SECONDS_PER_HOUR),
                ShiftInterval(start_sec=14.0 * SECONDS_PER_HOUR, end_sec=21.0 * SECONDS_PER_HOUR),
            ],
        )
    ]
    res_uncovered = validate_config(cfg)
    assert res_uncovered.is_valid is True
    assert not _has_code(res_uncovered.warnings, "STAFF_ZERO_COVERAGE")
    assert math.isfinite(res_uncovered.rho_max)
    gap = [iv for iv in res_uncovered.rho_profile if 12.0 * SECONDS_PER_HOUR <= iv.start_sec < 14.0 * SECONDS_PER_HOUR]
    assert gap and all(iv.staff_count == iv.total_work_rate == iv.rho == 0.0 for iv in gap)

    cfg_break = _healthy_two_staff_config()
    cfg_break.general.mode = "exogenous_A"
    cfg_break.staff.employees = [
        EmployeeConfig(
            emp_id="E1",
            name="WithBreak",
            shifts=[
                ShiftInterval(
                    start_sec=9.0 * SECONDS_PER_HOUR,
                    end_sec=21.0 * SECONDS_PER_HOUR,
                    break_start_sec=13.0 * SECONDS_PER_HOUR,
                    break_end_sec=13.5 * SECONDS_PER_HOUR,
                )
            ],
        )
    ]
    res_break = validate_config(cfg_break)
    assert res_break.is_valid is True
    assert not _has_code(res_break.warnings, "STAFF_ZERO_COVERAGE")
    intervals = [iv for iv in res_break.rho_profile if 13 * SECONDS_PER_HOUR <= iv.start_sec < 13.5 * SECONDS_PER_HOUR]
    assert intervals and all(iv.staff_count == iv.customer_work_rate == iv.rho == 0.0 for iv in intervals)


def test_weekday_relief_keeps_visit_load_during_a_personal_break() -> None:
    cfg = ScenarioConfig.default_ozon()
    hour = SECONDS_PER_HOUR
    cfg.general.mode = "exogenous_A"
    cfg.arrivals.weekday_mults = [1.0] * 7
    cfg.staff.employees = [
        EmployeeConfig(emp_id="E1", shifts=[ShiftInterval(9 * hour, 21 * hour, 13 * hour, 14 * hour)]),
        EmployeeConfig(emp_id="E2", shifts=[ShiftInterval(9 * hour, 21 * hour)], weekdays=[0]),
    ]
    with_break = validate_config(cfg)
    cfg.staff.employees[0].shifts[0] = ShiftInterval(9 * hour, 21 * hour)
    without_break = validate_config(cfg)

    def at_break(report: ValidationResult) -> RhoInterval:
        return next(iv for iv in report.rho_profile if iv.start_sec <= 13 * hour < iv.end_sec)

    actual, baseline = at_break(with_break), at_break(without_break)
    assert actual.staff_count == pytest.approx(1 / 7)
    assert baseline.customer_work_rate > 0
    assert actual.customer_work_rate == pytest.approx(baseline.customer_work_rate / 7)
    assert with_break.flow_balance.daily_orders < without_break.flow_balance.daily_orders


def test_weekday_schedule_scales_visits_and_staff_in_load_estimate() -> None:
    cfg = ScenarioConfig.default_ozon()
    cfg.general.mode = "exogenous_A"
    cfg.staff.employees = [EmployeeConfig(weekdays=[0, 2, 4])]
    cfg.arrivals.return_only_share = 0.0
    cfg.arrivals.weekday_mults = [1.0, 0.5, 2.0, 0.5, 3.0, 0.5, 0.5]

    res = validate_config(cfg)
    assert res.is_valid
    assert res.flow_balance.daily_orders == pytest.approx(165.0 * 6 / 7)
    assert all(iv.staff_count == pytest.approx(3 / 7) for iv in res.rho_profile)


def test_rho_accounts_for_fitting_lock_and_exogenous_a_mode() -> None:
    cfg_unlocked = _healthy_two_staff_config()
    cfg_unlocked.staff.lock_staff_on_fitting = False
    res_unlocked = validate_config(cfg_unlocked)

    cfg_locked = _healthy_two_staff_config()
    cfg_locked.staff.lock_staff_on_fitting = True
    res_locked = validate_config(cfg_locked)
    assert res_locked.rho_mean > res_unlocked.rho_mean

    cfg_a = _healthy_two_staff_config()
    cfg_a.general.mode = "exogenous_A"
    res_a = validate_config(cfg_a)
    assert res_a.is_valid is True
    assert all(iv.logistics_work_rate == pytest.approx(0.0) for iv in res_a.rho_profile)


def test_validation_result_properties_and_type_checks() -> None:
    issue_err = ValidationIssue(level="error", code="E1", message="err")
    issue_warn = ValidationIssue(level="warning", code="W1", message="warn")
    issue_info = ValidationIssue(level="info", code="I1", message="info")
    fb = FlowBalanceSummary(0.0, 1.0, 0.0, 0.0, 0.0, 10, 0.0, 0.0)
    iv = RhoInterval(0.0, 3600.0, 1.0, 0.2, 0.1, 0.3)
    res = ValidationResult(
        issues=[issue_err, issue_warn, issue_info],
        rho_profile=[iv],
        rho_mean=0.3,
        rho_max=0.3,
        sustained_overload_sec=0.0,
        flow_balance=fb,
    )
    assert res.errors == [issue_err]
    assert res.warnings == [issue_warn]
    assert res.infos == [issue_info]
    assert res.is_valid is False
    assert res.has_warnings is True
    assert iv.duration_sec == pytest.approx(3600.0)
    assert iv.total_work_rate == pytest.approx(0.3)

    with pytest.raises(ValueError):
        ValidationIssue(level="fatal", code="X", message="bad")  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        validate_config("not_a_config")  # type: ignore[arg-type]

    with pytest.raises(TypeError):
        validate_fields("not_a_config")  # type: ignore[arg-type]
