"""Static configuration validator, interval load rho(t), and A1 flow balance."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field as dc_field
from typing import Any, Literal

from pvzsim.core.arrivals import cumulative_intensity
from pvzsim.core.distributions import effective_moments, make_sampler
from pvzsim.model.config import (
    DIST_FAMILIES,
    SECONDS_PER_DAY,
    DistConfig,
    EmployeeConfig,
    FlightSchedule,
    ScenarioConfig,
)

IssueLevel = Literal["error", "warning", "info"]

VALID_ISSUE_LEVELS: frozenset[str] = frozenset({"error", "warning", "info"})
VALID_MODES: frozenset[str] = frozenset({"endogenous_B", "exogenous_A"})
VALID_CLOSE_POLICIES: frozenset[str] = frozenset({"serve_queued", "hard_close"})
VALID_WAIT_POLICIES: frozenset[str] = frozenset({"informed", "uninformed"})
VALID_PARTIAL_POLICIES: frozenset[str] = frozenset({"split_pickup", "wait_all", "leave_all"})
VALID_BREAK_POLICIES: frozenset[str] = frozenset({"ignore", "zero_cap"})
VALID_DISPATCH_POLICIES: frozenset[str] = frozenset(
    {"non_preemptive_steps", "aging", "preemptive_resume"}
)
VALID_OVERFLOW_POLICIES: frozenset[str] = frozenset({"BLOCK", "PARTIAL", "OVERFLOW_ZONE"})
VALID_NOTIFY_AT: frozenset[str] = frozenset({"scan", "shelve"})
VALID_INITIAL_STOCK_MODES: frozenset[str] = frozenset({"empty", "little", "fixed"})

RHO_MEAN_WARN_THRESHOLD: float = 0.9
RHO_OVERLOAD_MIN_DURATION_SEC: float = 1800.0
FLIGHT_PROCESSING_WINDOW_SEC: float = 3600.0
SAME_DAY_DWELL_OFFSET_DAYS: float = 0.25


@dataclass(frozen=True)
class ValidationIssue:
    """Single validation diagnostic produced by `validate_config`."""

    level: IssueLevel
    code: str
    message: str
    field: str = ""
    details: dict[str, Any] = dc_field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.level not in VALID_ISSUE_LEVELS:
            raise ValueError(
                f"ValidationIssue level must be one of {sorted(VALID_ISSUE_LEVELS)}, "
                f"got {self.level!r}"
            )


@dataclass(frozen=True)
class RhoInterval:
    """Piecewise-constant staff utilization estimate over `[start_sec, end_sec)`."""

    start_sec: float
    end_sec: float
    staff_count: float
    customer_work_rate: float
    logistics_work_rate: float
    rho: float

    @property
    def duration_sec(self) -> float:
        return max(0.0, self.end_sec - self.start_sec)

    @property
    def total_work_rate(self) -> float:
        return self.customer_work_rate + self.logistics_work_rate


@dataclass(frozen=True)
class FlowBalanceSummary:
    """Daily parcel inflow, equilibrium Little stock, and capacity balance (criterion A1)."""

    daily_orders: float
    expected_parcels_per_order: float
    daily_parcels: float
    expected_dwell_days: float
    expected_little_stock: float
    shelf_capacity_K_s: int
    daily_service_capacity_parcels: float
    net_daily_surplus: float


@dataclass(frozen=True)
class ValidationResult:
    """Complete validation report for a `ScenarioConfig`."""

    issues: list[ValidationIssue]
    rho_profile: list[RhoInterval]
    rho_mean: float
    rho_max: float
    sustained_overload_sec: float
    flow_balance: FlowBalanceSummary

    @property
    def errors(self) -> list[ValidationIssue]:
        return [issue for issue in self.issues if issue.level == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [issue for issue in self.issues if issue.level == "warning"]

    @property
    def infos(self) -> list[ValidationIssue]:
        return [issue for issue in self.issues if issue.level == "info"]

    @property
    def is_valid(self) -> bool:
        return not self.errors

    @property
    def has_warnings(self) -> bool:
        return bool(self.warnings)


def _is_int(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int)


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _add_issue(
    issues: list[ValidationIssue],
    level: IssueLevel,
    code: str,
    message: str,
    field_name: str = "",
    **details: Any,
) -> None:
    issues.append(
        ValidationIssue(
            level=level,
            code=code,
            message=message,
            field=field_name,
            details=details,
        )
    )


def _validate_general(config: ScenarioConfig, issues: list[ValidationIssue]) -> None:
    gen = config.general
    if gen.mode not in VALID_MODES:
        _add_issue(
            issues,
            "error",
            "GENERAL_INVALID_MODE",
            f"Недопустимый режим модели {gen.mode!r}; ожидается один из {sorted(VALID_MODES)}.",
            "general.mode",
            value=gen.mode,
        )
    if gen.close_policy not in VALID_CLOSE_POLICIES:
        _add_issue(
            issues,
            "error",
            "GENERAL_INVALID_CLOSE_POLICY",
            f"Недопустимая политика закрытия {gen.close_policy!r}; ожидается одна из {sorted(VALID_CLOSE_POLICIES)}.",
            "general.close_policy",
            value=gen.close_policy,
        )
    if not _is_finite_number(gen.horizon_days) or float(gen.horizon_days) <= 0.0:
        _add_issue(
            issues,
            "error",
            "GENERAL_HORIZON_NONPOSITIVE",
            f"Горизонт симуляции horizon_days должен быть > 0, получено {gen.horizon_days!r}.",
            "general.horizon_days",
            value=gen.horizon_days,
        )
    if not _is_finite_number(gen.warmup_days) or float(gen.warmup_days) < 0.0:
        _add_issue(
            issues,
            "error",
            "GENERAL_WARMUP_NEGATIVE",
            f"Период прогрева warmup_days должен быть >= 0, получено {gen.warmup_days!r}.",
            "general.warmup_days",
            value=gen.warmup_days,
        )
    elif (
        _is_finite_number(gen.horizon_days)
        and float(gen.horizon_days) > 0.0
        and float(gen.warmup_days) > float(gen.horizon_days)
    ):
        _add_issue(
            issues,
            "error",
            "GENERAL_WARMUP_EXCEEDS_HORIZON",
            f"warmup_days ({gen.warmup_days}) не может превышать horizon_days ({gen.horizon_days}).",
            "general.warmup_days",
            warmup_days=gen.warmup_days,
            horizon_days=gen.horizon_days,
        )
    elif (
        _is_finite_number(gen.horizon_days)
        and float(gen.horizon_days) > 0.0
        and float(gen.warmup_days) == float(gen.horizon_days)
    ):
        _add_issue(
            issues,
            "info",
            "GENERAL_ZERO_MEASUREMENT_WINDOW",
            "warmup_days равен horizon_days — окно пост-прогревной статистики пустое.",
            "general.warmup_days",
        )

    open_ok = _is_finite_number(gen.open_sec) and 0.0 <= float(gen.open_sec) <= SECONDS_PER_DAY
    close_ok = _is_finite_number(gen.close_sec) and 0.0 <= float(gen.close_sec) <= SECONDS_PER_DAY
    if not open_ok:
        _add_issue(
            issues,
            "error",
            "GENERAL_OPEN_OUT_OF_RANGE",
            f"open_sec должен быть в [0, {SECONDS_PER_DAY}], получено {gen.open_sec!r}.",
            "general.open_sec",
            value=gen.open_sec,
        )
    if not close_ok:
        _add_issue(
            issues,
            "error",
            "GENERAL_CLOSE_OUT_OF_RANGE",
            f"close_sec должен быть в [0, {SECONDS_PER_DAY}], получено {gen.close_sec!r}.",
            "general.close_sec",
            value=gen.close_sec,
        )
    if not gen.round_the_clock and open_ok and close_ok and float(gen.open_sec) >= float(gen.close_sec):
        _add_issue(
            issues,
            "error",
            "GENERAL_OPEN_AFTER_CLOSE",
            f"open_sec ({gen.open_sec}) должен быть строго меньше close_sec ({gen.close_sec}).",
            "general.open_sec",
            open_sec=gen.open_sec,
            close_sec=gen.close_sec,
        )


def _validate_pmf(
    pmf: Mapping[int, float] | Any,
    field_name: str,
    min_key: int,
    issues: list[ValidationIssue],
) -> bool:
    if not isinstance(pmf, Mapping) or len(pmf) == 0:
        _add_issue(
            issues,
            "error",
            "ARRIVALS_PMF_EMPTY",
            f"Дискретное распределение {field_name} должно быть непустым словарём.",
            field_name,
        )
        return False

    valid = True
    prob_sum = 0.0
    for k, p in pmf.items():
        if not _is_int(k) or int(k) < min_key:
            _add_issue(
                issues,
                "error",
                "ARRIVALS_PMF_INVALID_KEY",
                f"Ключ {k!r} в {field_name} должен быть целым числом >= {min_key}.",
                field_name,
                key=k,
            )
            valid = False
        if not _is_finite_number(p) or float(p) < 0.0 or float(p) > 1.0:
            _add_issue(
                issues,
                "error",
                "ARRIVALS_PMF_INVALID_PROB",
                f"Вероятность {p!r} в {field_name} должна быть в [0, 1].",
                field_name,
                key=k,
                prob=p,
            )
            valid = False
        else:
            prob_sum += float(p)

    if valid and (prob_sum <= 0.0 or abs(prob_sum - 1.0) > 1e-6):
        _add_issue(
            issues,
            "error",
            "ARRIVALS_PMF_SUM_NOT_ONE",
            f"Сумма вероятностей в {field_name} равна {prob_sum:.6g}, ожидается 1.0.",
            field_name,
            prob_sum=prob_sum,
        )
        valid = False
    return valid


def _validate_arrivals(
    config: ScenarioConfig,
    issues: list[ValidationIssue],
) -> tuple[bool, bool, bool, bool]:
    """Validate arrivals config and return flags for safe downstream integration."""
    arr = config.arrivals
    breaks_ok = True
    visit_rates_ok = True
    order_rates_ok = True

    if len(arr.breaks_sec) < 2:
        _add_issue(
            issues,
            "error",
            "ARRIVALS_EMPTY_PROFILE",
            "arrivals.breaks_sec должен содержать минимум 2 границы (1 интервал).",
            "arrivals.breaks_sec",
            length=len(arr.breaks_sec),
        )
        breaks_ok = False

    if breaks_ok:
        for idx, b in enumerate(arr.breaks_sec):
            if not _is_finite_number(b) or float(b) < 0.0 or float(b) > SECONDS_PER_DAY:
                _add_issue(
                    issues,
                    "error",
                    "ARRIVALS_BREAKS_OUT_OF_RANGE",
                    f"Граница breaks_sec[{idx}]={b!r} должна быть в [0, {SECONDS_PER_DAY}].",
                    "arrivals.breaks_sec",
                    index=idx,
                    value=b,
                )
                breaks_ok = False
                break

    if breaks_ok:
        for idx in range(len(arr.breaks_sec) - 1):
            b0 = float(arr.breaks_sec[idx])
            b1 = float(arr.breaks_sec[idx + 1])
            if b1 < b0:
                _add_issue(
                    issues,
                    "error",
                    "ARRIVALS_BREAKS_NOT_MONOTONIC",
                    f"arrivals.breaks_sec не монотонен на индексе {idx}: {b0} > {b1}.",
                    "arrivals.breaks_sec",
                    index=idx,
                    left=b0,
                    right=b1,
                )
                breaks_ok = False
                break
            if b1 == b0:
                _add_issue(
                    issues,
                    "warning",
                    "ARRIVALS_ZERO_WIDTH_INTERVAL",
                    f"arrivals.breaks_sec содержит интервал нулевой ширины на индексе {idx} ({b0}).",
                    "arrivals.breaks_sec",
                    index=idx,
                )

    expected_n = max(0, len(arr.breaks_sec) - 1)
    if len(arr.rates_visit_per_sec) != expected_n:
        _add_issue(
            issues,
            "error",
            "ARRIVALS_VISIT_LENGTH_MISMATCH",
            f"Длина rates_visit_per_sec ({len(arr.rates_visit_per_sec)}) должна быть равна len(breaks_sec) - 1 ({expected_n}).",
            "arrivals.rates_visit_per_sec",
        )
        visit_rates_ok = False

    for idx, r in enumerate(arr.rates_visit_per_sec):
        if not _is_finite_number(r) or float(r) < 0.0:
            _add_issue(
                issues,
                "error",
                "ARRIVALS_INVALID_VISIT_RATE",
                f"rates_visit_per_sec[{idx}]={r!r} должна быть конечной и >= 0.",
                "arrivals.rates_visit_per_sec",
                index=idx,
                value=r,
            )
            visit_rates_ok = False

    if len(arr.rates_order_per_sec) != expected_n:
        level: IssueLevel = "error" if config.general.mode == "endogenous_B" else "warning"
        _add_issue(
            issues,
            level,
            "ARRIVALS_ORDER_LENGTH_MISMATCH",
            f"Длина rates_order_per_sec ({len(arr.rates_order_per_sec)}) должна быть равна len(breaks_sec) - 1 ({expected_n}).",
            "arrivals.rates_order_per_sec",
        )
        order_rates_ok = False

    for idx, r in enumerate(arr.rates_order_per_sec):
        if not _is_finite_number(r) or float(r) < 0.0:
            _add_issue(
                issues,
                "error",
                "ARRIVALS_INVALID_ORDER_RATE",
                f"rates_order_per_sec[{idx}]={r!r} должна быть конечной и >= 0.",
                "arrivals.rates_order_per_sec",
                index=idx,
                value=r,
            )
            order_rates_ok = False

    mults_ok = True
    for field_name, mults in (
        ("arrivals.weekday_mults", arr.weekday_mults),
        ("arrivals.promo_mults", arr.promo_mults),
    ):
        if not mults:
            _add_issue(
                issues,
                "error",
                "ARRIVALS_EMPTY_MULTIPLIERS",
                f"{field_name} не может быть пустым.",
                field_name,
            )
            mults_ok = False
        else:
            for idx, m in enumerate(mults):
                if not _is_finite_number(m) or float(m) < 0.0:
                    _add_issue(
                        issues,
                        "error",
                        "ARRIVALS_INVALID_MULTIPLIER",
                        f"{field_name}[{idx}]={m!r} должен быть конечным и >= 0.",
                        field_name,
                        index=idx,
                        value=m,
                    )
                    mults_ok = False
    if arr.weekday_mults and len(arr.weekday_mults) != 7:
        _add_issue(
            issues,
            "warning",
            "ARRIVALS_WEEKDAY_MULTS_LEN",
            f"weekday_mults обычно содержит 7 значений (Пн..Вс), получено {len(arr.weekday_mults)}.",
            "arrivals.weekday_mults",
            length=len(arr.weekday_mults),
        )

    if not _is_finite_number(arr.cox_cv) or float(arr.cox_cv) < 0.0:
        _add_issue(
            issues,
            "error",
            "ARRIVALS_INVALID_COX_CV",
            f"arrivals.cox_cv должен быть конечным и >= 0, получено {arr.cox_cv!r}.",
            "arrivals.cox_cv",
            value=arr.cox_cv,
        )

    for prob_name in ("return_only_share", "p_early_visit", "p_notready"):
        p_val = getattr(arr, prob_name)
        if not _is_finite_number(p_val) or not (0.0 <= float(p_val) <= 1.0):
            _add_issue(
                issues,
                "error",
                "ARRIVALS_PROB_OUT_OF_RANGE",
                f"arrivals.{prob_name}={p_val!r} должен быть в [0, 1].",
                f"arrivals.{prob_name}",
                value=p_val,
            )

    parcels_pmf_ok = _validate_pmf(
        arr.parcels_per_order_pmf, "arrivals.parcels_per_order_pmf", min_key=1, issues=issues
    )
    _validate_pmf(
        arr.visit_lag_days_pmf, "arrivals.visit_lag_days_pmf", min_key=0, issues=issues
    )

    return (
        breaks_ok and visit_rates_ok and mults_ok,
        breaks_ok and order_rates_ok and mults_ok,
        parcels_pmf_ok,
        mults_ok,
    )


def _validate_dist(
    dist: DistConfig,
    field_name: str,
    issues: list[ValidationIssue],
) -> float:
    """Validate one `DistConfig` and return effective mean (or safe fallback)."""
    if not isinstance(dist, DistConfig):
        _add_issue(
            issues,
            "error",
            "DIST_INVALID_TYPE",
            f"{field_name} должен быть экземпляром DistConfig.",
            field_name,
        )
        return 0.0

    basic_ok = True
    if dist.family not in DIST_FAMILIES:
        _add_issue(
            issues,
            "error",
            "DIST_UNKNOWN_FAMILY",
            f"Неизвестное семейство распределения {dist.family!r} в {field_name}.",
            f"{field_name}.family",
            value=dist.family,
        )
        basic_ok = False

    if not _is_finite_number(dist.mean) or float(dist.mean) < 0.0:
        _add_issue(
            issues,
            "error",
            "DIST_INVALID_MEAN",
            f"{field_name}.mean должен быть конечным и >= 0, получено {dist.mean!r}.",
            f"{field_name}.mean",
            value=dist.mean,
        )
        basic_ok = False

    if not _is_finite_number(dist.scv) or float(dist.scv) < 0.0:
        _add_issue(
            issues,
            "error",
            "DIST_INVALID_SCV",
            f"{field_name}.scv должен быть конечным и >= 0, получено {dist.scv!r}.",
            f"{field_name}.scv",
            value=dist.scv,
        )
        basic_ok = False

    if not _is_finite_number(dist.shift) or float(dist.shift) < 0.0:
        _add_issue(
            issues,
            "error",
            "DIST_INVALID_SHIFT",
            f"{field_name}.shift должен быть конечным и >= 0, получено {dist.shift!r}.",
            f"{field_name}.shift",
            value=dist.shift,
        )
        basic_ok = False

    tmin_ok = dist.trunc_min is None or (
        _is_finite_number(dist.trunc_min) and float(dist.trunc_min) >= 0.0
    )
    tmax_ok = dist.trunc_max is None or (
        _is_finite_number(dist.trunc_max) and float(dist.trunc_max) >= 0.0
    )
    if not tmin_ok:
        _add_issue(
            issues,
            "error",
            "DIST_INVALID_TRUNC",
            f"{field_name}.trunc_min должен быть конечным и >= 0, получено {dist.trunc_min!r}.",
            f"{field_name}.trunc_min",
            value=dist.trunc_min,
        )
        basic_ok = False
    if not tmax_ok:
        _add_issue(
            issues,
            "error",
            "DIST_INVALID_TRUNC",
            f"{field_name}.trunc_max должен быть конечным и >= 0, получено {dist.trunc_max!r}.",
            f"{field_name}.trunc_max",
            value=dist.trunc_max,
        )
        basic_ok = False
    if (
        tmin_ok
        and tmax_ok
        and dist.trunc_min is not None
        and dist.trunc_max is not None
        and float(dist.trunc_min) > float(dist.trunc_max)
    ):
        _add_issue(
            issues,
            "error",
            "DIST_TRUNC_ORDER_INVALID",
            f"{field_name}: trunc_min ({dist.trunc_min}) > trunc_max ({dist.trunc_max}).",
            f"{field_name}.trunc_min",
            trunc_min=dist.trunc_min,
            trunc_max=dist.trunc_max,
        )
        basic_ok = False

    if not basic_ok:
        fallback_mean = float(dist.mean) if _is_finite_number(dist.mean) and float(dist.mean) >= 0.0 else 0.0
        fallback_shift = float(dist.shift) if _is_finite_number(dist.shift) and float(dist.shift) >= 0.0 else 0.0
        return fallback_mean + fallback_shift

    try:
        sampler = make_sampler(dist)
        eff_mean, _eff_scv, eff_m2 = effective_moments(dist)
        if not (math.isfinite(eff_mean) and math.isfinite(eff_m2) and eff_mean >= 0.0):
            raise ValueError(f"Non-finite or negative effective moments: mean={eff_mean}, m2={eff_m2}")
        _ = sampler.support_bounds()
        return float(eff_mean)
    except Exception as exc:
        _add_issue(
            issues,
            "error",
            "DIST_SAMPLER_ERROR",
            f"Некорректная спецификация распределения {field_name}: {exc}",
            field_name,
            error=str(exc),
        )
        return float(dist.mean) + float(dist.shift)


def _validate_all_distributions(
    config: ScenarioConfig,
    issues: list[ValidationIssue],
) -> dict[str, float]:
    eff_means: dict[str, float] = {}
    ops = config.operations
    for name in ops._FIELD_NAMES:
        eff_means[name] = _validate_dist(getattr(ops, name), f"operations.{name}", issues)
    _validate_dist(config.customer.queue_patience, "customer.queue_patience", issues)
    _validate_dist(config.customer.delivery_patience, "customer.delivery_patience", issues)
    _validate_dist(config.logistics.delay_dist, "logistics.delay_dist", issues)
    return eff_means


def _validate_customer(config: ScenarioConfig, issues: list[ValidationIssue]) -> None:
    cust = config.customer
    if not _is_int(cust.K_q) or int(cust.K_q) < 0:
        _add_issue(
            issues,
            "error",
            "CUSTOMER_INVALID_KQ",
            f"customer.K_q должен быть целым числом >= 0, получено {cust.K_q!r}.",
            "customer.K_q",
            value=cust.K_q,
        )
    if not _is_finite_number(cust.balk_gamma) or float(cust.balk_gamma) < 0.0:
        _add_issue(
            issues,
            "error",
            "CUSTOMER_INVALID_BALK_GAMMA",
            f"customer.balk_gamma должен быть конечным и >= 0, получено {cust.balk_gamma!r}.",
            "customer.balk_gamma",
            value=cust.balk_gamma,
        )
    if not _is_finite_number(cust.eta_max_wait_sec) or float(cust.eta_max_wait_sec) < 0.0:
        _add_issue(
            issues,
            "error",
            "CUSTOMER_INVALID_ETA_MAX_WAIT",
            f"customer.eta_max_wait_sec должен быть конечным и >= 0, получено {cust.eta_max_wait_sec!r}.",
            "customer.eta_max_wait_sec",
            value=cust.eta_max_wait_sec,
        )
    for prob_name in ("p_fitting", "p_refusal", "p_retry"):
        val = getattr(cust, prob_name)
        if not _is_finite_number(val) or not (0.0 <= float(val) <= 1.0):
            _add_issue(
                issues,
                "error",
                "CUSTOMER_PROB_OUT_OF_RANGE",
                f"customer.{prob_name}={val!r} должен быть в [0, 1].",
                f"customer.{prob_name}",
                value=val,
            )
    if cust.wait_policy not in VALID_WAIT_POLICIES:
        _add_issue(
            issues,
            "error",
            "CUSTOMER_INVALID_WAIT_POLICY",
            f"Недопустимая политика wait_policy {cust.wait_policy!r}; ожидается одна из {sorted(VALID_WAIT_POLICIES)}.",
            "customer.wait_policy",
            value=cust.wait_policy,
        )
    if cust.partial_policy not in VALID_PARTIAL_POLICIES:
        _add_issue(
            issues,
            "error",
            "CUSTOMER_INVALID_PARTIAL_POLICY",
            f"Недопустимая политика partial_policy {cust.partial_policy!r}; ожидается одна из {sorted(VALID_PARTIAL_POLICIES)}.",
            "customer.partial_policy",
            value=cust.partial_policy,
        )


def _validate_staff(config: ScenarioConfig, issues: list[ValidationIssue]) -> None:
    staff = config.staff
    cust = config.customer

    if staff.break_policy not in VALID_BREAK_POLICIES:
        _add_issue(
            issues,
            "error",
            "STAFF_INVALID_BREAK_POLICY",
            f"Недопустимая политика перерывов {staff.break_policy!r}; ожидается одна из {sorted(VALID_BREAK_POLICIES)}.",
            "staff.break_policy",
            value=staff.break_policy,
        )

    if not _is_int(staff.c_fitting) or int(staff.c_fitting) < 0:
        _add_issue(
            issues,
            "error",
            "STAFF_INVALID_CFITTING",
            f"staff.c_fitting должен быть целым числом >= 0, получено {staff.c_fitting!r}.",
            "staff.c_fitting",
            value=staff.c_fitting,
        )
    elif _is_finite_number(cust.p_fitting) and float(cust.p_fitting) > 0.0 and int(staff.c_fitting) <= 0:
        _add_issue(
            issues,
            "error",
            "STAFF_ZERO_FITTING_ROOMS",
            "staff.c_fitting должен быть > 0 при customer.p_fitting > 0.",
            "staff.c_fitting",
            c_fitting=staff.c_fitting,
            p_fitting=cust.p_fitting,
        )

    if not _is_finite_number(staff.aging_alpha) or float(staff.aging_alpha) < 0.0:
        _add_issue(
            issues,
            "error",
            "STAFF_INVALID_AGING_ALPHA",
            f"staff.aging_alpha должен быть конечным и >= 0, получено {staff.aging_alpha!r}.",
            "staff.aging_alpha",
            value=staff.aging_alpha,
        )

    if staff.dispatch_policy not in VALID_DISPATCH_POLICIES:
        _add_issue(
            issues,
            "error",
            "STAFF_INVALID_DISPATCH_POLICY",
            f"Недопустимая политика диспетчера {staff.dispatch_policy!r}; ожидается одна из {sorted(VALID_DISPATCH_POLICIES)}.",
            "staff.dispatch_policy",
            value=staff.dispatch_policy,
        )

    if not isinstance(staff.class_priorities, Mapping):
        _add_issue(
            issues,
            "error",
            "STAFF_INVALID_CLASS_PRIORITIES",
            "staff.class_priorities должен быть словарём {класс: приоритет}.",
            "staff.class_priorities",
        )
    else:
        prio_ok = True
        for k, v in staff.class_priorities.items():
            if not _is_int(k) or not (0 <= int(k) <= 5):
                _add_issue(
                    issues,
                    "error",
                    "STAFF_INVALID_CLASS_PRIORITIES",
                    f"Ключ {k!r} в class_priorities должен быть из диапазона 0..5.",
                    "staff.class_priorities",
                    key=k,
                )
                prio_ok = False
            if isinstance(v, bool) or not _is_finite_number(v):
                _add_issue(
                    issues,
                    "error",
                    "STAFF_INVALID_CLASS_PRIORITIES",
                    f"Значение приоритета {v!r} для класса {k!r} должно быть конечным числом.",
                    "staff.class_priorities",
                    key=k,
                    value=v,
                )
                prio_ok = False
        if prio_ok:
            missing = sorted(set(range(6)) - {int(k) for k in staff.class_priorities})
            if missing:
                _add_issue(
                    issues,
                    "warning",
                    "STAFF_MISSING_CLASS_PRIORITY",
                    f"В class_priorities отсутствуют классы {missing} (будут использованы значения по умолчанию).",
                    "staff.class_priorities",
                    missing=missing,
                )

    if not staff.employees:
        _add_issue(
            issues,
            "error",
            "STAFF_EMPTY_SCHEDULE",
            "Список сотрудников staff.employees не должен быть пустым.",
            "staff.employees",
        )
        return

    seen_ids: set[str] = set()
    has_positive_shift = False
    for emp_idx, emp in enumerate(staff.employees):
        if not str(emp.emp_id).strip():
            _add_issue(
                issues,
                "error",
                "STAFF_INVALID_EMP_ID",
                f"Сотрудник #{emp_idx} имеет пустой emp_id.",
                f"staff.employees[{emp_idx}].emp_id",
            )
        elif emp.emp_id in seen_ids:
            _add_issue(
                issues,
                "warning",
                "STAFF_DUPLICATE_EMP_ID",
                f"Повторяющийся emp_id {emp.emp_id!r} в staff.employees.",
                f"staff.employees[{emp_idx}].emp_id",
                emp_id=emp.emp_id,
            )
        seen_ids.add(emp.emp_id)

        if emp.weekdays is not None:
            if len(emp.weekdays) == 0:
                _add_issue(
                    issues,
                    "warning",
                    "STAFF_EMPTY_WEEKDAYS",
                    f"Сотрудник {emp.emp_id!r} имеет пустой список рабочих дней weekdays=[].",
                    f"staff.employees[{emp_idx}].weekdays",
                )
            for wd in emp.weekdays:
                if not _is_int(wd) or not (0 <= int(wd) <= 6):
                    _add_issue(
                        issues,
                        "error",
                        "STAFF_INVALID_WEEKDAYS",
                        f"День недели {wd!r} у сотрудника {emp.emp_id!r} должен быть целым числом в 0..6.",
                        f"staff.employees[{emp_idx}].weekdays",
                        emp_id=emp.emp_id,
                        weekday=wd,
                    )

        for sh_idx, sh in enumerate(emp.shifts):
            s_ok = _is_finite_number(sh.start_sec)
            e_ok = _is_finite_number(sh.end_sec)
            if (
                not s_ok
                or not e_ok
                or float(sh.start_sec) < 0.0
                or float(sh.end_sec) > SECONDS_PER_DAY
                or float(sh.start_sec) >= float(sh.end_sec)
            ):
                _add_issue(
                    issues,
                    "error",
                    "STAFF_INVALID_SHIFT_INTERVAL",
                    f"Смена #{sh_idx} сотрудника {emp.emp_id!r} ({sh.start_sec}..{sh.end_sec}) должна удовлетворять 0 <= start < end <= {SECONDS_PER_DAY}.",
                    f"staff.employees[{emp_idx}].shifts[{sh_idx}]",
                    emp_id=emp.emp_id,
                    start_sec=sh.start_sec,
                    end_sec=sh.end_sec,
                )
            else:
                if emp.weekdays is None or len(emp.weekdays) > 0:
                    has_positive_shift = True

            b_start = sh.break_start_sec
            b_end = sh.break_end_sec
            if (b_start is None) != (b_end is None):
                _add_issue(
                    issues,
                    "error",
                    "STAFF_INCOMPLETE_BREAK_INTERVAL",
                    f"Перерыв смены #{sh_idx} сотрудника {emp.emp_id!r} должен задавать обе границы или ни одной.",
                    f"staff.employees[{emp_idx}].shifts[{sh_idx}]",
                )
            elif b_start is not None and b_end is not None:
                if (
                    not _is_finite_number(b_start)
                    or not _is_finite_number(b_end)
                    or float(b_start) < 0.0
                    or float(b_end) > SECONDS_PER_DAY
                    or float(b_start) >= float(b_end)
                    or (
                        s_ok
                        and e_ok
                        and (float(b_start) < float(sh.start_sec) or float(b_end) > float(sh.end_sec))
                    )
                ):
                    _add_issue(
                        issues,
                        "error",
                        "STAFF_INVALID_BREAK_INTERVAL",
                        f"Перерыв ({b_start}..{b_end}) смены #{sh_idx} сотрудника {emp.emp_id!r} некорректен или выходит за пределы смены.",
                        f"staff.employees[{emp_idx}].shifts[{sh_idx}]",
                    )

    if not has_positive_shift and not config.general.round_the_clock:
        _add_issue(
            issues,
            "error",
            "STAFF_EMPTY_SCHEDULE",
            "Расписание смен не содержит ни одной смены положительной длительности.",
            "staff.employees",
        )


def _validate_logistics(config: ScenarioConfig, issues: list[ValidationIssue]) -> None:
    log = config.logistics
    if not _is_int(log.K_s) or int(log.K_s) < 1:
        _add_issue(
            issues,
            "error",
            "LOGISTICS_INVALID_KS",
            f"logistics.K_s должен быть целым числом >= 1, получено {log.K_s!r}.",
            "logistics.K_s",
            value=log.K_s,
        )
    if not _is_int(log.K_ret) or int(log.K_ret) < 0:
        _add_issue(
            issues,
            "error",
            "LOGISTICS_INVALID_KRET",
            f"logistics.K_ret должен быть целым числом >= 0, получено {log.K_ret!r}.",
            "logistics.K_ret",
            value=log.K_ret,
        )
    if not _is_finite_number(log.T_store_sec) or float(log.T_store_sec) < 0.0:
        _add_issue(
            issues,
            "error",
            "LOGISTICS_INVALID_T_STORE",
            f"logistics.T_store_sec должен быть конечным и >= 0, получено {log.T_store_sec!r}.",
            "logistics.T_store_sec",
            value=log.T_store_sec,
        )
    if not _is_finite_number(log.p_cancel) or not (0.0 <= float(log.p_cancel) <= 1.0):
        _add_issue(
            issues,
            "error",
            "LOGISTICS_INVALID_PCANCEL",
            f"logistics.p_cancel должен быть в [0, 1], получено {log.p_cancel!r}.",
            "logistics.p_cancel",
            value=log.p_cancel,
        )
    if not _is_finite_number(log.k_ovf) or float(log.k_ovf) < 1.0:
        _add_issue(
            issues,
            "error",
            "LOGISTICS_INVALID_KOVF",
            f"logistics.k_ovf должен быть конечным и >= 1.0, получено {log.k_ovf!r}.",
            "logistics.k_ovf",
            value=log.k_ovf,
        )
    if not _is_finite_number(log.search_beta) or float(log.search_beta) < 0.0:
        _add_issue(
            issues,
            "error",
            "LOGISTICS_INVALID_SEARCH_BETA",
            f"logistics.search_beta должен быть конечным и >= 0, получено {log.search_beta!r}.",
            "logistics.search_beta",
            value=log.search_beta,
        )
    if not _is_finite_number(log.hot_pick_penalty_sec) or float(log.hot_pick_penalty_sec) < 0.0:
        _add_issue(
            issues,
            "error",
            "LOGISTICS_INVALID_HOT_PICK_PENALTY",
            f"logistics.hot_pick_penalty_sec должен быть конечным и >= 0, получено {log.hot_pick_penalty_sec!r}.",
            "logistics.hot_pick_penalty_sec",
            value=log.hot_pick_penalty_sec,
        )
    if log.overflow_policy not in VALID_OVERFLOW_POLICIES:
        _add_issue(
            issues,
            "error",
            "LOGISTICS_INVALID_OVERFLOW_POLICY",
            f"Недопустимая политика переполнения {log.overflow_policy!r}; ожидается одна из {sorted(VALID_OVERFLOW_POLICIES)}.",
            "logistics.overflow_policy",
            value=log.overflow_policy,
        )
    if log.notify_at not in VALID_NOTIFY_AT:
        _add_issue(
            issues,
            "error",
            "LOGISTICS_INVALID_NOTIFY_AT",
            f"Недопустимое значение notify_at {log.notify_at!r}; ожидается одно из {sorted(VALID_NOTIFY_AT)}.",
            "logistics.notify_at",
            value=log.notify_at,
        )
    if log.initial_stock_mode not in VALID_INITIAL_STOCK_MODES:
        _add_issue(
            issues,
            "error",
            "LOGISTICS_INVALID_INITIAL_STOCK_MODE",
            f"Недопустимый режим initial_stock_mode {log.initial_stock_mode!r}; ожидается один из {sorted(VALID_INITIAL_STOCK_MODES)}.",
            "logistics.initial_stock_mode",
            value=log.initial_stock_mode,
        )
    if not _is_int(log.initial_stock_count) or int(log.initial_stock_count) < 0:
        _add_issue(
            issues,
            "error",
            "LOGISTICS_INVALID_INITIAL_STOCK_COUNT",
            f"logistics.initial_stock_count должен быть целым числом >= 0, получено {log.initial_stock_count!r}.",
            "logistics.initial_stock_count",
            value=log.initial_stock_count,
        )
    elif (
        log.initial_stock_mode == "fixed"
        and _is_int(log.K_s)
        and int(log.K_s) >= 1
        and int(log.initial_stock_count) > int(log.K_s)
    ):
        _add_issue(
            issues,
            "warning",
            "LOGISTICS_INITIAL_STOCK_EXCEEDS_KS",
            f"initial_stock_count ({log.initial_stock_count}) превышает ёмкость полок K_s ({log.K_s}).",
            "logistics.initial_stock_count",
        )

    if not _is_finite_number(log.outbound_arrival_sec) or not (
        0.0 <= float(log.outbound_arrival_sec) <= SECONDS_PER_DAY
    ):
        _add_issue(
            issues,
            "error",
            "LOGISTICS_INVALID_OUTBOUND_TIME",
            f"logistics.outbound_arrival_sec={log.outbound_arrival_sec!r} должен быть в [0, {SECONDS_PER_DAY}].",
            "logistics.outbound_arrival_sec",
            value=log.outbound_arrival_sec,
        )

    seen_flights: set[str] = set()
    inbound_count = 0
    for idx, fl in enumerate(log.flights):
        if not str(fl.flight_id).strip():
            _add_issue(
                issues,
                "error",
                "LOGISTICS_INVALID_FLIGHT",
                f"Рейс #{idx} имеет пустой flight_id.",
                f"logistics.flights[{idx}].flight_id",
            )
        elif fl.flight_id in seen_flights:
            _add_issue(
                issues,
                "warning",
                "LOGISTICS_DUPLICATE_FLIGHT_ID",
                f"Повторяющийся flight_id {fl.flight_id!r} в logistics.flights.",
                f"logistics.flights[{idx}].flight_id",
                flight_id=fl.flight_id,
            )
        seen_flights.add(fl.flight_id)

        if not _is_finite_number(fl.arrival_sec) or not (0.0 <= float(fl.arrival_sec) <= SECONDS_PER_DAY):
            _add_issue(
                issues,
                "error",
                "LOGISTICS_INVALID_FLIGHT_TIME",
                f"Рейс {fl.flight_id!r}: arrival_sec={fl.arrival_sec!r} должен быть в [0, {SECONDS_PER_DAY}].",
                f"logistics.flights[{idx}].arrival_sec",
                flight_id=fl.flight_id,
                value=fl.arrival_sec,
            )
        if not _is_finite_number(fl.cutoff_sec) or not (0.0 <= float(fl.cutoff_sec) <= SECONDS_PER_DAY):
            _add_issue(
                issues,
                "error",
                "LOGISTICS_INVALID_FLIGHT_TIME",
                f"Рейс {fl.flight_id!r}: cutoff_sec={fl.cutoff_sec!r} должен быть в [0, {SECONDS_PER_DAY}].",
                f"logistics.flights[{idx}].cutoff_sec",
                flight_id=fl.flight_id,
                value=fl.cutoff_sec,
            )
        if not fl.is_outbound:
            inbound_count += 1

    if config.general.mode == "endogenous_B" and inbound_count == 0:
        _add_issue(
            issues,
            "warning",
            "LOGISTICS_NO_INBOUND_FLIGHTS",
            "В режиме endogenous_B не задано ни одного прямого рейса доставки (is_outbound=False).",
            "logistics.flights",
        )


def _mean_multiplier(mults: Sequence[float], valid: bool) -> float:
    if not valid or not mults:
        return 1.0
    return float(sum(float(x) for x in mults)) / float(len(mults))


def _expected_pmf_value(pmf: Mapping[int, float], valid: bool, default: float) -> float:
    if not valid or not pmf:
        return default
    total_p = sum(max(0.0, float(p)) for p in pmf.values())
    if total_p <= 0.0:
        return default
    return float(sum(float(k) * max(0.0, float(p)) for k, p in pmf.items()) / total_p)


def _expected_dwell_days(
    lag_pmf: Mapping[int, float],
    t_store_days: float,
) -> tuple[float, float]:
    """Return `(expected_dwell_days_capped, raw_expected_lag_days)`."""
    if not isinstance(lag_pmf, Mapping) or not lag_pmf:
        return min(SAME_DAY_DWELL_OFFSET_DAYS, t_store_days), 0.0
    entries: list[tuple[int, float]] = []
    for k, p in lag_pmf.items():
        if _is_int(k) and int(k) >= 0 and _is_finite_number(p) and float(p) >= 0.0:
            entries.append((int(k), float(p)))
    total_p = sum(p for _, p in entries)
    if total_p <= 0.0:
        return min(SAME_DAY_DWELL_OFFSET_DAYS, t_store_days), 0.0

    raw_lag = sum(k * p for k, p in entries) / total_p
    if t_store_days <= 0.0:
        return 0.0, raw_lag

    capped_dwell = 0.0
    for k, p in entries:
        eff_k = SAME_DAY_DWELL_OFFSET_DAYS if k == 0 else float(k)
        capped_dwell += min(eff_k, t_store_days) * (p / total_p)
    return float(capped_dwell), float(raw_lag)


def _integral_on_interval(
    breaks_sec: Sequence[float],
    rates_per_sec: Sequence[float],
    t0: float,
    t1: float,
) -> float:
    if t1 <= t0 or not rates_per_sec or len(breaks_sec) != len(rates_per_sec) + 1:
        return 0.0
    vals = cumulative_intensity(breaks_sec, rates_per_sec, [t0, t1])
    return max(0.0, float(vals[1]) - float(vals[0]))


def _rate_at_time(
    breaks_sec: Sequence[float],
    rates_per_sec: Sequence[float],
    t_mid: float,
) -> float:
    if not rates_per_sec or len(breaks_sec) != len(rates_per_sec) + 1:
        return 0.0
    if t_mid < float(breaks_sec[0]) or t_mid >= float(breaks_sec[-1]):
        return 0.0
    for idx in range(len(rates_per_sec)):
        if float(breaks_sec[idx]) <= t_mid < float(breaks_sec[idx + 1]):
            return float(rates_per_sec[idx])
    return 0.0


def _operational_window(config: ScenarioConfig) -> tuple[float, float]:
    gen = config.general
    if gen.round_the_clock:
        return 0.0, SECONDS_PER_DAY
    if (
        _is_finite_number(gen.open_sec)
        and _is_finite_number(gen.close_sec)
        and 0.0 <= float(gen.open_sec) < float(gen.close_sec) <= SECONDS_PER_DAY
    ):
        return float(gen.open_sec), float(gen.close_sec)
    return 0.0, SECONDS_PER_DAY


def _employee_day_weight(emp: EmployeeConfig) -> float:
    if emp.weekdays is None:
        return 1.0
    valid_days = {int(d) for d in emp.weekdays if _is_int(d) and 0 <= int(d) <= 6}
    return float(len(valid_days)) / 7.0


def _staff_count_at(config: ScenarioConfig, t_mid: float) -> tuple[float, bool]:
    """Return `(effective_staff_count, is_intentional_break_only)` at `t_mid`."""
    if config.general.round_the_clock:
        return float(len(config.staff.employees)), False

    total = 0.0
    on_shift_ignoring_break = False
    break_policy = config.staff.break_policy
    for emp in config.staff.employees:
        weight = _employee_day_weight(emp)
        if weight <= 0.0:
            continue
        active = False
        in_shift_raw = False
        for sh in emp.shifts:
            if not (_is_finite_number(sh.start_sec) and _is_finite_number(sh.end_sec)):
                continue
            s0 = float(sh.start_sec)
            s1 = float(sh.end_sec)
            if not (0.0 <= s0 < s1 <= SECONDS_PER_DAY):
                continue
            if s0 <= t_mid < s1:
                in_shift_raw = True
                on_shift_ignoring_break = True
                on_break = False
                if (
                    break_policy == "zero_cap"
                    and sh.break_start_sec is not None
                    and sh.break_end_sec is not None
                    and _is_finite_number(sh.break_start_sec)
                    and _is_finite_number(sh.break_end_sec)
                ):
                    b0 = float(sh.break_start_sec)
                    b1 = float(sh.break_end_sec)
                    if b0 < b1 and b0 <= t_mid < b1:
                        on_break = True
                if not on_break:
                    active = True
                    break
        if active:
            total += weight
        elif in_shift_raw and break_policy == "zero_cap":
            continue

    intentional_break = (total <= 0.0) and on_shift_ignoring_break and (break_policy == "zero_cap")
    return float(total), intentional_break


def _compute_flight_batches(
    config: ScenarioConfig,
    order_profile_ok: bool,
    e_parcels_per_order: float,
    mult_mean: float,
) -> list[tuple[FlightSchedule, float]]:
    """Compute expected parcel batch size `B_f` for each valid inbound flight."""
    if config.general.mode != "endogenous_B" or not order_profile_ok:
        return []

    inbound = [
        fl
        for fl in config.logistics.flights
        if not fl.is_outbound
        and _is_finite_number(fl.arrival_sec)
        and _is_finite_number(fl.cutoff_sec)
        and 0.0 <= float(fl.arrival_sec) <= SECONDS_PER_DAY
        and 0.0 <= float(fl.cutoff_sec) <= SECONDS_PER_DAY
    ]
    if not inbound:
        return []

    breaks = config.arrivals.breaks_sec
    rates = config.arrivals.rates_order_per_sec
    sorted_flights = sorted(inbound, key=lambda fl: (float(fl.cutoff_sec), float(fl.arrival_sec)))

    batches: list[tuple[FlightSchedule, float]] = []
    if len(sorted_flights) == 1:
        orders = mult_mean * _integral_on_interval(breaks, rates, 0.0, SECONDS_PER_DAY)
        batches.append((sorted_flights[0], orders * e_parcels_per_order))
        return batches

    cutoffs = [float(fl.cutoff_sec) for fl in sorted_flights]
    for idx, fl in enumerate(sorted_flights):
        if idx == 0:
            prev_cut = cutoffs[-1]
            curr_cut = cutoffs[0]
            orders = mult_mean * (
                _integral_on_interval(breaks, rates, prev_cut, SECONDS_PER_DAY)
                + _integral_on_interval(breaks, rates, 0.0, curr_cut)
            )
        else:
            prev_cut = cutoffs[idx - 1]
            curr_cut = cutoffs[idx]
            orders = mult_mean * _integral_on_interval(breaks, rates, prev_cut, curr_cut)
        batches.append((fl, orders * e_parcels_per_order))
    return batches


def _resolve_processing_window(
    arrival_sec: float,
    day_start: float,
    day_end: float,
    window_sec: float = FLIGHT_PROCESSING_WINDOW_SEC,
) -> tuple[float, float] | None:
    if day_end <= day_start:
        return None
    if arrival_sec < day_start or arrival_sec >= day_end:
        w_start = day_start
    else:
        w_start = float(arrival_sec)
    w_end = min(day_end, w_start + window_sec)
    if w_end <= w_start:
        return None
    return w_start, w_end


def _compute_customer_work_per_visit(
    config: ScenarioConfig,
    eff_means: Mapping[str, float],
) -> tuple[float, float]:
    """Return `(expected_work_per_visit, expected_work_per_pickup_visit)` in seconds."""
    e_id = eff_means.get("identify", 0.0)
    e_search = eff_means.get("search", 0.0)
    e_handover = eff_means.get("handover", 0.0)
    e_fit = eff_means.get("fitting", 0.0)
    e_ret = eff_means.get("return_process", 0.0)

    r_ret = (
        min(1.0, max(0.0, float(config.arrivals.return_only_share)))
        if _is_finite_number(config.arrivals.return_only_share)
        else 0.0
    )
    p_fit = (
        min(1.0, max(0.0, float(config.customer.p_fitting)))
        if _is_finite_number(config.customer.p_fitting)
        else 0.0
    )
    p_ref = (
        min(1.0, max(0.0, float(config.customer.p_refusal)))
        if _is_finite_number(config.customer.p_refusal)
        else 0.0
    )
    p_nr = (
        min(1.0, max(0.0, float(config.arrivals.p_notready)))
        if (config.general.mode == "exogenous_A" and _is_finite_number(config.arrivals.p_notready))
        else 0.0
    )

    final_work = (1.0 - p_ref) * e_handover + p_ref * e_ret
    fitting_lock_work = (p_fit * e_fit) if config.staff.lock_staff_on_fitting else 0.0
    ready_pickup_work = e_id + e_search + final_work + fitting_lock_work
    pickup_work = p_nr * e_id + (1.0 - p_nr) * ready_pickup_work
    return_work = e_id + e_ret

    visit_work = r_ret * return_work + (1.0 - r_ret) * pickup_work
    return float(visit_work), float(ready_pickup_work)


def _merge_breakpoints(points: Sequence[float], day_start: float, day_end: float) -> list[float]:
    clipped = [day_start, day_end]
    for p in points:
        if _is_finite_number(p):
            pf = float(p)
            if day_start < pf < day_end:
                clipped.append(pf)
    clipped.sort()
    merged: list[float] = []
    for p in clipped:
        if not merged or abs(p - merged[-1]) > 1e-7:
            merged.append(p)
    if len(merged) >= 2 and abs(merged[-1] - day_end) <= 1e-7:
        merged[-1] = day_end
    return merged


def _build_rho_profile(
    config: ScenarioConfig,
    eff_means: Mapping[str, float],
    visit_profile_ok: bool,
    order_profile_ok: bool,
    e_parcels_per_order: float,
    mult_mean: float,
    issues: list[ValidationIssue],
) -> tuple[list[RhoInterval], float, float, float]:
    day_start, day_end = _operational_window(config)
    raw_points: list[float] = []

    if visit_profile_ok:
        raw_points.extend(float(b) for b in config.arrivals.breaks_sec)
    if not config.general.round_the_clock:
        for emp in config.staff.employees:
            for sh in emp.shifts:
                if _is_finite_number(sh.start_sec) and _is_finite_number(sh.end_sec):
                    raw_points.extend((float(sh.start_sec), float(sh.end_sec)))
                if (
                    config.staff.break_policy == "zero_cap"
                    and sh.break_start_sec is not None
                    and sh.break_end_sec is not None
                    and _is_finite_number(sh.break_start_sec)
                    and _is_finite_number(sh.break_end_sec)
                ):
                    raw_points.extend((float(sh.break_start_sec), float(sh.break_end_sec)))

    logistics_windows: list[tuple[float, float, float]] = []
    batches = _compute_flight_batches(config, order_profile_ok, e_parcels_per_order, mult_mean)
    e_unload = eff_means.get("unload", 0.0)
    e_scan = eff_means.get("scan", 0.0)
    e_shelve = eff_means.get("shelve", 0.0)
    e_outbound = eff_means.get("outbound_prep", 0.0)

    for fl, batch_parcels in batches:
        if batch_parcels <= 0.0:
            continue
        win = _resolve_processing_window(float(fl.arrival_sec), day_start, day_end)
        if win is None:
            continue
        w0, w1 = win
        work_sec = e_unload + batch_parcels * (e_scan + e_shelve)
        logistics_windows.append((w0, w1, work_sec / (w1 - w0)))
        raw_points.extend((w0, w1))

    daily_orders_raw = (
        mult_mean * _integral_on_interval(config.arrivals.breaks_sec, config.arrivals.rates_order_per_sec, 0.0, SECONDS_PER_DAY)
        if order_profile_ok
        else 0.0
    )
    if config.general.mode == "endogenous_B" and daily_orders_raw > 0.0 and e_outbound > 0.0:
        outbound_times: list[float] = []
        if _is_finite_number(config.logistics.outbound_arrival_sec):
            outbound_times.append(float(config.logistics.outbound_arrival_sec))
        for fl in config.logistics.flights:
            if fl.is_outbound and _is_finite_number(fl.arrival_sec):
                t_ob = float(fl.arrival_sec)
                if all(abs(t_ob - existing) > 1e-6 for existing in outbound_times):
                    outbound_times.append(t_ob)
        for t_ob in outbound_times:
            win = _resolve_processing_window(t_ob, day_start, day_end)
            if win is not None:
                w0, w1 = win
                logistics_windows.append((w0, w1, e_outbound / (w1 - w0)))
                raw_points.extend((w0, w1))

    breaks = _merge_breakpoints(raw_points, day_start, day_end)
    work_per_visit, _ = _compute_customer_work_per_visit(config, eff_means)

    rho_profile: list[RhoInterval] = []
    uncovered_windows: list[tuple[float, float]] = []
    has_any_staff_schedule = bool(config.staff.employees) and (
        config.general.round_the_clock
        or any(
            _is_finite_number(sh.start_sec)
            and _is_finite_number(sh.end_sec)
            and 0.0 <= float(sh.start_sec) < float(sh.end_sec) <= SECONDS_PER_DAY
            for emp in config.staff.employees
            for sh in emp.shifts
        )
    )

    for idx in range(len(breaks) - 1):
        t0 = breaks[idx]
        t1 = breaks[idx + 1]
        if t1 - t0 <= 1e-6:
            continue
        t_mid = 0.5 * (t0 + t1)
        staff_cnt, intentional_break = _staff_count_at(config, t_mid)
        if staff_cnt <= 0.0 and not intentional_break and has_any_staff_schedule and not config.general.round_the_clock:
            uncovered_windows.append((t0, t1))

        if visit_profile_ok:
            lambda_v = mult_mean * _rate_at_time(
                config.arrivals.breaks_sec, config.arrivals.rates_visit_per_sec, t_mid
            )
        else:
            lambda_v = 0.0
        cust_rate = lambda_v * work_per_visit

        log_rate = 0.0
        for w0, w1, rate in logistics_windows:
            if w0 <= t_mid < w1:
                log_rate += rate

        total_rate = cust_rate + log_rate
        if staff_cnt > 0.0:
            rho = total_rate / staff_cnt
        elif total_rate > 0.0:
            rho = math.inf
        else:
            rho = 0.0

        rho_profile.append(
            RhoInterval(
                start_sec=t0,
                end_sec=t1,
                staff_count=staff_cnt,
                customer_work_rate=cust_rate,
                logistics_work_rate=log_rate,
                rho=rho,
            )
        )

    if uncovered_windows and config.staff.break_policy != "zero_cap":
        _add_issue(
            issues,
            "warning",
            "STAFF_ZERO_COVERAGE",
            "В рабочие часы ПВЗ есть интервалы без персонала (c(t) == 0).",
            "staff.employees",
            uncovered_intervals=[(round(a, 1), round(b, 1)) for a, b in uncovered_windows],
        )
    elif uncovered_windows and config.staff.break_policy == "zero_cap":
        _add_issue(
            issues,
            "warning",
            "STAFF_ZERO_COVERAGE",
            "В рабочие часы ПВЗ (вне перерывов) есть интервалы с c(t) == 0.",
            "staff.employees",
            uncovered_intervals=[(round(a, 1), round(b, 1)) for a, b in uncovered_windows],
        )

    total_dur = sum(iv.duration_sec for iv in rho_profile)
    sustained_overload_sec = sum(iv.duration_sec for iv in rho_profile if iv.rho > 1.0)
    rho_max = max((iv.rho for iv in rho_profile), default=0.0)
    if any(math.isinf(iv.rho) and iv.duration_sec > 0.0 for iv in rho_profile):
        rho_mean = math.inf
    elif total_dur > 0.0:
        rho_mean = sum(iv.rho * iv.duration_sec for iv in rho_profile) / total_dur
    else:
        rho_mean = 0.0

    if rho_mean >= RHO_MEAN_WARN_THRESHOLD:
        _add_issue(
            issues,
            "warning",
            "RHO_MEAN_HIGH",
            f"Средняя загрузка персонала rho_mean={rho_mean:.3f} >= {RHO_MEAN_WARN_THRESHOLD}.",
            "staff.employees",
            rho_mean=rho_mean,
            threshold=RHO_MEAN_WARN_THRESHOLD,
        )

    if sustained_overload_sec >= RHO_OVERLOAD_MIN_DURATION_SEC:
        _add_issue(
            issues,
            "warning",
            "RHO_OVERLOAD",
            f"Затяжная перегрузка персонала: суммарно {sustained_overload_sec:.0f} с с rho(t) > 1.0 (max rho={rho_max:.2f}).",
            "staff.employees",
            sustained_overload_sec=sustained_overload_sec,
            rho_max=rho_max,
        )
    elif sustained_overload_sec > 0.0:
        _add_issue(
            issues,
            "info",
            "RHO_SHORT_PEAK",
            f"Кратковременный пик rho(t) > 1.0 длительностью {sustained_overload_sec:.0f} с.",
            "staff.employees",
            sustained_overload_sec=sustained_overload_sec,
            rho_max=rho_max,
        )

    return rho_profile, float(rho_mean), float(rho_max), float(sustained_overload_sec)


def _evaluate_flow_balance_a1(
    config: ScenarioConfig,
    eff_means: Mapping[str, float],
    rho_profile: Sequence[RhoInterval],
    visit_profile_ok: bool,
    order_profile_ok: bool,
    e_parcels_per_order: float,
    mult_mean: float,
    issues: list[ValidationIssue],
) -> FlowBalanceSummary:
    daily_visits = (
        mult_mean * _integral_on_interval(
            config.arrivals.breaks_sec, config.arrivals.rates_visit_per_sec, 0.0, SECONDS_PER_DAY
        )
        if visit_profile_ok
        else 0.0
    )
    r_ret = (
        min(1.0, max(0.0, float(config.arrivals.return_only_share)))
        if _is_finite_number(config.arrivals.return_only_share)
        else 0.0
    )

    if config.general.mode == "endogenous_B":
        daily_orders = (
            mult_mean * _integral_on_interval(
                config.arrivals.breaks_sec, config.arrivals.rates_order_per_sec, 0.0, SECONDS_PER_DAY
            )
            if order_profile_ok
            else 0.0
        )
    else:
        daily_orders = daily_visits * (1.0 - r_ret)

    daily_parcels = float(daily_orders) * float(e_parcels_per_order)
    t_store_days = (
        max(0.0, float(config.logistics.T_store_sec)) / SECONDS_PER_DAY
        if _is_finite_number(config.logistics.T_store_sec)
        else 0.0
    )
    dwell_days, raw_lag_days = _expected_dwell_days(config.arrivals.visit_lag_days_pmf, t_store_days)
    expected_little_stock = daily_parcels * dwell_days

    k_s = int(config.logistics.K_s) if _is_int(config.logistics.K_s) else 0
    daily_staff_sec = sum(iv.staff_count * iv.duration_sec for iv in rho_profile)

    _, ready_pickup_work = _compute_customer_work_per_visit(config, eff_means)
    e_id = eff_means.get("identify", 0.0)
    e_ret = eff_means.get("return_process", 0.0)
    e_unload = eff_means.get("unload", 0.0)
    e_scan = eff_means.get("scan", 0.0)
    e_shelve = eff_means.get("shelve", 0.0)
    e_outbound = eff_means.get("outbound_prep", 0.0)

    n_inbound = sum(1 for fl in config.logistics.flights if not fl.is_outbound)
    fixed_log_sec = (
        (n_inbound * e_unload + e_outbound)
        if (config.general.mode == "endogenous_B" and daily_orders > 0.0)
        else 0.0
    )
    return_only_sec = daily_visits * r_ret * (e_id + e_ret)
    available_staff_sec = max(0.0, daily_staff_sec - fixed_log_sec - return_only_sec)

    log_work_per_parcel = (e_scan + e_shelve) if config.general.mode == "endogenous_B" else 0.0
    cust_work_per_parcel = ready_pickup_work / max(e_parcels_per_order, 1e-9)
    total_work_per_parcel = log_work_per_parcel + cust_work_per_parcel

    if total_work_per_parcel > 0.0:
        daily_service_capacity_parcels = available_staff_sec / total_work_per_parcel
    elif available_staff_sec > 0.0:
        daily_service_capacity_parcels = math.inf
    else:
        daily_service_capacity_parcels = 0.0

    # Net daily parcel surplus over service capacity (> 0 indicates backlog/stock growth).
    if math.isinf(daily_service_capacity_parcels):
        net_daily_surplus = -math.inf if daily_parcels >= 0.0 else 0.0
    else:
        net_daily_surplus = daily_parcels - daily_service_capacity_parcels

    if config.general.mode == "endogenous_B":
        if k_s >= 1 and expected_little_stock > float(k_s):
            _add_issue(
                issues,
                "warning",
                "A1_SHELF_CAPACITY_LOW",
                f"Равновесный запас по Литтлу ({expected_little_stock:.1f} посылок) превышает ёмкость полок K_s={k_s}.",
                "logistics.K_s",
                expected_little_stock=expected_little_stock,
                shelf_capacity_K_s=k_s,
            )
        elif k_s >= 1 and expected_little_stock > 0.85 * float(k_s):
            _add_issue(
                issues,
                "info",
                "A1_SHELF_UTILIZATION_HIGH",
                f"Ожидаемая заполненность полок близка к пределу: {expected_little_stock:.1f} / {k_s} ({100.0 * expected_little_stock / k_s:.1f}%).",
                "logistics.K_s",
                expected_little_stock=expected_little_stock,
                shelf_capacity_K_s=k_s,
            )

        if t_store_days > 0.0 and raw_lag_days > t_store_days and daily_parcels > 0.0:
            _add_issue(
                issues,
                "warning",
                "A1_EXPIRY_RISK",
                f"Средний лаг визита ({raw_lag_days:.2f} сут) превышает срок хранения T_store ({t_store_days:.2f} сут).",
                "logistics.T_store_sec",
                raw_lag_days=raw_lag_days,
                T_store_days=t_store_days,
            )

        if (daily_orders == 0.0) != (daily_visits == 0.0):
            _add_issue(
                issues,
                "warning",
                "A1_FLOW_MISMATCH",
                f"Несогласованность потоков заказов ({daily_orders:.1f}/сут) и визитов ({daily_visits:.1f}/сут) в endogenous_B.",
                "arrivals",
                daily_orders=daily_orders,
                daily_visits=daily_visits,
            )

    if daily_parcels > 0.0 and (
        daily_service_capacity_parcels <= 0.0 or daily_parcels > daily_service_capacity_parcels
    ):
        _add_issue(
            issues,
            "warning",
            "A1_THROUGHPUT_IMBALANCE",
            f"Суточный приток посылок ({daily_parcels:.1f}/сут) превышает суточную пропускную способность ({daily_service_capacity_parcels:.1f}/сут).",
            "staff.employees",
            daily_parcels=daily_parcels,
            daily_service_capacity_parcels=daily_service_capacity_parcels,
            net_daily_surplus=net_daily_surplus,
        )

    return FlowBalanceSummary(
        daily_orders=float(daily_orders),
        expected_parcels_per_order=float(e_parcels_per_order),
        daily_parcels=float(daily_parcels),
        expected_dwell_days=float(dwell_days),
        expected_little_stock=float(expected_little_stock),
        shelf_capacity_K_s=k_s,
        daily_service_capacity_parcels=float(daily_service_capacity_parcels),
        net_daily_surplus=float(net_daily_surplus),
    )


def validate_config(config: ScenarioConfig) -> ValidationResult:
    """Run static checks, interval utilization rho(t), and A1 flow balance on `ScenarioConfig`."""
    if not isinstance(config, ScenarioConfig):
        raise TypeError(f"config must be ScenarioConfig, got {type(config).__name__}")

    issues: list[ValidationIssue] = []

    _validate_general(config, issues)
    visit_profile_ok, order_profile_ok, parcels_pmf_ok, mults_ok = _validate_arrivals(
        config, issues
    )
    eff_means = _validate_all_distributions(config, issues)
    _validate_customer(config, issues)
    _validate_staff(config, issues)
    _validate_logistics(config, issues)

    e_parcels_per_order = _expected_pmf_value(
        config.arrivals.parcels_per_order_pmf, parcels_pmf_ok, default=1.0
    )
    mult_mean = _mean_multiplier(config.arrivals.weekday_mults, mults_ok) * _mean_multiplier(
        config.arrivals.promo_mults, mults_ok
    )

    rho_profile, rho_mean, rho_max, sustained_overload_sec = _build_rho_profile(
        config,
        eff_means=eff_means,
        visit_profile_ok=visit_profile_ok,
        order_profile_ok=order_profile_ok,
        e_parcels_per_order=e_parcels_per_order,
        mult_mean=mult_mean,
        issues=issues,
    )

    flow_balance = _evaluate_flow_balance_a1(
        config,
        eff_means=eff_means,
        rho_profile=rho_profile,
        visit_profile_ok=visit_profile_ok,
        order_profile_ok=order_profile_ok,
        e_parcels_per_order=e_parcels_per_order,
        mult_mean=mult_mean,
        issues=issues,
    )

    return ValidationResult(
        issues=issues,
        rho_profile=rho_profile,
        rho_mean=rho_mean,
        rho_max=rho_max,
        sustained_overload_sec=sustained_overload_sec,
        flow_balance=flow_balance,
    )


__all__ = [
    "FLIGHT_PROCESSING_WINDOW_SEC",
    "RHO_MEAN_WARN_THRESHOLD",
    "RHO_OVERLOAD_MIN_DURATION_SEC",
    "FlowBalanceSummary",
    "IssueLevel",
    "RhoInterval",
    "ValidationIssue",
    "ValidationResult",
    "validate_config",
]
