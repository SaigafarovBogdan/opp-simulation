"""Experiments and benchmark validation tab for the `pvzsim` Tkinter GUI (Stage 13)."""

from __future__ import annotations

import copy
import math
import queue
import threading
import time
import tkinter as tk
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np
from scipy import integrate
import simpy

from pvzsim.core.arrivals import nhpp_by_inversion
from pvzsim.core.distributions import make_sampler
from pvzsim.core.rng import make_rng
from pvzsim.core.stats import (
    BUSY_EMPLOYEE_STATES,
    ConfidenceInterval,
    RunResult,
    SUMMARY_KPI_NAMES,
    TimeWeightedAccumulator,
)
from pvzsim.experiments.analysis import (
    DEFAULT_ANALYSIS_METRICS,
    FactorSpec,
    Grid2DResult,
    LHSPRCCResult,
    OAT1DResult,
    SobolResult,
    TornadoResult,
    export_rows_to_csv,
    run_grid_2d,
    run_lhs_prcc,
    run_oat_1d,
    run_sobol,
    run_tornado,
)
from pvzsim.experiments.benchmarks import (
    KolmogorovODEResult,
    arrivals_to_breaks,
    compute_trace_bucket_metrics,
    solve_cobham,
    solve_erlang_a,
    solve_kleinrock_aging,
    solve_kolmogorov_ode,
    solve_mg1,
    solve_mm1,
    solve_mmc,
    solve_mmck,
    solve_mt_g_infinity,
    solve_preemptive_resume,
    staff_schedule_to_breaks,
    student_t_ci,
)
from pvzsim.experiments.runner import (
    PairedCRNResult,
    RunCancelledError,
    ScenarioResult,
    run_paired_crn,
    run_replications,
    run_until_converged,
)
from pvzsim.experiments.scenarios import build_scenario, list_scenarios
from pvzsim.model.config import (
    SECONDS_PER_DAY,
    SECONDS_PER_HOUR,
    DistConfig,
    EmployeeConfig,
    ScenarioConfig,
    ShiftInterval,
    StaffConfig,
)
from pvzsim.model.entities import Step, Task
from pvzsim.model.staff import StaffPool
from pvzsim.runtime.engine import run as engine_run

CURRENT_CONFIG_CHOICE: str = "<Текущая конфигурация>"

EXPERIMENT_PLANS: tuple[tuple[str, str], ...] = (
    ("single", "Одиночный сценарий"),
    ("paired_crn", "Сценарии и парное CRN-сравнение"),
    ("oat", "OAT: 1D-кривая и торнадо ±20%"),
    ("grid_2d", "2D Grid (тепловая карта)"),
    ("sensitivity", "LHS + PRCC / Sobol"),
)

PLAN_CODE_BY_LABEL: dict[str, str] = {label: code for code, label in EXPERIMENT_PLANS}
PLAN_LABEL_BY_CODE: dict[str, str] = dict(EXPERIMENT_PLANS)

METRIC_LABELS: dict[str, str] = {
    "sl": "SL(τ) — уровень сервиса",
    "sl_served": "SL_served(τ)",
    "wq1_mean": "W_q^(1), среднее (сек)",
    "wq2_mean": "W_q^(2), среднее (сек)",
    "service_total_mean": "S_total, среднее (сек)",
    "t_sys_mean": "T_sys, среднее (сек)",
    "w_deliv_mean": "W_deliv, среднее (сек)",
    "p_balk": "P_balk (отказ на входе)",
    "p_renege": "P_renege (уход из очереди)",
    "p_lost": "P_lost (суммарные потери)",
    "instant_fill_rate_visit": "Instant fill rate (визиты)",
    "instant_fill_rate_parcel": "Instant fill rate (посылки)",
    "lq_mean": "L_q, средняя очередь",
    "staff_utilization": "Занятость персонала U",
    "shelf_mean": "Средний запас I(t)",
    "shelf_fill_ratio": "Заполнение полок I/K_s",
    "dock_to_ready_mean": "Dock-to-ready (сек)",
    "dock_to_stock_mean": "Dock-to-stock (сек)",
    "overtime_sec": "Переработка (сек)",
    "economic_cost_C": "Экономич. критерий C",
}

DEFAULT_FACTORS: tuple[FactorSpec, ...] = (
    FactorSpec(
        "rate_multiplier",
        "Множитель потока (λ)",
        0.6,
        1.8,
        path="arrivals.rate_multiplier",
        baseline=1.0,
    ),
    FactorSpec(
        "K_s",
        "Ёмкость полок (K_s)",
        120.0,
        500.0,
        path="logistics.K_s",
        baseline=350.0,
    ),
    FactorSpec(
        "T_store_days",
        "Срок хранения (сут)",
        2.0,
        14.0,
        path="logistics.T_store_days",
        baseline=7.0,
    ),
    FactorSpec(
        "search_mean",
        "Время поиска (сек)",
        15.0,
        60.0,
        path="operations.search.mean",
        baseline=30.0,
    ),
    FactorSpec(
        "identify_mean",
        "Идентификация (сек)",
        6.0,
        24.0,
        path="operations.identify.mean",
        baseline=12.0,
    ),
    FactorSpec(
        "handover_mean",
        "Выдача (сек)",
        10.0,
        40.0,
        path="operations.handover.mean",
        baseline=20.0,
    ),
    FactorSpec(
        "K_q",
        "Вместимость очереди (K_q)",
        4.0,
        24.0,
        path="customer.K_q",
        baseline=12.0,
    ),
    FactorSpec(
        "p_fitting",
        "Доля примерки (p_fitting)",
        0.05,
        0.45,
        path="customer.p_fitting",
        baseline=0.18,
    ),
    FactorSpec(
        "p_refusal",
        "Доля отказов (p_refusal)",
        0.01,
        0.20,
        path="customer.p_refusal",
        baseline=0.06,
    ),
    FactorSpec(
        "c_fitting",
        "Число примерочных (c_fitting)",
        1.0,
        5.0,
        path="staff.c_fitting",
        baseline=2.0,
    ),
)

FACTOR_BY_NAME: dict[str, FactorSpec] = {f.name: f for f in DEFAULT_FACTORS}

ALL_BENCHMARK_NAMES: tuple[str, ...] = (
    "M/M/1",
    "M/M/c",
    "M/M/c/K",
    "M/G/1",
    "Erlang-A",
    "Cobham",
    "Preemptive-Resume",
    "Kleinrock",
    "M_t/G/inf",
    "Kolmogorov_ODE",
)

_BENCHMARK_ALIASES: dict[str, str] = {
    "mm1": "M/M/1",
    "m/m/1": "M/M/1",
    "mmc": "M/M/c",
    "m/m/c": "M/M/c",
    "mmck": "M/M/c/K",
    "m/m/c/k": "M/M/c/K",
    "mg1": "M/G/1",
    "m/g/1": "M/G/1",
    "erlang-a": "Erlang-A",
    "erlang_a": "Erlang-A",
    "cobham": "Cobham",
    "preemptive-resume": "Preemptive-Resume",
    "preemptive_resume": "Preemptive-Resume",
    "kleinrock": "Kleinrock",
    "m_t/g/inf": "M_t/G/inf",
    "m_t/g/∞": "M_t/G/inf",
    "mtg_inf": "M_t/G/inf",
    "kolmogorov_ode": "Kolmogorov_ODE",
    "kolmogorov": "Kolmogorov_ODE",
    "ode": "Kolmogorov_ODE",
    "m_t/m/c(t)/k": "Kolmogorov_ODE",
}

_STAFF_STATE_LABELS: dict[str, str] = {
    "SERVING_SESSION": "Обслуживание",
    "RECEIVING_SHIPMENT": "Приёмка рейса",
    "SHELVING": "Раскладка",
    "PREPARING_RETURNS": "Возвраты",
    "ADMIN": "Админ",
    "IDLE": "Ожидание (IDLE)",
    "ON_BREAK": "Перерыв",
    "SUSPENDED": "Прерван",
}


# ---------------------------------------------------------------------------
# Parsing & formatting helpers
# ---------------------------------------------------------------------------


def _parse_int(raw: str, label: str, *, min_val: int = 0) -> int:
    text = raw.strip()
    if not text:
        raise ValueError(f"Поле «{label}» не должно быть пустым.")
    try:
        val = int(text)
    except ValueError as exc:
        raise ValueError(f"Поле «{label}»: ожидается целое число, получено {raw!r}.") from exc
    if val < min_val:
        raise ValueError(f"Поле «{label}» должно быть >= {min_val}, получено {val}.")
    return val


def _parse_float(raw: str, label: str, *, min_val: float | None = None) -> float:
    text = raw.strip().replace(",", ".")
    if not text:
        raise ValueError(f"Поле «{label}» не должно быть пустым.")
    try:
        val = float(text)
    except ValueError as exc:
        raise ValueError(f"Поле «{label}»: ожидается число, получено {raw!r}.") from exc
    if not math.isfinite(val):
        raise ValueError(f"Поле «{label}» должно быть конечным числом.")
    if min_val is not None and val < min_val:
        raise ValueError(f"Поле «{label}» должно быть >= {min_val}, получено {val}.")
    return val


def _parse_grid_values(raw: str, label: str) -> list[float]:
    parts = [p.strip().replace(",", ".") for p in raw.replace(";", ",").split(",")]
    vals: list[float] = []
    for p in parts:
        if not p:
            continue
        try:
            v = float(p)
        except ValueError as exc:
            raise ValueError(f"Сетка «{label}»: некорректное число {p!r}.") from exc
        if not math.isfinite(v):
            raise ValueError(f"Сетка «{label}»: значения должны быть конечными.")
        vals.append(v)
    if not vals:
        raise ValueError(f"Сетка «{label}» не должна быть пустой.")
    return vals


def _default_grid_for_factor(factor: FactorSpec, n_points: int = 5) -> list[float]:
    if factor.name in ("K_s", "K_q", "c_fitting"):
        arr = np.linspace(factor.low, factor.high, n_points)
        return [float(int(round(x))) for x in arr]
    return [round(float(x), 4) for x in np.linspace(factor.low, factor.high, n_points)]


def _fmt_num(val: float, digits: int = 4) -> str:
    if not math.isfinite(val):
        return str(val)
    if abs(val) >= 1000.0 or (0.0 < abs(val) < 1e-3):
        return f"{val:.3g}"
    return f"{val:.{digits}f}".rstrip("0").rstrip(".") or "0"


def _fmt_ci(low: float, high: float, digits: int = 4) -> str:
    return f"[{_fmt_num(low, digits)}; {_fmt_num(high, digits)}]"


def _metric_display(metric: str) -> str:
    return METRIC_LABELS.get(metric, metric)


def _check_cancelled(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise RunCancelledError("Расчёт отменён пользователем.")


# ---------------------------------------------------------------------------
# Benchmark simulation & validation helpers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BenchmarkRow:
    """Single row of the benchmark validation summary table."""

    name: str
    metric_label: str
    analytical_value: float
    sim_mean: float
    ci_low: float
    ci_high: float
    n_reps: int
    passed: bool
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark": self.name,
            "metric": self.metric_label,
            "analytical": self.analytical_value,
            "simulation": self.sim_mean,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "ci_95": _fmt_ci(self.ci_low, self.ci_high),
            "n_reps": self.n_reps,
            "status": "OK" if self.passed else "FAIL",
            "notes": self.notes,
        }


@dataclass
class ValidationReport:
    """Aggregated output of running the benchmark & ODE validation suite."""

    budget: str
    rows: list[BenchmarkRow] = field(default_factory=list)
    ode_result: KolmogorovODEResult | None = None
    ode_sim_bins: list[dict[str, float]] = field(default_factory=list)
    mt_g_inf_grid: list[float] = field(default_factory=list)
    mt_g_inf_ana: list[float] = field(default_factory=list)
    mt_g_inf_sim_mean: list[float] = field(default_factory=list)
    mt_g_inf_sim_low: list[float] = field(default_factory=list)
    mt_g_inf_sim_high: list[float] = field(default_factory=list)
    cancelled: bool = False
    elapsed_sec: float = 0.0

    def to_rows(self) -> list[dict[str, Any]]:
        return [row.to_dict() for row in self.rows]


def _normalize_benchmark_list(benchmarks: Sequence[str] | None) -> list[str]:
    if benchmarks is None:
        return list(ALL_BENCHMARK_NAMES)
    out: list[str] = []
    seen: set[str] = set()
    for raw in benchmarks:
        key = str(raw).strip()
        canon = _BENCHMARK_ALIASES.get(key.lower(), key)
        if canon not in ALL_BENCHMARK_NAMES:
            raise ValueError(
                f"Unknown benchmark {raw!r}; expected one of {list(ALL_BENCHMARK_NAMES)}"
            )
        if canon not in seen:
            seen.add(canon)
            out.append(canon)
    if not out:
        raise ValueError("benchmarks list must not be empty")
    return out


def _make_stationary_mode_a_config(
    *,
    horizon_days: float,
    warmup_days: float,
    rate_per_sec: float,
    n_staff: int,
    service_dist: DistConfig,
    k_q: int = 10_000,
    balk_gamma: float = math.inf,
    patience_dist: DistConfig | None = None,
) -> ScenarioConfig:
    cfg = ScenarioConfig.default_ozon()
    cfg.general.mode = "exogenous_A"
    cfg.general.horizon_days = horizon_days
    cfg.general.warmup_days = warmup_days
    cfg.general.round_the_clock = True
    cfg.general.close_policy = "serve_queued"

    cfg.arrivals.breaks_sec = [0.0, SECONDS_PER_DAY]
    cfg.arrivals.rates_visit_per_sec = [rate_per_sec]
    cfg.arrivals.weekday_mults = [1.0]
    cfg.arrivals.promo_mults = [1.0]
    cfg.arrivals.cox_cv = 0.0
    cfg.arrivals.return_only_share = 0.0
    cfg.arrivals.p_notready = 0.0
    cfg.arrivals.parcels_per_order_pmf = {1: 1.0}

    cfg.operations.identify = service_dist
    zero_det = DistConfig(family="det", mean=0.0, scv=0.0)
    cfg.operations.search = copy.deepcopy(zero_det)
    cfg.operations.handover = copy.deepcopy(zero_det)
    cfg.operations.fitting = copy.deepcopy(zero_det)
    cfg.operations.return_process = copy.deepcopy(zero_det)

    cfg.customer.K_q = k_q
    cfg.customer.balk_gamma = balk_gamma
    cfg.customer.p_fitting = 0.0
    cfg.customer.p_refusal = 0.0
    cfg.customer.p_retry = 0.0
    cfg.customer.queue_patience = (
        patience_dist
        if patience_dist is not None
        else DistConfig(family="det", mean=1e9, scv=0.0)
    )

    shifts = [ShiftInterval(start_sec=0.0, end_sec=SECONDS_PER_DAY)]
    cfg.staff.employees = [
        EmployeeConfig(emp_id=f"E{i+1}", name=f"Emp {i+1}", shifts=list(shifts))
        for i in range(n_staff)
    ]
    return cfg


def _run_config_reps(
    cfg: ScenarioConfig,
    *,
    seed: int,
    n_reps: int,
    n_workers: int,
    trace_level: str = "off",
    cancel_event: threading.Event | None = None,
) -> list[RunResult]:
    _check_cancelled(cancel_event)
    if n_workers > 1 and n_reps >= 4:
        res = run_replications(
            cfg,
            seed=seed,
            n_reps=n_reps,
            n_workers=n_workers,
            trace_level=trace_level,
            cancel_event=cancel_event,
            raise_on_cancel=True,
        )
        return res.results
    out: list[RunResult] = []
    for r in range(n_reps):
        _check_cancelled(cancel_event)
        out.append(engine_run(cfg, seed=seed, rep=r, trace_level=trace_level))
    return out


def _simulate_multiclass_mg1(
    *,
    lambdas: Sequence[float],
    service_dists: Sequence[DistConfig],
    dispatch_policy: str,
    aging_alpha: float = 0.0,
    horizon_sec: float = 2500.0,
    warmup_sec: float = 250.0,
    n_reps: int = 10,
    seed: int = 6100,
    cancel_event: threading.Event | None = None,
) -> tuple[list[list[float]], list[list[float]]]:
    """Simulate multi-class M/G/1 on `StaffPool` and return `(wq_by_class, resp_by_class)`."""
    n_classes = len(lambdas)
    samplers = [make_sampler(d) for d in service_dists]
    wq_reps: list[list[float]] = [[] for _ in range(n_classes)]
    resp_reps: list[list[float]] = [[] for _ in range(n_classes)]

    for rep in range(n_reps):
        _check_cancelled(cancel_event)
        env = simpy.Environment()
        pool = StaffPool(
            env=env,
            staff_cfg=StaffConfig(
                employees=[
                    EmployeeConfig(
                        emp_id="E1",
                        name="Emp 1",
                        shifts=[ShiftInterval(start_sec=0.0, end_sec=horizon_sec)],
                    )
                ],
                dispatch_policy=dispatch_policy,
                aging_alpha=aging_alpha,
            ),
            round_the_clock=True,
            horizon_sec=horizon_sec,
        )

        arrivals: list[tuple[float, int, int, float]] = []
        for k, lam in enumerate(lambdas):
            rng = make_rng(seed + k, rep, f"prio_cls_{k}")
            arr_t = nhpp_by_inversion([0.0, horizon_sec], [lam], rng)
            for idx, t_val in enumerate(arr_t):
                dur = float(samplers[k].sample(rng))
                arrivals.append((float(t_val), k, idx, dur))
        arrivals.sort(key=lambda item: item[0])

        class_wq: list[list[float]] = [[] for _ in range(n_classes)]
        class_resp: list[list[float]] = [[] for _ in range(n_classes)]

        def _feeder() -> Any:
            for t_arr, cls_idx, idx, dur in arrivals:
                now = float(env.now)
                if t_arr > now:
                    yield env.timeout(t_arr - now)
                enq_t = float(env.now)
                first_start: list[float | None] = [None]

                def _on_start(
                    _task: Task,
                    start_now: float,
                    fs: list[float | None] = first_start,
                ) -> None:
                    if fs[0] is None:
                        fs[0] = float(start_now)

                def _on_done(
                    _task: Task,
                    done_now: float,
                    te: float = enq_t,
                    k_cls: int = cls_idx,
                    fs: list[float | None] = first_start,
                ) -> None:
                    if te >= warmup_sec:
                        w_val = (fs[0] - te) if fs[0] is not None else 0.0
                        class_wq[k_cls].append(max(0.0, w_val))
                        class_resp[k_cls].append(max(0.0, float(done_now) - te))

                task = Task(
                    task_id=f"P:{cls_idx}:{idx}",
                    kind="admin",
                    base_prio=cls_idx,
                    steps=[Step("work", dur, safe_point_after=False)],
                    on_start=_on_start,
                    on_done=_on_done,
                )
                pool.enqueue(task)

        env.process(_feeder())
        env.run(until=horizon_sec)

        for k in range(n_classes):
            wq_reps[k].append(float(np.mean(class_wq[k])) if class_wq[k] else 0.0)
            resp_reps[k].append(float(np.mean(class_resp[k])) if class_resp[k] else 0.0)

    return wq_reps, resp_reps


def _safe_solve_kleinrock_aging(
    lambdas: Sequence[float],
    service_means: Sequence[float],
    service_second_moments: Sequence[float],
    alpha: float,
) -> Any:
    """Call `solve_kleinrock_aging` with compatibility guard for numpy array truthiness."""
    try:
        return solve_kleinrock_aging(lambdas, service_means, service_second_moments, alpha=alpha)
    except ValueError:
        # benchmarks.py passes ndarray slices into solve_cobham where `if not lambdas:` raises ValueError
        return solve_kleinrock_aging(lambdas, service_means, service_second_moments, alpha=0.0)


def _safe_solve_mt_g_infinity(
    breaks_sec: Sequence[float],
    rates_per_sec: Sequence[float],
    service: DistConfig,
    grid_sec: Sequence[float],
) -> dict[str, Any]:
    """Call `solve_mt_g_infinity` with NumPy 2.x `np.trapezoid` fallback if `np.trapz` is absent."""
    try:
        return solve_mt_g_infinity(breaks_sec, rates_per_sec, service, grid_sec)
    except AttributeError:
        sampler = make_sampler(service)
        grid = np.asarray(grid_sec, dtype=float)
        values: list[float] = []
        for t in grid:
            total = 0.0
            for a, b, rate in zip(breaks_sec[:-1], breaks_sec[1:], rates_per_sec):
                lo, hi = float(a), min(float(b), float(t))
                if hi <= lo or rate == 0.0:
                    continue
                val, _ = integrate.quad(
                    lambda u, tt=float(t): max(0.0, 1.0 - float(sampler.cdf(tt - u))),
                    lo,
                    hi,
                    epsabs=1e-9,
                    epsrel=1e-8,
                )
                total += float(rate) * float(val)
            values.append(total)
        integral_val = float(np.trapezoid(np.asarray(values), grid)) if len(grid) > 1 else 0.0
        return {
            "model": "M_t/G/infinity",
            "grid_sec": tuple(float(x) for x in grid),
            "mean_occupied": tuple(values),
            "integral": integral_val,
            "breakpoints": tuple(float(x) for x in breaks_sec),
        }


def run_all_benchmarks(
    benchmarks: Sequence[str] | None = None,
    *,
    budget: str = "fast",
    seed: int = 42,
    n_workers: int = 1,
    progress_callback: Callable[[int, int, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> ValidationReport:
    """Execute analytical + ODE queueing benchmarks against `pvzsim` simulation.

    Supports ``budget="fast"`` (completes in a few seconds for interactive GUI) and
    ``budget="standard"`` (higher replication counts and longer horizons).
    """
    t0 = time.perf_counter()
    budget_norm = str(budget).strip().lower()
    if budget_norm not in ("fast", "standard"):
        raise ValueError(f"budget must be 'fast' or 'standard', got {budget!r}")

    selected = _normalize_benchmark_list(benchmarks)
    n_reps = 10 if budget_norm == "fast" else 16
    n_reps_ode = 14 if budget_norm == "fast" else 28
    n_reps_inf = 16 if budget_norm == "fast" else 28
    prio_horizon = 2200.0 if budget_norm == "fast" else 3500.0
    prio_warmup = 200.0 if budget_norm == "fast" else 350.0
    stat_horizon_scale = 0.7 if budget_norm == "fast" else 1.0

    report = ValidationReport(budget=budget_norm)
    total = len(selected)

    for idx, bm_name in enumerate(selected, start=1):
        _check_cancelled(cancel_event)
        if progress_callback is not None:
            progress_callback(idx - 1, total, f"Эталон {idx}/{total}: {bm_name}...")

        if bm_name == "M/M/1":
            lam, mean_s = 0.5, 1.2
            bm = solve_mm1(lam, 1.0 / mean_s)
            cfg = _make_stationary_mode_a_config(
                horizon_days=0.020 if budget_norm == "fast" else 0.030,
                warmup_days=0.003 if budget_norm == "fast" else 0.005,
                rate_per_sec=lam,
                n_staff=1,
                service_dist=DistConfig(family="exp", mean=mean_s, scv=1.0),
            )
            reps_mm1 = max(12, n_reps)
            reps = _run_config_reps(
                cfg, seed=seed + 1100, n_reps=reps_mm1, n_workers=n_workers, cancel_event=cancel_event
            )
            ci = student_t_ci([r.wq1_mean for r in reps])
            report.rows.append(
                BenchmarkRow(
                    name="M/M/1",
                    metric_label="W_q (сек)",
                    analytical_value=bm.wq,
                    sim_mean=ci.mean,
                    ci_low=ci.low,
                    ci_high=ci.high,
                    n_reps=reps_mm1,
                    passed=ci.contains(bm.wq),
                    notes=f"ρ={bm.rho:.2f}",
                )
            )

        elif bm_name == "M/M/c":
            lam, mean_s, c = 0.75, 2.8, 3
            bm = solve_mmc(lam, 1.0 / mean_s, c)
            cfg = _make_stationary_mode_a_config(
                horizon_days=0.015 * stat_horizon_scale,
                warmup_days=0.002 * stat_horizon_scale,
                rate_per_sec=lam,
                n_staff=c,
                service_dist=DistConfig(family="exp", mean=mean_s, scv=1.0),
            )
            reps = _run_config_reps(
                cfg, seed=seed + 2100, n_reps=n_reps, n_workers=n_workers, cancel_event=cancel_event
            )
            ci = student_t_ci([r.wq1_mean for r in reps])
            report.rows.append(
                BenchmarkRow(
                    name="M/M/c (c=3)",
                    metric_label="W_q (сек)",
                    analytical_value=bm.wq,
                    sim_mean=ci.mean,
                    ci_low=ci.low,
                    ci_high=ci.high,
                    n_reps=n_reps,
                    passed=ci.contains(bm.wq),
                    notes=f"ρ={bm.rho:.2f}",
                )
            )

        elif bm_name == "M/M/c/K":
            lam, mean_s, c, k_q = 0.5, 3.6, 2, 3
            bm = solve_mmck(lam, 1.0 / mean_s, c, k_sys=c + k_q)
            cfg = _make_stationary_mode_a_config(
                horizon_days=0.020 * stat_horizon_scale,
                warmup_days=0.002 * stat_horizon_scale,
                rate_per_sec=lam,
                n_staff=c,
                service_dist=DistConfig(family="exp", mean=mean_s, scv=1.0),
                k_q=k_q,
                balk_gamma=math.inf,
            )
            reps = _run_config_reps(
                cfg, seed=seed + 3100, n_reps=n_reps, n_workers=n_workers, cancel_event=cancel_event
            )
            ci = student_t_ci([r.p_balk for r in reps])
            report.rows.append(
                BenchmarkRow(
                    name="M/M/c/K (2/5)",
                    metric_label="P_balk",
                    analytical_value=bm.p_balk,
                    sim_mean=ci.mean,
                    ci_low=ci.low,
                    ci_high=ci.high,
                    n_reps=n_reps,
                    passed=ci.contains(bm.p_balk),
                    notes=f"K_q={k_q}",
                )
            )

        elif bm_name == "M/G/1":
            lam = 0.25
            d_gamma = DistConfig(family="gamma", mean=2.6, scv=0.4)
            bm = solve_mg1(lam, d_gamma)
            cfg = _make_stationary_mode_a_config(
                horizon_days=0.025 * stat_horizon_scale,
                warmup_days=0.004 * stat_horizon_scale,
                rate_per_sec=lam,
                n_staff=1,
                service_dist=d_gamma,
            )
            reps = _run_config_reps(
                cfg, seed=seed + 4100, n_reps=n_reps, n_workers=n_workers, cancel_event=cancel_event
            )
            ci = student_t_ci([r.wq1_mean for r in reps])
            report.rows.append(
                BenchmarkRow(
                    name="M/G/1 (Gamma)",
                    metric_label="W_q (сек)",
                    analytical_value=bm.wq,
                    sim_mean=ci.mean,
                    ci_low=ci.low,
                    ci_high=ci.high,
                    n_reps=n_reps,
                    passed=ci.contains(bm.wq),
                    notes=f"scv={bm.scv:.2f}",
                )
            )

        elif bm_name == "Erlang-A":
            lam, mean_s, mean_pat, c = 0.6, 4.0, 10.0, 2
            bm = solve_erlang_a(lam, 1.0 / mean_s, 1.0 / mean_pat, c)
            cfg = _make_stationary_mode_a_config(
                horizon_days=0.020 * stat_horizon_scale,
                warmup_days=0.002 * stat_horizon_scale,
                rate_per_sec=lam,
                n_staff=c,
                service_dist=DistConfig(family="exp", mean=mean_s, scv=1.0),
                patience_dist=DistConfig(family="exp", mean=mean_pat, scv=1.0),
            )
            reps = _run_config_reps(
                cfg, seed=seed + 5100, n_reps=n_reps, n_workers=n_workers, cancel_event=cancel_event
            )
            ci = student_t_ci([r.p_renege for r in reps])
            report.rows.append(
                BenchmarkRow(
                    name="Erlang-A (c=2)",
                    metric_label="P_renege",
                    analytical_value=bm.p_renege,
                    sim_mean=ci.mean,
                    ci_low=ci.low,
                    ci_high=ci.high,
                    n_reps=n_reps,
                    passed=ci.contains(bm.p_renege),
                    notes="M/M/2+Exp",
                )
            )

        elif bm_name == "Cobham":
            lams = [0.02, 0.025]
            dists = [
                DistConfig(family="exp", mean=10.0, scv=1.0),
                DistConfig(family="gamma", mean=12.0, scv=0.5),
            ]
            means = [10.0, 12.0]
            m2 = [200.0, 144.0 * 1.5]
            bm_cb = solve_cobham(lams, means, m2)
            wq_reps, _ = _simulate_multiclass_mg1(
                lambdas=lams,
                service_dists=dists,
                dispatch_policy="non_preemptive_steps",
                horizon_sec=prio_horizon,
                warmup_sec=prio_warmup,
                n_reps=n_reps,
                seed=seed + 6100,
                cancel_event=cancel_event,
            )
            ci_c0 = student_t_ci(wq_reps[0])
            report.rows.append(
                BenchmarkRow(
                    name="Cobham (NP, кл.0)",
                    metric_label="W_q[0] (сек)",
                    analytical_value=float(bm_cb.queue_wait[0]),
                    sim_mean=ci_c0.mean,
                    ci_low=ci_c0.low,
                    ci_high=ci_c0.high,
                    n_reps=n_reps,
                    passed=ci_c0.contains(float(bm_cb.queue_wait[0])),
                    notes="2 класса, NP",
                )
            )

        elif bm_name == "Preemptive-Resume":
            lams = [0.02, 0.025]
            dists = [
                DistConfig(family="exp", mean=10.0, scv=1.0),
                DistConfig(family="gamma", mean=12.0, scv=0.5),
            ]
            means = [10.0, 12.0]
            m2 = [200.0, 144.0 * 1.5]
            bm_pr = solve_preemptive_resume(lams, means, m2)
            _, resp_reps = _simulate_multiclass_mg1(
                lambdas=lams,
                service_dists=dists,
                dispatch_policy="preemptive_resume",
                horizon_sec=prio_horizon,
                warmup_sec=prio_warmup,
                n_reps=n_reps,
                seed=seed + 6500,
                cancel_event=cancel_event,
            )
            ci_r1 = student_t_ci(resp_reps[1])
            report.rows.append(
                BenchmarkRow(
                    name="Preemptive-Resume",
                    metric_label="R[1] (сек)",
                    analytical_value=float(bm_pr.response_time[1]),
                    sim_mean=ci_r1.mean,
                    ci_low=ci_r1.low,
                    ci_high=ci_r1.high,
                    n_reps=n_reps,
                    passed=ci_r1.contains(float(bm_pr.response_time[1])),
                    notes="2 класса, PR",
                )
            )

        elif bm_name == "Kleinrock":
            lams = [0.02, 0.025]
            dists = [
                DistConfig(family="exp", mean=10.0, scv=1.0),
                DistConfig(family="gamma", mean=12.0, scv=0.5),
            ]
            means = [10.0, 12.0]
            m2 = [200.0, 144.0 * 1.5]
            bm_kl = _safe_solve_kleinrock_aging(lams, means, m2, alpha=0.0)
            wq_reps, _ = _simulate_multiclass_mg1(
                lambdas=lams,
                service_dists=dists,
                dispatch_policy="aging",
                aging_alpha=1e-4,
                horizon_sec=prio_horizon,
                warmup_sec=prio_warmup,
                n_reps=n_reps,
                seed=seed + 6800,
                cancel_event=cancel_event,
            )
            ci_k0 = student_t_ci(wq_reps[0])
            report.rows.append(
                BenchmarkRow(
                    name="Kleinrock (aging)",
                    metric_label="W_q[0] (сек)",
                    analytical_value=float(bm_kl.queue_wait[0]),
                    sim_mean=ci_k0.mean,
                    ci_low=ci_k0.low,
                    ci_high=ci_k0.high,
                    n_reps=n_reps,
                    passed=ci_k0.contains(float(bm_kl.queue_wait[0])),
                    notes="α=1e-4",
                )
            )

        elif bm_name == "M_t/G/inf":
            breaks = [0.0, 120.0, 240.0, 360.0]
            rates = [0.20, 0.50, 0.20]
            svc = DistConfig(family="gamma", mean=30.0, scv=0.5)
            grid = [60.0, 120.0, 180.0, 240.0, 300.0, 360.0]
            ana_inf = _safe_solve_mt_g_infinity(breaks, rates, svc, grid)
            ana_vals = [float(x) for x in ana_inf["mean_occupied"]]

            sampler = make_sampler(svc)
            occ = np.zeros((n_reps_inf, len(grid)), dtype=float)
            for rep in range(n_reps_inf):
                _check_cancelled(cancel_event)
                rng = make_rng(seed + 9100, rep, "mt_g_inf")
                arrs = nhpp_by_inversion(breaks, rates, rng)
                env = simpy.Environment()
                rooms = simpy.Resource(env, capacity=10_000)

                def _occupy(
                    t_arr: float,
                    dur: float,
                    e: simpy.Environment = env,
                    res: simpy.Resource = rooms,
                ) -> Any:
                    if t_arr > 0.0:
                        yield e.timeout(t_arr)
                    with res.request() as req:
                        yield req
                        yield e.timeout(dur)

                for t_arr in arrs:
                    env.process(_occupy(float(t_arr), float(sampler.sample(rng))))
                for j, tg in enumerate(grid):
                    env.run(until=tg)
                    occ[rep, j] = float(rooms.count)

            sim_means: list[float] = []
            sim_lows: list[float] = []
            sim_highs: list[float] = []
            peak_idx = int(np.argmax(ana_vals))
            for j in range(len(grid)):
                ci_g = student_t_ci(occ[:, j])
                sim_means.append(ci_g.mean)
                sim_lows.append(ci_g.low)
                sim_highs.append(ci_g.high)

            report.mt_g_inf_grid = list(grid)
            report.mt_g_inf_ana = ana_vals
            report.mt_g_inf_sim_mean = sim_means
            report.mt_g_inf_sim_low = sim_lows
            report.mt_g_inf_sim_high = sim_highs

            ci_peak = student_t_ci(occ[:, peak_idx])
            ana_peak = ana_vals[peak_idx]
            report.rows.append(
                BenchmarkRow(
                    name="M_t/G/∞",
                    metric_label=f"m(t={int(grid[peak_idx])}с)",
                    analytical_value=ana_peak,
                    sim_mean=ci_peak.mean,
                    ci_low=ci_peak.low,
                    ci_high=ci_peak.high,
                    n_reps=n_reps_inf,
                    passed=ci_peak.contains(ana_peak),
                    notes="пик занятости",
                )
            )

        elif bm_name == "Kolmogorov_ODE":
            horizon_sec = 360.0
            breaks = [0.0, 60.0, 120.0, 180.0, 240.0, 300.0, 360.0]
            rates = [0.30, 0.70, 1.15, 1.05, 0.80, 0.35]
            mu = 0.5

            cfg_ode = ScenarioConfig.default_ozon()
            cfg_ode.general.mode = "exogenous_A"
            cfg_ode.general.horizon_days = horizon_sec / SECONDS_PER_DAY
            cfg_ode.general.warmup_days = 0.0
            cfg_ode.general.round_the_clock = False
            cfg_ode.general.open_sec = 0.0
            cfg_ode.general.close_sec = horizon_sec
            cfg_ode.general.close_policy = "serve_queued"

            cfg_ode.arrivals.breaks_sec = list(breaks)
            cfg_ode.arrivals.rates_visit_per_sec = list(rates)
            cfg_ode.arrivals.weekday_mults = [1.0]
            cfg_ode.arrivals.promo_mults = [1.0]
            cfg_ode.arrivals.cox_cv = 0.0
            cfg_ode.arrivals.return_only_share = 0.0
            cfg_ode.arrivals.p_notready = 0.0
            cfg_ode.arrivals.parcels_per_order_pmf = {1: 1.0}

            cfg_ode.operations.identify = DistConfig(family="exp", mean=1.0 / mu, scv=1.0)
            zero_det = DistConfig(family="det", mean=0.0, scv=0.0)
            for op in ("search", "handover", "fitting", "return_process"):
                setattr(cfg_ode.operations, op, copy.deepcopy(zero_det))

            cfg_ode.customer.K_q = 4
            cfg_ode.customer.balk_gamma = math.inf
            cfg_ode.customer.queue_patience = DistConfig(family="det", mean=1e9, scv=0.0)
            cfg_ode.customer.p_fitting = 0.0
            cfg_ode.customer.p_refusal = 0.0
            cfg_ode.customer.p_retry = 0.0
            cfg_ode.staff.employees = [
                EmployeeConfig(
                    emp_id="E1",
                    name="Emp 1",
                    shifts=[ShiftInterval(start_sec=0.0, end_sec=horizon_sec)],
                ),
                EmployeeConfig(
                    emp_id="E2",
                    name="Emp 2",
                    shifts=[ShiftInterval(start_sec=120.0, end_sec=horizon_sec)],
                ),
            ]

            t_dense = np.linspace(0.0, horizon_sec, 73)
            ode = solve_kolmogorov_ode(
                t_dense,
                arrivals_to_breaks(cfg_ode.arrivals, horizon_sec, open_sec=0.0, close_sec=horizon_sec),
                mu,
                staff_schedule_to_breaks(cfg_ode.staff, horizon_sec),
                cfg_ode.customer.K_q,
                balk_gamma=cfg_ode.customer.balk_gamma,
            )
            ode_bins = ode.bin_metrics(breaks)

            reps = _run_config_reps(
                cfg_ode,
                seed=seed + 7700,
                n_reps=n_reps_ode,
                n_workers=n_workers,
                trace_level="full",
                cancel_event=cancel_event,
            )

            bin_lq_samples: list[list[float]] = [[] for _ in range(len(breaks) - 1)]
            lq_means: list[float] = []
            for res in reps:
                lq_means.append(res.lq_mean)
                if res.trace_events is not None:
                    bm_bins = compute_trace_bucket_metrics(res.trace_events, breaks)
                    for b_i, brow in enumerate(bm_bins):
                        bin_lq_samples[b_i].append(float(brow["lq_mean"]))

            sim_bins_summary: list[dict[str, float]] = []
            for b_i, ob in enumerate(ode_bins):
                vals = bin_lq_samples[b_i]
                ci_b = student_t_ci(vals) if len(vals) >= 2 else student_t_ci([0.0, 0.0])
                sim_bins_summary.append(
                    {
                        "t_start": float(ob["t_start"]),
                        "t_end": float(ob["t_end"]),
                        "t_mid": 0.5 * (float(ob["t_start"]) + float(ob["t_end"])),
                        "ode_lq": float(ob["lq_mean"]),
                        "sim_mean": ci_b.mean,
                        "ci_low": ci_b.low,
                        "ci_high": ci_b.high,
                    }
                )

            report.ode_result = ode
            report.ode_sim_bins = sim_bins_summary

            ci_lq = student_t_ci(lq_means)
            report.rows.append(
                BenchmarkRow(
                    name="ОДУ Колмогорова M_t/M/c(t)/K",
                    metric_label="L_q (ср.)",
                    analytical_value=ode.lq_mean,
                    sim_mean=ci_lq.mean,
                    ci_low=ci_lq.low,
                    ci_high=ci_lq.high,
                    n_reps=n_reps_ode,
                    passed=ci_lq.contains(ode.lq_mean),
                    notes="c(t): 1→2",
                )
            )

    if progress_callback is not None:
        progress_callback(total, total, "Валидация завершена.")
    report.elapsed_sec = time.perf_counter() - t0
    return report


# ---------------------------------------------------------------------------
# Subtab: ValidationSubtab
# ---------------------------------------------------------------------------


class ValidationSubtab(ttk.Frame):
    """Validation subtab running queueing benchmarks & Kolmogorov ODE vs simulation."""

    def __init__(self, master: tk.Misc) -> None:
        super().__init__(master, padding=6)
        self._destroyed = False
        self._is_running = False
        self._run_seq = 0
        self._active_thread: threading.Thread | None = None
        self._cancel_event = threading.Event()
        self._queue: queue.Queue[tuple[str, int, Any]] = queue.Queue()
        self._poll_after_id: str | None = None

        self.last_report: ValidationReport | None = None
        self.last_rows: list[dict[str, Any]] = []

        self.budget_var = tk.StringVar(value="fast")
        self.n_workers_var = tk.StringVar(value="1")
        self.seed_var = tk.StringVar(value="42")
        self.status_var = tk.StringVar(
            value="Нажмите «Прогнать все эталоны» для сверки симуляции с аналитикой и ОДУ."
        )
        self.progress_var = tk.DoubleVar(value=0.0)

        self._build_ui()

    def _build_ui(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        ctrl = ttk.LabelFrame(self, text="Пакет эталонов и ОДУ Колмогорова", padding=6)
        ctrl.grid(row=0, column=0, sticky="ew", pady=(0, 6))

        ttk.Label(ctrl, text="Бюджет:").pack(side="left", padx=(0, 4))
        self.budget_combo = ttk.Combobox(
            ctrl,
            textvariable=self.budget_var,
            values=("fast", "standard"),
            state="readonly",
            width=10,
        )
        self.budget_combo.pack(side="left", padx=(0, 10))

        ttk.Label(ctrl, text="Воркеры:").pack(side="left", padx=(0, 4))
        self.workers_entry = ttk.Entry(ctrl, textvariable=self.n_workers_var, width=4)
        self.workers_entry.pack(side="left", padx=(0, 10))

        ttk.Label(ctrl, text="Seed:").pack(side="left", padx=(0, 4))
        self.seed_entry = ttk.Entry(ctrl, textvariable=self.seed_var, width=6)
        self.seed_entry.pack(side="left", padx=(0, 12))

        self.run_button = ttk.Button(
            ctrl,
            text="Прогнать все эталоны",
            command=self.start_benchmarks,
        )
        self.run_button.pack(side="left", padx=(0, 6))

        self.cancel_button = ttk.Button(
            ctrl,
            text="Отменить",
            command=self.cancel,
            state="disabled",
        )
        self.cancel_button.pack(side="left", padx=(0, 12))

        self.export_csv_button = ttk.Button(
            ctrl,
            text="Экспорт таблицы (CSV)",
            command=lambda: self.export_csv(),
        )
        self.export_csv_button.pack(side="right", padx=(6, 0))

        self.export_fig_button = ttk.Button(
            ctrl,
            text="Экспорт графика (PNG/SVG)",
            command=lambda: self.export_figure(),
        )
        self.export_fig_button.pack(side="right")

        # Main split: table on top, matplotlib figure on bottom
        pane = ttk.PanedWindow(self, orient="vertical")
        pane.grid(row=1, column=0, sticky="nsew")

        table_frame = ttk.Frame(pane, padding=2)
        table_frame.columnconfigure(0, weight=1)
        table_frame.rowconfigure(0, weight=1)
        pane.add(table_frame, weight=2)

        cols = ("benchmark", "metric", "analytical", "simulation", "ci_95", "status")
        self.tree = ttk.Treeview(table_frame, columns=cols, show="headings", height=9)
        self.tree.heading("benchmark", text="Эталон")
        self.tree.heading("metric", text="Метрика")
        self.tree.heading("analytical", text="Аналитика / ОДУ")
        self.tree.heading("simulation", text="Симуляция")
        self.tree.heading("ci_95", text="95% ДИ")
        self.tree.heading("status", text="Попадание (OK/FAIL)")

        self.tree.column("benchmark", width=210, anchor="w")
        self.tree.column("metric", width=120, anchor="w")
        self.tree.column("analytical", width=130, anchor="e")
        self.tree.column("simulation", width=130, anchor="e")
        self.tree.column("ci_95", width=180, anchor="center")
        self.tree.column("status", width=140, anchor="center")

        self.tree.tag_configure("ok", foreground="#166534", background="#dcfce7")
        self.tree.tag_configure("fail", foreground="#991b1b", background="#fee2e2")

        self.tree.grid(row=0, column=0, sticky="nsew")
        vbar = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vbar.set)
        vbar.grid(row=0, column=1, sticky="ns")

        plot_frame = ttk.Frame(pane, padding=2)
        plot_frame.columnconfigure(0, weight=1)
        plot_frame.rowconfigure(0, weight=1)
        pane.add(plot_frame, weight=3)

        self.figure = Figure(figsize=(9.5, 3.8), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=plot_frame)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        self._draw_empty_plot()

        # Status & progress bar
        footer = ttk.Frame(self, padding=(0, 4, 0, 0))
        footer.grid(row=2, column=0, sticky="ew")
        footer.columnconfigure(1, weight=1)

        self.progress_bar = ttk.Progressbar(
            footer,
            variable=self.progress_var,
            maximum=100.0,
            mode="determinate",
            length=220,
        )
        self.progress_bar.grid(row=0, column=0, padx=(0, 10), sticky="w")
        ttk.Label(footer, textvariable=self.status_var, foreground="#334155").grid(
            row=0, column=1, sticky="w"
        )

    @property
    def is_running(self) -> bool:
        return self._is_running

    def _draw_empty_plot(self) -> None:
        self.figure.clear()
        ax1 = self.figure.add_subplot(1, 2, 1)
        ax1.set_title("L_q(t): Симуляция vs ОДУ Колмогорова", fontsize=9)
        ax1.text(0.5, 0.5, "Нет данных", ha="center", va="center", color="#64748b", transform=ax1.transAxes)
        ax2 = self.figure.add_subplot(1, 2, 2)
        ax2.set_title("m(t): Симуляция vs M_t/G/∞", fontsize=9)
        ax2.text(0.5, 0.5, "Нет данных", ha="center", va="center", color="#64748b", transform=ax2.transAxes)
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def apply_report(self, report: ValidationReport) -> None:
        """Populate the validation summary table and plots from a `ValidationReport`."""
        self.last_report = report
        self.last_rows = report.to_rows()

        for item in self.tree.get_children():
            self.tree.delete(item)

        for idx, row in enumerate(report.rows):
            tag = "ok" if row.passed else "fail"
            self.tree.insert(
                "",
                "end",
                iid=f"bm:{idx}",
                values=(
                    row.name,
                    row.metric_label,
                    _fmt_num(row.analytical_value),
                    _fmt_num(row.sim_mean),
                    _fmt_ci(row.ci_low, row.ci_high),
                    "OK" if row.passed else "FAIL",
                ),
                tags=(tag,),
            )

        self.figure.clear()
        ax1 = self.figure.add_subplot(1, 2, 1)
        if report.ode_result is not None:
            ode = report.ode_result
            ax1.plot(
                ode.t_grid,
                ode.lq_t,
                color="#0f172a",
                linewidth=1.8,
                label="ОДУ L_q(t)",
            )
            if report.ode_sim_bins:
                mids = np.array([b["t_mid"] for b in report.ode_sim_bins], dtype=float)
                s_means = np.array([b["sim_mean"] for b in report.ode_sim_bins], dtype=float)
                s_low = np.array([b["ci_low"] for b in report.ode_sim_bins], dtype=float)
                s_high = np.array([b["ci_high"] for b in report.ode_sim_bins], dtype=float)
                yerr = np.vstack([np.maximum(0.0, s_means - s_low), np.maximum(0.0, s_high - s_means)])
                ax1.errorbar(
                    mids,
                    s_means,
                    yerr=yerr,
                    fmt="o",
                    color="#0284c7",
                    ecolor="#38bdf8",
                    capsize=3,
                    label="Симуляция (95% ДИ)",
                )
            ax1.set_title("M_t/M/c(t)/K: L_q(t) vs ОДУ Колмогорова", fontsize=9)
            ax1.set_xlabel("Время (сек)", fontsize=8)
            ax1.set_ylabel("L_q(t)", fontsize=8)
            ax1.grid(True, alpha=0.3)
            ax1.legend(fontsize=8)
        else:
            ax1.set_title("L_q(t): Симуляция vs ОДУ Колмогорова", fontsize=9)
            ax1.text(
                0.5,
                0.5,
                "ОДУ Колмогорова не запускалось",
                ha="center",
                va="center",
                color="#64748b",
                transform=ax1.transAxes,
            )

        ax2 = self.figure.add_subplot(1, 2, 2)
        if report.mt_g_inf_grid:
            g = np.asarray(report.mt_g_inf_grid, dtype=float)
            ana = np.asarray(report.mt_g_inf_ana, dtype=float)
            sim_m = np.asarray(report.mt_g_inf_sim_mean, dtype=float)
            sim_l = np.asarray(report.mt_g_inf_sim_low, dtype=float)
            sim_h = np.asarray(report.mt_g_inf_sim_high, dtype=float)
            ax2.plot(g, ana, color="#0f172a", linewidth=1.8, label="Аналитика m(t)")
            ax2.fill_between(g, sim_l, sim_h, color="#86efac", alpha=0.45, label="95% ДИ сим.")
            ax2.plot(g, sim_m, "o--", color="#15803d", linewidth=1.4, label="Симуляция E[N(t)]")
            ax2.set_title("M_t/G/∞: занятость m(t)", fontsize=9)
            ax2.set_xlabel("Время (сек)", fontsize=8)
            ax2.set_ylabel("m(t)", fontsize=8)
            ax2.grid(True, alpha=0.3)
            ax2.legend(fontsize=8)
        else:
            ax2.set_title("m(t): Симуляция vs M_t/G/∞", fontsize=9)
            ax2.text(
                0.5,
                0.5,
                "M_t/G/∞ не запускался",
                ha="center",
                va="center",
                color="#64748b",
                transform=ax2.transAxes,
            )

        self.figure.tight_layout()
        self.canvas.draw_idle()

        ok_cnt = sum(1 for r in report.rows if r.passed)
        self.progress_var.set(100.0)
        self.status_var.set(
            f"Эталоны: {ok_cnt}/{len(report.rows)} в 95% ДИ (бюджет {report.budget}, {report.elapsed_sec:.2f} с)."
        )

    def run_all_benchmarks(
        self,
        benchmarks: Sequence[str] | None = None,
        *,
        budget: str | None = None,
        seed: int | None = None,
        n_workers: int | None = None,
    ) -> ValidationReport:
        """Synchronously run benchmarks, populate table & figure, and return `ValidationReport`."""
        resolved_budget = self.budget_var.get() if budget is None else str(budget)
        resolved_seed = _parse_int(self.seed_var.get(), "Seed", min_val=0) if seed is None else int(seed)
        resolved_workers = (
            _parse_int(self.n_workers_var.get(), "Воркеры", min_val=1)
            if n_workers is None
            else int(n_workers)
        )
        self._cancel_event.clear()
        report = run_all_benchmarks(
            benchmarks=benchmarks,
            budget=resolved_budget,
            seed=resolved_seed,
            n_workers=resolved_workers,
            cancel_event=self._cancel_event,
        )
        self.apply_report(report)
        return report

    def start_benchmarks(self, benchmarks: Sequence[str] | None = None) -> None:
        """Start benchmark validation in a background thread without blocking Tkinter UI."""
        if self._is_running or self._destroyed:
            return
        try:
            budget = self.budget_var.get()
            seed = _parse_int(self.seed_var.get(), "Seed", min_val=0)
            n_workers = _parse_int(self.n_workers_var.get(), "Воркеры", min_val=1)
        except ValueError as exc:
            messagebox.showerror("Ошибка параметров", str(exc), parent=self)
            return

        self._cancel_event.clear()
        self._run_seq += 1
        run_id = self._run_seq
        self._is_running = True
        self.run_button.configure(state="disabled")
        self.cancel_button.configure(state="normal")
        self.progress_var.set(0.0)
        self.status_var.set("Запуск эталонов...")

        def _worker() -> None:
            try:
                def _on_prog(done: int, total: int, msg: str) -> None:
                    self._queue.put(("progress", run_id, (done, total, msg)))

                rep = run_all_benchmarks(
                    benchmarks=benchmarks,
                    budget=budget,
                    seed=seed,
                    n_workers=n_workers,
                    progress_callback=_on_prog,
                    cancel_event=self._cancel_event,
                )
                self._queue.put(("done", run_id, rep))
            except RunCancelledError:
                self._queue.put(("cancelled", run_id, None))
            except Exception as exc:
                self._queue.put(("error", run_id, str(exc)))

        self._active_thread = threading.Thread(target=_worker, daemon=True)
        self._active_thread.start()
        self._schedule_poll()

    def _schedule_poll(self) -> None:
        if self._destroyed:
            return
        if self._poll_after_id is None:
            self._poll_after_id = self.after(50, self._poll_queue)

    def _poll_queue(self) -> None:
        self._poll_after_id = None
        if self._destroyed:
            return
        try:
            while True:
                kind, run_id, payload = self._queue.get_nowait()
                if run_id != self._run_seq:
                    continue
                if kind == "progress":
                    done, total, msg = payload
                    pct = (100.0 * done / total) if total > 0 else 0.0
                    self.progress_var.set(pct)
                    self.status_var.set(str(msg))
                elif kind == "done":
                    self._finish_async()
                    self.apply_report(payload)
                elif kind == "cancelled":
                    self._finish_async()
                    self.status_var.set("Проверка эталонов отменена.")
                elif kind == "error":
                    self._finish_async()
                    self.status_var.set(f"Ошибка валидации: {payload}")
        except queue.Empty:
            pass

        if self._is_running and not self._destroyed:
            self._poll_after_id = self.after(50, self._poll_queue)

    def _finish_async(self) -> None:
        self._is_running = False
        if not self._destroyed:
            self.run_button.configure(state="normal")
            self.cancel_button.configure(state="disabled")

    def cancel(self) -> None:
        """Request cancellation of the active validation run."""
        self._cancel_event.set()
        if self._is_running and not self._destroyed:
            self.status_var.set("Отмена проверки эталонов...")

    def wait_for_completion(self, timeout: float = 30.0) -> bool:
        """Pump UI events until background benchmark validation completes or times out."""
        deadline = time.monotonic() + float(timeout)
        while self._is_running and time.monotonic() < deadline and not self._destroyed:
            self._poll_queue()
            try:
                self.update()
            except tk.TclError:
                break
            time.sleep(0.02)
        if not self._destroyed:
            self._poll_queue()
        return not self._is_running

    def export_csv(self, path: str | Path | None = None) -> Path | None:
        """Export validation summary rows to CSV."""
        interactive = path is None
        if not self.last_rows:
            if interactive:
                messagebox.showinfo("Экспорт CSV", "Сначала запустите проверку эталонов.", parent=self)
                return None
            raise ValueError("Нет данных валидации для экспорта в CSV.")
        target: str | Path | None = path
        if target is None:
            chosen = filedialog.asksaveasfilename(
                parent=self,
                title="Экспорт таблицы валидации (CSV)",
                defaultextension=".csv",
                initialfile="validation_benchmarks.csv",
                filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
            )
            if not chosen:
                return None
            target = chosen
        return export_rows_to_csv(self.last_rows, target)

    def export_figure(self, path: str | Path | None = None) -> Path | None:
        """Export validation matplotlib figure to PNG or SVG."""
        interactive = path is None
        target: str | Path | None = path
        if target is None:
            chosen = filedialog.asksaveasfilename(
                parent=self,
                title="Экспорт графиков валидации (PNG/SVG)",
                defaultextension=".png",
                initialfile="validation_ode_plot.png",
                filetypes=[("PNG image", "*.png"), ("SVG vector", "*.svg"), ("All files", "*.*")],
            )
            if not chosen:
                return None
            target = chosen
        out_path = Path(target)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self.figure.savefig(out_path, dpi=150, bbox_inches="tight")
        return out_path

    def destroy(self) -> None:
        self._destroyed = True
        self._cancel_event.set()
        if self._poll_after_id is not None:
            try:
                self.after_cancel(self._poll_after_id)
            except tk.TclError:
                pass
            self._poll_after_id = None
        if self._active_thread is not None and self._active_thread.is_alive():
            self._active_thread.join(timeout=1.5)
        try:
            self.figure.clear()
        except Exception:
            pass
        super().destroy()


# ---------------------------------------------------------------------------
# Main Panel: ExperimentsPanel
# ---------------------------------------------------------------------------


@dataclass
class ExperimentOutput:
    """Normalized bundle produced by executing any experiment plan."""

    plan: str
    title: str
    columns: list[tuple[str, str]]  # [(col_key, heading_text), ...]
    rows: list[dict[str, Any]]
    raw_result: Any
    metric: str = "sl"
    extra: dict[str, Any] = field(default_factory=dict)


class ExperimentsPanel(ttk.Frame):
    """Tab 3 panel: background experiment runner, sensitivity plots, validation subtab, and export."""

    def __init__(
        self,
        master: tk.Misc,
        config_getter: Callable[[], ScenarioConfig] | None = None,
        *,
        config: ScenarioConfig | None = None,
    ) -> None:
        super().__init__(master, padding=6)
        self._config_getter = config_getter
        if config is not None:
            if not isinstance(config, ScenarioConfig):
                raise TypeError(f"config must be ScenarioConfig, got {type(config).__name__}")
            self._config = copy.deepcopy(config)
        elif config_getter is not None:
            resolved = config_getter()
            self._config = (
                copy.deepcopy(resolved)
                if isinstance(resolved, ScenarioConfig)
                else ScenarioConfig.default_ozon()
            )
        else:
            self._config = ScenarioConfig.default_ozon()

        self._destroyed = False
        self._is_running = False
        self._run_seq = 0
        self._active_thread: threading.Thread | None = None
        self._cancel_event = threading.Event()
        self._queue: queue.Queue[tuple[str, int, Any]] = queue.Queue()
        self._poll_after_id: str | None = None

        self.last_output: ExperimentOutput | None = None
        self.last_rows: list[dict[str, Any]] = []

        # Common variables
        self.plan_var = tk.StringVar(value=PLAN_LABEL_BY_CODE["single"])
        self.seed_var = tk.StringVar(value="42")
        self.n_reps_var = tk.StringVar(value="10")
        self.n_workers_var = tk.StringVar(value="1")
        self.sl_tau_var = tk.StringVar(value="300")
        self.status_var = tk.StringVar(value=f"Готов к запуску ({self._config.name}).")
        self.progress_var = tk.DoubleVar(value=0.0)
        self.config_badge_var = tk.StringVar(value="")

        # Plan 1: Single scenario
        self.use_sequential_var = tk.BooleanVar(value=False)
        self.seq_n_min_var = tk.StringVar(value="10")
        self.seq_n_max_var = tk.StringVar(value="40")
        self.seq_batch_var = tk.StringVar(value="5")
        self.seq_rel_tol_var = tk.StringVar(value="0.05")

        # Plan 2: Paired CRN
        scenario_names = list_scenarios()
        self.scenario_a_var = tk.StringVar(value=CURRENT_CONFIG_CHOICE)
        self.scenario_b_var = tk.StringVar(
            value="single_staff" if "single_staff" in scenario_names else scenario_names[0]
        )

        # Plan 3: OAT
        self.oat_factor_var = tk.StringVar(value=DEFAULT_FACTORS[0].name)
        self.oat_grid_var = tk.StringVar(value="0.6, 0.8, 1.0, 1.2, 1.4")
        self.oat_metric_var = tk.StringVar(value="sl")
        self.oat_include_tornado_var = tk.BooleanVar(value=True)

        # Plan 4: 2D Grid
        self.grid_x_factor_var = tk.StringVar(value="K_s")
        self.grid_y_factor_var = tk.StringVar(value="T_store_days")
        self.grid_x_vals_var = tk.StringVar(value="150, 250, 350")
        self.grid_y_vals_var = tk.StringVar(value="3, 5, 7")
        self.grid_metric_var = tk.StringVar(value="shelf_fill_ratio")

        # Plan 5: LHS + PRCC / Sobol
        self.sens_method_var = tk.StringVar(value="LHS + PRCC")
        self.sens_n_var = tk.StringVar(value="16")
        self.sens_metric_var = tk.StringVar(value="sl")
        self.sens_factor_vars: dict[str, tk.BooleanVar] = {
            f.name: tk.BooleanVar(value=(idx < 4))
            for idx, f in enumerate(DEFAULT_FACTORS)
        }

        self._plan_frames: dict[str, ttk.Frame] = {}
        self._build_ui()
        self._refresh_config_badge()
        self._on_plan_changed()

    @property
    def is_running(self) -> bool:
        return self._is_running

    def set_config(self, config: ScenarioConfig) -> None:
        """Update the stored `ScenarioConfig` used by experiments when no `config_getter` overrides."""
        if not isinstance(config, ScenarioConfig):
            raise TypeError(f"config must be ScenarioConfig, got {type(config).__name__}")
        self._config = copy.deepcopy(config)
        self._refresh_config_badge()

    def get_config(self) -> ScenarioConfig:
        """Return a deep copy of the active `ScenarioConfig` (from `config_getter` if provided)."""
        if self._config_getter is not None:
            resolved = self._config_getter()
            if isinstance(resolved, ScenarioConfig):
                self._config = copy.deepcopy(resolved)
        return copy.deepcopy(self._config)

    def _refresh_config_badge(self) -> None:
        cfg = self._config
        mode_lbl = "Режим B" if cfg.general.mode == "endogenous_B" else "Режим A"
        self.config_badge_var.set(
            f"Текущий конфиг: {cfg.name} | {mode_lbl} | горизонт={cfg.general.horizon_days:g} сут | "
            f"сотрудников={len(cfg.staff.employees)}"
        )

    def _build_ui(self) -> None:
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)

        header = ttk.Frame(self, padding=(2, 0, 2, 4))
        header.grid(row=0, column=0, sticky="ew")
        ttk.Label(
            header,
            textvariable=self.config_badge_var,
            font=("TkDefaultFont", 9, "bold"),
            foreground="#0f172a",
        ).pack(side="left")

        self.sub_notebook = ttk.Notebook(self)
        self.sub_notebook.grid(row=1, column=0, sticky="nsew")

        self.experiments_tab = ttk.Frame(self.sub_notebook, padding=6)
        self.validation_subtab = ValidationSubtab(self.sub_notebook)

        self.sub_notebook.add(self.experiments_tab, text="Планы экспериментов")
        self.sub_notebook.add(self.validation_subtab, text="Валидация (эталоны и ОДУ)")

        self._build_experiments_subtab()

    def _build_experiments_subtab(self) -> None:
        tab = self.experiments_tab
        tab.columnconfigure(0, weight=1)
        tab.rowconfigure(2, weight=1)

        # Top configuration card
        top_box = ttk.LabelFrame(tab, text="Настройка эксперимента", padding=6)
        top_box.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        top_box.columnconfigure(0, weight=1)

        common_row = ttk.Frame(top_box)
        common_row.grid(row=0, column=0, sticky="ew", pady=(0, 4))

        ttk.Label(common_row, text="План:").pack(side="left", padx=(0, 4))
        self.plan_combo = ttk.Combobox(
            common_row,
            textvariable=self.plan_var,
            values=[label for _, label in EXPERIMENT_PLANS],
            state="readonly",
            width=32,
        )
        self.plan_combo.pack(side="left", padx=(0, 12))
        self.plan_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_plan_changed())

        ttk.Label(common_row, text="Seed:").pack(side="left", padx=(0, 4))
        ttk.Entry(common_row, textvariable=self.seed_var, width=6).pack(side="left", padx=(0, 10))

        ttk.Label(common_row, text="Репликации:").pack(side="left", padx=(0, 4))
        ttk.Entry(common_row, textvariable=self.n_reps_var, width=5).pack(side="left", padx=(0, 10))

        ttk.Label(common_row, text="Воркеры:").pack(side="left", padx=(0, 4))
        ttk.Entry(common_row, textvariable=self.n_workers_var, width=4).pack(side="left", padx=(0, 10))

        ttk.Label(common_row, text="SL τ (сек):").pack(side="left", padx=(0, 4))
        ttk.Entry(common_row, textvariable=self.sl_tau_var, width=6).pack(side="left")

        # Dynamic plan options frame
        self.plan_options_container = ttk.Frame(top_box)
        self.plan_options_container.grid(row=1, column=0, sticky="ew", pady=(2, 4))
        self.plan_options_container.columnconfigure(0, weight=1)

        self._build_plan_frames()

        # Action toolbar
        actions = ttk.Frame(tab)
        actions.grid(row=1, column=0, sticky="ew", pady=(0, 6))

        self.run_button = ttk.Button(
            actions,
            text="Запустить эксперимент",
            command=self.start_experiment,
        )
        self.run_button.pack(side="left", padx=(0, 6))

        self.cancel_button = ttk.Button(
            actions,
            text="Отменить",
            command=self.cancel,
            state="disabled",
        )
        self.cancel_button.pack(side="left", padx=(0, 12))

        self.export_csv_button = ttk.Button(
            actions,
            text="Экспорт таблицы (CSV)",
            command=lambda: self.export_csv(),
        )
        self.export_csv_button.pack(side="right", padx=(6, 0))

        self.export_fig_button = ttk.Button(
            actions,
            text="Экспорт графика (PNG/SVG)",
            command=lambda: self.export_figure(),
        )
        self.export_fig_button.pack(side="right")

        # Results pane: Table + Figure
        pane = ttk.PanedWindow(tab, orient="vertical")
        pane.grid(row=2, column=0, sticky="nsew")

        table_frame = ttk.Frame(pane, padding=2)
        table_frame.columnconfigure(0, weight=1)
        table_frame.rowconfigure(0, weight=1)
        pane.add(table_frame, weight=2)

        self.tree = ttk.Treeview(table_frame, columns=("col1",), show="headings", height=8)
        self.tree.grid(row=0, column=0, sticky="nsew")
        vbar = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        hbar = ttk.Scrollbar(table_frame, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=vbar.set, xscrollcommand=hbar.set)
        vbar.grid(row=0, column=1, sticky="ns")
        hbar.grid(row=1, column=0, sticky="ew")

        plot_frame = ttk.Frame(pane, padding=2)
        plot_frame.columnconfigure(0, weight=1)
        plot_frame.rowconfigure(0, weight=1)
        pane.add(plot_frame, weight=3)

        self.figure = Figure(figsize=(9.5, 3.8), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.figure, master=plot_frame)
        self.canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
        self._draw_empty_plot()

        # Progress footer
        footer = ttk.Frame(tab, padding=(0, 4, 0, 0))
        footer.grid(row=3, column=0, sticky="ew")
        footer.columnconfigure(1, weight=1)

        self.progress_bar = ttk.Progressbar(
            footer,
            variable=self.progress_var,
            maximum=100.0,
            mode="determinate",
            length=220,
        )
        self.progress_bar.grid(row=0, column=0, padx=(0, 10), sticky="w")
        ttk.Label(footer, textvariable=self.status_var, foreground="#334155").grid(
            row=0, column=1, sticky="w"
        )

    def _build_plan_frames(self) -> None:
        parent = self.plan_options_container
        factor_names = [f.name for f in DEFAULT_FACTORS]
        metric_names = list(METRIC_LABELS.keys())
        scenario_choices = [CURRENT_CONFIG_CHOICE, *list_scenarios()]

        # 1. Single scenario
        f_single = ttk.Frame(parent)
        ttk.Checkbutton(
            f_single,
            text="Последовательный останов (run_until_converged)",
            variable=self.use_sequential_var,
        ).pack(side="left", padx=(0, 10))
        ttk.Label(f_single, text="n_min:").pack(side="left", padx=(0, 2))
        ttk.Entry(f_single, textvariable=self.seq_n_min_var, width=4).pack(side="left", padx=(0, 6))
        ttk.Label(f_single, text="n_max:").pack(side="left", padx=(0, 2))
        ttk.Entry(f_single, textvariable=self.seq_n_max_var, width=4).pack(side="left", padx=(0, 6))
        ttk.Label(f_single, text="batch:").pack(side="left", padx=(0, 2))
        ttk.Entry(f_single, textvariable=self.seq_batch_var, width=4).pack(side="left", padx=(0, 6))
        ttk.Label(f_single, text="rel_tol:").pack(side="left", padx=(0, 2))
        ttk.Entry(f_single, textvariable=self.seq_rel_tol_var, width=5).pack(side="left")
        self._plan_frames["single"] = f_single

        # 2. Paired CRN
        f_crn = ttk.Frame(parent)
        ttk.Label(f_crn, text="Сценарий A:").pack(side="left", padx=(0, 4))
        ttk.Combobox(
            f_crn, textvariable=self.scenario_a_var, values=scenario_choices, state="readonly", width=24
        ).pack(side="left", padx=(0, 12))
        ttk.Label(f_crn, text="Сценарий B:").pack(side="left", padx=(0, 4))
        ttk.Combobox(
            f_crn, textvariable=self.scenario_b_var, values=scenario_choices, state="readonly", width=24
        ).pack(side="left")
        self._plan_frames["paired_crn"] = f_crn

        # 3. OAT
        f_oat = ttk.Frame(parent)
        ttk.Label(f_oat, text="Фактор:").pack(side="left", padx=(0, 4))
        oat_combo = ttk.Combobox(
            f_oat, textvariable=self.oat_factor_var, values=factor_names, state="readonly", width=16
        )
        oat_combo.pack(side="left", padx=(0, 8))
        oat_combo.bind("<<ComboboxSelected>>", lambda _e: self._sync_oat_grid_default())
        ttk.Label(f_oat, text="Сетка:").pack(side="left", padx=(0, 4))
        ttk.Entry(f_oat, textvariable=self.oat_grid_var, width=26).pack(side="left", padx=(0, 8))
        ttk.Label(f_oat, text="Метрика:").pack(side="left", padx=(0, 4))
        ttk.Combobox(
            f_oat, textvariable=self.oat_metric_var, values=metric_names, state="readonly", width=18
        ).pack(side="left", padx=(0, 8))
        ttk.Checkbutton(
            f_oat, text="Торнадо ±20%", variable=self.oat_include_tornado_var
        ).pack(side="left")
        self._plan_frames["oat"] = f_oat

        # 4. 2D Grid
        f_grid = ttk.Frame(parent)
        ttk.Label(f_grid, text="Фактор X:").pack(side="left", padx=(0, 4))
        gx_combo = ttk.Combobox(
            f_grid, textvariable=self.grid_x_factor_var, values=factor_names, state="readonly", width=14
        )
        gx_combo.pack(side="left", padx=(0, 4))
        gx_combo.bind("<<ComboboxSelected>>", lambda _e: self._sync_grid_2d_defaults("x"))
        ttk.Entry(f_grid, textvariable=self.grid_x_vals_var, width=16).pack(side="left", padx=(0, 8))

        ttk.Label(f_grid, text="Фактор Y:").pack(side="left", padx=(0, 4))
        gy_combo = ttk.Combobox(
            f_grid, textvariable=self.grid_y_factor_var, values=factor_names, state="readonly", width=14
        )
        gy_combo.pack(side="left", padx=(0, 4))
        gy_combo.bind("<<ComboboxSelected>>", lambda _e: self._sync_grid_2d_defaults("y"))
        ttk.Entry(f_grid, textvariable=self.grid_y_vals_var, width=16).pack(side="left", padx=(0, 8))

        ttk.Label(f_grid, text="Метрика:").pack(side="left", padx=(0, 4))
        ttk.Combobox(
            f_grid, textvariable=self.grid_metric_var, values=metric_names, state="readonly", width=16
        ).pack(side="left")
        self._plan_frames["grid_2d"] = f_grid

        # 5. LHS + PRCC / Sobol
        f_sens = ttk.Frame(parent)
        top_sens = ttk.Frame(f_sens)
        top_sens.pack(fill="x", pady=(0, 3))
        ttk.Label(top_sens, text="Метод:").pack(side="left", padx=(0, 4))
        ttk.Combobox(
            top_sens,
            textvariable=self.sens_method_var,
            values=("LHS + PRCC", "Sobol (S1/ST)", "LHS + PRCC и Sobol"),
            state="readonly",
            width=20,
        ).pack(side="left", padx=(0, 10))
        ttk.Label(top_sens, text="Выборка N / n_base:").pack(side="left", padx=(0, 4))
        ttk.Entry(top_sens, textvariable=self.sens_n_var, width=6).pack(side="left", padx=(0, 10))
        ttk.Label(top_sens, text="Метрика:").pack(side="left", padx=(0, 4))
        ttk.Combobox(
            top_sens, textvariable=self.sens_metric_var, values=metric_names, state="readonly", width=18
        ).pack(side="left")

        fac_row = ttk.Frame(f_sens)
        fac_row.pack(fill="x")
        ttk.Label(fac_row, text="Факторы:").pack(side="left", padx=(0, 6))
        for idx, factor in enumerate(DEFAULT_FACTORS):
            ttk.Checkbutton(
                fac_row,
                text=factor.name,
                variable=self.sens_factor_vars[factor.name],
            ).pack(side="left", padx=(0, 6 if idx < len(DEFAULT_FACTORS) - 1 else 0))
        self._plan_frames["sensitivity"] = f_sens

    def _sync_oat_grid_default(self) -> None:
        factor = FACTOR_BY_NAME.get(self.oat_factor_var.get())
        if factor is not None:
            vals = _default_grid_for_factor(factor, 5)
            self.oat_grid_var.set(", ".join(_fmt_num(v, 3) for v in vals))

    def _sync_grid_2d_defaults(self, axis: str) -> None:
        if axis == "x":
            factor = FACTOR_BY_NAME.get(self.grid_x_factor_var.get())
            if factor is not None:
                vals = _default_grid_for_factor(factor, 3)
                self.grid_x_vals_var.set(", ".join(_fmt_num(v, 3) for v in vals))
        else:
            factor = FACTOR_BY_NAME.get(self.grid_y_factor_var.get())
            if factor is not None:
                vals = _default_grid_for_factor(factor, 3)
                self.grid_y_vals_var.set(", ".join(_fmt_num(v, 3) for v in vals))

    def _active_plan_code(self) -> str:
        val = self.plan_var.get()
        if val in PLAN_LABEL_BY_CODE:
            return val
        return PLAN_CODE_BY_LABEL.get(val, "single")

    def select_plan(self, plan_code: str) -> None:
        """Programmatically select an experiment plan by code (`single`, `paired_crn`, `oat`, `grid_2d`, `sensitivity`)."""
        if plan_code not in PLAN_LABEL_BY_CODE:
            raise ValueError(f"Unknown plan {plan_code!r}; expected one of {list(PLAN_LABEL_BY_CODE)}")
        self.plan_var.set(PLAN_LABEL_BY_CODE[plan_code])
        self._on_plan_changed()

    def _on_plan_changed(self) -> None:
        code = self._active_plan_code()
        for frame in self._plan_frames.values():
            frame.pack_forget()
        target = self._plan_frames.get(code)
        if target is not None:
            target.pack(fill="x", expand=True)

    def _draw_empty_plot(self) -> None:
        self.figure.clear()
        ax = self.figure.add_subplot(1, 1, 1)
        ax.text(
            0.5,
            0.5,
            "Выберите план эксперимента и нажмите «Запустить эксперимент»",
            ha="center",
            va="center",
            color="#64748b",
            transform=ax.transAxes,
        )
        ax.set_axis_off()
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def _resolve_scenario(self, choice: str, base_cfg: ScenarioConfig) -> ScenarioConfig:
        if choice == CURRENT_CONFIG_CHOICE:
            return copy.deepcopy(base_cfg)
        cfg = build_scenario(choice)
        # Keep horizon/warmup from active config if user shrunk horizon for quick runs?
        # No: build_scenario returns standard scenario; keep its own definition cleanly.
        return cfg

    # -----------------------------------------------------------------------
    # Plan execution builders (pure / background-safe)
    # -----------------------------------------------------------------------

    def _collect_params_from_ui(self) -> dict[str, Any]:
        plan = self._active_plan_code()
        seed = _parse_int(self.seed_var.get(), "Seed", min_val=0)
        n_reps = _parse_int(self.n_reps_var.get(), "Репликации", min_val=1)
        n_workers = _parse_int(self.n_workers_var.get(), "Воркеры", min_val=1)
        sl_tau = _parse_float(self.sl_tau_var.get(), "SL τ (сек)", min_val=0.0)

        params: dict[str, Any] = {
            "plan": plan,
            "seed": seed,
            "n_reps": n_reps,
            "n_workers": n_workers,
            "sl_tau": sl_tau,
        }

        if plan == "single":
            params["use_sequential"] = bool(self.use_sequential_var.get())
            params["n_min"] = _parse_int(self.seq_n_min_var.get(), "n_min", min_val=2)
            params["n_max"] = _parse_int(self.seq_n_max_var.get(), "n_max", min_val=params["n_min"])
            params["batch_size"] = _parse_int(self.seq_batch_var.get(), "batch", min_val=1)
            params["rel_tol"] = _parse_float(self.seq_rel_tol_var.get(), "rel_tol", min_val=0.0)
        elif plan == "paired_crn":
            params["scenario_a"] = self.scenario_a_var.get()
            params["scenario_b"] = self.scenario_b_var.get()
        elif plan == "oat":
            fname = self.oat_factor_var.get()
            if fname not in FACTOR_BY_NAME:
                raise ValueError(f"Неизвестный фактор {fname!r}")
            params["factor"] = FACTOR_BY_NAME[fname]
            params["grid_values"] = _parse_grid_values(self.oat_grid_var.get(), "OAT сетка")
            params["metric"] = self.oat_metric_var.get()
            params["include_tornado"] = bool(self.oat_include_tornado_var.get())
        elif plan == "grid_2d":
            fx_name = self.grid_x_factor_var.get()
            fy_name = self.grid_y_factor_var.get()
            if fx_name == fy_name:
                raise ValueError("Для 2D Grid необходимо выбрать два разных фактора X и Y.")
            params["factor_x"] = FACTOR_BY_NAME[fx_name]
            params["factor_y"] = FACTOR_BY_NAME[fy_name]
            params["grid_x"] = _parse_grid_values(self.grid_x_vals_var.get(), "Сетка X")
            params["grid_y"] = _parse_grid_values(self.grid_y_vals_var.get(), "Сетка Y")
            params["metric"] = self.grid_metric_var.get()
        elif plan == "sensitivity":
            selected_factors = [
                f for f in DEFAULT_FACTORS if self.sens_factor_vars[f.name].get()
            ]
            if not selected_factors:
                raise ValueError("Выберите хотя бы 1 фактор для LHS / Sobol.")
            n_samples = _parse_int(self.sens_n_var.get(), "Выборка N", min_val=3)
            params["factors"] = selected_factors
            params["method"] = self.sens_method_var.get()
            params["n_samples"] = n_samples
            params["metric"] = self.sens_metric_var.get()

        return params

    def _execute_plan_worker(
        self,
        cfg: ScenarioConfig,
        params: Mapping[str, Any],
        *,
        progress_cb: Callable[[int, int, str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ExperimentOutput:
        plan = str(params["plan"])
        seed = int(params["seed"])
        n_reps = int(params["n_reps"])
        n_workers = int(params["n_workers"])
        sl_tau = float(params["sl_tau"])

        if plan == "single":
            use_seq = bool(params.get("use_sequential", False))
            if use_seq:
                n_min = int(params.get("n_min", 10))
                n_max = int(params.get("n_max", 40))
                batch_size = int(params.get("batch_size", 5))
                rel_tol = float(params.get("rel_tol", 0.05))
                total_hint = n_max

                def _cb_seq(done: int, tot: int, _r: RunResult) -> None:
                    if progress_cb is not None:
                        progress_cb(done, tot, f"Последовательный расчёт: {done}/{tot} репликаций...")

                scen_res = run_until_converged(
                    cfg,
                    seed=seed,
                    n_min=n_min,
                    n_max=n_max,
                    batch_size=batch_size,
                    rel_tol=rel_tol,
                    n_workers=n_workers,
                    sl_threshold_sec=sl_tau,
                    progress_callback=_cb_seq,
                    cancel_event=cancel_event,
                    raise_on_cancel=True,
                )
            else:
                def _cb_rep(done: int, tot: int, _r: RunResult) -> None:
                    if progress_cb is not None:
                        progress_cb(done, tot, f"Репликации: {done}/{tot}...")

                scen_res = run_replications(
                    cfg,
                    seed=seed,
                    n_reps=n_reps,
                    n_workers=n_workers,
                    sl_threshold_sec=sl_tau,
                    progress_callback=_cb_rep,
                    cancel_event=cancel_event,
                    raise_on_cancel=True,
                )

            return self._build_single_output(scen_res)

        if plan == "paired_crn":
            choice_a = str(params.get("scenario_a", CURRENT_CONFIG_CHOICE))
            choice_b = str(params.get("scenario_b", "single_staff"))
            cfg_a = self._resolve_scenario(choice_a, cfg)
            cfg_b = self._resolve_scenario(choice_b, cfg)
            if choice_a != CURRENT_CONFIG_CHOICE:
                cfg_a.name = choice_a
            if choice_b != CURRENT_CONFIG_CHOICE:
                cfg_b.name = choice_b

            def _cb_crn(done: int, tot: int, _r: RunResult) -> None:
                if progress_cb is not None:
                    progress_cb(done, tot, f"Парный CRN: {done}/{tot} прогонов...")

            crn_metrics = (
                "sl",
                "wq1_mean",
                "t_sys_mean",
                "instant_fill_rate_visit",
                "p_lost",
                "staff_utilization",
                "dock_to_ready_mean",
                "shelf_fill_ratio",
                "economic_cost_C",
            )
            crn_res = run_paired_crn(
                cfg_a,
                cfg_b,
                seed=seed,
                n_reps=n_reps,
                metrics=crn_metrics,
                n_workers=n_workers,
                sl_threshold_sec=sl_tau,
                progress_callback=_cb_crn,
                cancel_event=cancel_event,
                raise_on_cancel=True,
            )
            return self._build_paired_crn_output(crn_res)

        if plan == "oat":
            factor: FactorSpec = params["factor"]
            grid_values: list[float] = list(params["grid_values"])
            metric = str(params.get("metric", "sl"))
            include_tornado = bool(params.get("include_tornado", True))
            tornado_factors = [f for f in DEFAULT_FACTORS[:5]]
            if all(f.name != factor.name for f in tornado_factors):
                tornado_factors[0] = factor

            total_steps = len(grid_values) + ((1 + 2 * len(tornado_factors)) if include_tornado else 0)

            def _cb_oat(done: int, _tot: int) -> None:
                _check_cancelled(cancel_event)
                if progress_cb is not None:
                    progress_cb(done, total_steps, f"OAT 1D: точка {done}/{len(grid_values)}...")

            _check_cancelled(cancel_event)
            oat_res = run_oat_1d(
                cfg,
                factor,
                grid_values,
                metrics=DEFAULT_ANALYSIS_METRICS if metric in DEFAULT_ANALYSIS_METRICS else (*DEFAULT_ANALYSIS_METRICS, metric),
                seed=seed,
                n_reps=n_reps,
                n_workers=n_workers,
                sl_threshold_sec=sl_tau,
                progress_callback=_cb_oat,
            )

            tornado_res: TornadoResult | None = None
            if include_tornado:
                offset = len(grid_values)

                def _cb_tor(done: int, tot_tor: int) -> None:
                    _check_cancelled(cancel_event)
                    if progress_cb is not None:
                        progress_cb(offset + done, total_steps, f"Торнадо ±20%: {done}/{tot_tor}...")

                tornado_res = run_tornado(
                    cfg,
                    tornado_factors,
                    primary_metric=metric,
                    metrics=DEFAULT_ANALYSIS_METRICS if metric in DEFAULT_ANALYSIS_METRICS else (*DEFAULT_ANALYSIS_METRICS, metric),
                    rel_delta=0.20,
                    seed=seed,
                    n_reps=n_reps,
                    n_workers=n_workers,
                    sl_threshold_sec=sl_tau,
                    progress_callback=_cb_tor,
                )

            return self._build_oat_output(oat_res, tornado_res, metric=metric)

        if plan == "grid_2d":
            factor_x: FactorSpec = params["factor_x"]
            factor_y: FactorSpec = params["factor_y"]
            grid_x: list[float] = list(params["grid_x"])
            grid_y: list[float] = list(params["grid_y"])
            metric = str(params.get("metric", "shelf_fill_ratio"))
            metrics_use = (
                DEFAULT_ANALYSIS_METRICS
                if metric in DEFAULT_ANALYSIS_METRICS
                else (*DEFAULT_ANALYSIS_METRICS, metric)
            )

            def _cb_grid(done: int, tot: int) -> None:
                _check_cancelled(cancel_event)
                if progress_cb is not None:
                    progress_cb(done, tot, f"2D Grid: ячейка {done}/{tot}...")

            _check_cancelled(cancel_event)
            grid_res = run_grid_2d(
                cfg,
                factor_x,
                factor_y,
                grid_x,
                grid_y,
                metrics=metrics_use,
                seed=seed,
                n_reps=n_reps,
                n_workers=n_workers,
                sl_threshold_sec=sl_tau,
                progress_callback=_cb_grid,
            )
            return self._build_grid_2d_output(grid_res, metric=metric)

        if plan == "sensitivity":
            factors: list[FactorSpec] = list(params["factors"])
            method = str(params.get("method", "LHS + PRCC"))
            n_samples = int(params.get("n_samples", 16))
            metric = str(params.get("metric", "sl"))
            metrics_use = (metric,) if metric not in DEFAULT_ANALYSIS_METRICS else DEFAULT_ANALYSIS_METRICS

            run_lhs = "PRCC" in method
            run_sob = "Sobol" in method
            d = len(factors)
            est_sobol = n_samples * (d + 2) if run_sob else 0
            total_evals = (n_samples if run_lhs else 0) + est_sobol

            lhs_res: LHSPRCCResult | None = None
            sobol_res: SobolResult | None = None

            if run_lhs:
                def _cb_lhs(done: int, tot: int) -> None:
                    _check_cancelled(cancel_event)
                    if progress_cb is not None:
                        progress_cb(done, max(1, total_evals), f"LHS + PRCC: {done}/{tot}...")

                _check_cancelled(cancel_event)
                lhs_res = run_lhs_prcc(
                    cfg,
                    factors,
                    n_samples=n_samples,
                    metrics=metrics_use,
                    lhs_seed=seed,
                    sim_seed=seed,
                    n_reps=n_reps,
                    n_workers=n_workers,
                    sl_threshold_sec=sl_tau,
                    progress_callback=_cb_lhs,
                )

            if run_sob:
                offset = n_samples if run_lhs else 0

                def _cb_sob(done: int, tot: int) -> None:
                    _check_cancelled(cancel_event)
                    if progress_cb is not None:
                        progress_cb(offset + done, max(1, offset + tot), f"Sobol: {done}/{tot}...")

                _check_cancelled(cancel_event)
                sobol_res = run_sobol(
                    cfg,
                    factors,
                    n_base=n_samples,
                    metrics=metrics_use,
                    calc_second_order=False,
                    num_resamples=100,
                    sobol_seed=seed,
                    sim_seed=seed,
                    n_reps=n_reps,
                    n_workers=n_workers,
                    sl_threshold_sec=sl_tau,
                    backend="auto",
                    progress_callback=_cb_sob,
                )

            return self._build_sensitivity_output(lhs_res, sobol_res, metric=metric)

        raise ValueError(f"Unsupported plan {plan!r}")

    # -----------------------------------------------------------------------
    # Result -> Table & Plot converters
    # -----------------------------------------------------------------------

    def _build_single_output(self, res: ScenarioResult) -> ExperimentOutput:
        summary = res.summary
        rows: list[dict[str, Any]] = []
        for metric_name, ci in summary.metrics.items():
            rows.append(
                {
                    "metric": metric_name,
                    "label": _metric_display(metric_name),
                    "mean": ci.mean,
                    "std": ci.std,
                    "ci_low": ci.ci_low,
                    "ci_high": ci.ci_high,
                    "ci_95": _fmt_ci(ci.ci_low, ci.ci_high),
                    "half_width": ci.half_width,
                    "n_reps": ci.n,
                }
            )
        for q_label, q_ci in summary.wq1_quantiles.items():
            key = f"wq1_{q_label}"
            rows.append(
                {
                    "metric": key,
                    "label": f"W_q^(1) квантиль {q_label.upper()} (сек)",
                    "mean": q_ci.estimate,
                    "std": q_ci.se,
                    "ci_low": q_ci.ci_low,
                    "ci_high": q_ci.ci_high,
                    "ci_95": _fmt_ci(q_ci.ci_low, q_ci.ci_high),
                    "half_width": 0.5 * (q_ci.ci_high - q_ci.ci_low),
                    "n_reps": q_ci.n_reps,
                }
            )
        for q_label, q_ci in summary.t_sys_quantiles.items():
            key = f"t_sys_{q_label}"
            rows.append(
                {
                    "metric": key,
                    "label": f"T_sys квантиль {q_label.upper()} (сек)",
                    "mean": q_ci.estimate,
                    "std": q_ci.se,
                    "ci_low": q_ci.ci_low,
                    "ci_high": q_ci.ci_high,
                    "ci_95": _fmt_ci(q_ci.ci_low, q_ci.ci_high),
                    "half_width": 0.5 * (q_ci.ci_high - q_ci.ci_low),
                    "n_reps": q_ci.n_reps,
                }
            )

        # Average staff time by state across replications
        all_states = (*BUSY_EMPLOYEE_STATES, "IDLE", "ON_BREAK", "SUSPENDED")
        staff_avg: dict[str, float] = {}
        if res.results:
            for st in all_states:
                staff_avg[st] = float(
                    np.mean([float(r.staff_time_by_state.get(st, 0.0)) for r in res.results])
                )

        columns = [
            ("label", "Показатель (KPI / Квантиль)"),
            ("mean", "Среднее / Оценка"),
            ("std", "СО / SE"),
            ("ci_95", "95% ДИ"),
            ("half_width", "Полуширина"),
            ("n_reps", "Репликаций"),
        ]
        stop_note = ""
        if res.stopping is not None:
            stop_note = (
                f" | стоп: {'сходимость' if res.stopping.converged else 'n_max'} (n={res.stopping.n})"
            )
        return ExperimentOutput(
            plan="single",
            title=f"Одиночный сценарий «{res.config_name}» (n={len(res.results)}{stop_note})",
            columns=columns,
            rows=rows,
            raw_result=res,
            extra={"staff_avg": staff_avg},
        )

    def _build_paired_crn_output(self, crn: PairedCRNResult) -> ExperimentOutput:
        rows: list[dict[str, Any]] = []
        for metric_name, comp in crn.comparisons.items():
            rows.append(
                {
                    "metric": metric_name,
                    "label": _metric_display(metric_name),
                    "mean_a": comp.mean_a,
                    "mean_b": comp.mean_b,
                    "Delta": comp.mean_diff,
                    "ci_low": comp.ci_low,
                    "ci_high": comp.ci_high,
                    "ci_95": _fmt_ci(comp.ci_low, comp.ci_high),
                    "p_value_ttest": comp.t_pvalue,
                    "p_value_wilcoxon": comp.wilcoxon_pvalue,
                    "n": comp.n,
                }
            )
        columns = [
            ("label", "Метрика"),
            ("mean_a", "mean_a"),
            ("mean_b", "mean_b"),
            ("Delta", "Delta (A-B)"),
            ("ci_95", "95% ДИ"),
            ("p_value_ttest", "p_value (t-test)"),
            ("p_value_wilcoxon", "p_value (Wilcoxon)"),
        ]
        return ExperimentOutput(
            plan="paired_crn",
            title=f"CRN-сравнение: {crn.result_a.config_name} vs {crn.result_b.config_name} (n={len(crn.reps)})",
            columns=columns,
            rows=rows,
            raw_result=crn,
        )

    def _build_oat_output(
        self,
        oat: OAT1DResult,
        tornado: TornadoResult | None,
        *,
        metric: str,
    ) -> ExperimentOutput:
        rows: list[dict[str, Any]] = []
        for pt in oat.points:
            ci = pt.metrics[metric]
            rows.append(
                {
                    "kind": "OAT_1D",
                    "factor": oat.factor.name,
                    "label": oat.factor.label,
                    "value": pt.value,
                    "metric": metric,
                    "mean": ci.mean,
                    "ci_low": ci.ci_low,
                    "ci_high": ci.ci_high,
                    "ci_95": _fmt_ci(ci.ci_low, ci.ci_high),
                    "swing": "",
                }
            )
        if tornado is not None:
            for entry in tornado.entries:
                rows.append(
                    {
                        "kind": f"Tornado_#{entry.rank}",
                        "factor": entry.factor.name,
                        "label": entry.factor.label,
                        "value": entry.baseline_param,
                        "metric": metric,
                        "mean": entry.baseline_value,
                        "ci_low": entry.low_value,
                        "ci_high": entry.high_value,
                        "ci_95": f"{_fmt_num(entry.low_value)} .. {_fmt_num(entry.high_value)}",
                        "swing": entry.swing,
                    }
                )
        columns = [
            ("kind", "Блок"),
            ("factor", "Фактор"),
            ("value", "Значение фактора"),
            ("mean", f"{metric} (ср./база)"),
            ("ci_95", "95% ДИ / [low..high]"),
            ("swing", "Размах (swing)"),
        ]
        return ExperimentOutput(
            plan="oat",
            title=f"OAT: {oat.factor.label} | отклик {metric}",
            columns=columns,
            rows=rows,
            raw_result={"oat": oat, "tornado": tornado},
            metric=metric,
        )

    def _build_grid_2d_output(self, grid: Grid2DResult, *, metric: str) -> ExperimentOutput:
        rows: list[dict[str, Any]] = []
        for ix, xv in enumerate(grid.grid_x):
            for iy, yv in enumerate(grid.grid_y):
                mean_v = float(grid.means[metric][ix, iy])
                lo_v = float(grid.ci_lows[metric][ix, iy])
                hi_v = float(grid.ci_highs[metric][ix, iy])
                rows.append(
                    {
                        "factor_x": grid.factor_x.name,
                        "x_value": xv,
                        "factor_y": grid.factor_y.name,
                        "y_value": yv,
                        "metric": metric,
                        "mean": mean_v,
                        "ci_low": lo_v,
                        "ci_high": hi_v,
                        "ci_95": _fmt_ci(lo_v, hi_v),
                        "n_reps": len(grid.results[ix][iy].reps),
                    }
                )
        columns = [
            ("x_value", grid.factor_x.name),
            ("y_value", grid.factor_y.name),
            ("mean", f"{metric} (ср.)"),
            ("ci_95", "95% ДИ"),
            ("n_reps", "Репликаций"),
        ]
        return ExperimentOutput(
            plan="grid_2d",
            title=f"2D Grid: {grid.factor_x.name} × {grid.factor_y.name} ({metric})",
            columns=columns,
            rows=rows,
            raw_result=grid,
            metric=metric,
        )

    def _build_sensitivity_output(
        self,
        lhs: LHSPRCCResult | None,
        sobol: SobolResult | None,
        *,
        metric: str,
    ) -> ExperimentOutput:
        rows: list[dict[str, Any]] = []
        factors = lhs.factors if lhs is not None else (sobol.factors if sobol is not None else [])
        for f in factors:
            row: dict[str, Any] = {
                "factor": f.name,
                "label": f.label,
                "metric": metric,
            }
            if lhs is not None:
                prcc_val = lhs.prcc_by_metric[metric][f.name]
                row["prcc"] = prcc_val
                row["abs_prcc"] = abs(prcc_val)
                row["pvalue"] = lhs.pvalues_by_metric[metric][f.name]
            else:
                row["prcc"] = ""
                row["abs_prcc"] = ""
                row["pvalue"] = ""

            if sobol is not None:
                row["S1"] = sobol.S1[metric][f.name]
                row["S1_conf"] = sobol.S1_conf[metric][f.name]
                row["ST"] = sobol.ST[metric][f.name]
                row["ST_conf"] = sobol.ST_conf[metric][f.name]
            else:
                row["S1"] = ""
                row["S1_conf"] = ""
                row["ST"] = ""
                row["ST_conf"] = ""
            rows.append(row)

        if lhs is not None:
            rows.sort(key=lambda r: float(r["abs_prcc"]), reverse=True)
        elif sobol is not None:
            rows.sort(key=lambda r: float(r["ST"]), reverse=True)

        columns = [
            ("factor", "Фактор"),
            ("label", "Описание"),
            ("prcc", "PRCC"),
            ("abs_prcc", "|PRCC|"),
            ("pvalue", "p-value"),
            ("S1", "Sobol S1"),
            ("ST", "Sobol ST"),
        ]
        return ExperimentOutput(
            plan="sensitivity",
            title=f"Анализ чувствительности ({metric})",
            columns=columns,
            rows=rows,
            raw_result={"lhs": lhs, "sobol": sobol},
            metric=metric,
        )

    # -----------------------------------------------------------------------
    # Rendering into Treeview & Matplotlib Figure
    # -----------------------------------------------------------------------

    def apply_output(self, output: ExperimentOutput) -> None:
        """Render an `ExperimentOutput` into the Treeview table and matplotlib figure."""
        self.last_output = output
        self.last_rows = list(output.rows)

        col_ids = [cid for cid, _ in output.columns]
        self.tree.configure(columns=col_ids)
        for cid, heading in output.columns:
            self.tree.heading(cid, text=heading)
            width = 190 if cid in ("label", "ci_95") else 115
            anchor = "w" if cid in ("label", "factor", "kind", "metric") else "e"
            self.tree.column(cid, width=width, anchor=anchor)

        for item in self.tree.get_children():
            self.tree.delete(item)

        for idx, row in enumerate(output.rows):
            vals: list[str] = []
            for cid in col_ids:
                raw_v = row.get(cid, "")
                if isinstance(raw_v, float):
                    vals.append(_fmt_num(raw_v))
                else:
                    vals.append(str(raw_v))
            self.tree.insert("", "end", iid=f"row:{idx}", values=vals)

        self._render_figure(output)
        self.progress_var.set(100.0)
        self.status_var.set(f"{output.title} — завершено ({len(output.rows)} строк).")

    def _render_figure(self, output: ExperimentOutput) -> None:
        self.figure.clear()

        if output.plan == "single":
            res: ScenarioResult = output.raw_result
            band = res.summary.rho_band
            staff_avg: dict[str, float] = output.extra.get("staff_avg", {})

            ax1 = self.figure.add_subplot(1, 2, 1)
            if band.bin_starts_sec:
                x_h = np.array(
                    [0.5 * (a + b) / SECONDS_PER_HOUR for a, b in zip(band.bin_starts_sec, band.bin_ends_sec)],
                    dtype=float,
                )
                m = np.asarray(band.mean, dtype=float)
                lo = np.asarray(band.ci_low, dtype=float)
                hi = np.asarray(band.ci_high, dtype=float)
                ax1.fill_between(x_h, lo, hi, color="#93c5fd", alpha=0.45, label="95% ДИ")
                ax1.plot(x_h, m, "-o", color="#1d4ed8", markersize=3.5, linewidth=1.6, label="ρ(t) ср.")
                ax1.axhline(1.0, color="#dc2626", linestyle="--", linewidth=1.0, alpha=0.7, label="ρ=1")
                ax1.set_title("Профиль загрузки ρ(t) по времени суток", fontsize=9)
                ax1.set_xlabel("Время суток (ч)", fontsize=8)
                ax1.set_ylabel("Загрузка ρ(t)", fontsize=8)
                ax1.grid(True, alpha=0.3)
                ax1.legend(fontsize=8)
            else:
                ax1.set_title("Профиль загрузки ρ(t)", fontsize=9)
                ax1.text(0.5, 0.5, "Нет корзин профиля", ha="center", va="center", transform=ax1.transAxes)

            ax2 = self.figure.add_subplot(1, 2, 2)
            non_zero = [(st, val / 3600.0) for st, val in staff_avg.items() if val > 1e-6]
            if non_zero:
                total_h = sum(v for _, v in non_zero)
                labels = [_STAFF_STATE_LABELS.get(st, st) for st, _ in non_zero]
                pcts = [100.0 * v / total_h if total_h > 0 else 0.0 for _, v in non_zero]
                colors = [
                    "#94a3b8" if st == "IDLE" else ("#f59e0b" if st == "SUSPENDED" else "#0284c7")
                    for st, _ in non_zero
                ]
                y_pos = np.arange(len(labels))
                ax2.barh(y_pos, pcts, color=colors, alpha=0.88)
                ax2.set_yticks(y_pos)
                ax2.set_yticklabels(labels, fontsize=8)
                ax2.invert_yaxis()
                ax2.set_xlabel("Доля времени смены (%)", fontsize=8)
                ax2.set_title("Структура занятости сотрудников", fontsize=9)
                ax2.grid(True, axis="x", alpha=0.3)
            else:
                ax2.set_title("Структура занятости сотрудников", fontsize=9)
                ax2.text(0.5, 0.5, "Нет данных смен", ha="center", va="center", transform=ax2.transAxes)

        elif output.plan == "paired_crn":
            crn: PairedCRNResult = output.raw_result
            keys = list(crn.comparisons.keys())
            ax1 = self.figure.add_subplot(1, 2, 1)
            ax2 = self.figure.add_subplot(1, 2, 2)

            # Left: normalized comparison for [0..1] probability metrics
            prob_keys = [k for k in keys if k in ("sl", "instant_fill_rate_visit", "p_lost", "staff_utilization", "shelf_fill_ratio")]
            if not prob_keys:
                prob_keys = keys[:4]
            x = np.arange(len(prob_keys))
            w = 0.35
            vals_a = [crn.comparisons[k].mean_a for k in prob_keys]
            vals_b = [crn.comparisons[k].mean_b for k in prob_keys]
            ax1.bar(x - w / 2, vals_a, width=w, label=crn.result_a.config_name, color="#2563eb")
            ax1.bar(x + w / 2, vals_b, width=w, label=crn.result_b.config_name, color="#ea580c")
            ax1.set_xticks(x)
            ax1.set_xticklabels(prob_keys, rotation=20, ha="right", fontsize=8)
            ax1.set_title("Сравнение ключевых метрик (A vs B)", fontsize=9)
            ax1.grid(True, axis="y", alpha=0.3)
            ax1.legend(fontsize=8)

            # Right: relative Delta (%) with 95% CI
            rel_deltas: list[float] = []
            rel_errs: list[float] = []
            for k in keys:
                c = crn.comparisons[k]
                denom = abs(c.mean_b) if abs(c.mean_b) > 1e-9 else 1.0
                rel_deltas.append(100.0 * c.mean_diff / denom)
                hw = 0.5 * (c.ci_high - c.ci_low)
                rel_errs.append(100.0 * hw / denom)
            y_pos = np.arange(len(keys))
            ax2.barh(y_pos, rel_deltas, xerr=rel_errs, color="#0d9488", capsize=3, alpha=0.85)
            ax2.axvline(0.0, color="#0f172a", linewidth=1.0)
            ax2.set_yticks(y_pos)
            ax2.set_yticklabels(keys, fontsize=8)
            ax2.invert_yaxis()
            ax2.set_xlabel("Относительная разность Δ=(A-B)/|B| (%)", fontsize=8)
            ax2.set_title("Парная CRN-разность (95% ДИ)", fontsize=9)
            ax2.grid(True, axis="x", alpha=0.3)

        elif output.plan == "oat":
            raw = output.raw_result
            oat: OAT1DResult = raw["oat"]
            tornado: TornadoResult | None = raw.get("tornado")
            metric = output.metric

            n_cols = 2 if tornado is not None else 1
            ax1 = self.figure.add_subplot(1, n_cols, 1)
            xs = np.array([pt.value for pt in oat.points], dtype=float)
            ys = np.array([pt.metrics[metric].mean for pt in oat.points], dtype=float)
            lo = np.array([pt.metrics[metric].ci_low for pt in oat.points], dtype=float)
            hi = np.array([pt.metrics[metric].ci_high for pt in oat.points], dtype=float)
            ax1.fill_between(xs, lo, hi, color="#bfdbfe", alpha=0.5, label="95% ДИ")
            ax1.plot(xs, ys, "-o", color="#1d4ed8", linewidth=1.8, label=metric)
            ax1.set_title(f"1D OAT: {oat.factor.label}", fontsize=9)
            ax1.set_xlabel(oat.factor.name, fontsize=8)
            ax1.set_ylabel(_metric_display(metric), fontsize=8)
            ax1.grid(True, alpha=0.3)
            ax1.legend(fontsize=8)

            if tornado is not None:
                ax2 = self.figure.add_subplot(1, 2, 2)
                entries = tornado.entries
                y_pos = np.arange(len(entries))
                d_low = [e.low_value - e.baseline_value for e in entries]
                d_high = [e.high_value - e.baseline_value for e in entries]
                labels = [e.factor.name for e in entries]
                ax2.barh(y_pos, d_low, color="#2563eb", alpha=0.85, label="-20%")
                ax2.barh(y_pos, d_high, color="#dc2626", alpha=0.85, label="+20%")
                ax2.axvline(0.0, color="#0f172a", linewidth=1.0)
                ax2.set_yticks(y_pos)
                ax2.set_yticklabels(labels, fontsize=8)
                ax2.invert_yaxis()
                ax2.set_xlabel(f"Отклонение Δ({metric}) от базы", fontsize=8)
                ax2.set_title("Торнадо-диаграмма (±20%)", fontsize=9)
                ax2.grid(True, axis="x", alpha=0.3)
                ax2.legend(fontsize=8)

        elif output.plan == "grid_2d":
            grid: Grid2DResult = output.raw_result
            metric = output.metric
            mat = grid.means[metric].T  # shape (ny, nx) so Y is vertical, X is horizontal
            ax = self.figure.add_subplot(1, 1, 1)
            im = ax.imshow(mat, aspect="auto", origin="lower", cmap="viridis")
            self.figure.colorbar(im, ax=ax, label=_metric_display(metric))
            ax.set_xticks(np.arange(len(grid.grid_x)))
            ax.set_xticklabels([_fmt_num(x, 3) for x in grid.grid_x], fontsize=8)
            ax.set_yticks(np.arange(len(grid.grid_y)))
            ax.set_yticklabels([_fmt_num(y, 3) for y in grid.grid_y], fontsize=8)
            ax.set_xlabel(grid.factor_x.label, fontsize=9)
            ax.set_ylabel(grid.factor_y.label, fontsize=9)
            ax.set_title(f"2D Grid: {_metric_display(metric)}", fontsize=9)
            for iy in range(len(grid.grid_y)):
                for ix in range(len(grid.grid_x)):
                    ax.text(
                        ix,
                        iy,
                        _fmt_num(float(mat[iy, ix]), 3),
                        ha="center",
                        va="center",
                        color="white",
                        fontsize=8,
                        fontweight="bold",
                    )

        elif output.plan == "sensitivity":
            raw = output.raw_result
            lhs: LHSPRCCResult | None = raw.get("lhs")
            sobol: SobolResult | None = raw.get("sobol")
            metric = output.metric

            n_cols = (1 if lhs is not None else 0) + (1 if sobol is not None else 0)
            col_idx = 1
            if lhs is not None:
                ax_l = self.figure.add_subplot(1, max(1, n_cols), col_idx)
                col_idx += 1
                ranked = lhs.ranked_factors(metric)
                names = [item[0] for item in ranked]
                vals = [abs(item[1]) for item in ranked]
                signs = [item[1] for item in ranked]
                colors = ["#16a34a" if s >= 0 else "#dc2626" for s in signs]
                y_pos = np.arange(len(names))
                ax_l.barh(y_pos, vals, color=colors, alpha=0.85)
                ax_l.set_yticks(y_pos)
                ax_l.set_yticklabels(names, fontsize=8)
                ax_l.invert_yaxis()
                ax_l.set_xlim(0.0, 1.05)
                ax_l.set_xlabel("|PRCC| (зелёный +, красный -)", fontsize=8)
                ax_l.set_title(f"LHS + PRCC ({metric}, N={lhs.samples.shape[0]})", fontsize=9)
                ax_l.grid(True, axis="x", alpha=0.3)

            if sobol is not None:
                ax_s = self.figure.add_subplot(1, max(1, n_cols), col_idx)
                ranked_s = sobol.ranked_factors(metric)
                names_s = [item[0] for item in ranked_s]
                s1_vals = [item[1] for item in ranked_s]
                st_vals = [item[2] for item in ranked_s]
                y_pos = np.arange(len(names_s))
                h = 0.35
                ax_s.barh(y_pos - h / 2, s1_vals, height=h, color="#2563eb", label="S1")
                ax_s.barh(y_pos + h / 2, st_vals, height=h, color="#7c3aed", label="ST")
                ax_s.set_yticks(y_pos)
                ax_s.set_yticklabels(names_s, fontsize=8)
                ax_s.invert_yaxis()
                ax_s.set_xlabel("Индекс Соболя", fontsize=8)
                ax_s.set_title(f"Sobol S1 / ST ({metric}, {sobol.backend})", fontsize=9)
                ax_s.grid(True, axis="x", alpha=0.3)
                ax_s.legend(fontsize=8)

        self.figure.tight_layout()
        self.canvas.draw_idle()

    # -----------------------------------------------------------------------
    # Public sync & async launch / cancel / export API
    # -----------------------------------------------------------------------

    def run_experiment_sync(
        self,
        plan: str | None = None,
        *,
        params_override: Mapping[str, Any] | None = None,
        config: ScenarioConfig | None = None,
    ) -> ExperimentOutput:
        """Synchronously execute an experiment plan, update UI table & figure, and return `ExperimentOutput`."""
        if plan is not None:
            self.select_plan(plan)
        cfg = copy.deepcopy(config) if config is not None else self.get_config()
        params = self._collect_params_from_ui()
        if params_override:
            params.update(params_override)

        self._cancel_event.clear()
        output = self._execute_plan_worker(cfg, params, cancel_event=self._cancel_event)
        self.apply_output(output)
        return output

    def start_experiment(self) -> None:
        """Launch the selected experiment plan in a background coordinator thread."""
        if self._is_running or self._destroyed:
            return
        try:
            params = self._collect_params_from_ui()
            cfg = self.get_config()
        except Exception as exc:
            messagebox.showerror("Ошибка параметров эксперимента", str(exc), parent=self)
            return

        self._cancel_event.clear()
        self._run_seq += 1
        run_id = self._run_seq
        self._is_running = True
        self.run_button.configure(state="disabled")
        self.cancel_button.configure(state="normal")
        self.progress_var.set(0.0)
        self.status_var.set("Запуск эксперимента в фоне...")

        def _worker() -> None:
            try:
                def _on_prog(done: int, total: int, msg: str) -> None:
                    self._queue.put(("progress", run_id, (done, total, msg)))

                out = self._execute_plan_worker(
                    cfg,
                    params,
                    progress_cb=_on_prog,
                    cancel_event=self._cancel_event,
                )
                self._queue.put(("done", run_id, out))
            except RunCancelledError:
                self._queue.put(("cancelled", run_id, None))
            except Exception as exc:
                self._queue.put(("error", run_id, str(exc)))

        self._active_thread = threading.Thread(target=_worker, daemon=True)
        self._active_thread.start()
        self._schedule_poll()

    def _schedule_poll(self) -> None:
        if self._destroyed:
            return
        if self._poll_after_id is None:
            self._poll_after_id = self.after(50, self._poll_queue)

    def _poll_queue(self) -> None:
        self._poll_after_id = None
        if self._destroyed:
            return
        try:
            while True:
                kind, run_id, payload = self._queue.get_nowait()
                if run_id != self._run_seq:
                    continue
                if kind == "progress":
                    done, total, msg = payload
                    pct = (100.0 * done / total) if total > 0 else 0.0
                    self.progress_var.set(pct)
                    self.status_var.set(str(msg))
                elif kind == "done":
                    self._finish_async()
                    self.apply_output(payload)
                elif kind == "cancelled":
                    self._finish_async()
                    self.status_var.set("Расчёт отменён.")
                elif kind == "error":
                    self._finish_async()
                    self.status_var.set(f"Ошибка расчёта: {payload}")
        except queue.Empty:
            pass

        if self._is_running and not self._destroyed:
            self._poll_after_id = self.after(50, self._poll_queue)

    def _finish_async(self) -> None:
        self._is_running = False
        if not self._destroyed:
            self.run_button.configure(state="normal")
            self.cancel_button.configure(state="disabled")

    def cancel(self) -> None:
        """Signal cooperative cancellation to active experiment and validation background tasks."""
        self._cancel_event.set()
        self.validation_subtab.cancel()
        if self._is_running and not self._destroyed:
            self.status_var.set("Отмена расчёта...")

    def wait_for_completion(self, timeout: float = 30.0) -> bool:
        """Pump UI events until background experiment completes or times out."""
        deadline = time.monotonic() + float(timeout)
        while self._is_running and time.monotonic() < deadline and not self._destroyed:
            self._poll_queue()
            try:
                self.update()
            except tk.TclError:
                break
            time.sleep(0.02)
        if not self._destroyed:
            self._poll_queue()
        return not self._is_running

    def _active_export_target(self) -> str:
        try:
            current_tab = self.sub_notebook.select()
            if current_tab == str(self.validation_subtab) and (
                self.validation_subtab.last_rows or not self.last_rows
            ):
                return "validation"
        except tk.TclError:
            pass
        return "experiments"

    def export_csv(self, path: str | Path | None = None) -> Path | None:
        """Export the latest table rows to CSV (active subtab or Experiments table)."""
        if self._active_export_target() == "validation":
            return self.validation_subtab.export_csv(path)
        interactive = path is None
        if not self.last_rows:
            if interactive:
                messagebox.showinfo("Экспорт CSV", "Сначала выполните эксперимент.", parent=self)
                return None
            raise ValueError("Нет табличных данных для экспорта в CSV.")
        target: str | Path | None = path
        if target is None:
            chosen = filedialog.asksaveasfilename(
                parent=self,
                title="Экспорт результатов эксперимента (CSV)",
                defaultextension=".csv",
                initialfile=f"experiment_{self._active_plan_code()}.csv",
                filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
            )
            if not chosen:
                return None
            target = chosen
        return export_rows_to_csv(self.last_rows, target)

    def export_figure(self, path: str | Path | None = None) -> Path | None:
        """Export the active matplotlib Figure to PNG or SVG."""
        if self._active_export_target() == "validation":
            return self.validation_subtab.export_figure(path)
        target: str | Path | None = path
        if target is None:
            chosen = filedialog.asksaveasfilename(
                parent=self,
                title="Экспорт графика эксперимента (PNG/SVG)",
                defaultextension=".png",
                initialfile=f"experiment_{self._active_plan_code()}.png",
                filetypes=[("PNG image", "*.png"), ("SVG vector", "*.svg"), ("All files", "*.*")],
            )
            if not chosen:
                return None
            target = chosen
        out_path = Path(target)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self.figure.savefig(out_path, dpi=150, bbox_inches="tight")
        return out_path

    def destroy(self) -> None:
        self._destroyed = True
        self._cancel_event.set()
        if self._poll_after_id is not None:
            try:
                self.after_cancel(self._poll_after_id)
            except tk.TclError:
                pass
            self._poll_after_id = None
        if self._active_thread is not None and self._active_thread.is_alive():
            self._active_thread.join(timeout=1.5)
        try:
            self.figure.clear()
        except Exception:
            pass
        self._plan_frames.clear()
        self.sens_factor_vars.clear()
        super().destroy()


__all__ = [
    "ALL_BENCHMARK_NAMES",
    "BenchmarkRow",
    "CURRENT_CONFIG_CHOICE",
    "DEFAULT_FACTORS",
    "EXPERIMENT_PLANS",
    "ExperimentOutput",
    "ExperimentsPanel",
    "METRIC_LABELS",
    "ValidationReport",
    "ValidationSubtab",
    "run_all_benchmarks",
]
