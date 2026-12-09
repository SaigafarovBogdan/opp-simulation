"""Multi-process replication runner, sequential stopping, and paired CRN experiments.

Compatible with Windows ``spawn`` multiprocessing via a top-level picklable
worker function (:func:`_run_replication_task`). Supports progress reporting,
safe cooperative cancellation via :class:`threading.Event`, sequential stopping
(:func:`run_until_converged`), and Common Random Numbers paired comparison
(:func:`run_paired_crn`).
"""

from __future__ import annotations

import concurrent.futures
import math
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

from pvzsim.core.stats import (
    PairedComparisonResult,
    RunResult,
    ScenarioResultSummary,
    SequentialStopStatus,
    aggregate_run_results,
    evaluate_sequential_stopping,
    extract_run_metric,
    paired_crn_comparison,
)
from pvzsim.model.config import ScenarioConfig
from pvzsim.runtime.engine import run as engine_run
from pvzsim.runtime.trace import VALID_LEVELS


class RunCancelledError(RuntimeError):
    """Raised when a replication batch is cancelled with ``raise_on_cancel=True``."""


ReplicationPayload = tuple[ScenarioConfig, int, int, str, float]
ProgressCallback = Callable[[int, int, RunResult], None]


def _run_replication_task(payload: ReplicationPayload) -> RunResult:
    """Top-level picklable worker for ``ProcessPoolExecutor`` under Windows ``spawn``."""
    config, seed, rep, trace_level, sl_threshold_sec = payload
    return engine_run(
        config,
        seed=int(seed),
        rep=int(rep),
        trace_level=str(trace_level),
        sl_threshold_sec=float(sl_threshold_sec),
    )


def _validate_non_negative_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return int(value)


def _validate_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be int, got {type(value).__name__}")
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return int(value)


def _validate_common_args(
    *,
    seed: int,
    n_workers: int | None,
    trace_level: str,
    sl_threshold_sec: float,
    alpha: float,
) -> int:
    seed_int = _validate_non_negative_int("seed", seed)
    if n_workers is not None:
        _validate_positive_int("n_workers", n_workers)
    if trace_level not in VALID_LEVELS:
        raise ValueError(
            f"Invalid trace_level {trace_level!r}; expected one of {sorted(VALID_LEVELS)}"
        )
    sl_val = float(sl_threshold_sec)
    if not math.isfinite(sl_val) or sl_val < 0.0:
        raise ValueError(
            f"sl_threshold_sec must be finite and >= 0, got {sl_threshold_sec!r}"
        )
    alpha_val = float(alpha)
    if not math.isfinite(alpha_val) or not (0.0 < alpha_val < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    return seed_int


def _resolve_reps(
    *,
    n_reps: int,
    rep_start: int,
    reps: Sequence[int] | None,
) -> list[int]:
    if reps is not None:
        rep_list = [_validate_non_negative_int("rep", r) for r in reps]
        if not rep_list:
            raise ValueError("reps must not be empty")
        if len(set(rep_list)) != len(rep_list):
            raise ValueError("reps must not contain duplicate replication indices")
        return sorted(rep_list)

    count = _validate_positive_int("n_reps", n_reps)
    start = _validate_non_negative_int("rep_start", rep_start)
    return list(range(start, start + count))


@dataclass
class ScenarioResult:
    """Aggregated result of running multiple replications of a scenario."""

    config_name: str
    seed: int
    reps: list[int]
    results: list[RunResult]
    summary: ScenarioResultSummary
    stopping: SequentialStopStatus | None = None
    cancelled: bool = False
    elapsed_sec: float = 0.0

    def metric_values(self, metric_name: str, *, sl_tau: float | None = None) -> list[float]:
        """Extract a per-replication metric vector ordered by ``self.reps``."""
        return [
            extract_run_metric(res, metric_name, sl_tau=sl_tau) for res in self.results
        ]


@dataclass
class PairedCRNResult:
    """Result of a Common Random Numbers (CRN) paired comparison between two configs."""

    result_a: ScenarioResult
    result_b: ScenarioResult
    comparisons: dict[str, PairedComparisonResult]
    seed: int
    reps: list[int]
    alpha: float = 0.05
    cancelled: bool = False
    elapsed_sec: float = 0.0


def _execute_task_batch(
    tasks: Sequence[tuple[Any, ReplicationPayload]],
    *,
    n_workers: int | None,
    executor: ProcessPoolExecutor | None,
    total_planned: int,
    initial_completed: int = 0,
    progress_callback: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[dict[Any, RunResult], bool]:
    """Execute ``tasks`` sequentially or on a ``ProcessPoolExecutor`` with cancellation.

    Returns ``(results_by_key, cancelled)``.
    """
    results_by_key: dict[Any, RunResult] = {}
    completed_count = initial_completed

    if cancel_event is not None and cancel_event.is_set():
        return results_by_key, True

    if n_workers == 1:
        for key, payload in tasks:
            if cancel_event is not None and cancel_event.is_set():
                return results_by_key, True
            res = _run_replication_task(payload)
            results_by_key[key] = res
            completed_count += 1
            if progress_callback is not None:
                progress_callback(completed_count, total_planned, res)
            if cancel_event is not None and cancel_event.is_set():
                return results_by_key, True
        return results_by_key, False

    owns_executor = executor is None
    pool = (
        ProcessPoolExecutor(max_workers=n_workers)
        if executor is None
        else executor
    )
    cancelled = False
    failed = False
    pending: dict[Future[RunResult], Any] = {}

    try:
        pending = {
            pool.submit(_run_replication_task, payload): key
            for key, payload in tasks
        }
        while pending:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                for fut in list(pending.keys()):
                    fut.cancel()
                break

            done, _ = concurrent.futures.wait(
                pending.keys(),
                timeout=0.05,
                return_when=concurrent.futures.FIRST_COMPLETED,
            )
            if not done:
                continue

            for fut in done:
                key = pending.pop(fut)
                if fut.cancelled():
                    cancelled = True
                    continue
                res = fut.result()
                results_by_key[key] = res
                completed_count += 1
                if progress_callback is not None:
                    progress_callback(completed_count, total_planned, res)
                if cancel_event is not None and cancel_event.is_set():
                    cancelled = True
                    for rem_fut in list(pending.keys()):
                        rem_fut.cancel()
                    break
            if cancelled:
                break
    except BaseException:
        failed = True
        for fut in list(pending.keys()):
            fut.cancel()
        if owns_executor:
            pool.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        if not failed:
            if cancelled:
                pool.shutdown(wait=False, cancel_futures=True)
            elif owns_executor:
                pool.shutdown(wait=True)

    return results_by_key, cancelled


def run_replications(
    config: ScenarioConfig,
    *,
    seed: int = 42,
    n_reps: int = 20,
    rep_start: int = 0,
    reps: Sequence[int] | None = None,
    n_workers: int | None = None,
    trace_level: str = "off",
    sl_threshold_sec: float = 300.0,
    alpha: float = 0.05,
    progress_callback: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
    raise_on_cancel: bool = False,
) -> ScenarioResult:
    """Run independent replications of ``config`` sequentially or via ``ProcessPoolExecutor``.

    Results in the returned :class:`ScenarioResult` are strictly sorted by
    ascending ``rep`` regardless of worker completion order.
    """
    t0 = time.perf_counter()
    seed_int = _validate_common_args(
        seed=seed,
        n_workers=n_workers,
        trace_level=trace_level,
        sl_threshold_sec=sl_threshold_sec,
        alpha=alpha,
    )
    rep_list = _resolve_reps(n_reps=n_reps, rep_start=rep_start, reps=reps)

    tasks: list[tuple[int, ReplicationPayload]] = [
        (r, (config, seed_int, r, trace_level, float(sl_threshold_sec)))
        for r in rep_list
    ]

    results_by_rep, cancelled = _execute_task_batch(
        tasks,
        n_workers=n_workers,
        executor=None,
        total_planned=len(rep_list),
        initial_completed=0,
        progress_callback=progress_callback,
        cancel_event=cancel_event,
    )

    if cancelled and raise_on_cancel:
        raise RunCancelledError("run_replications was cancelled")

    ordered_reps = sorted(results_by_rep.keys())
    ordered_results = [results_by_rep[r] for r in ordered_reps]
    summary = aggregate_run_results(
        ordered_results,
        alpha=float(alpha),
        sl_tau=float(sl_threshold_sec),
    )

    return ScenarioResult(
        config_name=config.name,
        seed=seed_int,
        reps=ordered_reps,
        results=ordered_results,
        summary=summary,
        stopping=None,
        cancelled=cancelled,
        elapsed_sec=time.perf_counter() - t0,
    )


def run_until_converged(
    config: ScenarioConfig,
    *,
    seed: int = 42,
    target_metrics: Sequence[str] = ("sl", "wq1_mean", "instant_fill_rate_visit"),
    n_min: int = 20,
    n_max: int = 100,
    batch_size: int = 10,
    rel_tol: float = 0.05,
    abs_tols: Mapping[str, float] | float = 1e-3,
    alpha: float = 0.05,
    bonferroni: bool = True,
    n_workers: int | None = None,
    trace_level: str = "off",
    sl_threshold_sec: float = 300.0,
    progress_callback: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
    raise_on_cancel: bool = False,
) -> ScenarioResult:
    """Incrementally run replications in batches until sequential stopping converges or ``n_max``.

    Reuses a single ``ProcessPoolExecutor`` across batches when ``n_workers != 1``
    to minimize Windows ``spawn`` overhead.
    """
    t0 = time.perf_counter()
    seed_int = _validate_common_args(
        seed=seed,
        n_workers=n_workers,
        trace_level=trace_level,
        sl_threshold_sec=sl_threshold_sec,
        alpha=alpha,
    )
    n_min_int = _validate_positive_int("n_min", n_min)
    n_max_int = _validate_positive_int("n_max", n_max)
    batch_int = _validate_positive_int("batch_size", batch_size)
    if n_max_int < n_min_int:
        raise ValueError(f"n_max ({n_max_int}) must be >= n_min ({n_min_int})")
    metrics_list = list(target_metrics)
    if not metrics_list:
        raise ValueError("target_metrics must not be empty")

    results_by_rep: dict[int, RunResult] = {}
    stopping: SequentialStopStatus | None = None
    cancelled = False
    next_rep = 0

    pool: ProcessPoolExecutor | None = (
        None if n_workers == 1 else ProcessPoolExecutor(max_workers=n_workers)
    )
    failed = False
    try:
        while len(results_by_rep) < n_max_int:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break

            if not results_by_rep:
                batch_n = min(n_min_int, n_max_int)
            else:
                batch_n = min(batch_int, n_max_int - len(results_by_rep))

            batch_reps = list(range(next_rep, next_rep + batch_n))
            next_rep += batch_n

            tasks: list[tuple[int, ReplicationPayload]] = [
                (r, (config, seed_int, r, trace_level, float(sl_threshold_sec)))
                for r in batch_reps
            ]

            batch_res, batch_cancelled = _execute_task_batch(
                tasks,
                n_workers=n_workers,
                executor=pool,
                total_planned=n_max_int,
                initial_completed=len(results_by_rep),
                progress_callback=progress_callback,
                cancel_event=cancel_event,
            )
            results_by_rep.update(batch_res)

            if results_by_rep:
                ordered_reps = sorted(results_by_rep.keys())
                ordered_results = [results_by_rep[r] for r in ordered_reps]
                values_by_metric = {
                    m: [
                        extract_run_metric(res, m, sl_tau=float(sl_threshold_sec))
                        for res in ordered_results
                    ]
                    for m in metrics_list
                }
                stopping = evaluate_sequential_stopping(
                    values_by_metric,
                    n_min=n_min_int,
                    rel_tol=float(rel_tol),
                    abs_tols=abs_tols,
                    alpha=float(alpha),
                    bonferroni=bool(bonferroni),
                )

            if batch_cancelled:
                cancelled = True
                break

            if stopping is not None and stopping.converged:
                break
    except BaseException:
        failed = True
        if pool is not None:
            pool.shutdown(wait=False, cancel_futures=True)
        raise
    finally:
        if not failed and pool is not None:
            if cancelled:
                pool.shutdown(wait=False, cancel_futures=True)
            else:
                pool.shutdown(wait=True)

    if cancelled and raise_on_cancel:
        raise RunCancelledError("run_until_converged was cancelled")

    ordered_reps = sorted(results_by_rep.keys())
    ordered_results = [results_by_rep[r] for r in ordered_reps]
    summary = aggregate_run_results(
        ordered_results,
        alpha=float(alpha),
        sl_tau=float(sl_threshold_sec),
    )

    return ScenarioResult(
        config_name=config.name,
        seed=seed_int,
        reps=ordered_reps,
        results=ordered_results,
        summary=summary,
        stopping=stopping,
        cancelled=cancelled,
        elapsed_sec=time.perf_counter() - t0,
    )


def run_paired_crn(
    config_a: ScenarioConfig,
    config_b: ScenarioConfig,
    *,
    seed: int = 42,
    n_reps: int = 20,
    metrics: Sequence[str] = (
        "sl",
        "wq1_mean",
        "p_lost",
        "instant_fill_rate_visit",
        "economic_cost_C",
    ),
    alpha: float = 0.05,
    n_workers: int | None = None,
    trace_level: str = "off",
    sl_threshold_sec: float = 300.0,
    progress_callback: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
    raise_on_cancel: bool = False,
) -> PairedCRNResult:
    """Run ``config_a`` and ``config_b`` on identical ``(seed, rep)`` pairs and compare via CRN."""
    t0 = time.perf_counter()
    seed_int = _validate_common_args(
        seed=seed,
        n_workers=n_workers,
        trace_level=trace_level,
        sl_threshold_sec=sl_threshold_sec,
        alpha=alpha,
    )
    n_reps_int = _validate_positive_int("n_reps", n_reps)
    metrics_list = list(metrics)
    if not metrics_list:
        raise ValueError("metrics must not be empty")

    rep_list = list(range(n_reps_int))
    tasks: list[tuple[tuple[str, int], ReplicationPayload]] = []
    for r in rep_list:
        tasks.append(
            (("A", r), (config_a, seed_int, r, trace_level, float(sl_threshold_sec)))
        )
        tasks.append(
            (("B", r), (config_b, seed_int, r, trace_level, float(sl_threshold_sec)))
        )

    results_by_key, cancelled = _execute_task_batch(
        tasks,
        n_workers=n_workers,
        executor=None,
        total_planned=len(tasks),
        initial_completed=0,
        progress_callback=progress_callback,
        cancel_event=cancel_event,
    )

    if cancelled and raise_on_cancel:
        raise RunCancelledError("run_paired_crn was cancelled")

    map_a: dict[int, RunResult] = {}
    map_b: dict[int, RunResult] = {}
    for (tag, r), res in results_by_key.items():
        if tag == "A":
            map_a[r] = res
        else:
            map_b[r] = res

    reps_a = sorted(map_a.keys())
    res_a_list = [map_a[r] for r in reps_a]
    reps_b = sorted(map_b.keys())
    res_b_list = [map_b[r] for r in reps_b]

    summary_a = aggregate_run_results(
        res_a_list, alpha=float(alpha), sl_tau=float(sl_threshold_sec)
    )
    summary_b = aggregate_run_results(
        res_b_list, alpha=float(alpha), sl_tau=float(sl_threshold_sec)
    )

    elapsed = time.perf_counter() - t0
    scenario_a = ScenarioResult(
        config_name=config_a.name,
        seed=seed_int,
        reps=reps_a,
        results=res_a_list,
        summary=summary_a,
        stopping=None,
        cancelled=cancelled,
        elapsed_sec=elapsed,
    )
    scenario_b = ScenarioResult(
        config_name=config_b.name,
        seed=seed_int,
        reps=reps_b,
        results=res_b_list,
        summary=summary_b,
        stopping=None,
        cancelled=cancelled,
        elapsed_sec=elapsed,
    )

    common_reps = sorted(set(reps_a) & set(reps_b))
    comparisons: dict[str, PairedComparisonResult] = {}
    if common_reps:
        for m in metrics_list:
            x_a = [
                extract_run_metric(map_a[r], m, sl_tau=float(sl_threshold_sec))
                for r in common_reps
            ]
            x_b = [
                extract_run_metric(map_b[r], m, sl_tau=float(sl_threshold_sec))
                for r in common_reps
            ]
            comparisons[m] = paired_crn_comparison(x_a, x_b, alpha=float(alpha))

    return PairedCRNResult(
        result_a=scenario_a,
        result_b=scenario_b,
        comparisons=comparisons,
        seed=seed_int,
        reps=common_reps,
        alpha=float(alpha),
        cancelled=cancelled,
        elapsed_sec=elapsed,
    )


__all__ = [
    "PairedCRNResult",
    "RunCancelledError",
    "ScenarioResult",
    "_run_replication_task",
    "run_paired_crn",
    "run_replications",
    "run_until_converged",
]
