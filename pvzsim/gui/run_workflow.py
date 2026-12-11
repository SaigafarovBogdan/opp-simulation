"""Synchronous scenario execution for the GUI, independent of its widgets."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass

from pvzsim.core.stats import RunResult
from pvzsim.model.config import SECONDS_PER_MINUTE, ScenarioConfig
from pvzsim.model.validator import ValidationResult, validate_config
from pvzsim.runtime import engine


@dataclass(frozen=True)
class RunOptions:
    """Options captured from the GUI before running a scenario."""

    seed: int = 42
    sl_threshold_sec: float = 300.0
    diagnostics: bool = False

    @classmethod
    def from_text(cls, seed: str, sl_minutes: str, diagnostics: bool) -> RunOptions:
        """Parse the seed and convert a service-level threshold from minutes to seconds."""
        seed_error = "Начальное значение генератора (seed) должно быть целым неотрицательным числом."
        try:
            seed_value = int(seed)
        except ValueError:
            raise ValueError(seed_error) from None
        if seed_value < 0:
            raise ValueError(seed_error)

        sl_error = "Порог SL в минутах должен быть конечным неотрицательным числом."
        try:
            threshold_sec = float(sl_minutes.replace(",", ".")) * SECONDS_PER_MINUTE
        except ValueError:
            raise ValueError(sl_error) from None
        if not math.isfinite(threshold_sec) or threshold_sec < 0.0:
            raise ValueError(sl_error)

        return cls(seed=seed_value, sl_threshold_sec=threshold_sec, diagnostics=diagnostics)


@dataclass(frozen=True)
class RunSession:
    """A simulation result and the scenario snapshot that produced it."""

    config: ScenarioConfig
    options: RunOptions
    result: RunResult
    validation: ValidationResult | None


def execute_run(config: ScenarioConfig, options: RunOptions) -> RunSession:
    """Run a single replication with a full trace and optional scenario diagnostics."""
    snapshot = deepcopy(config)
    result = engine.run(
        snapshot,
        seed=options.seed,
        trace_level="full",
        sl_threshold_sec=options.sl_threshold_sec,
    )
    validation = validate_config(snapshot) if options.diagnostics else None
    return RunSession(config=snapshot, options=options, result=result, validation=validation)


__all__ = ["RunOptions", "RunSession", "execute_run"]
