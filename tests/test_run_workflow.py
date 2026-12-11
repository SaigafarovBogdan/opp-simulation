"""Tests for the GUI's synchronous scenario execution contract."""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError

import pytest

from pvzsim.gui import run_workflow
from pvzsim.gui.run_workflow import RunOptions, execute_run
from pvzsim.model.config import ScenarioConfig
from pvzsim.model.validator import ValidationResult, validate_config


def test_run_options_defaults_and_parsing() -> None:
    assert RunOptions.from_text("42", "5", False) == RunOptions()
    assert RunOptions.from_text(" 7 ", " 2,5 ", True) == RunOptions(7, 150.0, True)
    assert RunOptions.from_text("0", "0.0", False) == RunOptions(0, 0.0, False)

    options = RunOptions()
    with pytest.raises(FrozenInstanceError):
        options.seed = 7  # type: ignore[misc]


@pytest.mark.parametrize("seed", ["", "-1", "1,5", "1.0", "NaN", "inf"])
def test_run_options_reject_invalid_seed(seed: str) -> None:
    with pytest.raises(ValueError, match="целым неотрицательным числом"):
        RunOptions.from_text(seed, "5", False)


@pytest.mark.parametrize("minutes", ["", "abc", "-0,5", "nan", "inf", "-inf", "1e307"])
def test_run_options_reject_invalid_sl_threshold(minutes: str) -> None:
    with pytest.raises(ValueError, match="Порог SL в минутах"):
        RunOptions.from_text("42", minutes, False)


@pytest.mark.parametrize("mode", ["exogenous_A", "endogenous_B"])
@pytest.mark.parametrize("diagnostics", [False, True])
def test_execute_run_captures_scenario_and_options(
    mode: str, diagnostics: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = ScenarioConfig.default_ozon()
    cfg.general.mode = mode
    cfg.general.horizon_days = 1.0
    cfg.general.warmup_days = 0.0
    cfg.arrivals.promo_mults = [0.5]
    options = RunOptions.from_text("17", "2,5", diagnostics)
    validated_configs: list[ScenarioConfig] = []

    def record_validation(config: ScenarioConfig) -> ValidationResult:
        validated_configs.append(config)
        return validate_config(config)

    monkeypatch.setattr(run_workflow, "validate_config", record_validation)
    session = execute_run(cfg, options)

    assert session.config == cfg
    assert session.config is not cfg
    assert session.options == RunOptions(17, 150.0, diagnostics)
    result = session.result
    assert result.seed == options.seed
    assert result.sl_threshold_sec == options.sl_threshold_sec
    assert result.trace_events
    assert any(event.kind == "fsm" for event in result.trace_events)
    assert result.order_conservation_ok
    assert result.order_conservation_expected == result.order_conservation_observed
    assert max(
        result.little_queue_diff,
        result.little_queue_diff_full,
        result.little_dock_diff,
        result.little_dock_diff_full,
        result.little_shelf_diff,
        result.little_shelf_diff_full,
    ) <= 1e-6

    if diagnostics:
        assert len(validated_configs) == 1
        assert validated_configs[0] is session.config
        assert session.validation is not None
        assert session.validation.is_valid
        assert session.validation.rho_profile
    else:
        assert not validated_configs
        assert session.validation is None

    cfg.general.horizon_days = 2.0
    cfg.arrivals.promo_mults[0] = 2.0
    cfg.operations.handover.params["k"] = 5
    assert session.config.general.horizon_days == 1.0
    assert session.config.arrivals.promo_mults == [0.5]
    assert session.config.operations.handover.params["k"] == 2
    with pytest.raises(FrozenInstanceError):
        session.config = cfg  # type: ignore[misc]


def test_execute_run_does_not_block_on_positive_infinite_gamma() -> None:
    cfg = ScenarioConfig.default_ozon()
    cfg.general.mode = "exogenous_A"
    cfg.general.horizon_days = 1.0
    cfg.general.warmup_days = 0.0
    cfg.customer.balk_gamma = math.inf

    session = execute_run(cfg, RunOptions(diagnostics=True))

    assert session.config.customer.balk_gamma == math.inf
    assert session.result.arrivals_total > 0
    assert session.validation is not None
    assert {issue.code for issue in session.validation.errors} == {"CUSTOMER_INVALID_BALK_GAMMA"}
