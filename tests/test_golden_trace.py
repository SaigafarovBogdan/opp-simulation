"""Golden-trace SHA-256 regression test for Stage 14 (`pvzsim`)."""

from __future__ import annotations

import json

import pytest

from pvzsim.model.config import ScenarioConfig
from pvzsim.runtime.engine import run

GOLDEN_SEED: int = 42
GOLDEN_REP: int = 0
GOLDEN_HORIZON_DAYS: float = 2.0
GOLDEN_WARMUP_DAYS: float = 0.0
# The shift clock runs before other events at its boundaries and logs only the signal and day.
GOLDEN_TRACE_DIGEST: str = "483899e05f86d2a3c9e4357f4941ea0823d71d42a9cdd19bc4ff895e8ec65f7b"
GOLDEN_EVENTS_COUNT: int = 8380
GOLDEN_ARRIVALS_TOTAL: int = 304
GOLDEN_SERVED_COUNT: int = 252
GOLDEN_EXPECTED_PARCEL_SLOTS: int = 699


def _make_golden_config() -> ScenarioConfig:
    cfg = ScenarioConfig.default_ozon()
    cfg.general.mode = "endogenous_B"
    cfg.general.horizon_days = GOLDEN_HORIZON_DAYS
    cfg.general.warmup_days = GOLDEN_WARMUP_DAYS
    return cfg


def test_golden_trace_digest_and_key_counters() -> None:
    """Reference 2-day default_ozon run matches frozen SHA-256 trace_digest and KPIs."""
    cfg = _make_golden_config()
    res = run(cfg, seed=GOLDEN_SEED, rep=GOLDEN_REP, trace_level="full")

    assert res.trace_digest == GOLDEN_TRACE_DIGEST
    assert res.events_count == GOLDEN_EVENTS_COUNT
    assert res.arrivals_total == GOLDEN_ARRIVALS_TOTAL
    assert res.served_count == GOLDEN_SERVED_COUNT
    assert res.order_conservation_ok is True
    assert res.order_conservation_expected == GOLDEN_EXPECTED_PARCEL_SLOTS
    assert res.order_conservation_observed == GOLDEN_EXPECTED_PARCEL_SLOTS
    assert res.little_queue_diff_full < 1e-6
    assert res.little_dock_diff_full < 1e-6
    assert res.little_shelf_diff_full < 1e-6
    assert res.instant_fill_rate_visit == pytest.approx(0.8371212121212122)
    assert res.sl(300.0) == pytest.approx(0.8289473684210527)


def test_golden_trace_cross_process_pythonhashseed_reproducibility(run_python_with_hashseed) -> None:
    """Golden trace_digest matches bitwise across separate Python processes with distinct PYTHONHASHSEED."""
    in_proc = run(_make_golden_config(), seed=GOLDEN_SEED, rep=GOLDEN_REP, trace_level="full")

    script = (
        "import json; "
        "from pvzsim.model.config import ScenarioConfig; "
        "from pvzsim.runtime.engine import run; "
        "cfg = ScenarioConfig.default_ozon(); "
        f"cfg.general.horizon_days = {GOLDEN_HORIZON_DAYS}; "
        f"cfg.general.warmup_days = {GOLDEN_WARMUP_DAYS}; "
        f"res = run(cfg, seed={GOLDEN_SEED}, rep={GOLDEN_REP}, trace_level='full'); "
        "print(json.dumps({"
        "'digest': res.trace_digest, "
        "'events': res.events_count, "
        "'arrivals': res.arrivals_total, "
        "'served': res.served_count, "
        "'orders': res.order_conservation_observed"
        "}))"
    )
    out_1 = json.loads(run_python_with_hashseed(script, "1"))
    out_2 = json.loads(run_python_with_hashseed(script, "987654321"))

    assert out_1["digest"] == GOLDEN_TRACE_DIGEST
    assert out_2["digest"] == GOLDEN_TRACE_DIGEST
    assert in_proc.trace_digest == out_1["digest"] == out_2["digest"]
    assert out_1["events"] == out_2["events"] == GOLDEN_EVENTS_COUNT
    assert out_1["arrivals"] == out_2["arrivals"] == GOLDEN_ARRIVALS_TOTAL
    assert out_1["served"] == out_2["served"] == GOLDEN_SERVED_COUNT
    assert out_1["orders"] == out_2["orders"] == GOLDEN_EXPECTED_PARCEL_SLOTS


def test_golden_trace_detects_seed_and_config_changes() -> None:
    """Trace digest is sensitive to seed, rep, and logistics policy perturbations."""
    cfg_base = _make_golden_config()
    cfg_hot = _make_golden_config()
    cfg_hot.logistics.hot_pick = True

    res_rep1 = run(cfg_base, seed=GOLDEN_SEED, rep=1, trace_level="full")
    res_hot = run(cfg_hot, seed=GOLDEN_SEED, rep=GOLDEN_REP, trace_level="full")

    assert res_rep1.trace_digest != GOLDEN_TRACE_DIGEST
    assert res_hot.trace_digest != GOLDEN_TRACE_DIGEST
