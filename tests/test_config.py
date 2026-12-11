"""Tests for ScenarioConfig, field metadata, unit conversions, and JSON round-trip."""

from __future__ import annotations

import json
from dataclasses import fields, is_dataclass
from pathlib import Path

import pytest

from pvzsim.model.config import (
    ArrivalsConfig,
    CustomerConfig,
    DistConfig,
    EmployeeConfig,
    FlightSchedule,
    GeneralConfig,
    LogisticsConfig,
    OperationsConfig,
    SECONDS_PER_DAY,
    SECONDS_PER_HOUR,
    SECONDS_PER_MINUTE,
    ScenarioConfig,
    ShiftInterval,
    StaffConfig,
)
from pvzsim.model.schedule import daily_open_windows


def _iter_dataclass_classes() -> list[type]:
    return [
        ScenarioConfig,
        GeneralConfig,
        ArrivalsConfig,
        OperationsConfig,
        CustomerConfig,
        StaffConfig,
        EmployeeConfig,
        ShiftInterval,
        LogisticsConfig,
        FlightSchedule,
        DistConfig,
    ]


def test_default_ozon_preset_values() -> None:
    cfg = ScenarioConfig.default_ozon()

    assert cfg.name == "default_ozon"
    assert cfg.general.mode == "endogenous_B"
    assert cfg.general.horizon_days == 7.0
    assert cfg.general.warmup_days == 2.0
    assert daily_open_windows(cfg.staff, 0) == [(9.0 * SECONDS_PER_HOUR, 21.0 * SECONDS_PER_HOUR)]

    # Arrivals: 12 hourly bins 09:00..21:00 summing to ~165 visits/day; E[n] = 1.3 parcels/order
    assert len(cfg.arrivals.breaks_sec) == 13
    assert len(cfg.arrivals.rates_visit_per_sec) == 12
    assert len(cfg.arrivals.rates_order_per_sec) == 12
    daily_visits = sum(
        r * (b1 - b0)
        for r, b0, b1 in zip(
            cfg.arrivals.rates_visit_per_sec,
            cfg.arrivals.breaks_sec[:-1],
            cfg.arrivals.breaks_sec[1:],
        )
    )
    assert daily_visits == pytest.approx(165.0)
    mean_parcels = sum(k * p for k, p in cfg.arrivals.parcels_per_order_pmf.items())
    assert mean_parcels == pytest.approx(1.3)

    # Operations catalog (SMO.md 2.1, in seconds)
    assert cfg.operations.identify.mean == pytest.approx(15.0)
    assert cfg.operations.search.mean == pytest.approx(30.0)
    assert cfg.operations.search.shift == pytest.approx(5.0)
    assert cfg.operations.fitting.mean == pytest.approx(240.0)
    assert cfg.operations.handover.mean == pytest.approx(20.0)
    assert cfg.operations.return_process.mean == pytest.approx(180.0)
    assert cfg.operations.unload.mean == pytest.approx(240.0)
    assert cfg.operations.scan.mean == pytest.approx(14.0)
    assert cfg.operations.shelve.mean == pytest.approx(18.0)

    # Customer & Staff & Logistics
    assert cfg.customer.K_q == 12
    assert cfg.customer.wait_policy == "informed"
    assert cfg.customer.eta_max_wait_sec == pytest.approx(1800.0)
    assert cfg.customer.partial_policy == "split_pickup"

    assert len(cfg.staff.employees) == 2
    assert cfg.staff.c_fitting == 3
    assert cfg.staff.dispatch_policy == "non_preemptive_steps"
    assert set(cfg.staff.class_priorities.keys()) == {0, 1, 2, 3, 4, 5}

    assert len(cfg.logistics.flights) == 2
    assert cfg.logistics.K_s == 550
    assert cfg.logistics.K_ret == 80
    assert cfg.logistics.T_store_sec == pytest.approx(7.0 * SECONDS_PER_DAY)
    assert cfg.logistics.notify_at == "shelve"
    assert cfg.logistics.overflow_policy == "BLOCK"


def test_all_config_fields_have_gui_metadata() -> None:
    required_keys = {"label", "unit", "min_val", "max_val", "choices", "description", "display_unit"}
    for cls in _iter_dataclass_classes():
        assert is_dataclass(cls)
        for f in fields(cls):
            assert required_keys.issubset(f.metadata.keys()), f"Missing metadata keys on {cls.__name__}.{f.name}"
            assert isinstance(f.metadata["label"], str) and f.metadata["label"].strip()
            assert isinstance(f.metadata["unit"], str) and f.metadata["unit"].strip()

    # Spot-check enum choices metadata for auto-inspector dropdowns
    gen_fields = {f.name: f.metadata for f in fields(GeneralConfig)}
    assert gen_fields["mode"]["choices"] == ("endogenous_B", "exogenous_A")
    assert set(gen_fields) == {"mode", "horizon_days", "warmup_days"}

    staff_fields = {f.name: f.metadata for f in fields(StaffConfig)}
    assert staff_fields["dispatch_policy"]["choices"] == (
        "non_preemptive_steps",
        "aging",
        "preemptive_resume",
    )

    log_fields = {f.name: f.metadata for f in fields(LogisticsConfig)}
    assert log_fields["overflow_policy"]["choices"] == ("BLOCK", "PARTIAL", "OVERFLOW_ZONE")
    assert log_fields["notify_at"]["choices"] == ("scan", "shelve")


def test_json_roundtrip_external_units_and_file_io(tmp_path: Path) -> None:
    cfg = ScenarioConfig.default_ozon()
    cfg.name = "roundtrip_ozon"
    cfg.staff.employees[0].shifts[0].start_sec = 8.5 * SECONDS_PER_HOUR
    cfg.staff.employees[0].shifts[0].end_sec = 21.5 * SECONDS_PER_HOUR
    cfg.customer.eta_max_wait_sec = 45.0 * SECONDS_PER_MINUTE
    cfg.staff.employees[0].shifts[0].break_start_sec = 13.5 * SECONDS_PER_HOUR
    cfg.staff.employees[0].shifts[0].break_end_sec = 14.0 * SECONDS_PER_HOUR
    cfg.staff.employees[1].weekdays = [4, 5, 6]
    cfg.logistics.T_store_sec = 5.0 * SECONDS_PER_DAY
    cfg.operations.admin = DistConfig(
        family="pert",
        mean=180.0,
        scv=0.2,
        three_point=(120.0, 160.0, 300.0),
    )

    json_path = tmp_path / "scenario.json"
    json_str = cfg.to_json(json_path, external_units=True)
    raw = json.loads(json_str)

    # Check external units in serialized JSON
    assert raw["units"] == "external"
    assert set(raw["general"]) == {"mode", "horizon_days", "warmup_days"}
    assert raw["arrivals"]["breaks_hour"][0] == pytest.approx(9.0)
    assert raw["arrivals"]["rates_visit_per_hour"][0] == pytest.approx(6.0)
    assert raw["arrivals"]["rates_order_per_hour"][-1] == pytest.approx(16.0)
    assert raw["customer"]["eta_max_wait_min"] == pytest.approx(45.0)
    assert raw["staff"]["employees"][0]["shifts"][0]["start_hour"] == pytest.approx(8.5)
    assert raw["staff"]["employees"][0]["shifts"][0]["end_hour"] == pytest.approx(21.5)
    assert raw["staff"]["employees"][0]["shifts"][0]["break_start_hour"] == pytest.approx(13.5)
    assert raw["logistics"]["outbound_arrival_hour"] == pytest.approx(20.0)
    assert raw["logistics"]["T_store_days"] == pytest.approx(5.0)
    assert raw["logistics"]["flights"][1]["arrival_hour"] == pytest.approx(17.5)

    # Load from JSON string and from Path / str path
    loaded_from_str = ScenarioConfig.from_json(json_str)
    loaded_from_path = ScenarioConfig.from_json(json_path)
    loaded_from_path_str = ScenarioConfig.from_json(str(json_path))

    for loaded in (loaded_from_str, loaded_from_path, loaded_from_path_str):
        assert loaded.name == "roundtrip_ozon"
        assert daily_open_windows(loaded.staff, 0) == [(8.5 * SECONDS_PER_HOUR, 21.5 * SECONDS_PER_HOUR)]
        assert loaded.customer.eta_max_wait_sec == pytest.approx(45.0 * SECONDS_PER_MINUTE)
        assert loaded.logistics.T_store_sec == pytest.approx(5.0 * SECONDS_PER_DAY)
        assert loaded.arrivals.breaks_sec == pytest.approx(cfg.arrivals.breaks_sec)
        assert loaded.arrivals.rates_visit_per_sec == pytest.approx(cfg.arrivals.rates_visit_per_sec)
        assert loaded.arrivals.rates_order_per_sec == pytest.approx(cfg.arrivals.rates_order_per_sec)
        assert loaded.staff.employees[0].shifts[0].break_start_sec == pytest.approx(13.5 * SECONDS_PER_HOUR)
        assert loaded.staff.employees[0].shifts[0].break_end_sec == pytest.approx(14.0 * SECONDS_PER_HOUR)
        assert loaded.staff.employees[1].weekdays == [4, 5, 6]
        assert isinstance(loaded.operations.admin.three_point, tuple)
        assert loaded.operations.admin.three_point == pytest.approx((120.0, 160.0, 300.0))

        # Integer dict keys must be restored as int, not str
        assert all(isinstance(k, int) for k in loaded.arrivals.parcels_per_order_pmf)
        assert all(isinstance(k, int) for k in loaded.arrivals.visit_lag_days_pmf)
        assert all(isinstance(k, int) for k in loaded.staff.class_priorities)
        assert loaded.arrivals.parcels_per_order_pmf == cfg.arrivals.parcels_per_order_pmf
        assert loaded.arrivals.visit_lag_days_pmf == cfg.arrivals.visit_lag_days_pmf
        assert loaded.staff.class_priorities == cfg.staff.class_priorities


def test_dict_and_json_roundtrip_internal_seconds() -> None:
    cfg = ScenarioConfig.default_ozon()
    internal_dict = cfg.to_dict(external_units=False)
    assert internal_dict["units"] == "internal_sec"
    assert internal_dict["staff"]["employees"][0]["shifts"][0]["start_sec"] == 9.0 * SECONDS_PER_HOUR
    assert internal_dict["logistics"]["T_store_sec"] == pytest.approx(7.0 * SECONDS_PER_DAY)

    restored_from_dict = ScenarioConfig.from_dict(internal_dict)
    assert restored_from_dict == cfg

    internal_json = cfg.to_json(external_units=False)
    restored_from_json = ScenarioConfig.from_json(internal_json)
    assert restored_from_json == cfg


def test_legacy_general_schedule_is_ignored_when_loading_json() -> None:
    payload = ScenarioConfig.default_ozon().to_dict(external_units=True)
    payload["general"].update(open_hour=0, close_hour=24, round_the_clock=True, close_policy="hard_close")
    cfg = ScenarioConfig.from_json(json.dumps(payload))

    assert daily_open_windows(cfg.staff, 0) == [(9.0 * SECONDS_PER_HOUR, 21.0 * SECONDS_PER_HOUR)]
    assert set(json.loads(cfg.to_json())["general"]) == {"mode", "horizon_days", "warmup_days"}


@pytest.mark.parametrize("legacy_value", ["ignore", "zero_cap"])
def test_legacy_break_policy_is_ignored_but_break_times_are_preserved(legacy_value: str) -> None:
    payload = ScenarioConfig.default_ozon().to_dict(external_units=True)
    payload["staff"]["break_policy"] = legacy_value
    payload["staff"]["employees"][0]["shifts"][0].update(break_start_hour=13, break_end_hour=13.5)

    cfg = ScenarioConfig.from_json(json.dumps(payload))

    shift = cfg.staff.employees[0].shifts[0]
    assert (shift.break_start_sec, shift.break_end_sec) == (13 * SECONDS_PER_HOUR, 13.5 * SECONDS_PER_HOUR)
    assert "break_policy" not in json.loads(cfg.to_json())["staff"]


def test_dist_config_unit_conversions_on_boundary() -> None:
    d_min = DistConfig.from_dict(
        {
            "family": "pert",
            "mean": 4.0,
            "scv": 0.3,
            "shift": 0.5,
            "trunc_min": 1.0,
            "trunc_max": 10.0,
            "three_point": [1.0, 3.0, 9.0],
            "unit": "min",
        }
    )
    assert d_min.mean == pytest.approx(240.0)
    assert d_min.shift == pytest.approx(30.0)
    assert d_min.trunc_min == pytest.approx(60.0)
    assert d_min.trunc_max == pytest.approx(600.0)
    assert d_min.three_point == pytest.approx((60.0, 180.0, 540.0))

    d_mix = DistConfig.from_dict(
        {
            "family": "mix",
            "mean": 1.0,
            "scv": 1.5,
            "unit": "hour",
            "mix_components": [
                {"weight": 0.9, "family": "normal_pos", "mean": 3.0, "scv": 0.2, "unit": "min"},
                {"weight": 0.1, "dist": {"family": "gamma", "mean": 2.0, "scv": 0.5, "unit": "hour"}},
            ],
        }
    )
    assert d_mix.mean == pytest.approx(3600.0)
    assert d_mix.mix_components is not None
    assert d_mix.mix_components[0]["mean"] == pytest.approx(180.0)
    assert d_mix.mix_components[1]["dist"]["mean"] == pytest.approx(7200.0)


def test_invalid_config_inputs_raise(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        DistConfig.from_dict({"family": "gamma", "mean": 10.0, "unit": "weeks"})

    with pytest.raises(ValueError):
        DistConfig.from_dict({"family": "pert", "three_point": [1.0, 2.0]})

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError):
        ScenarioConfig.from_json(bad_json)

    with pytest.raises(TypeError):
        ScenarioConfig.from_json(123)  # type: ignore[arg-type]
