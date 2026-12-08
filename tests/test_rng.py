"""Unit and cross-process determinism tests for pvzsim.core.rng."""

from __future__ import annotations

import json
import zlib

import numpy as np
import pytest

from pvzsim.core.rng import (
    derive_seed_int,
    make_rng,
    make_seed_sequence,
    stream_key_hash,
)


def test_make_rng_same_arguments_identical() -> None:
    rng_a = make_rng(master_seed=42, rep=0, stream_key="customer", index=17)
    rng_b = make_rng(master_seed=42, rep=0, stream_key="customer", index=17)

    assert np.array_equal(rng_a.random(25), rng_b.random(25))
    assert np.array_equal(
        rng_a.integers(0, 10_000, size=25),
        rng_b.integers(0, 10_000, size=25),
    )
    assert np.array_equal(
        rng_a.exponential(scale=12.5, size=25),
        rng_b.exponential(scale=12.5, size=25),
    )


def test_make_rng_default_index_matches_zero() -> None:
    rng_default = make_rng(100, 2, "order")
    rng_zero = make_rng(100, 2, "order", index=0)
    assert np.array_equal(rng_default.random(10), rng_zero.random(10))


def test_make_rng_matches_smoke_contract_crc32_seed_sequence() -> None:
    key = "shipment"
    expected_crc = zlib.crc32(key.encode("utf-8"))
    assert stream_key_hash(key) == expected_crc

    expected_rng = np.random.default_rng(
        np.random.SeedSequence([2025, 4, int(expected_crc), 9])
    )
    actual_rng = make_rng(2025, 4, key, 9)
    assert np.array_equal(actual_rng.random(30), expected_rng.random(30))


def test_make_rng_cross_process_determinism_different_pythonhashseed(
    run_python_with_hashseed,
) -> None:
    script = (
        "import json; "
        "from pvzsim.core.rng import make_rng, derive_seed_int; "
        "payload = {"
        "'builtin_hash': hash('customer'), "
        "'customer': make_rng(777, 3, 'customer', 12).random(8).tolist(), "
        "'order': make_rng(777, 3, 'order', 12).random(8).tolist(), "
        "'shipment': make_rng(777, 3, 'shipment', 12).random(8).tolist(), "
        "'seed32': derive_seed_int(777, 3, 'customer', 12, bits=32), "
        "'seed64': derive_seed_int(777, 3, 'customer', 12, bits=64), "
        "}; "
        "print(json.dumps(payload))"
    )

    out_1 = json.loads(run_python_with_hashseed(script, "1"))
    out_2 = json.loads(run_python_with_hashseed(script, "999999"))

    assert out_1["builtin_hash"] != out_2["builtin_hash"]
    assert out_1["customer"] == out_2["customer"]
    assert out_1["order"] == out_2["order"]
    assert out_1["shipment"] == out_2["shipment"]
    assert out_1["seed32"] == out_2["seed32"]
    assert out_1["seed64"] == out_2["seed64"]


def test_stream_independence_across_stream_keys() -> None:
    keys = ["customer", "order", "shipment"]
    samples = {k: make_rng(42, 0, k, 0).random(5000) for k in keys}

    for i, k1 in enumerate(keys):
        for k2 in keys[i + 1 :]:
            assert not np.array_equal(samples[k1], samples[k2])
            corr = float(np.corrcoef(samples[k1], samples[k2])[0, 1])
            assert abs(corr) < 0.05


def test_stream_independence_across_reps_and_indices() -> None:
    rep_samples = [make_rng(42, rep, "customer", 5).random(5000) for rep in range(4)]
    for i in range(len(rep_samples)):
        for j in range(i + 1, len(rep_samples)):
            assert not np.array_equal(rep_samples[i], rep_samples[j])
            corr = float(np.corrcoef(rep_samples[i], rep_samples[j])[0, 1])
            assert abs(corr) < 0.05

    idx_samples = [make_rng(42, 1, "order", idx).random(5000) for idx in (0, 1, 2, 99)]
    for i in range(len(idx_samples)):
        for j in range(i + 1, len(idx_samples)):
            assert not np.array_equal(idx_samples[i], idx_samples[j])
            corr = float(np.corrcoef(idx_samples[i], idx_samples[j])[0, 1])
            assert abs(corr) < 0.05


def test_stream_independence_from_consumption_order_crn() -> None:
    # Consuming from "order" must not perturb "customer" stream (no shared state / .spawn())
    cust_before = make_rng(11, 2, "customer", 8).random(15)
    order_rng = make_rng(11, 2, "order", 8)
    _ = order_rng.random(10_000)
    cust_after = make_rng(11, 2, "customer", 8).random(15)
    assert np.array_equal(cust_before, cust_after)


def test_derive_seed_int_and_seed_sequence() -> None:
    ss = make_seed_sequence(1, 2, "arrivals", 3)
    assert isinstance(ss, np.random.SeedSequence)

    s32 = derive_seed_int(1, 2, "arrivals", 3, bits=32)
    s64 = derive_seed_int(1, 2, "arrivals", 3, bits=64)
    assert 0 <= s32 < 2**32
    assert 0 <= s64 < 2**64
    assert s32 == derive_seed_int(1, 2, "arrivals", 3, bits=32)
    assert s64 == derive_seed_int(1, 2, "arrivals", 3, bits=64)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"master_seed": -1, "rep": 0, "stream_key": "customer", "index": 0},
        {"master_seed": 1, "rep": -1, "stream_key": "customer", "index": 0},
        {"master_seed": 1, "rep": 0, "stream_key": "customer", "index": -5},
    ],
)
def test_negative_integers_raise_value_error(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        make_rng(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"master_seed": True, "rep": 0, "stream_key": "customer", "index": 0},
        {"master_seed": 1, "rep": 0, "stream_key": 123, "index": 0},
        {"master_seed": 1, "rep": 0.5, "stream_key": "customer", "index": 0},
    ],
)
def test_invalid_types_raise_type_error(kwargs: dict) -> None:
    with pytest.raises(TypeError):
        make_rng(**kwargs)


def test_derive_seed_int_invalid_bits() -> None:
    with pytest.raises(ValueError):
        derive_seed_int(1, 0, "customer", 0, bits=16)
