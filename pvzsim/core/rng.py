"""Deterministic cross-platform RNG stream factory for pvzsim.

Uses ``zlib.crc32`` and explicit ``numpy.random.SeedSequence`` entropy lists
instead of Python's built-in ``hash()`` (which depends on ``PYTHONHASHSEED``)
or sequential ``SeedSequence.spawn()`` (which depends on call order).
"""

from __future__ import annotations

import zlib
from typing import Union

import numpy as np

IntLike = Union[int, np.integer]


def _validate_non_negative_int(name: str, value: IntLike) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be int, got {type(value).__name__}")
    int_val = int(value)
    if int_val < 0:
        raise ValueError(f"{name} must be non-negative, got {int_val}")
    return int_val


def stream_key_hash(stream_key: str) -> int:
    """Return a deterministic unsigned 32-bit CRC32 hash for ``stream_key``."""
    if not isinstance(stream_key, str):
        raise TypeError(f"stream_key must be str, got {type(stream_key).__name__}")
    return int(zlib.crc32(stream_key.encode("utf-8")) & 0xFFFFFFFF)


def make_seed_sequence(
    master_seed: IntLike,
    rep: IntLike,
    stream_key: str,
    index: IntLike = 0,
) -> np.random.SeedSequence:
    """Create a deterministic ``SeedSequence`` from ``(master_seed, rep, stream_key, index)``."""
    seed_int = _validate_non_negative_int("master_seed", master_seed)
    rep_int = _validate_non_negative_int("rep", rep)
    idx_int = _validate_non_negative_int("index", index)
    key_hash = stream_key_hash(stream_key)
    return np.random.SeedSequence([seed_int, rep_int, int(key_hash), idx_int])


def make_rng(
    master_seed: IntLike,
    rep: IntLike,
    stream_key: str,
    index: IntLike = 0,
) -> np.random.Generator:
    """Create a deterministic ``numpy.random.Generator`` for an entity or stream.

    Implements the contract from SMO.md section 2.5:
    ``key_hash = zlib.crc32(stream_key.encode("utf-8"))`` and
    ``np.random.SeedSequence([int(master_seed), int(rep), int(key_hash), int(index)])``.
    """
    ss = make_seed_sequence(master_seed, rep, stream_key, index)
    return np.random.default_rng(ss)


def derive_seed_int(
    master_seed: IntLike,
    rep: IntLike,
    stream_key: str,
    index: IntLike = 0,
    bits: int = 32,
) -> int:
    """Derive a deterministic unsigned 32-bit or 64-bit integer seed."""
    if bits not in (32, 64):
        raise ValueError(f"bits must be 32 or 64, got {bits}")
    ss = make_seed_sequence(master_seed, rep, stream_key, index)
    dtype = np.uint32 if bits == 32 else np.uint64
    return int(ss.generate_state(1, dtype=dtype)[0])


__all__ = [
    "derive_seed_int",
    "make_rng",
    "make_seed_sequence",
    "stream_key_hash",
]
