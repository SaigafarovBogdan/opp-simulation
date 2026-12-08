"""Unified event trace logger for DES execution, replay, and determinism checks."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from typing import Any

VALID_KINDS: frozenset[str] = frozenset(
    {
        "spawn",
        "fsm",
        "queue_enq",
        "queue_deq",
        "queue_reorder",
        "staff_bind",
        "staff_unbind",
        "stock",
        "signal",
        "end",
    }
)

VALID_LEVELS: frozenset[str] = frozenset({"off", "aggregates", "full"})

AGGREGATE_KINDS: frozenset[str] = frozenset({"spawn", "stock", "signal", "end"})


def _norm_float(value: float) -> float:
    """Normalize numeric scalars to finite Python floats without signed zero."""
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"Trace numeric value must be finite, got {value!r}")
    return 0.0 if num == 0.0 else num


def _canonicalize_value(value: Any) -> Any:
    """Recursively convert values into JSON-canonical Python primitives."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return _norm_float(value)
    if hasattr(value, "item") and callable(value.item):
        # Handle numpy scalars deterministically without importing numpy.
        return _canonicalize_value(value.item())
    if isinstance(value, dict):
        return {str(k): _canonicalize_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonicalize_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        items = [_canonicalize_value(item) for item in value]
        return sorted(items, key=lambda item: json.dumps(item, sort_keys=True, ensure_ascii=False))
    raise TypeError(f"Unsupported trace data value type: {type(value).__name__}")


@dataclass(frozen=True)
class TraceEvent:
    """Single immutable simulation trace event."""

    t: float
    kind: str
    ent: str
    station: str
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a canonical plain-dict representation of the event."""
        return {
            "t": _norm_float(self.t),
            "kind": self.kind,
            "ent": self.ent,
            "station": self.station,
            "data": _canonicalize_value(self.data),
        }


class TraceLogger:
    """Flat event trace recorder with deterministic canonical digest."""

    def __init__(self, level: str = "off") -> None:
        if level not in VALID_LEVELS:
            raise ValueError(f"Invalid trace level {level!r}; expected one of {sorted(VALID_LEVELS)}")
        self._level: str = level
        self._events: list[TraceEvent] = []

    @property
    def level(self) -> str:
        """Return the configured trace verbosity level."""
        return self._level

    @property
    def events(self) -> list[TraceEvent]:
        """Return a shallow copy of recorded trace events."""
        return list(self._events)

    def log(
        self,
        t: float,
        kind: str,
        ent: str,
        station: str,
        data: dict[str, Any] | None = None,
    ) -> None:
        """Record a trace event according to the active trace level."""
        if kind not in VALID_KINDS:
            raise ValueError(f"Invalid trace event kind {kind!r}; expected one of {sorted(VALID_KINDS)}")
        if self._level == "off":
            return
        if self._level == "aggregates" and kind not in AGGREGATE_KINDS:
            return
        payload = _canonicalize_value(data) if data is not None else {}
        if not isinstance(payload, dict):
            raise TypeError("Trace event data must be a dict or None")
        self._events.append(
            TraceEvent(
                t=_norm_float(t),
                kind=str(kind),
                ent=str(ent),
                station=str(station),
                data=payload,
            )
        )

    def clear(self) -> None:
        """Discard all recorded events."""
        self._events.clear()

    def to_canonical_bytes(self) -> bytes:
        """Serialize recorded events to deterministic UTF-8 canonical JSON bytes."""
        records = [ev.to_dict() for ev in self._events]
        serialized = json.dumps(
            records,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        return serialized.encode("utf-8")

    def digest(self) -> str:
        """Compute cross-platform SHA-256 hex digest of the canonical trace."""
        return hashlib.sha256(self.to_canonical_bytes()).hexdigest()
