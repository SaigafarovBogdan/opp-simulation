"""Core DES mathematical and state-machine primitives (no GUI dependencies)."""

from pvzsim.core.fsm import (
    CUSTOMER_INITIAL_STATE,
    CUSTOMER_TRANSITIONS,
    EMPLOYEE_INITIAL_STATE,
    EMPLOYEE_TRANSITIONS,
    FSM,
    ORDER_INITIAL_STATE,
    ORDER_TRANSITIONS,
    SHIPMENT_INITIAL_STATE,
    SHIPMENT_TRANSITIONS,
    IllegalTransitionError,
)

__all__ = [
    "CUSTOMER_INITIAL_STATE",
    "CUSTOMER_TRANSITIONS",
    "EMPLOYEE_INITIAL_STATE",
    "EMPLOYEE_TRANSITIONS",
    "FSM",
    "ORDER_INITIAL_STATE",
    "ORDER_TRANSITIONS",
    "SHIPMENT_INITIAL_STATE",
    "SHIPMENT_TRANSITIONS",
    "IllegalTransitionError",
]
