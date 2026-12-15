"""Compatibility exports for the shared operating-mode contracts."""

from gridtwin.core.operating import (
    FaultEvent,
    FaultKind,
    GridModeEvent,
    OperatingConstraintViolation,
    OperatingMode,
    OperatingModeError,
    OperatingStateMachine,
    ReconnectionCheck,
    ReconnectionLimits,
    ReconnectionValidation,
    validate_reconnection,
)

__all__ = (
    "FaultEvent",
    "FaultKind",
    "GridModeEvent",
    "OperatingConstraintViolation",
    "OperatingMode",
    "OperatingModeError",
    "OperatingStateMachine",
    "ReconnectionCheck",
    "ReconnectionLimits",
    "ReconnectionValidation",
    "validate_reconnection",
)
