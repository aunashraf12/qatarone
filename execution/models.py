"""Execution states, evidence types and the allowed-transition table.

Execution is separate from planning: a task can be *ready* in the plan while its
execution step is still *pending*. Completion evidence is always explicit:

* ``mock_execution``      – produced by the simulation provider (demo only),
* ``user_reported``       – the user said they completed it on an official channel,
* ``externally_verified`` – confirmed by an authorised agency API (none exist yet).

Nothing marks a government transaction as submitted because a button was clicked
or a model said so.
"""
from __future__ import annotations

from enum import Enum


class ExecState(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    AWAITING_USER = "awaiting_user"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    SKIPPED = "skipped"
    UNAVAILABLE = "unavailable"


class Evidence(str, Enum):
    NONE = "none"
    MOCK = "mock_execution"
    USER_REPORTED = "user_reported"
    EXTERNALLY_VERIFIED = "externally_verified"


class CheckpointKind(str, Enum):
    USER_INPUT = "user_input"
    AUTHENTICATION = "authentication"
    CONSENT = "consent"
    DOCUMENT_CONFIRMATION = "document_confirmation"
    PAYMENT = "payment"


TRANSITIONS: dict[ExecState, set[ExecState]] = {
    ExecState.PENDING: {ExecState.RUNNING, ExecState.SKIPPED, ExecState.UNAVAILABLE},
    ExecState.RUNNING: {ExecState.AWAITING_USER, ExecState.SUCCEEDED, ExecState.FAILED, ExecState.UNAVAILABLE},
    ExecState.AWAITING_USER: {ExecState.RUNNING, ExecState.SKIPPED, ExecState.FAILED},
    ExecState.FAILED: {ExecState.RUNNING, ExecState.SKIPPED},
    ExecState.SKIPPED: {ExecState.PENDING},
    ExecState.UNAVAILABLE: {ExecState.PENDING},
    ExecState.SUCCEEDED: set(),
}

EVIDENCE_LABELS = {
    Evidence.NONE: "Not completed",
    Evidence.MOCK: "Simulated (demo only, nothing was submitted)",
    Evidence.USER_REPORTED: "Self-reported by you (not verified)",
    Evidence.EXTERNALLY_VERIFIED: "Verified by the agency",
}

STATE_LABELS = {
    ExecState.PENDING: "Pending", ExecState.RUNNING: "Running", ExecState.AWAITING_USER: "Waiting for you",
    ExecState.SUCCEEDED: "Done", ExecState.FAILED: "Failed", ExecState.SKIPPED: "Skipped",
    ExecState.UNAVAILABLE: "Unavailable",
}


class TransitionError(ValueError):
    """A requested transition is not allowed (safe to display)."""


def check_transition(current: ExecState, target: ExecState) -> None:
    if target not in TRANSITIONS[current]:
        raise TransitionError(f"Cannot move a step from “{STATE_LABELS[current]}” to “{STATE_LABELS[target]}”.")
