"""Normalized request/result/error model (issue FlossWare/thinkpad-p1-gen8#26).

All times are ``time.monotonic()`` seconds (absolute deadlines, durations as
floats).  Token counts are integers counted with the model's own tokenizer --
never estimated from character counts.

Design rules enforced across this module:

* **No silent fallback.**  A result records the backend and device that
  actually executed it.  A backend that cannot serve the requested device
  must raise :class:`DeviceUnavailableError`, not execute elsewhere.
* **Discovery is not readiness, readiness is not execution.**  Device
  presence lives in :mod:`accelerator.contracts.devices`; the only proof of
  execution is a completed result's ``executed_on``.
* **Deadlines span queue wait and execution.**  ``deadline`` is absolute
  monotonic time; a request that expires while queued must never be
  dispatched afterwards.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Requests
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class InferenceRequest:
    """One normalized inference request, backend-agnostic.

    ``prompt`` is plain text (protocol adapters convert from OpenAI /
    Anthropic / native shapes before submission).  ``session`` is an opaque
    conversation key; backends without session support treat each request
    independently.  ``deadline`` is an absolute ``time.monotonic()`` value or
    ``None`` for no deadline; it bounds queue wait AND execution together.
    """

    request_id: str
    model: str
    prompt: str
    max_new_tokens: int
    session: Optional[str] = None
    deadline: Optional[float] = None
    created: float = field(default_factory=time.monotonic)
    metadata: dict = field(default_factory=dict)

    def seconds_left(self, now: Optional[float] = None) -> Optional[float]:
        """Seconds until the deadline, or None when no deadline is set.

        Negative values mean the deadline has already passed.
        """
        if self.deadline is None:
            return None
        return self.deadline - (now if now is not None else time.monotonic())

    def expired(self, now: Optional[float] = None) -> bool:
        """True when the deadline has passed."""
        left = self.seconds_left(now)
        return left is not None and left < 0


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

class FinishReason(Enum):
    """Why generation stopped.  Reported truthfully, never defaulted."""

    END_TURN = 'end_turn'          # the model produced its stop token
    MAX_TOKENS = 'max_tokens'      # the requested max_new_tokens was reached
    LENGTH = 'length'              # backend capacity (e.g. KV window) stopped it
    CANCELLED = 'cancelled'        # cooperative cancellation mid-run


@dataclass(frozen=True)
class InferenceResult:
    """One completed inference execution.

    ``generated_tokens`` is the true tokenizer count of ``text``;
    ``prompt_tokens`` the tokenizer count of the prompt that produced it
    (protocol adapters need it for usage; never estimate from characters).
    ``executed_on`` names the backend and device that actually ran the
    request -- the only execution evidence the contracts recognize.
    ``fallback_used``/``fallback_reason`` are how an *explicit* fallback
    policy makes itself observable; they default to "no fallback".
    """

    request_id: str
    text: str
    generated_tokens: int
    finish_reason: FinishReason
    backend: str                    # backend implementation name
    device: str                     # device that actually executed (e.g. 'NPU')
    prompt_tokens: Optional[int] = None
    queue_wait_s: float = 0.0
    execution_s: float = 0.0
    token_ids: Optional[list] = None
    fallback_used: bool = False
    fallback_reason: Optional[str] = None
    details: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class ErrorKind(Enum):
    """Stable error taxonomy shared by backends, schedulers, and adapters."""

    INVALID_REQUEST = 'invalid_request'        # caller error; do not retry as-is
    UNSUPPORTED_MODEL = 'unsupported_model'    # backend cannot serve this model
    DEVICE_UNAVAILABLE = 'device_unavailable'  # requested device absent/not ready
    OVERLOAD = 'overload'                      # admission refused; retry later
    BACKEND_FAILURE = 'backend_failure'        # execution raised
    TIMEOUT = 'timeout'                        # deadline exceeded


class ExecutionError(Exception):
    """Normalized error raised by backends and schedulers.

    ``kind`` drives mapping to protocol responses (400/404/429/500/504);
    ``retryable`` marks overload-style errors where a later retry of the
    *same* request can succeed.
    """

    def __init__(self, kind: ErrorKind, message: str, *,
                 retryable: bool = False, details: Optional[dict] = None):
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.retryable = retryable
        self.details = details or {}


class UnsupportedModelError(ExecutionError):
    def __init__(self, model: str, backend: str):
        super().__init__(ErrorKind.UNSUPPORTED_MODEL,
                         f'backend {backend!r} does not support model {model!r}')


class DeviceUnavailableError(ExecutionError):
    def __init__(self, device: str, backend: str, reason: str = ''):
        super().__init__(ErrorKind.DEVICE_UNAVAILABLE,
                         f'backend {backend!r} cannot execute on device {device!r}'
                         + (f': {reason}' if reason else ''))


class OverloadError(ExecutionError):
    """Admission refused (bounded queue full, concurrency cap reached).

    Retryable by contract: the caller may resubmit the same request later.
    """

    def __init__(self, message: str, details: Optional[dict] = None):
        super().__init__(ErrorKind.OVERLOAD, message, retryable=True,
                         details=details)


# ---------------------------------------------------------------------------
# Capabilities and model/device descriptions
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BackendCapabilities:
    """What a backend can do -- consulted before execution, never guessed.

    ``models`` is the set of model names the backend serves.  ``devices`` is
    the set of device kinds it can execute on (e.g. {'NPU'} or {'GPU','CPU'}).
    ``max_concurrency`` is the number of simultaneous executions the backend
    itself supports (schedulers may still bound below it).  A backend whose
    device is unavailable reports it here AND raises
    :class:`DeviceUnavailableError` on execute -- capability data is a hint
    for routing, not a promise of success.
    """

    backend: str
    models: frozenset
    devices: frozenset
    max_new_tokens_min: int = 1
    max_new_tokens_max: int = 256
    supports_streaming: bool = False
    supports_cancellation: bool = False
    max_concurrency: int = 1
    extra: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ModelInfo:
    """Model limits and capabilities as known to the registry."""

    name: str
    context_tokens: Optional[int] = None
    max_new_tokens_max: Optional[int] = None
    devices: frozenset = frozenset()
    extra: dict = field(default_factory=dict)
