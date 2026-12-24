"""Embedding contracts (the ensemble embedder migration).

Embeddings get the same discipline as generation: a normalized
request/result model, a backend contract with capabilities, honest
admission (over-limit batches raise at submit, never mid-run), no silent
fallback, and scheduler compatibility — :class:`EmbeddingBackend.
execute` delegates to :meth:`~EmbeddingBackend.embed`, so the SAME
:class:`~accelerator.schedulers.BoundedFifoScheduler` (bounded
admission, expiry spanning queue wait, cancellation, metrics) drives
embed work without any scheduler changes.

Semantic notes:

* **Mode is explicit** (``DOCUMENT`` vs ``QUERY``): the nomic convention
  prefixes texts per mode; the contract carries the mode so backends
  apply it and results record what was done.
* **Dimensions are declared**, and a result's vectors must match both
  the declared dimensions and the request's text count — shape truth is
  part of the contract.
* Token counts are reported when the runtime provides them; adapters
  must not estimate.
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from .model import (ErrorKind, ExecutionError, UnsupportedModelError)


class EmbedMode(Enum):
    """Why the text is being embedded; backends prefix accordingly."""

    DOCUMENT = 'document'   # corpus side (nomic: ``search_document: ``)
    QUERY = 'query'         # retrieval side (nomic: ``search_query: ``)


@dataclass(frozen=True)
class EmbeddingRequest:
    """One normalized embedding request.

    ``texts`` is a tuple (immutable); constructors accept any sequence.
    ``deadline`` is absolute ``time.monotonic()`` time and spans queue
    wait and execution, exactly like generation requests.
    """

    request_id: str
    model: str
    texts: tuple
    mode: EmbedMode = EmbedMode.DOCUMENT
    deadline: Optional[float] = None
    created: float = field(default_factory=time.monotonic)
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.texts, tuple):
            object.__setattr__(self, 'texts', tuple(self.texts))

    def seconds_left(self, now: Optional[float] = None) -> Optional[float]:
        if self.deadline is None:
            return None
        return self.deadline - (now if now is not None else time.monotonic())

    def expired(self, now: Optional[float] = None) -> bool:
        left = self.seconds_left(now)
        return left is not None and left < 0


@dataclass(frozen=True)
class EmbeddingResult:
    """One completed embedding execution.

    ``embeddings[i]`` embeds ``request.texts[i]``; every vector has
    ``dimensions`` components.  ``executed_on`` semantics match
    generation: ``backend``/``device`` name what actually ran.
    """

    request_id: str
    model: str
    dimensions: int
    embeddings: tuple
    backend: str
    device: str
    total_tokens: Optional[int] = None
    queue_wait_s: float = 0.0
    execution_s: float = 0.0
    details: dict = field(default_factory=dict)

    def __post_init__(self):
        if not isinstance(self.embeddings, tuple):
            object.__setattr__(self, 'embeddings', tuple(
                tuple(v) if not isinstance(v, tuple) else v
                for v in self.embeddings))


@dataclass(frozen=True)
class EmbeddingCapabilities:
    """What an embedding backend serves -- consulted before execution."""

    backend: str
    models: frozenset
    devices: frozenset
    dimensions: int
    max_texts: int = 64
    max_text_chars: int = 65536
    supports_cancellation: bool = False
    max_concurrency: int = 1
    extra: dict = field(default_factory=dict)


class EmbeddingBackend(ABC):
    """Executes normalized embedding requests on one runtime kind.

    ``execute`` delegates to :meth:`embed` so the generation schedulers
    drive embed work unchanged (they call ``execute``); domain callers
    may call :meth:`embed` directly.

    Contract obligations: shape truth (vector count == text count, each
    of ``capabilities().dimensions``), no silent fallback (an
    unavailable device raises, never executes elsewhere), failure
    isolation, and admission-time limit checks via :meth:`supports`
    (False for model mismatch; a raised ``ExecutionError
    (INVALID_REQUEST)`` with the specific reason for limit violations).
    """

    name: str = 'embed-backend'

    @abstractmethod
    def capabilities(self) -> EmbeddingCapabilities:
        """Cheap, pre-execution capability data."""

    @abstractmethod
    def embed(self, request: EmbeddingRequest) -> EmbeddingResult:
        """Embed ``request.texts`` per ``request.mode``.

        Raises:
            UnsupportedModelError: the model is not served.
            ExecutionError(DEVICE_UNAVAILABLE): the requested device is
                absent or not ready.
            ExecutionError(BACKEND_FAILURE): the runtime raised.
        """

    def execute(self, request: EmbeddingRequest) -> EmbeddingResult:
        """Scheduler-compatible alias for :meth:`embed`."""
        return self.embed(request)

    def supports(self, request: EmbeddingRequest) -> bool:
        """True when this backend can attempt *request*.

        Default: model membership, explicit-device membership, and the
        batch limits (``max_texts``, ``max_text_chars``) — the latter
        raise with the specific reason so admission refusals are
        explainable.
        """
        caps = self.capabilities()
        if request.model not in caps.models:
            return False
        requested_device = request.metadata.get('device')
        if (requested_device is not None
                and caps.devices and requested_device not in caps.devices):
            return False
        if not request.texts:
            raise ExecutionError(
                ErrorKind.INVALID_REQUEST, 'texts must be a non-empty list')
        if len(request.texts) > caps.max_texts:
            raise ExecutionError(
                ErrorKind.INVALID_REQUEST,
                f'at most {caps.max_texts} texts per request '
                f'(max_texts); received {len(request.texts)}')
        longest = max(len(t) for t in request.texts)
        if longest > caps.max_text_chars:
            raise ExecutionError(
                ErrorKind.INVALID_REQUEST,
                f'each text is limited to {caps.max_text_chars} characters '
                f'(max_text_chars); received {longest}')
        return True

    def cancel(self, request_id: str) -> bool:
        """Cooperative interruption of running work; not supported by
        default (embedding calls are short and uninterruptible)."""
        return False

    def warm_up(self) -> None:
        """Eagerly load the runtime; serving stacks call this at startup
        so a broken model dir fails fast.  Default: no-op."""
