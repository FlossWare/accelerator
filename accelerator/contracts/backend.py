"""Inference backend contract (issue FlossWare/thinkpad-p1-gen8#26, #28).

A backend executes one normalized request at a time via :meth:`InferenceBackend.execute`.
It does not own protocol compatibility, scheduling policy, admission, or
fallback decisions.  A backend must not need to know which scheduler
submitted its work.

Contract obligations for every implementation:

* **Truthful results.**  ``generated_tokens`` is a real tokenizer count,
  ``finish_reason`` reflects why generation actually stopped, and
  ``executed_on`` names the device that really ran the request.
* **No silent fallback.**  If the requested device cannot execute, raise
  :class:`~accelerator.contracts.model.DeviceUnavailableError`.  Executing on
  a different device and reporting the requested one is a contract violation.
* **Isolated failures.**  An exception while serving one request must leave
  the backend able to serve the next.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from .model import InferenceRequest, InferenceResult


class InferenceBackend(ABC):
    """Executes normalized inference requests on one accelerator kind."""

    #: Stable implementation name reported in results (e.g. 'openvino-npu').
    name: str = 'backend'

    @abstractmethod
    def capabilities(self):
        """Return :class:`~accelerator.contracts.model.BackendCapabilities`.

        Called before execution for routing decisions; must be cheap and must
        never block on a generation.
        """

    @abstractmethod
    def execute(self, request: InferenceRequest) -> InferenceResult:
        """Execute one request, blocking until it completes or fails.

        Raises:
            UnsupportedModelError: the model is outside ``capabilities().models``.
            DeviceUnavailableError: the requested device is absent or not ready.
            ExecutionError: any other execution failure (BACKEND_FAILURE).
        """

    def supports(self, request: InferenceRequest) -> bool:
        """True when this backend can attempt *request* (model + device).

        Default: model membership, plus -- when the request *explicitly*
        names a device in ``metadata['device']`` -- device membership from
        capabilities.  Requests without a device preference are routable
        anywhere the model is served; the routing layer chooses.

        Backends with per-request constraints (prompt length, KV window)
        override this to fail fast at admission instead of mid-execution:
        return False for model/device mismatches, and raise
        :class:`ExecutionError` (``INVALID_REQUEST``) with the specific
        reason when the model matches but a constraint is violated --
        schedulers count both as admission rejections.
        """
        caps = self.capabilities()
        requested_device = request.metadata.get('device')
        return (request.model in caps.models
                and (not caps.devices or requested_device is None
                     or requested_device in caps.devices))

    def cancel(self, request_id: str) -> bool:
        """Cooperatively interrupt a *running* request (issue #27).

        Returns True only when the interruption was requested in time;
        False when the backend cannot interrupt (the default) or the
        request already finished.  A True return does not guarantee the
        handle reports CANCELLED -- execution may have completed first;
        callers re-check state.  Backends advertising
        ``capabilities().supports_cancellation`` must override this.
        """
        return False
