"""Deterministic fakes for contract-level tests (issue #26).

These are test doubles, not toys: they model the awkward behaviours real
backends exhibit -- unsupported models, unavailable devices, mid-execution
failures, slow execution, cooperative cancellation -- so contract tests can
exercise failure paths without hardware.  They also serve as executable
examples of the contracts.
"""
from __future__ import annotations

import threading
import time

from .contracts import (BackendCapabilities, DeviceInfo, DeviceKind,
                        DeviceReadiness, DeviceProvider, ErrorKind,
                        ExecutionError, FinishReason, InferenceBackend,
                        InferenceRequest, InferenceResult, ModelInfo,
                        ModelRegistry, UnsupportedModelError)


class FakeBackend(InferenceBackend):
    """Scriptable backend for tests.

    ``model`` is the single model it serves; ``device`` the device it
    executes on (e.g. 'NPU').  Behaviour knobs:

    * ``fail_on_prompt`` -- substring that makes execution raise
      (BACKEND_FAILURE) *after* the lock is taken, so isolation can be
      tested; the backend remains usable for the next request.
    * ``execute_delay_s`` -- simulated execution latency (releases the GIL
      via sleep).
    * ``generated_text`` -- deterministic output text.
    * ``device_ready`` -- when False, execute raises DeviceUnavailableError,
      the no-silent-fallback behaviour.
    """

    name = 'fake'

    def __init__(self, model: str = 'fake-model', device: str = 'NPU',
                 *, generated_text: str = 'fake output',
                 execute_delay_s: float = 0.0,
                 fail_on_prompt: str | None = None,
                 device_ready: bool = True,
                 supports_cancellation: bool = False):
        self._model = model
        self._device = device
        self._generated_text = generated_text
        self.execute_delay_s = execute_delay_s
        self.fail_on_prompt = fail_on_prompt
        self.device_ready = device_ready
        self.execution_count = 0
        self.failure_count = 0
        self._cancel_event = threading.Event()
        self._interruptible = supports_cancellation
        self._running_id: str | None = None
        self._running_lock = threading.Lock()

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            backend=self.name,
            models=frozenset({self._model}),
            devices=frozenset({self._device}),
            supports_cancellation=self._interruptible,
            max_concurrency=1,
        )

    def execute(self, request: InferenceRequest) -> InferenceResult:
        caps = self.capabilities()
        if request.model not in caps.models:
            raise UnsupportedModelError(request.model, self.name)
        if not self.device_ready:
            raise ExecutionError(
                ErrorKind.DEVICE_UNAVAILABLE,
                f'fake device {self._device!r} is not ready')
        t0 = time.monotonic()
        self.execution_count += 1
        with self._running_lock:
            self._running_id = request.request_id
        try:
            if self.execute_delay_s:
                # Sleep in small slices so cancellation stays responsive.
                deadline = t0 + self.execute_delay_s
                while True:
                    now = time.monotonic()
                    if now >= deadline:
                        break
                    if self._interruptible and self._cancel_event.is_set():
                        return self._cancelled_result(request, now - t0)
                    time.sleep(min(0.005, deadline - now))
            if self.fail_on_prompt and self.fail_on_prompt in request.prompt:
                self.failure_count += 1
                raise ExecutionError(ErrorKind.BACKEND_FAILURE,
                                     f'fake failure on prompt {request.prompt!r}')
            text = self._generated_text
            return InferenceResult(
                request_id=request.request_id,
                text=text,
                generated_tokens=max(1, len(text.split())),
                finish_reason=FinishReason.END_TURN,
                backend=self.name,
                device=self._device,
                execution_s=round(time.monotonic() - t0, 6),
            )
        finally:
            with self._running_lock:
                self._running_id = None
            self._cancel_event.clear()

    def cancel(self, request_id: str) -> bool:
        """Cooperative cancellation (only when supports_cancellation)."""
        if not self._interruptible:
            return False
        with self._running_lock:
            running = self._running_id
        if running != request_id:
            return False
        self._cancel_event.set()
        return True

    def _cancelled_result(self, request: InferenceRequest,
                          elapsed: float) -> InferenceResult:
        return InferenceResult(
            request_id=request.request_id,
            text='',
            generated_tokens=0,
            finish_reason=FinishReason.CANCELLED,
            backend=self.name,
            device=self._device,
            execution_s=round(elapsed, 6),
        )


class FakeDeviceProvider(DeviceProvider):
    """Reports scripted presence/readiness per device kind."""

    def __init__(self,
                 present: dict | None = None,
                 ready: dict | None = None):
        # Defaults: everything present and ready -- tests override per case.
        self._present = {DeviceKind.NPU: True, DeviceKind.GPU: True,
                         DeviceKind.CPU: True}
        self._ready = {DeviceKind.NPU: (True, None),
                       DeviceKind.GPU: (True, None),
                       DeviceKind.CPU: (True, None)}
        if present:
            self._present.update({DeviceKind(k): v for k, v in present.items()})
        if ready:
            self._ready.update({DeviceKind(k): (v, reason) if not isinstance(v, tuple)
                                else v for k, (v, reason) in
                                ((k, v if isinstance(v, tuple) else (v, None))
                                 for k, v in ready.items())})

    def discover(self) -> list:
        return [DeviceInfo(kind=kind, present=present)
                for kind, present in self._present.items()]

    def readiness(self) -> list:
        out = []
        for kind, (ready, reason) in self._ready.items():
            out.append(DeviceReadiness(kind=kind, ready=ready, reason=reason))
        return out


class FakeModelRegistry(ModelRegistry):
    """In-memory registry for tests."""

    def __init__(self, models: dict | None = None):
        self._models = {name: ModelInfo(name=name, **(info or {}))
                        for name, info in (models or {}).items()}

    def add(self, name: str, **info) -> None:
        self._models[name] = ModelInfo(name=name, **info)

    def models(self) -> list:
        return sorted(self._models)

    def describe(self, model: str) -> ModelInfo:
        try:
            return self._models[model]
        except KeyError:
            raise KeyError(f'unknown model {model!r}') from None
