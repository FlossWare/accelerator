"""Routing policy: choose an eligible backend for a request (issue #28).

Routing is separate from scheduling and from backend execution.  The router
picks a backend; the caller passes that backend to
``ExecutionScheduler.submit``.  A scheduler therefore can never re-route
work, and the routing decision is fully observable by the caller.

The two hard rules (contracts.md):

1. **No silent fallback.**  A request that explicitly demands a device
   (``metadata['device']``) is only ever routed to a backend serving that
   device.  When none is eligible the router raises
   :class:`DeviceUnavailableError` -- it never substitutes another device,
   because executing an NPU-only request on the CPU is exactly the failure
   mode these contracts exist to prevent.
2. **Fallback is an explicit policy, and observable.**  Construct the
   router with ``allow_fallback=True`` to permit cross-device fallback when
   no eligible backend exists.  The decision then carries
   ``fallback_used=True`` and a human-readable ``fallback_reason``, and
   :func:`annotate_fallback` stamps it onto the completed result so
   callers and telemetry see it (``InferenceResult.fallback_used``).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Optional

from .contracts import (DeviceKind, DeviceProvider, DeviceUnavailableError,
                        InferenceResult, UnsupportedModelError)


@dataclass(frozen=True)
class RoutingDecision:
    """The backend chosen for one request, and why.

    ``fallback_used`` is False for every decision made under the default
    (no-fallback) policy -- including refusals, which raise instead.
    """

    backend: object
    fallback_used: bool = False
    fallback_reason: Optional[str] = None
    #: Backends considered but not eligible, with the reason
    #: (``(backend.capabilities().backend, reason)`` tuples).
    rejected: tuple = ()


class Router:
    """Selects an eligible backend per request; never schedules or executes."""

    def __init__(self, backends: list,
                 device_provider: Optional[DeviceProvider] = None,
                 allow_fallback: bool = False):
        if not backends:
            raise ValueError('Router needs at least one backend')
        self._backends = list(backends)
        self._device_provider = device_provider
        self._allow_fallback = allow_fallback

    @property
    def allow_fallback(self) -> bool:
        return self._allow_fallback

    def select(self, request) -> RoutingDecision:
        """Choose the backend for *request*.

        Raises:
            UnsupportedModelError: no registered backend serves the model
                at all (fallback cannot fix this).
            DeviceUnavailableError: the request's device (explicit or the
                only serving backend's) is not available -- unless
                ``allow_fallback`` and another device can serve the model,
                in which case the fallback decision is returned instead.
        """
        rejected: list = []

        def consider(backend, eligible, reason):
            if eligible:
                return True
            rejected.append((backend.capabilities().backend, reason))
            return False

        serving_model = [b for b in self._backends
                         if b.capabilities().models
                         and request.model in b.capabilities().models]
        if not serving_model:
            raise UnsupportedModelError(request.model, 'router')

        eligible = [b for b in self._backends if b.supports(request)]
        for b in self._backends:
            if b not in eligible:
                consider(b, False, self._ineligibility_reason(b, request))

        requested = request.metadata.get('device')

        # First choice: eligible (model + explicit device) and not known
        # to be unready.  (Multi-device backends keep eligibility; which
        # device they would use is ambiguous -- v1 leaves that to the
        # backend's own execute-time checks.)
        ready_eligible = [b for b in eligible if not self._known_unready(b)]
        if ready_eligible:
            return RoutingDecision(backend=ready_eligible[0],
                                   rejected=tuple(rejected))

        # No ready eligible backend.  Under an explicit fallback policy,
        # any ready backend serving the model will do -- the decision
        # records the cross-device routing so it is never silent.
        fallback_pool = [b for b in serving_model if not self._known_unready(b)]
        if self._allow_fallback and fallback_pool:
            backend = fallback_pool[0]
            if eligible:
                why = f': {self._unready_reason(eligible[0])}'
            elif requested is not None:
                why = f': no backend serves device {requested!r}'
            else:
                why = ''
            return RoutingDecision(
                backend=backend, fallback_used=True,
                fallback_reason=(f'no ready backend serves this request as '
                                 f'asked{why}; explicit fallback policy '
                                 f'routed to {backend.capabilities().backend}'),
                rejected=tuple(rejected))

        # Refusal -- never a silent substitution.  Be as specific as the
        # facts allow.
        if eligible:
            # Eligible but known unready (all of them, else we returned).
            b = eligible[0]
            raise DeviceUnavailableError(self._device_name(b),
                                         b.capabilities().backend,
                                         self._unready_reason(b))
        if requested is not None:
            raise DeviceUnavailableError(requested, 'router',
                                         f'no backend serves device {requested!r}')
        raise UnsupportedModelError(request.model, 'router')

    # -- readiness helpers ---------------------------------------------------

    def _device_name(self, backend) -> str:
        devices = backend.capabilities().devices
        return next(iter(devices)) if len(devices) == 1 else 'any'

    def _readiness_for(self, device_name: str):
        """Provider readiness for a *string* device name, or None.

        Capabilities use string device names ('NPU'); the provider speaks
        :class:`DeviceKind`.  Unknown names and absent kinds read as
        "no information" (None), never as unready.
        """
        if self._device_provider is None:
            return None
        try:
            kind = DeviceKind(device_name)
        except ValueError:
            return None
        return self._device_provider.ready_for(kind)

    def _known_unready(self, backend) -> bool:
        """True when the provider says the backend's single device is
        present-but-unready or absent."""
        readiness = self._readiness_for(self._device_name(backend))
        if readiness is None:
            return False
        return not readiness.ready

    def _unready_reason(self, backend) -> str:
        readiness = self._readiness_for(self._device_name(backend))
        if readiness is not None and readiness.reason:
            return readiness.reason
        return f'{self._device_name(backend)} not ready'

    def _is_ready_enough(self, backend, request) -> bool:
        """First-choice eligibility: model+device support, and not known
        to be unready."""
        return backend.supports(request) and not self._known_unready(backend)

    def _ineligibility_reason(self, backend, request) -> str:
        caps = backend.capabilities()
        if request.model not in caps.models:
            return 'model not served'
        requested = request.metadata.get('device')
        if requested is not None and requested not in caps.devices:
            return f'device {requested!r} not served'
        if self._known_unready(backend):
            return self._unready_reason(backend)
        return 'not selected'


def annotate_fallback(result: InferenceResult,
                      decision: RoutingDecision) -> InferenceResult:
    """Stamp an explicit fallback decision onto a completed result.

    The backend builds a truthful result (it executed, after all); the
    router's decision is what makes the *cross-device* routing observable.
    No-op for decisions made without fallback.
    """
    if decision.fallback_used:
        return dataclasses.replace(result, fallback_used=True,
                                   fallback_reason=decision.fallback_reason)
    return result
