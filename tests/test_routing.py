#!/usr/bin/env python3
"""Router conformance tests (issue #28).

Routing is separate from scheduling and backend execution.  The two hard
rules under test:

1. A request that demands a device is only ever routed to a backend serving
   that device -- never silently substituted.
2. Fallback happens only under an explicit policy and is observable on the
   routing decision and the completed result.

Run:  python3 -m pytest tests/ -v
"""
from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from accelerator import (DeviceKind, DeviceUnavailableError,
                         InferenceRequest, UnsupportedModelError)
from accelerator.contracts.model import BackendCapabilities
from accelerator.contracts.backend import InferenceBackend
from accelerator.fakes import FakeDeviceProvider
from accelerator.routing import Router, RoutingDecision, annotate_fallback


class StubBackend(InferenceBackend):
    """Minimal fixed-capabilities backend for routing tests."""

    def __init__(self, name: str, models, devices):
        self.name = name
        self._caps = BackendCapabilities(backend=name,
                                         models=frozenset(models),
                                         devices=frozenset(devices))

    def capabilities(self):
        return self._caps

    def execute(self, request):
        raise AssertionError('routing tests never execute')


def req(**overrides) -> InferenceRequest:
    base = dict(request_id='r', model='qwen', prompt='p', max_new_tokens=1)
    base.update(overrides)
    return InferenceRequest(**base)


class RouterTests(unittest.TestCase):
    def setUp(self):
        self.npu = StubBackend('openvino-npu', ['qwen'], ['NPU'])
        self.gpu = StubBackend('openvino-gpu', ['qwen'], ['GPU'])
        self.cpu = StubBackend('ollama-cpu', ['qwen'], ['CPU'])

    # -- first-choice routing ---------------------------------------------------

    def test_no_preference_routes_to_first_registered_backend(self):
        r = Router([self.npu, self.gpu])
        d = r.select(req())
        self.assertIs(d.backend, self.npu)
        self.assertFalse(d.fallback_used)

    def test_explicit_device_routes_to_that_device(self):
        r = Router([self.npu, self.gpu])
        d = r.select(req(metadata={'device': 'GPU'}))
        self.assertIs(d.backend, self.gpu)
        self.assertFalse(d.fallback_used)

    def test_rejected_backends_are_observable(self):
        r = Router([self.npu, self.gpu])
        d = r.select(req(metadata={'device': 'GPU'}))
        reasons = dict(d.rejected)
        self.assertEqual(reasons['openvino-npu'], "device 'GPU' not served")

    # -- no silent fallback (the default) -------------------------------------------

    def test_device_demand_without_eligible_backend_refuses(self):
        """An NPU-only request must NEVER be silently routed to CPU/GPU."""
        r = Router([self.gpu, self.cpu])   # no NPU backend registered
        with self.assertRaises(DeviceUnavailableError):
            r.select(req(metadata={'device': 'NPU'}))

    def test_unready_device_refuses_without_fallback(self):
        provider = FakeDeviceProvider(ready={'NPU': (False, 'compiler unset')})
        r = Router([self.npu, self.gpu], device_provider=provider)
        with self.assertRaises(DeviceUnavailableError) as ctx:
            r.select(req(metadata={'device': 'NPU'}))
        self.assertIn('compiler unset', str(ctx.exception))

    def test_unknown_model_is_unsupported_even_with_fallback(self):
        r = Router([self.npu], allow_fallback=True)
        with self.assertRaises(UnsupportedModelError):
            r.select(req(model='nope'))

    # -- explicit fallback -------------------------------------------------------------

    def test_fallback_is_explicit_and_observable(self):
        provider = FakeDeviceProvider(ready={'NPU': (False, 'driver missing')})
        r = Router([self.npu, self.gpu], device_provider=provider,
                   allow_fallback=True)
        d = r.select(req(metadata={'device': 'NPU'}))
        self.assertIs(d.backend, self.gpu)
        self.assertTrue(d.fallback_used)
        self.assertIn('driver missing', d.fallback_reason)
        self.assertIn('fallback', d.fallback_reason)

    def test_fallback_annotation_stamps_the_result(self):
        provider = FakeDeviceProvider(ready={'NPU': (False, 'driver missing')})
        r = Router([self.npu, self.gpu], device_provider=provider,
                   allow_fallback=True)
        d = r.select(req(metadata={'device': 'NPU'}))
        # A result the GPU backend produced:
        from accelerator import FinishReason, InferenceResult
        raw = InferenceResult(request_id='r', text='t', generated_tokens=1,
                              finish_reason=FinishReason.END_TURN,
                              backend='openvino-gpu', device='GPU')
        stamped = annotate_fallback(raw, d)
        self.assertTrue(stamped.fallback_used)
        self.assertIn('driver missing', stamped.fallback_reason)
        # No fallback -> no stamping.
        clean = annotate_fallback(raw, RoutingDecision(self.gpu))
        self.assertFalse(clean.fallback_used)

    def test_no_fallback_when_requested_device_is_ready(self):
        provider = FakeDeviceProvider()  # everything ready
        r = Router([self.npu, self.gpu], device_provider=provider,
                   allow_fallback=True)
        d = r.select(req(metadata={'device': 'NPU'}))
        self.assertIs(d.backend, self.npu)
        self.assertFalse(d.fallback_used)

    def test_fallback_crosses_devices_but_never_models(self):
        """An explicit fallback may route qwen+GPU-request to the NPU
        backend -- cross-device is what the policy permits.  It must never
        route to a backend that does not serve the model."""
        other_model = StubBackend('other', ['llama'], ['GPU'])
        r = Router([self.npu, other_model], allow_fallback=True)
        d = r.select(req(metadata={'device': 'GPU'}))
        self.assertIs(d.backend, self.npu)   # serves qwen -- fallback target
        self.assertTrue(d.fallback_used)
        self.assertIsNot(d.backend.name, 'other')
        # And the model-less backend is never chosen for a model it lacks.
        with self.assertRaises(UnsupportedModelError):
            r.select(req(model='mistral'))


class RouterValidationTests(unittest.TestCase):
    def test_router_requires_backends(self):
        with self.assertRaises(ValueError):
            Router([])


if __name__ == '__main__':
    unittest.main(verbosity=2)
