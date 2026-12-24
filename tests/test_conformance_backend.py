#!/usr/bin/env python3
"""Backend contract conformance suite (issue #26).

Any :class:`~accelerator.contracts.InferenceBackend` implementation must
pass every test here: subclass :class:`BackendConformanceMixin` and
implement ``make_backend``.  The suite runs against
:class:`~accelerator.fakes.FakeBackend` out of the box, so CI proves the
contracts and the fakes together; ``accelerator-npu`` / ``accelerator-gpu``
will parameterize the same suite over their real backends (hardware runs).

Run:  python3 -m pytest tests/ -v
"""
from __future__ import annotations

import pathlib
import sys
import unittest
import uuid

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from accelerator import (ErrorKind, ExecutionError, FinishReason,
                         InferenceBackend, InferenceRequest,
                         UnsupportedModelError)
from accelerator.fakes import FakeBackend


def make_request(backend: InferenceBackend, **overrides) -> InferenceRequest:
    """A request the *backend* should be able to serve."""
    base = dict(request_id=f'req-{uuid.uuid4().hex[:8]}',
                model=next(iter(backend.capabilities().models)),
                prompt='hello', max_new_tokens=8)
    base.update(overrides)
    return InferenceRequest(**base)


class BackendConformanceMixin:
    """Contract tests parameterized by ``make_backend()``.

    Subclasses implement ``make_backend`` returning a FRESH backend with
    default behaviour.  Tests that need a behaviour knob
    (``fail_on_prompt``, ``device_ready``) skip when the implementation
    does not provide it; hardware backends provide equivalent knobs in
    their own test fixtures.
    """

    def make_backend(self) -> InferenceBackend:
        raise NotImplementedError

    def make_valid_request(self, backend, **overrides) -> InferenceRequest:
        return make_request(backend, **overrides)

    # -- truthful results ------------------------------------------------------

    def test_result_reports_actual_backend_and_device(self):
        backend = self.make_backend()
        caps = backend.capabilities()
        result = backend.execute(self.make_valid_request(backend))
        self.assertEqual(result.backend, caps.backend)
        # The device reported must be one the backend declares.
        self.assertIn(result.device, caps.devices | {'any'})

    def test_generated_tokens_is_a_real_count(self):
        backend = self.make_backend()
        result = backend.execute(self.make_valid_request(backend))
        self.assertIsInstance(result.generated_tokens, int)
        if result.text:
            # Non-empty text tokenizes to at least one token; a
            # len(text)//4 style estimate can return 0 here.
            self.assertGreaterEqual(result.generated_tokens, 1)

    def test_finish_reason_is_reported(self):
        backend = self.make_backend()
        result = backend.execute(self.make_valid_request(backend))
        self.assertIsInstance(result.finish_reason, FinishReason)

    def test_request_id_round_trips(self):
        backend = self.make_backend()
        req = self.make_valid_request(backend)
        self.assertEqual(backend.execute(req).request_id, req.request_id)

    def test_no_silent_fallback_when_device_unavailable(self):
        """The no-fallback rule: an unavailable device must raise, never
        execute elsewhere.  Backends without an unavailability knob
        override this with their hardware-specific failure mode."""
        backend = self.make_backend()
        if not hasattr(backend, 'device_ready'):
            self.skipTest('backend has no unavailability knob')
        backend.device_ready = False
        with self.assertRaises(ExecutionError) as ctx:
            backend.execute(self.make_valid_request(backend))
        self.assertEqual(ctx.exception.kind, ErrorKind.DEVICE_UNAVAILABLE)

    # -- admission -------------------------------------------------------------

    def test_unsupported_model_raises_without_executing(self):
        backend = self.make_backend()
        before = getattr(backend, 'execution_count', None)
        bad = InferenceRequest(request_id='req-unsupported',
                               model='no-such-model',
                               prompt='x', max_new_tokens=1)
        with self.assertRaises(UnsupportedModelError):
            backend.execute(bad)
        if before is not None:
            self.assertEqual(backend.execution_count, before)

    def test_supports_agrees_with_capabilities(self):
        backend = self.make_backend()
        caps = backend.capabilities()
        self.assertIsInstance(caps.models, frozenset)
        self.assertIsInstance(caps.devices, frozenset)
        self.assertTrue(backend.supports(self.make_valid_request(backend)))
        self.assertFalse(backend.supports(
            InferenceRequest(request_id='req-y', model='no-such-model',
                             prompt='x', max_new_tokens=1)))

    # -- failure isolation -------------------------------------------------------

    def test_backend_failure_does_not_break_next_request(self):
        backend = self.make_backend()
        if not hasattr(backend, 'fail_on_prompt'):
            self.skipTest('backend has no failure-injection knob')
        backend.fail_on_prompt = 'BOOM'
        with self.assertRaises(ExecutionError) as ctx:
            backend.execute(self.make_valid_request(backend,
                                                    prompt='please BOOM now'))
        self.assertEqual(ctx.exception.kind, ErrorKind.BACKEND_FAILURE)
        # The backend must still serve the next request.
        ok = backend.execute(self.make_valid_request(backend, prompt='fine'))
        self.assertEqual(ok.finish_reason, FinishReason.END_TURN)


class FakeBackendConformance(BackendConformanceMixin, unittest.TestCase):
    """The reference run of the conformance suite: the fake itself."""

    def make_backend(self) -> FakeBackend:
        return FakeBackend()

    def test_fake_failure_counter_is_truthful(self):
        backend = FakeBackend(fail_on_prompt='BOOM')
        with self.assertRaises(ExecutionError):
            backend.execute(InferenceRequest(
                request_id='r', model='fake-model',
                prompt='BOOM', max_new_tokens=2))
        self.assertEqual(backend.failure_count, 1)
        backend.execute(InferenceRequest(
            request_id='r2', model='fake-model', prompt='ok',
            max_new_tokens=2))
        self.assertEqual(backend.failure_count, 1)
        self.assertEqual(backend.execution_count, 2)


if __name__ == '__main__':
    unittest.main(verbosity=2)
