#!/usr/bin/env python3
"""FakeBackend run of the shared backend conformance suite.

The suite itself lives in :mod:`accelerator.testing` so sibling repos run
the identical tests against their real backends.

Run:  python3 -m pytest tests/ -v
"""
from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from accelerator import ErrorKind, ExecutionError, FinishReason, \
    InferenceRequest
from accelerator.fakes import FakeBackend
from accelerator.testing import BackendConformanceMixin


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
