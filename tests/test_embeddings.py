#!/usr/bin/env python3
"""Embedding contract tests (the ensemble embedder migration, phase 1).

Any :class:`~accelerator.contracts.embeddings.EmbeddingBackend` must pass
:class:`EmbeddingBackendConformanceMixin`; the fake anchors the suite.
Embeddings also run through the SAME schedulers as generation (the
scheduler is request-agnostic by design), which these tests prove.

Run:  python3 -m pytest tests/ -v
"""
from __future__ import annotations

import pathlib
import sys
import time
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from accelerator import (EmbedMode, EmbeddingCapabilities,
                         EmbeddingRequest, ErrorKind, ExecutionError,
                         OverloadError, UnsupportedModelError)
from accelerator.contracts.embeddings import EmbeddingBackend
from accelerator.fakes import FakeEmbedBackend
from accelerator.schedulers import BoundedFifoScheduler
from accelerator.testing import EmbeddingBackendConformanceMixin


def ereq(texts=('hello', 'world'), **overrides) -> EmbeddingRequest:
    base = dict(request_id='er1', model='nomic-embed-text-v1.5',
                texts=texts)
    base.update(overrides)
    return EmbeddingRequest(**base)


class FakeEmbedBackendConformance(EmbeddingBackendConformanceMixin,
                                  unittest.TestCase):
    """The reference run of the embedding conformance suite: the fake."""

    def make_backend(self) -> FakeEmbedBackend:
        return FakeEmbedBackend()

    def test_fake_vectors_deterministic_and_unit_norm(self):
        backend = FakeEmbedBackend()
        r1 = backend.embed(ereq())
        r2 = backend.embed(ereq())
        self.assertEqual(r1.embeddings, r2.embeddings)
        for vector in r1.embeddings:
            norm = sum(v * v for v in vector) ** 0.5
            self.assertAlmostEqual(norm, 1.0, places=5)

    def test_fake_records_modes(self):
        backend = FakeEmbedBackend()
        backend.embed(ereq(mode=EmbedMode.QUERY))
        self.assertEqual(backend.modes_seen, [EmbedMode.QUERY])


class EmbeddingSchedulerTests(unittest.TestCase):
    """Embeddings ride the same schedulers as generation — expiry,
    cancellation, and bounded admission apply unchanged."""

    def test_round_trip_through_bounded_fifo(self):
        sched = BoundedFifoScheduler(queue_max=4, concurrency=1)
        backend = FakeEmbedBackend()
        handle = sched.submit(ereq(), backend)
        self.assertTrue(handle.wait(5))
        result = handle.result()
        self.assertEqual(len(result.embeddings), 2)
        self.assertEqual(result.dimensions, 768)
        self.assertGreaterEqual(result.queue_wait_s, 0.0)
        m = sched.metrics()
        self.assertEqual(m.completed, 1)

    def test_expired_embed_requests_are_never_dispatched(self):
        sched = BoundedFifoScheduler(queue_max=4, concurrency=1)
        slow = FakeEmbedBackend(execute_delay_s=0.2)
        first = sched.submit(ereq(('slow',)), slow)
        second = sched.submit(
            ereq(('dead',), deadline=time.monotonic() + 0.05), slow)
        self.assertTrue(second.wait(5))
        self.assertEqual(second.state().value, 'expired')
        self.assertEqual(slow.execution_count, 1)   # only the first ran
        self.assertTrue(first.wait(5))

    def test_over_limit_batch_refused_at_submit(self):
        sched = BoundedFifoScheduler(queue_max=4, concurrency=1)
        backend = FakeEmbedBackend(max_texts=2)
        with self.assertRaises(ExecutionError) as ctx:
            sched.submit(ereq(('a', 'b', 'c')), backend)
        self.assertEqual(ctx.exception.kind, ErrorKind.INVALID_REQUEST)
        self.assertIn('max_texts', ctx.exception.message)
        self.assertEqual(sched.metrics().rejected, 1)

    def test_saturation_raises_overload(self):
        sched = BoundedFifoScheduler(queue_max=1, concurrency=1)
        slow = FakeEmbedBackend(execute_delay_s=0.2)
        running = sched.submit(ereq(('a',)), slow)
        # Wait until the first is RUNNING so the queue is observably free.
        deadline = time.monotonic() + 5
        while running.state().value != 'running' and time.monotonic() < deadline:
            time.sleep(0.002)
        self.assertEqual(running.state().value, 'running')
        queued = sched.submit(ereq(('b',)), slow)
        with self.assertRaises(OverloadError):
            sched.submit(ereq(('c',)), slow)
        self.assertTrue(running.wait(5) and queued.wait(5))
        sched.shutdown(5.0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
