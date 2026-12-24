#!/usr/bin/env python3
"""Unit tests for the contracts themselves: state machine legality, request
deadline semantics, and the fake device/model providers.

Run:  python3 -m pytest tests/ -v
"""
from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from accelerator import (DeviceKind, ExecutionState as ES, InferenceRequest,
                         is_terminal, transition_allowed)
from accelerator.fakes import FakeDeviceProvider, FakeModelRegistry


class StateMachineTests(unittest.TestCase):
    def test_terminal_states_have_no_exits(self):
        for state in (ES.COMPLETED, ES.REJECTED, ES.CANCELLED, ES.EXPIRED,
                      ES.FAILED):
            self.assertTrue(is_terminal(state))
            self.assertFalse(transition_allowed(state, ES.RUNNING))
            self.assertFalse(transition_allowed(state, state))

    def test_happy_path_transitions_are_legal(self):
        path = [ES.SUBMITTED, ES.ACCEPTED, ES.QUEUED, ES.RUNNING,
                ES.COMPLETED]
        for a, b in zip(path, path[1:]):
            self.assertTrue(transition_allowed(a, b), f'{a} -> {b}')

    def test_reject_paths_are_legal(self):
        self.assertTrue(transition_allowed(ES.SUBMITTED, ES.REJECTED))
        self.assertTrue(transition_allowed(ES.ACCEPTED, ES.REJECTED))
        self.assertTrue(transition_allowed(ES.QUEUED, ES.EXPIRED))
        self.assertTrue(transition_allowed(ES.QUEUED, ES.CANCELLED))
        self.assertTrue(transition_allowed(ES.RUNNING, ES.CANCELLED))
        self.assertTrue(transition_allowed(ES.RUNNING, ES.FAILED))

    def test_no_shortcut_from_queued_to_completed(self):
        """Only RUNNING may complete -- 'completed' means execution happened."""
        self.assertFalse(transition_allowed(ES.QUEUED, ES.COMPLETED))
        self.assertFalse(transition_allowed(ES.SUBMITTED, ES.COMPLETED))


class DeadlineTests(unittest.TestCase):
    def test_no_deadline_never_expires(self):
        r = InferenceRequest(request_id='r', model='m', prompt='p',
                             max_new_tokens=1)
        self.assertIsNone(r.seconds_left())
        self.assertFalse(r.expired())

    def test_deadline_expiry(self):
        r = InferenceRequest(request_id='r', model='m', prompt='p',
                             max_new_tokens=1, deadline=100.0)
        self.assertFalse(r.expired(now=99.0))
        self.assertTrue(r.expired(now=101.0))
        self.assertAlmostEqual(r.seconds_left(now=100.0), 0.0)


class FakeProviderTests(unittest.TestCase):
    def test_discovery_and_readiness_are_separate_facts(self):
        p = FakeDeviceProvider(present={DeviceKind.NPU: False},
                               ready={'NPU': (False, 'driver missing')})
        npu_discovered = [d for d in p.discover()
                          if d.kind is DeviceKind.NPU][0]
        npu_ready = p.ready_for(DeviceKind.NPU)
        self.assertFalse(npu_discovered.present)
        self.assertFalse(npu_ready.ready)
        self.assertEqual(npu_ready.reason, 'driver missing')
        # A different kind keeps defaults.
        gpu = p.ready_for(DeviceKind.GPU)
        self.assertTrue(gpu.ready)

    def test_registry_round_trip(self):
        reg = FakeModelRegistry({'qwen3-0.6b': {'context_tokens': 128}})
        self.assertEqual(reg.models(), ['qwen3-0.6b'])
        self.assertEqual(reg.describe('qwen3-0.6b').context_tokens, 128)
        with self.assertRaises(KeyError):
            reg.describe('missing')


if __name__ == '__main__':
    unittest.main(verbosity=2)
