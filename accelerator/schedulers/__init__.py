"""Scheduler implementations (issue #27).

``direct`` executes immediately; ``fifo`` is the bounded FIFO scheduler
with admission control, expiry, and cancellation.  Both pass the same
conformance suite -- that interchangeability is the contract.
"""
from .direct import DirectScheduler
from .fifo import BoundedFifoScheduler

__all__ = ['BoundedFifoScheduler', 'DirectScheduler']
