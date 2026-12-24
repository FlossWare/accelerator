"""Scheduler implementations (issue #27).

``direct`` executes immediately; the bounded FIFO scheduler joins in a
follow-up and must pass the same conformance suite.
"""
from .direct import DirectScheduler

__all__ = ['DirectScheduler']
