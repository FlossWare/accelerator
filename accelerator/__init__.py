"""FlossWare accelerator -- vendor-neutral contracts for inference
scheduling and accelerator backends.

Repository: https://github.com/FlossWare/accelerator
Design doc: docs/contracts.md
"""
from . import contracts
from .contracts import *  # noqa: F401,F403 -- re-export the public surface
from .contracts import __all__ as _contract_all
from .routing import Router, RoutingDecision, annotate_fallback

__version__ = '0.1.0'

__all__ = list(_contract_all) + ['contracts',
                                 'Router', 'RoutingDecision', 'annotate_fallback',
                                 'testing']
