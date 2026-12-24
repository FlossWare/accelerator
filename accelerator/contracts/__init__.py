"""FlossWare accelerator contracts -- vendor-neutral inference and execution
interfaces (thinkpad-p1-gen8 issues #26-#28).

Public surface, re-exported at the package level::

    from accelerator import (InferenceRequest, InferenceResult, ExecutionError,
                             InferenceBackend, ExecutionScheduler, ...)
"""
from .states import (ExecutionState, TERMINAL_STATES, LEGAL_TRANSITIONS,
                     is_terminal, transition_allowed)
from .model import (InferenceRequest, InferenceResult, FinishReason, ErrorKind,
                    ExecutionError, UnsupportedModelError, DeviceUnavailableError,
                    OverloadError, BackendCapabilities, ModelInfo)
from .backend import InferenceBackend
from .scheduler import (ExecutionScheduler, ExecutionHandle, SchedulerMetrics)
from .devices import (DeviceKind, DeviceInfo, DeviceReadiness, DeviceProvider,
                      ModelRegistry)
from .embeddings import (EmbedMode, EmbeddingBackend, EmbeddingCapabilities,
                         EmbeddingRequest, EmbeddingResult)
from .observer import ExecutionEvent, ExecutionObserver

#: Request types the schedulers accept: generation and embedding requests
#: share the execution interface (request_id, deadline, expired()).
REQUEST_TYPES = (InferenceRequest, EmbeddingRequest)

__all__ = [
    'ExecutionState', 'TERMINAL_STATES', 'LEGAL_TRANSITIONS',
    'is_terminal', 'transition_allowed',
    'InferenceRequest', 'InferenceResult', 'FinishReason', 'ErrorKind',
    'ExecutionError', 'UnsupportedModelError', 'DeviceUnavailableError',
    'OverloadError', 'BackendCapabilities', 'ModelInfo',
    'InferenceBackend',
    'ExecutionScheduler', 'ExecutionHandle', 'SchedulerMetrics',
    'DeviceKind', 'DeviceInfo', 'DeviceReadiness', 'DeviceProvider',
    'ModelRegistry',
    'EmbedMode', 'EmbeddingBackend', 'EmbeddingCapabilities',
    'EmbeddingRequest', 'EmbeddingResult',
    'ExecutionEvent', 'ExecutionObserver', 'REQUEST_TYPES',
]
