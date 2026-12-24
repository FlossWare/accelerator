"""Protocol error shapes shared by the adapters (thinkpad-p1-gen8 #24).

Every admission/validation failure is a structured
:class:`AdapterError` carrying the HTTP status and the protocol-shaped
error body; execution failures are mapped from
:class:`~accelerator.contracts.ExecutionError` by
:func:`http_status_for` / :func:`error_body` with the same discipline.
"""
from __future__ import annotations

from ..contracts import (ErrorKind, ExecutionError, InferenceResult)

#: HTTP status per contract error kind.
_STATUS = {
    ErrorKind.INVALID_REQUEST: 400,
    ErrorKind.UNSUPPORTED_MODEL: 404,
    ErrorKind.DEVICE_UNAVAILABLE: 503,
    ErrorKind.OVERLOAD: 429,
    ErrorKind.BACKEND_FAILURE: 500,
    ErrorKind.TIMEOUT: 504,
}

#: Anthropic error "type" per contract error kind.
_ANTHROPIC_TYPE = {
    ErrorKind.INVALID_REQUEST: 'invalid_request_error',
    ErrorKind.UNSUPPORTED_MODEL: 'not_found_error',
    ErrorKind.DEVICE_UNAVAILABLE: 'api_error',
    ErrorKind.OVERLOAD: 'rate_limit_error',
    ErrorKind.BACKEND_FAILURE: 'api_error',
    ErrorKind.TIMEOUT: 'api_error',
}

#: OpenAI error "code" per contract error kind.
_OPENAI_CODE = {
    ErrorKind.INVALID_REQUEST: None,           # message alone
    ErrorKind.UNSUPPORTED_MODEL: 'model_not_found',
    ErrorKind.DEVICE_UNAVAILABLE: 'service_unavailable',
    ErrorKind.OVERLOAD: 'rate_limit_exceeded',
    ErrorKind.BACKEND_FAILURE: 'internal_error',
    ErrorKind.TIMEOUT: 'timeout',
}


class AdapterError(Exception):
    """A protocol-level failure with its HTTP status and error body.

    ``protocol`` is ``'anthropic'`` or ``'openai'``; ``body`` is the
    already-shaped error JSON the server should send with ``status``.
    """

    def __init__(self, status: int, body: dict, protocol: str):
        super().__init__(body.get('error', {}).get('message', ''))
        self.status = status
        self.body = body
        self.protocol = protocol

    # -- Anthropic shape -----------------------------------------------------

    @classmethod
    def anthropic(cls, status: int, error_type: str, message: str) -> 'AdapterError':
        return cls(status, {'type': 'error',
                            'error': {'type': error_type, 'message': message}},
                   'anthropic')

    # -- OpenAI shape ----------------------------------------------------------

    @classmethod
    def openai(cls, status: int, message: str, param: str | None = None,
               code: str | None = None) -> 'AdapterError':
        err = {'message': message, 'type': 'invalid_request_error'}
        if param is not None:
            err['param'] = param
        if code is not None:
            err['code'] = code
        return cls(status, {'error': err}, 'openai')


def http_status_for(error: ExecutionError) -> int:
    """HTTP status for a contract-level execution error."""
    return _STATUS.get(error.kind, 500)


def error_body(error: ExecutionError, protocol: str) -> dict:
    """Protocol-shaped error body for a contract-level execution error."""
    if protocol == 'anthropic':
        return {'type': 'error',
                'error': {'type': _ANTHROPIC_TYPE.get(error.kind,
                                                      'api_error'),
                          'message': error.message}}
    code = _OPENAI_CODE.get(error.kind)
    err = {'message': error.message, 'type': 'invalid_request_error'}
    if code is not None:
        err['code'] = code
    return {'error': err}
