"""Anthropic Messages API adapter (text-only subset, honestly stated).

Covers the text-only subset the local backends actually serve:

* ``model`` (string), ``max_tokens`` (required by the API, mapped to
  ``max_new_tokens``), ``messages`` (``user``/``assistant`` turns),
  ``system`` (string or text blocks, prepended).
* Content may be a plain string or a list of ``{"type": "text"}`` blocks
  (concatenated).  Non-text blocks are refused with a structured 400 --
  silently dropping an image the backend cannot see would be a lie.
* ``stream: true`` is refused with a structured 400 stating streaming is
  unsupported (thinkpad-p1-gen8 #24) -- never a single pseudo-delta
  masquerading as a stream.
* ``usage`` reports the result's tokenizer-true token counts; if a
  backend could not provide ``prompt_tokens`` the adapter raises rather
  than estimating.
* ``stop_reason``: ``end_turn`` (END_TURN), ``max_tokens`` (MAX_TOKENS or
  LENGTH -- the protocol has no separate capacity reason, and a
  generation stopped by capacity is a length stop, not a natural turn).
"""
from __future__ import annotations

import uuid

from ..contracts import (FinishReason, InferenceRequest, InferenceResult)
from .errors import AdapterError


class AnthropicMessagesAdapter:
    """Translate Anthropic Messages payloads <-> the normalized contract.

    ``prompt_formatter(system, turns)`` turns the validated
    (role, text) pairs into the model prompt -- the adapter does not
    hardcode a chat template.  ``turns`` is a list of ``(role, text)``
    tuples.  The default flattens system + raw text with
    ``prompt_separator``; serving layers with model-specific formats
    (``Human:``/``Assistant:`` tagging) inject their own.

    ``max_tokens_limit`` (default 4096) is the protocol-level ceiling on
    ``max_tokens``; backend-level bounds (KV window) are checked by the
    serving layer, which knows the backend.
    """

    def __init__(self, prompt_separator: str = '\n\n',
                 max_tokens_limit: int = 4096,
                 prompt_formatter=None):
        self._sep = prompt_separator
        self._max_tokens_limit = max_tokens_limit
        self._formatter = prompt_formatter or self._default_formatter

    @staticmethod
    def _default_formatter(system: str, turns: list) -> str:
        parts = ([system] if system else []) + [text for _r, text in turns]
        return '\n\n'.join(parts)

    # -- protocol -> contract ---------------------------------------------------

    def parse(self, payload: dict) -> InferenceRequest:
        if not isinstance(payload, dict):
            raise AdapterError.anthropic(
                400, 'invalid_request_error', 'request body must be a JSON object')
        model = payload.get('model')
        if not isinstance(model, str) or not model:
            raise AdapterError.anthropic(
                400, 'invalid_request_error', 'model must be a non-empty string')
        max_tokens = payload.get('max_tokens')
        if max_tokens is None:
            raise AdapterError.anthropic(
                400, 'invalid_request_error', 'max_tokens is required')
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) \
                or max_tokens < 1:
            raise AdapterError.anthropic(
                400, 'invalid_request_error',
                'max_tokens must be a positive integer')
        if max_tokens > self._max_tokens_limit:
            raise AdapterError.anthropic(
                400, 'invalid_request_error',
                f'max_tokens must be at most {self._max_tokens_limit}')
        if payload.get('stream'):
            raise AdapterError.anthropic(
                400, 'invalid_request_error',
                'stream=true is not supported: this backend is '
                'non-streaming, and pretending to stream would hide '
                'real first-token latency (issue #24)')
        if payload.get('tools'):
            raise AdapterError.anthropic(
                400, 'invalid_request_error',
                'tool use is not supported by this text-only backend; '
                'requests carrying tools are rejected rather than '
                'silently ignored')

        system = self._text_of(payload.get('system'),
                                'system') if payload.get('system') else ''
        messages = payload.get('messages')
        if not isinstance(messages, list) or not messages:
            raise AdapterError.anthropic(
                400, 'invalid_request_error',
                'messages must be a non-empty array')
        turns = [self._turn(m, i) for i, m in enumerate(messages)]
        prompt = self._formatter(system, turns)
        if not prompt.strip():
            raise AdapterError.anthropic(
                400, 'invalid_request_error', 'messages must contain text')

        return InferenceRequest(
            request_id=f'msg_{uuid.uuid4().hex[:24]}',
            model=model,
            prompt=prompt,
            max_new_tokens=max_tokens,
            metadata={'protocol': 'anthropic'},
        )

    # -- contract -> protocol -----------------------------------------------------

    def render(self, result: InferenceResult) -> dict:
        if result.prompt_tokens is None:
            raise ValueError(
                'backend did not report prompt_tokens; usage must not be '
                'estimated (issue #24)')
        stop_reason = {
            FinishReason.END_TURN: 'end_turn',
            FinishReason.MAX_TOKENS: 'max_tokens',
            FinishReason.LENGTH: 'max_tokens',   # capacity stop = length stop
            FinishReason.CANCELLED: None,
        }[result.finish_reason]
        return {
            'id': result.request_id,
            'type': 'message',
            'role': 'assistant',
            'model': self._model_of(result),
            'content': [{'type': 'text', 'text': result.text}],
            'stop_reason': stop_reason,
            'stop_sequence': None,
            'usage': {'input_tokens': result.prompt_tokens,
                      'output_tokens': result.generated_tokens},
        }

    # -- internals -------------------------------------------------------------

    def _turn(self, message, index: int) -> tuple:
        if not isinstance(message, dict):
            raise AdapterError.anthropic(
                400, 'invalid_request_error',
                f'messages[{index}] must be an object')
        role = message.get('role')
        if role not in ('user', 'assistant'):
            raise AdapterError.anthropic(
                400, 'invalid_request_error',
                f"messages[{index}].role must be 'user' or 'assistant'")
        text = self._text_of(message.get('content'),
                             f'messages[{index}].content')
        if not text:
            raise AdapterError.anthropic(
                400, 'invalid_request_error',
                f'messages[{index}].content must contain text')
        return role, text

    @staticmethod
    def _text_of(content, field: str) -> str:
        """Anthropic content: a string, or a list of text blocks."""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for i, block in enumerate(content):
                if not isinstance(block, dict) or block.get('type') != 'text':
                    raise AdapterError.anthropic(
                        400, 'invalid_request_error',
                        f'{field}[{i}] must be a text block '
                        f'(non-text blocks are not served by this backend)')
                text = block.get('text')
                if not isinstance(text, str):
                    raise AdapterError.anthropic(
                        400, 'invalid_request_error',
                        f'{field}[{i}].text must be a string')
                parts.append(text)
            return '\n'.join(parts)
        raise AdapterError.anthropic(
            400, 'invalid_request_error', f'{field} must be a string or array')

    @staticmethod
    def _model_of(result: InferenceResult) -> str:
        return result.details.get('model', result.backend)
