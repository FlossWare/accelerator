"""OpenAI Chat Completions adapter (text-only subset, honestly stated).

Mirrors the Anthropic adapter's discipline:

* ``model`` (string), ``messages`` (``system``/``user``/``assistant``
  turns; content may be a string or a list of ``{"type": "text"}`` parts
  -- image parts are refused with a structured 400), and
  ``max_tokens``/``max_completion_tokens`` (defaulted when absent).
* ``stream: true`` is refused with a structured 400 stating streaming is
  unsupported -- never a single pseudo-chunk (thinkpad-p1-gen8 #24).
* ``usage`` reports tokenizer-true counts; missing counts raise rather
  than estimate.
* ``finish_reason``: ``stop`` (END_TURN), ``length`` (MAX_TOKENS or
  LENGTH).
"""
from __future__ import annotations

import time
import uuid

from ..contracts import (FinishReason, InferenceRequest, InferenceResult)
from .errors import AdapterError

DEFAULT_MAX_TOKENS = 256


class OpenAIChatAdapter:
    """Translate Chat Completions payloads <-> the normalized contract.

    ``prompt_formatter(system, turns)`` mirrors the Anthropic hook: the
    adapter hardcodes no chat template.  OpenAI carries ``system`` as an
    inline role, so *system* is always ``''`` here and system turns
    arrive inside *turns*; the default flattens raw texts with
    ``prompt_separator``.
    """

    def __init__(self, default_max_tokens: int = DEFAULT_MAX_TOKENS,
                 prompt_separator: str = '\n\n',
                 prompt_formatter=None):
        self._default_max_tokens = default_max_tokens
        self._sep = prompt_separator
        self._formatter = prompt_formatter or self._default_formatter

    @staticmethod
    def _default_formatter(system: str, turns: list) -> str:
        return '\n\n'.join(text for _r, text in turns)

    # -- protocol -> contract ---------------------------------------------------

    def parse(self, payload: dict) -> InferenceRequest:
        if not isinstance(payload, dict):
            raise AdapterError.openai(
                400, 'request body must be a JSON object')
        model = payload.get('model')
        if not isinstance(model, str) or not model:
            raise AdapterError.openai(
                400, 'model must be a non-empty string', param='model')
        max_tokens = payload.get('max_completion_tokens',
                                 payload.get('max_tokens'))
        if max_tokens is None:
            max_tokens = self._default_max_tokens
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) \
                or max_tokens < 1:
            raise AdapterError.openai(
                400, 'max_tokens must be a positive integer',
                param='max_tokens')
        if payload.get('stream'):
            raise AdapterError.openai(
                400, 'stream=true is not supported: this backend is '
                     'non-streaming, and pretending to stream would hide '
                     'real first-token latency (issue #24)')

        messages = payload.get('messages')
        if not isinstance(messages, list) or not messages:
            raise AdapterError.openai(
                400, 'messages must be a non-empty array', param='messages')
        turns = [self._turn(m, i) for i, m in enumerate(messages)]
        prompt = self._formatter('', turns)
        if not prompt.strip():
            raise AdapterError.openai(
                400, 'messages must contain text', param='messages')

        return InferenceRequest(
            request_id=f'chatcmpl_{uuid.uuid4().hex[:24]}',
            model=model,
            prompt=prompt,
            max_new_tokens=max_tokens,
            metadata={'protocol': 'openai'},
        )

    # -- contract -> protocol -----------------------------------------------------

    def render(self, result: InferenceResult) -> dict:
        if result.prompt_tokens is None:
            raise ValueError(
                'backend did not report prompt_tokens; usage must not be '
                'estimated (issue #24)')
        finish_reason = {
            FinishReason.END_TURN: 'stop',
            FinishReason.MAX_TOKENS: 'length',
            FinishReason.LENGTH: 'length',      # capacity stop = length stop
            FinishReason.CANCELLED: None,
        }[result.finish_reason]
        return {
            'id': result.request_id,
            'object': 'chat.completion',
            'created': int(time.time()),
            'model': result.details.get('model', result.backend),
            'choices': [{
                'index': 0,
                'message': {'role': 'assistant', 'content': result.text},
                'finish_reason': finish_reason,
            }],
            'usage': {'prompt_tokens': result.prompt_tokens,
                      'completion_tokens': result.generated_tokens,
                      'total_tokens': result.prompt_tokens
                                      + result.generated_tokens},
        }

    # -- internals -------------------------------------------------------------

    def _turn(self, message, index: int) -> tuple:
        if not isinstance(message, dict):
            raise AdapterError.openai(
                400, f'messages[{index}] must be an object',
                param=f'messages[{index}]')
        role = message.get('role')
        if role not in ('system', 'user', 'assistant'):
            raise AdapterError.openai(
                400, f"messages[{index}].role must be 'system', 'user', "
                     f"or 'assistant'", param=f'messages[{index}].role')
        text = self._text_of(message.get('content'),
                             f'messages[{index}].content')
        if not text:
            raise AdapterError.openai(
                400, f'messages[{index}].content must contain text',
                param=f'messages[{index}].content')
        return role, text

    @staticmethod
    def _text_of(content, field: str) -> str:
        """OpenAI content: a string, or a list of parts (text only)."""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for i, part in enumerate(content):
                if not isinstance(part, dict) or part.get('type') != 'text':
                    raise AdapterError.openai(
                        400, f'{field}[{i}] must be a text part '
                             f'(non-text parts are not served by this backend)',
                        param=field)
                text = part.get('text')
                if not isinstance(text, str):
                    raise AdapterError.openai(
                        400, f'{field}[{i}].text must be a string',
                        param=field)
                parts.append(text)
            return '\n'.join(parts)
        raise AdapterError.openai(
            400, f'{field} must be a string or array', param=field)
