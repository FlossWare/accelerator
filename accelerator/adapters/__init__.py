"""Protocol adapters: OpenAI, Anthropic (issue #28, thinkpad #24).

Adapters are pure translation functions -- protocol payload in, normalized
:class:`~accelerator.contracts.InferenceRequest` out; completed
:class:`~accelerator.contracts.InferenceResult` in, protocol response
out.  No HTTP, no sockets, no state: the serving layer owns transport and
calls these.  That keeps the adapter layer exhaustively testable and
externally stable while execution evolves behind the contracts.

Honesty rules (thinkpad-p1-gen8 #24), enforced here:

* **Usage is never estimated.**  ``input_tokens``/``output_tokens`` come
  from the result's tokenizer-true ``prompt_tokens``/``generated_tokens``;
  when a backend could not provide them the adapter says so -- it never
  falls back to ``len(text) // 4``.
* **stop_reason/finish_reason is reported, never defaulted.**  END_TURN
  and MAX_TOKENS map to their protocol equivalents; a generation stopped
  at a capacity boundary maps to the protocol's length-style reason.
* **Streaming is not faked.**  v1 execution is non-streaming; ``stream``
  requests are refused with a clear structured error rather than
  delivering the whole generation as one pseudo-delta.  When backends
  grow streaming support, these adapters grow it -- the contracts
  document how first (docs/contracts.md, "Streaming").
* **Malformed input is a structured error**, never an unhandled
  exception: :class:`AdapterError` carries the HTTP status and the
  protocol-shaped error body.
"""
from .errors import AdapterError, error_body, http_status_for
from .anthropic import AnthropicMessagesAdapter
from .openai import OpenAIChatAdapter

__all__ = ['AdapterError', 'error_body', 'http_status_for',
           'AnthropicMessagesAdapter', 'OpenAIChatAdapter']
