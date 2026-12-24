#!/usr/bin/env python3
"""Protocol adapter tests (issue #28; thinkpad-p1-gen8 #24 acceptance).

Covers the honesty rules: usage from real token counts (never estimated),
truthful stop/finish reasons, structured 400s for malformed input, and
streaming refused rather than faked.  Plus the #24 acceptance matrix:
EOS before max tokens, max-token termination, empty output, non-ASCII and
code output.

Run:  python3 -m pytest tests/ -v
"""
from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from accelerator import (ErrorKind, ExecutionError, FinishReason,
                         InferenceResult)
from accelerator.adapters import (AnthropicMessagesAdapter, AdapterError,
                                  OpenAIChatAdapter, error_body,
                                  http_status_for)


def result(text: str = 'answer', generated: int = 1, finish=FinishReason.END_TURN,
           prompt_tokens: int = 3) -> InferenceResult:
    return InferenceResult(request_id='r1', text=text,
                           generated_tokens=generated, finish_reason=finish,
                           backend='stub', device='NPU',
                           prompt_tokens=prompt_tokens)


class AnthropicParseTests(unittest.TestCase):
    def setUp(self):
        self.adapter = AnthropicMessagesAdapter()

    def valid(self, **overrides):
        payload = dict(model='qwen', max_tokens=16,
                       messages=[{'role': 'user', 'content': 'hi'}])
        payload.update(overrides)
        return payload

    def test_minimal_request_parses(self):
        req = self.adapter.parse(self.valid())
        self.assertEqual(req.model, 'qwen')
        self.assertEqual(req.max_new_tokens, 16)
        self.assertEqual(req.prompt, 'hi')
        self.assertTrue(req.request_id.startswith('msg_'))

    def test_system_prompt_is_prepended(self):
        req = self.adapter.parse(self.valid(
            system='Be terse.',
            messages=[{'role': 'user', 'content': 'hi'}]))
        self.assertEqual(req.prompt, 'Be terse.\n\nhi')

    def test_multi_turn_content_is_joined(self):
        req = self.adapter.parse(self.valid(messages=[
            {'role': 'user', 'content': 'one'},
            {'role': 'assistant', 'content': 'two'},
            {'role': 'user', 'content': 'three'}]))
        self.assertEqual(req.prompt, 'one\n\ntwo\n\nthree')

    def test_text_blocks_are_concatenated(self):
        req = self.adapter.parse(self.valid(messages=[
            {'role': 'user', 'content': [
                {'type': 'text', 'text': 'part one '},
                {'type': 'text', 'text': 'part two'}]}]))
        self.assertEqual(req.prompt, 'part one \npart two')

    def test_system_blocks_are_accepted(self):
        req = self.adapter.parse(self.valid(
            system=[{'type': 'text', 'text': 'sys'}]))
        self.assertTrue(req.prompt.startswith('sys'))

    # -- structured 400s (issue #24: no unhandled exceptions) ----------------

    def _assert_400(self, payload, needle):
        with self.assertRaises(AdapterError) as ctx:
            self.adapter.parse(payload)
        self.assertEqual(ctx.exception.status, 400)
        self.assertEqual(ctx.exception.body['type'], 'error')
        self.assertIn(needle, ctx.exception.body['error']['message'])

    def test_missing_max_tokens_is_400(self):
        p = self.valid()
        del p['max_tokens']
        self._assert_400(p, 'max_tokens is required')

    def test_non_positive_max_tokens_is_400(self):
        self._assert_400(self.valid(max_tokens=0), 'positive integer')

    def test_non_string_model_is_400(self):
        self._assert_400(self.valid(model=42), 'model')

    def test_empty_messages_is_400(self):
        self._assert_400(self.valid(messages=[]), 'non-empty array')

    def test_bad_role_is_400_with_index(self):
        self._assert_400(self.valid(messages=[
            {'role': 'user', 'content': 'ok'},
            {'role': 'system', 'content': 'no'}]),
            "messages[1].role")

    def test_non_dict_message_member_is_400(self):
        self._assert_400(self.valid(messages=['plain']), 'messages[0]')

    def test_image_block_is_refused_not_dropped(self):
        self._assert_400(self.valid(messages=[
            {'role': 'user', 'content': [
                {'type': 'text', 'text': 'see'},
                {'type': 'image', 'source': {}}]}]),
            'text block')

    def test_empty_content_is_400(self):
        self._assert_400(self.valid(messages=[
            {'role': 'user', 'content': ''}]), 'contain text')

    def test_stream_true_is_refused_not_faked(self):
        self._assert_400(self.valid(stream=True), 'stream=true is not supported')

    def test_tools_are_rejected_not_ignored(self):
        self._assert_400(self.valid(
            tools=[{'name': 'x', 'input_schema': {}}]), 'tool use')

    def test_max_tokens_ceiling_is_enforced(self):
        self._assert_400(self.valid(max_tokens=99999), 'at most 4096')

    def test_custom_prompt_formatter_receives_roles(self):
        tagged = AnthropicMessagesAdapter(
            prompt_formatter=lambda system, turns: (
                ('SYSTEM: ' + system + '\n\n' if system else '')
                + '\n'.join(f'{r.upper()}: {t}' for r, t in turns)
                + '\nASSISTANT:'))
        req = tagged.parse(self.valid(
            system='Be terse.',
            messages=[{'role': 'user', 'content': 'one'},
                      {'role': 'assistant', 'content': 'two'}]))
        self.assertEqual(req.prompt,
                         'SYSTEM: Be terse.\n\nUSER: one\nASSISTANT: two'
                         '\nASSISTANT:')

    def test_non_object_body_is_400(self):
        self._assert_400('not a dict', 'JSON object')


class AnthropicRenderTests(unittest.TestCase):
    def setUp(self):
        self.adapter = AnthropicMessagesAdapter()

    def test_usage_is_tokenizer_truth(self):
        out = self.adapter.render(result(text='one two three four',
                                         generated=4, prompt_tokens=7))
        self.assertEqual(out['usage'], {'input_tokens': 7, 'output_tokens': 4})

    def test_end_turn_maps_to_end_turn(self):
        out = self.adapter.render(result(finish=FinishReason.END_TURN))
        self.assertEqual(out['stop_reason'], 'end_turn')

    def test_max_tokens_maps_to_max_tokens(self):
        out = self.adapter.render(result(finish=FinishReason.MAX_TOKENS))
        self.assertEqual(out['stop_reason'], 'max_tokens')

    def test_capacity_stop_maps_to_max_tokens(self):
        """A KV-window stop is a length stop in this protocol, never
        end_turn."""
        out = self.adapter.render(result(finish=FinishReason.LENGTH))
        self.assertEqual(out['stop_reason'], 'max_tokens')

    def test_non_ascii_and_code_output_round_trip(self):
        text = 'def f():\n    return "héllo wörld ✓"  # コメント'
        out = self.adapter.render(result(text=text, generated=12))
        self.assertEqual(out['content'][0]['text'], text)
        self.assertEqual(out['usage']['output_tokens'], 12)

    def test_empty_output_is_reported_not_inflated(self):
        out = self.adapter.render(result(text='', generated=0))
        self.assertEqual(out['content'][0]['text'], '')
        self.assertEqual(out['usage']['output_tokens'], 0)

    def test_missing_prompt_tokens_raises_rather_than_estimates(self):
        r = result()
        object.__setattr__(r, 'prompt_tokens', None)
        with self.assertRaises(ValueError):
            self.adapter.render(r)

    def test_response_shape(self):
        out = self.adapter.render(result())
        self.assertEqual(out['type'], 'message')
        self.assertEqual(out['role'], 'assistant')
        self.assertIsNone(out['stop_sequence'])
        self.assertEqual(out['content'],
                         [{'type': 'text', 'text': 'answer'}])


class OpenAIParseTests(unittest.TestCase):
    def setUp(self):
        self.adapter = OpenAIChatAdapter()

    def valid(self, **overrides):
        payload = dict(model='qwen',
                       messages=[{'role': 'user', 'content': 'hi'}])
        payload.update(overrides)
        return payload

    def test_minimal_request_defaults_max_tokens(self):
        req = self.adapter.parse(self.valid())
        self.assertEqual(req.max_new_tokens, 256)
        self.assertTrue(req.request_id.startswith('chatcmpl_'))

    def test_max_tokens_and_max_completion_tokens(self):
        self.assertEqual(self.adapter.parse(
            self.valid(max_tokens=32)).max_new_tokens, 32)
        self.assertEqual(self.adapter.parse(
            self.valid(max_completion_tokens=33)).max_new_tokens, 33)
        # max_completion_tokens wins when both present.
        self.assertEqual(self.adapter.parse(
            self.valid(max_tokens=32,
                       max_completion_tokens=33)).max_new_tokens, 33)

    def test_system_role_is_allowed_inline(self):
        req = self.adapter.parse(self.valid(messages=[
            {'role': 'system', 'content': 'sys'},
            {'role': 'user', 'content': 'hi'}]))
        self.assertEqual(req.prompt, 'sys\n\nhi')

    def test_stream_true_is_refused_not_faked(self):
        with self.assertRaises(AdapterError) as ctx:
            self.adapter.parse(self.valid(stream=True))
        self.assertEqual(ctx.exception.status, 400)
        self.assertIn('stream=true is not supported',
                      ctx.exception.body['error']['message'])

    def _assert_400(self, payload, needle):
        with self.assertRaises(AdapterError) as ctx:
            self.adapter.parse(payload)
        self.assertEqual(ctx.exception.status, 400)
        self.assertIn(needle, ctx.exception.body['error']['message'])

    def test_bad_role_is_400(self):
        self._assert_400(self.valid(messages=[
            {'role': 'wizard', 'content': 'x'}]), 'role')

    def test_image_part_is_refused(self):
        self._assert_400(self.valid(messages=[
            {'role': 'user', 'content': [
                {'type': 'text', 'text': 'a'},
                {'type': 'image_url', 'image_url': {}}]}]), 'text part')

    def test_empty_messages_is_400(self):
        self._assert_400(self.valid(messages=[]), 'non-empty array')


class OpenAIRenderTests(unittest.TestCase):
    def setUp(self):
        self.adapter = OpenAIChatAdapter()

    def test_usage_is_tokenizer_truth(self):
        out = self.adapter.render(result(text='a b c', generated=3,
                                         prompt_tokens=5))
        self.assertEqual(out['usage'], {'prompt_tokens': 5,
                                        'completion_tokens': 3,
                                        'total_tokens': 8})

    def test_finish_reason_mapping(self):
        self.assertEqual(self.adapter.render(result(
            finish=FinishReason.END_TURN))['choices'][0]['finish_reason'],
            'stop')
        self.assertEqual(self.adapter.render(result(
            finish=FinishReason.MAX_TOKENS))['choices'][0]['finish_reason'],
            'length')
        self.assertEqual(self.adapter.render(result(
            finish=FinishReason.LENGTH))['choices'][0]['finish_reason'],
            'length')

    def test_response_shape(self):
        out = self.adapter.render(result())
        self.assertEqual(out['object'], 'chat.completion')
        self.assertEqual(out['choices'][0]['message']['content'], 'answer')
        self.assertEqual(out['choices'][0]['message']['role'], 'assistant')

    def test_missing_prompt_tokens_raises_rather_than_estimates(self):
        r = result()
        object.__setattr__(r, 'prompt_tokens', None)
        with self.assertRaises(ValueError):
            self.adapter.render(r)


class ErrorMappingTests(unittest.TestCase):
    def test_http_status_per_kind(self):
        self.assertEqual(http_status_for(
            ExecutionError(ErrorKind.INVALID_REQUEST, 'x')), 400)
        self.assertEqual(http_status_for(
            ExecutionError(ErrorKind.UNSUPPORTED_MODEL, 'x')), 404)
        self.assertEqual(http_status_for(
            ExecutionError(ErrorKind.OVERLOAD, 'x')), 429)
        self.assertEqual(http_status_for(
            ExecutionError(ErrorKind.DEVICE_UNAVAILABLE, 'x')), 503)
        self.assertEqual(http_status_for(
            ExecutionError(ErrorKind.BACKEND_FAILURE, 'x')), 500)
        self.assertEqual(http_status_for(
            ExecutionError(ErrorKind.TIMEOUT, 'x')), 504)

    def test_anthropic_error_body(self):
        body = error_body(ExecutionError(ErrorKind.OVERLOAD,
                                         'queue full'), 'anthropic')
        self.assertEqual(body['type'], 'error')
        self.assertEqual(body['error']['type'], 'rate_limit_error')

    def test_openai_error_body(self):
        body = error_body(ExecutionError(ErrorKind.UNSUPPORTED_MODEL,
                                         'nope'), 'openai')
        self.assertEqual(body['error']['code'], 'model_not_found')


if __name__ == '__main__':
    unittest.main(verbosity=2)
