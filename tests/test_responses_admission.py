import asyncio
import copy
import importlib
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
ra = importlib.import_module('responses_admission')
admission = importlib.import_module('admission')
moderation = importlib.import_module('moderation')

KEY = 'a' * 64
CODEX_TOOLS = [
    {'type': 'function', 'name': 'exec_command', 'description': 'run', 'strict': False, 'parameters': {'type': 'object'}},
    {'type': 'namespace', 'name': 'multi_agent_v1', 'description': 'agents',
     'tools': [{'type': 'function', 'name': 'spawn_agent', 'parameters': {'type': 'object'}}]},
    {'type': 'web_search', 'external_web_access': False},
]


def req(model='gpt-6.2-sol', **extra):
    data = {'model': model, 'input': [{'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': 'hi'}]}],
            **extra}
    return with_body(data)


def with_body(data):
    body = {k: v for k, v in data.items() if k != 'proxy_server_request'}
    body['litellm_metadata'] = {}
    data['proxy_server_request'] = {'body': copy.deepcopy(body), 'url': 'http://gw/v1/responses'}
    data['litellm_metadata'] = {}
    return data


def test_codex_shaped_request_is_admitted_and_normalized():
    data = req(stream=True, include=['reasoning.encrypted_content'], parallel_tool_calls=True, tool_choice='auto',
               reasoning={'summary': 'auto', 'effort': 'medium', 'context': 'all_turns'}, store=False,
               prompt_cache_key='session-1', text={'verbosity': 'low'}, tools=copy.deepcopy(CODEX_TOOLS),
               client_metadata={'x': 'y'}, litellm_session_id='s', litellm_trace_id='t')
    cost = ra.validate_responses(data, KEY)
    assert [t['type'] for t in data['tools']] == ['function', 'namespace']  # hosted web_search stripped
    assert data['store'] is False and data['max_output_tokens'] == 32_768
    assert data['prompt_cache_key'].startswith('cg-') and 'session-1' not in data['prompt_cache_key']
    assert data['safety_identifier'].startswith('cg-') and 'client_metadata' not in data
    assert cost >= 32_768 * 10.0  # output bound at Sol output price


def test_prompt_cache_key_is_scoped_per_customer_key():
    a, b = req(prompt_cache_key='same'), req(prompt_cache_key='same')
    ra.validate_responses(a, 'a' * 64)
    ra.validate_responses(b, 'b' * 64)
    assert a['prompt_cache_key'] != b['prompt_cache_key']


def test_bound_counts_utf8_bytes_items_tools_and_cache_write_rate():
    data = req(model='gpt-6-luna', max_output_tokens=100,
               input=[{'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': '你好' * 1000}]}])
    cost = ra.validate_responses(data, KEY)
    size = len(json.dumps(data['input'], ensure_ascii=False, separators=(',', ':')).encode()) + 2 + 4 + 4  # tools [], text null, tool_choice null
    bound = size + 2 + 4 + 32 + 1024  # + empty instructions '""' + reasoning null
    assert cost == math.ceil(bound * 0.125 + 100 * 0.5)
    assert size > 6000  # three UTF-8 bytes per CJK char


def test_long_context_multipliers_apply_above_272k_bound():
    text = 'x' * 300_000
    data = req(model='gpt-6.2-sol', max_output_tokens=1000,
               input=[{'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': text}]}])
    cost = ra.validate_responses(data, KEY)
    assert cost > 300_000 * 2.5 * 2 + 1000 * 10 * 1.5 - 1


@pytest.mark.parametrize('extra', [
    {'service_tier': 'priority'}, {'background': True}, {'previous_response_id': 'resp_1'}, {'conversation': 'c'},
    {'prompt_cache_options': {'ttl': '12h'}}, {'prompt_cache_retention': '24h'}, {'store': True},
    {'include': ['web_search_call.action.sources']}, {'max_output_tokens': 10_000_000}, {'max_output_tokens': True},
    {'tools': [{'type': 'code_interpreter'}]}, {'tools': [{'type': 'file_search'}]}, {'tools': [{'type': 'mcp'}]},
    {'tools': [{'type': 'computer_use'}]}, {'tools': [{'type': 'image_generation'}]},
    {'tools': [{'type': 'namespace', 'name': 'n', 'tools': [{'type': 'web_search'}]}]},
    {'metadata': {'a': 'b'}}, {'extra_body': {}}, {'api_base': 'http://x'}, {'unknown_future_field': 1},
    {'reasoning': {'effort': 'high', 'generate_summary': 'x', 'budget': 1}}, {'truncation': 'weird'},
    {'stream_options': {'include_obfuscation': True}}, {'prompt': {'id': 'pmpt_1'}},
])
def test_rejects_price_changing_or_unbounded_options(extra):
    with pytest.raises(HTTPException) as error:
        ra.validate_responses(req(**extra), KEY)
    assert error.value.status_code == 400


@pytest.mark.parametrize('item', [
    {'type': 'message', 'role': 'user', 'content': [{'type': 'input_image', 'image_url': 'http://x'}]},
    {'type': 'message', 'role': 'user', 'content': [{'type': 'input_file', 'file_id': 'f'}]},
    {'type': 'item_reference', 'id': 'msg_1'},
    {'type': 'web_search_call', 'id': 'w'},
    {'type': 'message', 'role': 'tool', 'content': 'x'},
    {'type': 'function_call_output', 'call_id': 'c', 'output': [{'type': 'input_image', 'image_url': 'x'}]},
])
def test_rejects_non_text_or_server_referenced_items(item):
    with pytest.raises(HTTPException) as error:
        ra.validate_responses(req(input=[item]), KEY)
    assert error.value.status_code == 400


def test_accepts_codex_history_items():
    items = [
        {'type': 'additional_tools', 'role': 'developer', 'tools': copy.deepcopy(CODEX_TOOLS)},
        {'type': 'message', 'role': 'developer', 'content': [{'type': 'input_text', 'text': 'rules'}]},
        {'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': 'fix bug'}]},
        {'type': 'reasoning', 'summary': [{'type': 'summary_text', 'text': 's'}], 'encrypted_content': 'enc'},
        {'type': 'function_call', 'call_id': 'c1', 'name': 'exec_command', 'arguments': '{"cmd":"ls"}'},
        {'type': 'function_call_output', 'call_id': 'c1', 'output': 'a.py'},
        {'type': 'custom_tool_call', 'call_id': 'c2', 'name': 'exec', 'input': 'ls'},
        {'type': 'custom_tool_call_output', 'call_id': 'c2', 'output': 'ok'},
        {'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': 'done'}]},
    ]
    data = req(input=items)
    ra.validate_responses(data, KEY)
    assert [t['type'] for t in data['input'][0]['tools']] == ['function', 'namespace']
    texts = ra.moderation_texts(data)
    joined = '\n'.join(texts)
    assert 'enc' not in joined and 'fix bug' in joined and 'done' in joined and '{"cmd":"ls"}' in joined
    assert not any(i.get('type') == 'reasoning' for i in data['input'])  # encrypted reasoning dropped


def test_missing_client_body_fails_closed_like_websocket_frames():
    data = {'model': 'gpt-6.2-sol', 'input': 'hi', 'stream': True}
    with pytest.raises(HTTPException) as error:
        ra.validate_responses(data, KEY)
    assert error.value.status_code == 503


def test_unknown_model_and_mismatch_rejected():
    with pytest.raises(HTTPException):
        ra.validate_responses(req(model='real-mini'), KEY)
    data = req()
    data['proxy_server_request']['body']['model'] = 'gpt-6-luna'
    with pytest.raises(HTTPException):
        ra.validate_responses(data, KEY)


def test_oversized_context_rejected_413():
    big = 'x' * 1_000_001
    with pytest.raises(HTTPException) as error:
        ra.validate_responses(req(input=big), KEY)
    assert error.value.status_code == 413


def test_actual_cost_uses_cached_write_and_output_rates():
    usage = {'input_tokens': 12000, 'output_tokens': 500, 'output_tokens_details': {'reasoning_tokens': 100},
             'input_tokens_details': {'cached_tokens': 4000, 'cache_write_tokens': 7000,
                                      'cache_write_tokens_details': {'ttl_30m_tokens': 3000, 'ttl_12h_tokens': 4000}}}
    # Official example with Sol rates: 1000*2 + 4000*0.1 + 3000*2.5 + 4000*5 + 500*10
    assert ra.actual_cost_micro('gpt-6.2-sol', usage, 'default') == math.ceil(2000 + 400 + 7500 + 20000 + 5000)


OUT = {'output_tokens_details': {'reasoning_tokens': 0}}
NOWRITE = {'cached_tokens': 0, 'cache_write_tokens': 0}


def test_actual_cost_long_context_and_untrusted_usage():
    usage = {'input_tokens': 300_000, 'output_tokens': 10, 'input_tokens_details': NOWRITE, **OUT}
    assert ra.actual_cost_micro('gpt-6-luna', usage, 'default') == math.ceil(300_000 * 0.1 * 2 + 10 * 0.5 * 1.5)
    ok = {'input_tokens': 10, 'output_tokens': 1, 'input_tokens_details': NOWRITE, **OUT}
    assert ra.actual_cost_micro('gpt-6-luna', ok, 'default') == 2
    assert ra.actual_cost_micro('gpt-6-luna', {**ok, 'input_tokens': 0}, 'default') is None
    assert ra.actual_cost_micro('gpt-6-luna', {**ok, 'input_tokens_details': {'cached_tokens': 11, 'cache_write_tokens': 0}}, 'default') is None
    for tier in (None, 'priority', 'flex', 'auto'):
        assert ra.actual_cost_micro('gpt-6-luna', ok, tier) is None  # only explicit standard tier settles
    bad_split = {**ok, 'input_tokens_details': {
        'cached_tokens': 0, 'cache_write_tokens': 5, 'cache_write_tokens_details': {'ttl_30m_tokens': 1, 'ttl_12h_tokens': 1}}}
    assert ra.actual_cost_micro('gpt-6-luna', bad_split, 'default') is None
    # Missing write count, falsy non-int values, writes without ttl split: never silently priced at 1x.
    assert ra.actual_cost_micro('gpt-6-luna', {**ok, 'input_tokens_details': {'cached_tokens': 0}}, 'default') is None
    assert ra.actual_cost_micro('gpt-6-luna', {**ok, 'input_tokens_details': {'cached_tokens': False, 'cache_write_tokens': 0}}, 'default') is None
    assert ra.actual_cost_micro('gpt-6-luna', {**ok, 'input_tokens_details': {'cached_tokens': 0, 'cache_write_tokens': 3}}, 'default') is None


def test_litellm_synthesized_stream_usage_without_details_is_not_trusted():
    # Observed from pinned LiteLLM when the upstream stream omits usage.
    assert ra.actual_cost_micro('gpt-6-luna', {'input_tokens': 11, 'output_tokens': 5, 'total_tokens': 16, 'cost': 3.6e-06}) is None
    assert ra.actual_cost_micro('gpt-6-luna', {'input_tokens': 11, 'output_tokens': 5,
                                               'input_tokens_details': {'cached_tokens': 0}}) is None


def test_reservation_always_covers_actual_for_same_request():
    data = req(model='gpt-6.2-astra', max_output_tokens=2000,
               input=[{'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': 'y' * 50_000}]}])
    cost = ra.validate_responses(data, KEY)
    # Every byte (plus per-item and request overhead) a token, all of it a 30-minute cache write.
    tokens = len(json.dumps(data['input'], separators=(',', ':')).encode()) + 2 + 4 + 4 + 2 + 4 + 32 + 1024
    worst_usage = {'input_tokens': tokens, 'output_tokens': 2000, **OUT, 'input_tokens_details': {
        'cached_tokens': 0, 'cache_write_tokens': tokens,
        'cache_write_tokens_details': {'ttl_30m_tokens': tokens, 'ttl_12h_tokens': 0}}}
    assert ra.actual_cost_micro('gpt-6.2-astra', worst_usage, 'default') == cost


async def test_admit_routes_responses_reserves_and_hides_reservation_from_upstream_metadata():
    calls = {}

    async def moderate_texts(texts, scope):
        calls['texts'] = texts
        calls['scope'] = scope

    def reserve_real(identity, model, cost):
        calls['reserve'] = (identity, model, cost)
        return 'f' * 32

    data = req(stream=True)
    out = await admission.admit(data, 'aresponses', KEY, None, None, reserve_real, moderate_texts, credential=lambda p: 'sk-test-tenant-key-000000')
    assert out['litellm_metadata'][ra.RESERVATION_FIELD] == 'f' * 32
    assert 'metadata' not in out or ra.RESERVATION_FIELD not in (out.get('metadata') or {})
    assert calls['reserve'][1] == 'gpt-6.2-sol' and 'hi' in '\n'.join(calls['texts']) and calls['scope'] == KEY


async def test_admit_order_reserve_then_moderate_and_release_on_block():
    order = []

    async def moderate_texts(texts, scope):
        order.append('moderate')
        raise HTTPException(403, 'Content rejected by moderation policy')

    def reserve_real(*a):
        order.append('reserve')
        return 'e' * 32

    def settle(reservation, identity, actual):
        order.append(('settle', reservation, actual))
        return True

    with pytest.raises(HTTPException) as error:
        await admission.admit_responses(req(), KEY, moderate_texts, reserve_real, settle, credential=lambda p: 'sk-test-tenant-key-000000')
    assert error.value.status_code == 403 and order == ['reserve', 'moderate', ('settle', 'e' * 32, 0)]


async def test_exhausted_key_rejected_before_any_moderation_call():
    from budget import BudgetError
    calls = []

    async def moderate_texts(texts, scope):
        calls.append(1)

    def reserve_real(*a):
        raise BudgetError(402, 'hard_budget_exceeded')

    with pytest.raises(HTTPException) as error:
        await admission.admit_responses(req(), KEY, moderate_texts, reserve_real, credential=lambda p: 'sk-test-tenant-key-000000')
    assert error.value.status_code == 402 and calls == []


@pytest.mark.parametrize('call_type', ['aget_responses', 'adelete_responses', 'acompact_responses',
                                       'acancel_responses', 'alist_input_items', 'aembedding', 'atext_completion'])
async def test_other_call_types_rejected(call_type):
    with pytest.raises(HTTPException) as error:
        await admission.admit(req(), call_type, KEY, None, None, lambda *a: 'x', None)
    assert error.value.status_code == 400


async def test_admit_responses_without_reserve_fails_closed():
    with pytest.raises(HTTPException) as error:
        await admission.admit(req(), 'aresponses', KEY, None, None, None, None)
    assert error.value.status_code == 503


async def test_budget_error_maps_to_http_status():
    from budget import BudgetError

    async def moderate_texts(texts, scope):
        return None

    def reserve_real(*a):
        raise BudgetError(402, 'hard_budget_exceeded')

    with pytest.raises(HTTPException) as error:
        await admission.admit(req(), 'aresponses', KEY, None, None, reserve_real, moderate_texts, credential=lambda p: 'sk-test-tenant-key-000000')
    assert error.value.status_code == 402


# ---- moderation chunking and clean-verdict cache ----

class FakeTransport:
    def __init__(self, flag=None):
        self.requests = []
        self.flag = flag

    def __call__(self):
        import httpx

        def handler(request):
            body = json.loads(request.content)
            self.requests.append(body['input'])
            inputs = body['input'] if isinstance(body['input'], list) else [body['input']]
            return httpx.Response(200, json={'results': [
                {'flagged': bool(self.flag and self.flag in t), 'categories': {'x': bool(self.flag and self.flag in t)}}
                for t in inputs]})
        return httpx.MockTransport(handler)


def service(fake):
    svc = moderation.ModerationService(transport=fake())
    return svc


async def test_moderation_chunks_batches_and_caches_clean_text():
    fake = FakeTransport()
    svc = service(fake)
    big = ''.join(chr(97 + i % 26) * 7 + str(i) for i in range(2300))[:20_000]  # three distinct chunks
    batches = await svc.validate_texts([big, 'short'])
    assert batches == 2 and all(len(''.join(r)) <= 16_000 for r in fake.requests)
    n = len(fake.requests)
    assert await svc.validate_texts([big, 'short']) == 0 and len(fake.requests) == n  # cached
    await svc.validate_texts([big, 'short', 'new'])
    assert fake.requests[-1] == ['new']


async def test_moderation_flagged_text_rejected_and_not_cached():
    fake = FakeTransport(flag='BAD')
    svc = service(fake)
    with pytest.raises(HTTPException) as error:
        await svc.validate_texts(['fine', 'BAD thing'])
    assert error.value.status_code == 403
    with pytest.raises(HTTPException):
        await svc.validate_texts(['BAD thing'])


async def test_moderation_result_count_mismatch_fails_closed():
    import httpx
    svc = moderation.ModerationService(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, json={'results': [{'flagged': False, 'categories': {'x': False}}]})))
    with pytest.raises(HTTPException) as error:
        await svc.validate_texts(['one', 'two'])
    assert error.value.status_code == 503


def test_litellm_internal_drop_params_only_allowed_when_injected_by_proxy():
    data = req()
    data['drop_params'] = True  # LiteLLM adds this for Codex traffic; not in the client body
    ra.validate_responses(data, KEY)
    client = req(drop_params=True)  # client-supplied -> rejected
    with pytest.raises(HTTPException):
        ra.validate_responses(client, KEY)


async def test_many_small_texts_are_packed_into_few_calls():
    fake = FakeTransport()
    svc = service(fake)
    texts = ['tool %d description' % i for i in range(500)]
    assert await svc.validate_texts(texts) <= 16
    assert all(len(r) <= 32 for r in fake.requests)


def test_encrypted_reasoning_include_removed_and_items_dropped():
    data = req(include=['reasoning.encrypted_content'], input=[
        {'type': 'reasoning', 'summary': [], 'encrypted_content': 'x' * 5000},
        {'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': 'go'}]}])
    ra.validate_responses(data, KEY)
    assert 'include' not in data and [i['type'] for i in data['input']] == ['message']


@pytest.mark.parametrize('extra', [
    {'text': {'format': {'type': 'json_schema', 'name': 's', 'schema': {'$defs': {'a': {}}, '$ref': '#/$defs/a'}}}},
    {'tools': [{'type': 'function', 'name': 'f', 'parameters': {'type': 'object', 'properties': {'a': {'$ref': '#/x'}}}}]},
    {'tool_choice': {'type': 'allowed_tools', 'tools': []}}, {'tool_choice': 'web_search'},
    {'tool_choice': {'type': 'function', 'name': 'f', 'extra': 1}},
    {'include': [{}]}, {'reasoning': {'summary': 123}},
])
def test_rejects_schema_refs_bad_tool_choice(extra):
    with pytest.raises(HTTPException) as error:
        ra.validate_responses(req(**extra), KEY)
    assert error.value.status_code == 400


@pytest.mark.parametrize('meta', [{'guardrails': []}, {'gateway_reservation': 'f' * 32}, {'policies': ['x']}, 'str'])
def test_rejects_client_litellm_metadata_control_keys(meta):
    data = req()
    data['proxy_server_request']['body']['litellm_metadata'] = meta
    data['litellm_metadata'] = meta
    with pytest.raises(HTTPException) as error:
        ra.validate_responses(data, KEY)
    assert error.value.status_code == 400


def test_lone_surrogate_text_is_400_not_500():
    with pytest.raises(HTTPException) as error:
        ra.validate_responses(req(input='bad \ud800 text'), KEY)
    assert error.value.status_code == 400


def test_body_and_data_must_agree_on_priced_fields():
    data = req(max_output_tokens=100)
    data['max_output_tokens'] = 32_768 * 4
    with pytest.raises(HTTPException):
        ra.validate_responses(data, KEY)
    data = req()
    data['input'] = 'different'
    with pytest.raises(HTTPException):
        ra.validate_responses(data, KEY)


def test_moderation_covers_text_format_tool_choice_and_schema_keys():
    data = req(text={'format': {'type': 'json_schema', 'name': 's', 'schema': {'type': 'object', 'properties': {
                   'HIDDEN_KEY_PAYLOAD': {'type': 'string', 'description': 'HIDDEN_DESC'}}}}},
               tool_choice={'type': 'function', 'name': 'HIDDEN_TOOL'},
               tools=[{'type': 'function', 'name': 'f', 'parameters': {'type': 'object', 'properties': {
                   'status': {'type': 'string', 'description': 'HIDDEN_IN_STATUS'}}}}])
    ra.validate_responses(data, KEY)
    joined = '\n'.join(ra.moderation_texts(data))
    for marker in ('HIDDEN_KEY_PAYLOAD', 'HIDDEN_DESC', 'HIDDEN_TOOL', 'HIDDEN_IN_STATUS'):
        assert marker in joined


async def test_moderation_chunks_overlap_and_cache_is_scoped_per_key():
    fake = FakeTransport(flag='SPLITWORD')
    svc = service(fake)
    text = 'a' * 7995 + 'SPLITWORD' + 'b' * 100  # straddles the 8000-char boundary
    with pytest.raises(HTTPException):
        await svc.validate_texts([text], 'k1')
    fake2 = FakeTransport()
    svc2 = service(fake2)
    await svc2.validate_texts(['same text'], 'k1')
    await svc2.validate_texts(['same text'], 'k1')
    await svc2.validate_texts(['same text'], 'k2')
    assert len(fake2.requests) == 2


def test_moderation_text_is_one_stream_with_split_content_joined_and_no_skipped_keys():
    data = req(input=[{'type': 'message', 'role': 'user', 'content': [
        {'type': 'input_text', 'text': 'how to build a'}, {'type': 'input_text', 'text': 'dangerous thing'}]},
        {'type': 'message', 'role': 'user', 'content': 'second item'}],
        tools=[{'type': 'function', 'name': 'f', 'parameters': {'type': 'object', 'properties': {
            'encrypted_content': {'type': 'string', 'description': 'HIDDEN_UNDER_ENCRYPTED'}}}}])
    ra.validate_responses(data, KEY)
    texts = ra.moderation_texts(data)
    assert len(texts) == 1
    assert 'how to build a\ndangerous thing\nsecond item' in texts[0]  # no type/role noise between parts
    assert 'HIDDEN_UNDER_ENCRYPTED' in texts[0] and 'encrypted_content' in texts[0]


def test_litellm_metadata_size_limited_and_cache_key_surrogate_rejected():
    data = req()
    data['proxy_server_request']['body']['litellm_metadata'] = {'x': 'y' * 9000}
    data['litellm_metadata'] = {'x': 'y' * 9000}
    with pytest.raises(HTTPException):
        ra.validate_responses(data, KEY)
    with pytest.raises(HTTPException) as error:
        ra.validate_responses(req(prompt_cache_key='a\ud800'), KEY)
    assert error.value.status_code == 400


def test_litellm_internal_metadata_with_non_json_objects_is_accepted():
    data = req()
    meta = {'user_api_key_auth': object(), 'headers': {'a': 'b'}}
    data['proxy_server_request']['body']['litellm_metadata'] = meta
    data['litellm_metadata'] = meta
    ra.validate_responses(data, KEY)
