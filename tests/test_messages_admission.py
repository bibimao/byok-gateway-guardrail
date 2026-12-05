"""Anthropic Messages (/v1/messages, Claude Code) admission, settlement and stream accounting."""
import asyncio
import copy
import json
import math
import pathlib

import pytest
from fastapi import HTTPException

import admission
import messages_admission as ma

H = 'a' * 64
FIXTURE = json.loads((pathlib.Path(__file__).parent / 'fixtures' / 'claude_code_2.1.319.json').read_text(encoding='utf-8'))


def data_for(body, betas=None, model='claude-sonnet-5-5'):
    """The shape pinned LiteLLM hands the pre_call hook for /v1/messages (probed in the IT stack)."""
    body = copy.deepcopy(body)
    body['model'] = model
    data = copy.deepcopy(body)
    data.update({'proxy_server_request': {'body': body, 'headers': {}}, 'litellm_call_id': 'x',
                 'litellm_logging_obj': object(), 'secret_fields': {'raw_headers': {}}, 'drop_params': True,
                 'provider_specific_header': [
                     {'custom_llm_provider': 'anthropic,bedrock', 'extra_headers': {
                         'anthropic-beta': betas if betas is not None else FIXTURE['beta'],
                         'anthropic-version': '2023-06-01'}}]})
    return data


def turn(n=2, **override):
    body = copy.deepcopy(FIXTURE[f'turn{n}'])
    body.update(override)
    return body


def bad(data, status=400, text=None):
    with pytest.raises(HTTPException) as e:
        ma.validate_messages(data, H)
    assert e.value.status_code == status, e.value.detail
    if text:
        assert text in e.value.detail
    return e.value.detail


# ---- validation of real Claude Code traffic ----

def test_real_claude_code_turns_are_admitted_and_normalized():
    for n in (1, 2):
        data = data_for(turn(n))
        cost = ma.validate_messages(data, H, 'acme')
        assert cost > 0
        assert data['max_tokens'] == ma.MAX_OUTPUT_CAP  # Claude Code asks for 128000
        assert data['service_tier'] == 'standard_only'
        user_id = data['metadata']['user_id']
        assert user_id.startswith('cg-') and 'device_id' not in user_id
        headers = data['provider_specific_header'][0]['extra_headers']
        assert headers['anthropic-version'] == '2023-06-01'
        assert set(headers['anthropic-beta'].split(',')) == set(FIXTURE['beta'].split(','))  # all on the allow-list


def test_user_id_is_per_customer_and_stable():
    a, b = data_for(turn()), data_for(turn())
    ma.validate_messages(a, H, 'acme')
    ma.validate_messages(b, 'b' * 64, 'acme')
    assert a['metadata'] == b['metadata']  # same customer, rotated key
    c = data_for(turn())
    ma.validate_messages(c, H, 'other')
    assert c['metadata'] != a['metadata']


def test_cost_bound_formula():
    data = data_for(turn())
    cost = ma.validate_messages(data, H)
    size = sum(ma._json_bytes(data[k]) for k in ('system', 'messages', 'tools'))
    bound = (size + ma.MESSAGE_OVERHEAD_TOKENS * len(data['messages']) + ma.TOOL_OVERHEAD_TOKENS * len(data['tools'])
             + ma.REQUEST_OVERHEAD_TOKENS)
    spec = ma.MESSAGES_MODELS['claude-sonnet-5-5']
    assert cost == math.ceil((bound * spec['write5_micro'] + ma.MAX_OUTPUT_CAP * spec['output_micro']) * 1.1)


def test_one_hour_cache_ttl_prices_bound_at_1h_write():
    plain = data_for(turn())
    with_1h = data_for(turn(system=[{'type': 'text', 'text': 'x', 'cache_control': {'type': 'ephemeral', 'ttl': '1h'}}]))
    plain_small = data_for(turn(system=[{'type': 'text', 'text': 'x', 'cache_control': {'type': 'ephemeral'}}]))
    assert ma.validate_messages(with_1h, H) > ma.validate_messages(plain_small, H)
    assert ma.validate_messages(plain, H) > 0


def test_haiku_switches_to_high_tier_above_100k():
    small = data_for(turn(), model='claude-haiku-5-5')
    big_text = 'y' * 120_000
    big = data_for(turn(messages=[{'role': 'user', 'content': big_text}]), model='claude-haiku-5-5')
    hi = ma.MESSAGES_MODELS['claude-haiku-5-5']['high_tier']
    cost_big = ma.validate_messages(big, H)
    assert cost_big >= math.ceil(120_000 * hi['write5_micro'] * 1.1 + ma.MAX_OUTPUT_CAP * hi['output_micro'] * 1.1)
    assert ma.validate_messages(small, H) < cost_big


def test_unknown_betas_are_dropped_and_extra_headers_replaced():
    data = data_for(turn(), betas='fast-mode-2026-02-01, claude-code-20250219,mcp-client-2025-04-04,claude-code-20250219')
    data['provider_specific_header'][0]['extra_headers']['x-evil'] = '1'
    ma.validate_messages(data, H)
    assert data['provider_specific_header'][0]['extra_headers'] == {
        'anthropic-version': '2023-06-01', 'anthropic-beta': 'claude-code-20250219'}
    none = data_for(turn(), betas='fast-mode-2026-02-01')
    ma.validate_messages(none, H)
    assert 'anthropic-beta' not in none['provider_specific_header'][0]['extra_headers']


def test_thinking_signature_is_counted_in_the_bound():
    sig = 'S' * 40_000  # ~16000 billed thinking tokens measured at 42348 signature chars
    with_sig = turn(messages=[{'role': 'user', 'content': 'q'},
                              {'role': 'assistant', 'content': [{'type': 'thinking', 'thinking': '', 'signature': sig},
                                                                {'type': 'text', 'text': 'a'}]},
                              {'role': 'user', 'content': 'next'}])
    without = turn(messages=[{'role': 'user', 'content': 'q'}, {'role': 'assistant', 'content': 'a'},
                             {'role': 'user', 'content': 'next'}])
    diff = ma.validate_messages(data_for(with_sig), H) - ma.validate_messages(data_for(without), H)
    assert diff >= 40_000 * ma.MESSAGES_MODELS['claude-sonnet-5-5']['write5_micro']


@pytest.mark.parametrize('override,text', [
    ({'speed': 'fast'}, 'Fast mode'),
    ({'inference_geo': 'us'}, 'Unsupported request fields'),
    ({'container': 'c'}, 'Unsupported request fields'),
    ({'mcp_servers': []}, 'Unsupported request fields'),
    ({'service_tier': 'auto'}, 'standard service tier'),
    ({'api_base': 'http://evil'}, 'Unsupported request fields'),
    ({'tools': [{'type': 'web_search_20250305', 'name': 'web_search'}]}, 'custom (client) tools'),
    ({'tools': [{'name': 'x', 'input_schema': {}, 'allowed_callers': ['code_execution_20250825']}]}, 'Unsupported tool'),
    ({'tools': [{'name': 'x', 'input_schema': {'$defs': {}}}]}, 'Schema references'),
    ({'tools': [{'name': 'x', 'input_schema': {}}, {'name': 'x', 'input_schema': {}}]}, 'Invalid tool name'),
    ({'tool_choice': {'type': 'tool', 'name': 'missing'}}, 'tool_choice'),
    ({'messages': [{'role': 'user', 'content': [{'type': 'image', 'source': {}}]}]}, 'Unsupported content block'),
    ({'messages': [{'role': 'user', 'content': [{'type': 'document', 'source': {}}]}]}, 'Unsupported content block'),
    ({'messages': [{'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 't1',
                                                 'content': [{'type': 'image', 'source': {}}]}]}]}, 'text tool results'),
    ({'messages': [{'role': 'assistant', 'content': [{'type': 'server_tool_use', 'id': 's', 'name': 'web_search',
                                                      'input': {}}]}]}, 'Unsupported content block'),
    ({'messages': [{'role': 'user', 'content': [{'type': 'tool_use', 'id': 't', 'name': 'x', 'input': {}}]}]},
     'Unsupported content block'),
    ({'messages': [{'role': 'user', 'content': 'x', 'name': 'n'}]}, 'role and content'),
    ({'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': 'x',
                                                 'cache_control': {'type': 'ephemeral', 'ttl': '24h'}}]}]}, 'cache_control'),
    ({'cache_control': {'type': 'persistent'}}, 'cache_control'),
    ({'context_management': {'edits': [{'type': 'compact_20260112'}]}}, 'context edits'),
    ({'context_management': {'edits': [{'type': 'clear_thinking_20251015', 'note': 'x'}]}}, 'context edits'),
    ({'context_management': {'edits': [{'type': 'clear_thinking_20251015', 'keep': {'type': 'tool_uses', 'value': 1}}]}},
     'context edits'),
    ({'context_management': {'edits': [{'type': 'clear_tool_uses_20250919', 'exclude_tools': ['bad name!']}]}},
     'context edits'),
    ({'context_management': {'edits': [{'type': 'clear_tool_uses_20250919', 'trigger': {'type': 'input_tokens',
                                                                                       'value': '9'}}]}}, 'context edits'),
    ({'tool_choice': {'type': 'auto', 'disable_parallel_tool_use': 1}}, 'tool_choice'),
    ({'tool_choice': {'type': 'tool', 'name': []}}, 'tool_choice'),
    ({'context_management': {'edits': [{'type': 'clear_thinking_20251015', 'keep': {'type': [], 'value': 1}}]}},
     'context edits'),
    ({'litellm_metadata': {'gateway_route': 'messages'}}, 'litellm_metadata'),
    ({'litellm_session_id': 'x' * 500}, 'litellm_session_id'),
    ({'thinking': {'type': 'enabled'}}, 'Invalid thinking'),
    ({'output_config': {'effort': 'ultra'}}, 'effort'),
    ({'max_tokens': None}, 'max_tokens is required'),
    ({'max_tokens': 0}, 'max_tokens is required'),
    ({'stream': 'yes'}, 'Invalid stream'),
    ({'litellm_metadata': {'gateway_reservation': 'forged'}}, 'litellm_metadata'),
])
def test_rejected_options(override, text):
    bad(data_for(turn(**override)), text=text)


def test_body_data_mismatch_and_unexpected_data_keys():
    data = data_for(turn())
    data['max_tokens'] = 5  # LiteLLM-side value differing from the client body
    bad(data, text='mismatch')
    data = data_for(turn())
    data['mock_response'] = 'x'
    bad(data, text='Unsupported request fields')
    data = data_for(turn())
    data['proxy_server_request'] = {}
    bad(data, status=503)


def test_hostile_nesting_is_400_not_recursion_error():
    deep = cur = {}
    for _ in range(1200):
        cur['a'] = {}
        cur = cur['a']
    data = data_for(turn())  # built shallow, then the client body alone gets the hostile schema
    data['proxy_server_request']['body']['tools'] = [{'name': 'x', 'input_schema': deep}]
    data['tools'] = [{'name': 'x', 'input_schema': {'a': 1}}]  # distinct objects: no identity shortcut
    bad(data, text='nested too deeply')


def test_too_large_is_413(monkeypatch):
    big = 'z' * (ma.MESSAGES_MODELS['claude-opus-5-5']['max_request_bytes'] + 10)
    bad(data_for(turn(messages=[{'role': 'user', 'content': big}]), model='claude-opus-5-5'), status=413)
    # under the byte cap but over the per-request cost cap
    monkeypatch.setitem(ma.MESSAGES_MODELS['claude-haiku-5-5'], 'max_reservation_micro', 100_000)
    bad(data_for(turn(messages=[{'role': 'user', 'content': 'q' * 200_000}]), model='claude-haiku-5-5'), status=413,
        text='per-request cost limit')


def test_unknown_model():
    bad(data_for(turn(), model='gemini-3.8-flash'), text='not available')
    bad(data_for(turn(), model=['claude-sonnet-5-5']), text='not available')


def test_documented_context_edits_are_accepted_and_excluded_tools_moderated():
    edits = [{'type': 'clear_thinking_20251015', 'keep': {'type': 'thinking_turns', 'value': 2}},
             {'type': 'clear_tool_uses_20250919', 'trigger': {'type': 'input_tokens', 'value': 30000},
              'keep': {'type': 'tool_uses', 'value': 3}, 'clear_at_least': {'type': 'input_tokens', 'value': 5000},
              'exclude_tools': ['EXCLUDEDTOOL'], 'clear_tool_inputs': True}]
    data = data_for(turn(context_management={'edits': edits}))
    ma.validate_messages(data, H)
    assert 'EXCLUDEDTOOL' in ma.moderation_texts(data)[0]


def test_messages_reservation_requires_the_server_route_marker(guardrail):
    module, g, key, settled = guardrail
    unmarked = {'model': 'claude-sonnet-5-5', 'litellm_metadata': {'gateway_reservation': 'u' * 32}}
    assert module._messages_reservation(unmarked) is None


def test_thinking_budget_is_clamped_below_max_tokens():
    data = data_for(turn(thinking={'type': 'enabled', 'budget_tokens': 100_000}, max_tokens=128_000))
    ma.validate_messages(data, H)
    assert data['max_tokens'] == ma.MAX_OUTPUT_CAP and data['thinking']['budget_tokens'] < data['max_tokens']


# ---- settlement ----

def usage(**kw):
    u = {'input_tokens': 1000, 'output_tokens': 200, 'cache_read_input_tokens': 5000, 'cache_creation_input_tokens': 300,
         'cache_creation': {'ephemeral_5m_input_tokens': 300, 'ephemeral_1h_input_tokens': 0},
         'service_tier': 'standard', 'inference_geo': 'global', 'speed': 'standard'}
    u.update(kw)
    return u


def test_actual_cost_standard():
    s = ma.MESSAGES_MODELS['claude-sonnet-5-5']
    assert ma.actual_cost_micro('claude-sonnet-5-5', usage()) == math.ceil(
        1000 * s['input_micro'] + 5000 * s['read_micro'] + 300 * s['write5_micro'] + 200 * s['output_micro'])


def test_actual_cost_1h_writes_geo_and_tier():
    s = ma.MESSAGES_MODELS['claude-opus-5-5']
    u = usage(cache_creation_input_tokens=500, cache_creation={'ephemeral_5m_input_tokens': 100,
                                                               'ephemeral_1h_input_tokens': 400})
    assert ma.actual_cost_micro('claude-opus-5-5', u) == math.ceil(
        1000 * s['input_micro'] + 5000 * s['read_micro'] + 100 * s['write5_micro'] + 400 * s['write1h_micro']
        + 200 * s['output_micro'])
    no_split = dict(u)
    del no_split['cache_creation']
    assert ma.actual_cost_micro('claude-opus-5-5', no_split) == math.ceil(
        1000 * s['input_micro'] + 5000 * s['read_micro'] + 500 * s['write1h_micro'] + 200 * s['output_micro'])
    base = ma.actual_cost_micro('claude-opus-5-5', usage())
    assert ma.actual_cost_micro('claude-opus-5-5', usage(inference_geo='us')) == math.ceil(
        (1000 * s['input_micro'] + 5000 * s['read_micro'] + 300 * s['write5_micro'] + 200 * s['output_micro']) * 1.1)
    assert ma.actual_cost_micro('claude-opus-5-5', usage(inference_geo=None)) > base  # unreported geo: 1.1x
    hi = ma.MESSAGES_MODELS['claude-haiku-5-5']['high_tier']
    assert ma.actual_cost_micro('claude-haiku-5-5', usage(input_tokens=100_000)) == math.ceil(
        100_000 * hi['input_micro'] + 5000 * hi['read_micro'] + 300 * hi['write5_micro'] + 200 * hi['output_micro'])


@pytest.mark.parametrize('u', [
    None, {}, usage(service_tier='priority'), usage(speed='fast'),
    usage(server_tool_use={'web_search_requests': 1, 'web_fetch_requests': 0}),
    usage(cache_creation={'ephemeral_5m_input_tokens': 1, 'ephemeral_1h_input_tokens': 1}),  # 2 != 300
    usage(server_tool_use={'code_execution_requests': 1}), usage(server_tool_use={'web_search_requests': '0'}),
    usage(server_tool_use=[0]), usage(cache_read_input_tokens=False), usage(cache_creation_input_tokens=0.0),
    usage(cache_creation={'ephemeral_5m_input_tokens': 300, 'ephemeral_24h_input_tokens': 0}),
    usage(cache_creation='300'),
    usage(input_tokens=-1), usage(output_tokens='5'), usage(input_tokens=0, cache_read_input_tokens=0,
                                                            cache_creation_input_tokens=0, cache_creation=None),
])
def test_untrusted_usage_keeps_reservation(u):
    assert ma.actual_cost_micro('claude-sonnet-5-5', u) is None


def test_unknown_model_never_settles():
    assert ma.actual_cost_micro('gpt-6-luna', usage()) is None


# ---- SSE stream accounting ----

def sse(*events):
    return b''.join(f'event: {e["type"]}\ndata: {json.dumps(e)}\n\n'.encode() for e in events)


START = {'type': 'message_start', 'message': {'id': 'm', 'type': 'message', 'role': 'assistant', 'content': [],
                                              'usage': usage(output_tokens=1)}}
DELTA = {'type': 'message_delta', 'delta': {'stop_reason': 'end_turn'}, 'usage': {'output_tokens': 321}}
STOP = {'type': 'message_stop'}
BLOCK = [{'type': 'content_block_start', 'index': 0, 'content_block': {'type': 'text', 'text': ''}},
         {'type': 'content_block_delta', 'index': 0, 'delta': {'type': 'text_delta', 'text': 'hi'}},
         {'type': 'content_block_stop', 'index': 0}, {'type': 'ping'}]


def feed(raw, step=7, crlf=False):
    s = ma.StreamUsage()
    if crlf:
        raw = raw.replace(b'\n', b'\r\n')
    for i in range(0, len(raw), step):
        s.feed(raw[i:i + step])  # frames split at arbitrary byte boundaries
    return s.settled_usage()


@pytest.mark.parametrize('step', [1, 7, 100000])
@pytest.mark.parametrize('crlf', [False, True])
def test_stream_usage_complete(step, crlf):
    u = feed(sse(START, *BLOCK, DELTA, STOP), step, crlf)
    assert u['output_tokens'] == 321 and u['cache_read_input_tokens'] == 5000 and u['service_tier'] == 'standard'


@pytest.mark.parametrize('events', [
    [START, *BLOCK, STOP],                                        # no message_delta: provisional output count only
    [START, dict(DELTA, usage={}), STOP],                         # delta without a final output count
    [START, dict(DELTA, usage={'output_tokens': -3}), STOP],
    [START, *BLOCK, DELTA],                                       # no message_stop (cut / disconnect)
    [START, *BLOCK, {'type': 'error', 'error': {'type': 'overloaded_error'}}, DELTA, STOP],
    [DELTA, STOP],                                                # usage before message_start
    [START, START, DELTA, STOP],                                  # duplicate start
    [START, DELTA, STOP, {'type': 'message_start', 'message': {'usage': usage()}}],  # anything after stop
])
def test_stream_usage_incomplete_or_error_never_settles(events):
    assert feed(sse(*events)) is None


def test_untyped_json_after_stop_fails_closed():
    for tail in (b'data: {"foo": 1}\n\n', b'data: [1]\n\n'):
        s = ma.StreamUsage()
        s.feed(sse(START, DELTA, STOP) + tail)
        assert s.settled_usage() is None


def test_stream_usage_corrupt_or_error_frames_fail_closed():
    for bad_frame in (b'event: message_delta\ndata: {"type": "message_delta", "usa\n\n',
                      b'event: error\ndata: not json\n\n'):
        s = ma.StreamUsage()
        s.feed(sse(START) + bad_frame + sse(DELTA, STOP))
        assert s.settled_usage() is None
    s = ma.StreamUsage()
    s.feed(sse(START) + b': keep-alive comment\n\n' + sse({'type': 'ping'}, DELTA, STOP, {'type': 'ping'}))
    assert s.settled_usage() is not None


def test_stream_delta_updates_tier_geo_speed_and_split():
    for field, value in (('service_tier', 'priority'), ('speed', 'fast')):
        u = feed(sse(START, dict(DELTA, usage={'output_tokens': 5, field: value}), STOP))
        assert u[field] == value and ma.actual_cost_micro('claude-sonnet-5-5', u) is None
    u = feed(sse(START, dict(DELTA, usage={'output_tokens': 5, 'inference_geo': 'us'}), STOP))
    assert ma.actual_cost_micro('claude-sonnet-5-5', u) > ma.actual_cost_micro('claude-sonnet-5-5', dict(u, inference_geo='global'))
    u = feed(sse(START, dict(DELTA, usage={'output_tokens': 5, 'cache_creation_input_tokens': 900}), STOP))
    assert 'cache_creation' not in u  # stale split dropped -> every write priced at the 1h rate
    s = ma.MESSAGES_MODELS['claude-sonnet-5-5']
    assert ma.actual_cost_micro('claude-sonnet-5-5', u) == math.ceil(
        1000 * s['input_micro'] + 5000 * s['read_micro'] + 900 * s['write1h_micro'] + 5 * s['output_micro'])


def test_trailing_half_frame_after_stop_never_settles():
    s = ma.StreamUsage()
    s.feed(sse(START, DELTA, STOP) + b'data: {"type": "message_delta"')
    assert s.settled_usage() is None


def test_delta_with_new_ttl_split_settles_on_the_new_split():
    split = {'ephemeral_5m_input_tokens': 100, 'ephemeral_1h_input_tokens': 800}
    u = feed(sse(START, dict(DELTA, usage={'output_tokens': 5, 'cache_creation_input_tokens': 900,
                                           'cache_creation': split}), STOP))
    s = ma.MESSAGES_MODELS['claude-sonnet-5-5']
    assert ma.actual_cost_micro('claude-sonnet-5-5', u) == math.ceil(
        1000 * s['input_micro'] + 5000 * s['read_micro'] + 100 * s['write5_micro'] + 800 * s['write1h_micro']
        + 5 * s['output_micro'])


def test_stream_usage_non_bytes_chunk_fails_closed():
    s = ma.StreamUsage()
    s.feed({'type': 'message_start'})
    s.feed(sse(START, DELTA, STOP))
    assert s.settled_usage() is None


def test_stream_delta_cumulative_input_replaces_running_value():
    delta = dict(DELTA, usage={'output_tokens': 50, 'input_tokens': 1200, 'cache_read_input_tokens': 5000})
    u = feed(sse(START, delta, STOP))
    assert u['input_tokens'] == 1200 and u['output_tokens'] == 50


# ---- moderation coverage ----

def test_moderation_texts_cover_all_client_text_but_not_signatures():
    body = turn(messages=[
        {'role': 'user', 'content': [{'type': 'text', 'text': 'USER-TEXT'}]},
        {'role': 'system', 'content': 'MID-SYSTEM'},
        {'role': 'assistant', 'content': [{'type': 'thinking', 'thinking': 'THOUGHT', 'signature': 'SIGNATURE'},
                                          {'type': 'redacted_thinking', 'data': 'REDACTED'},
                                          {'type': 'tool_use', 'id': 'toolu_ID', 'name': 'Read',
                                           'input': {'KEYNAME': 'ARGVALUE'}}]},
        {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 'toolu_ID',
                                      'content': [{'type': 'text', 'text': 'RESULT'},
                                                  {'type': 'tool_reference', 'tool_name': 'REFTOOL'}]}]}],
        stop_sequences=['STOPSEQ'], output_config={'format': {'type': 'json_schema',
                                                              'schema': {'properties': {'FMTKEY': {}}}}})
    data = data_for(body)
    ma.validate_messages(data, H)
    [text] = ma.moderation_texts(data)
    for needle in ('USER-TEXT', 'MID-SYSTEM', 'THOUGHT', 'toolu_ID', 'Read', 'KEYNAME', 'ARGVALUE', 'RESULT', 'REFTOOL',
                   'STOPSEQ', 'FMTKEY', 'input_schema', 'Use this tool'[:4]):
        assert needle in text, needle
    assert 'SIGNATURE' not in text and 'REDACTED' not in text
    assert FIXTURE['turn2']['system'][2]['text'][:100] in text


# ---- admission flow ----

def run_admit(data, moderate_ok=True, credential=lambda p: 'sk-ant-tenant-key'):
    events = []

    def reserve_real(identity, model, cost):
        events.append(('reserve', model, cost))
        return 'r' * 32

    async def moderate_texts(texts, identity):
        events.append(('moderate', len(texts)))
        if not moderate_ok:
            raise HTTPException(403, 'flagged')

    def settle(reservation, identity, actual):
        events.append(('settle', actual))
        return True

    async def go():
        return await admission.admit_messages(data, H, moderate_texts, reserve_real, settle_fn=settle,
                                              customer_id='acme', credential=credential)
    return asyncio.run(go()), events


def test_admit_messages_reserves_then_moderates_and_injects_key():
    data = data_for(turn())
    data['litellm_metadata'] = {'headers': {}}
    out, events = run_admit(data)
    assert [e[0] for e in events] == ['reserve', 'moderate']
    assert out['litellm_metadata']['gateway_reservation'] == 'r' * 32
    assert out['litellm_metadata']['gateway_route'] == 'messages'
    assert out['api_key'] == 'sk-ant-tenant-key'
    assert 'gateway_reservation' not in (out.get('metadata') or {})


def test_admit_messages_moderation_block_releases_reservation():
    with pytest.raises(HTTPException) as e:
        run_admit(data_for(turn()), moderate_ok=False)
    assert e.value.status_code == 403


def test_admit_messages_missing_tenant_key_is_503_before_reserving():
    with pytest.raises(HTTPException) as e:
        run_admit(data_for(turn()), credential=lambda p: None)
    assert e.value.status_code == 503 and 'anthropic' in e.value.detail


def test_admit_dispatches_anthropic_messages_call_type():
    async def go():
        return await admission.admit(data_for(turn()), 'anthropic_messages', H, None, None, None, None)
    with pytest.raises(HTTPException) as e:
        asyncio.run(go())
    assert e.value.status_code == 503  # reached admit_messages (no reserve_real wired)


def test_opus_is_also_a_chat_model():
    assert admission.PROVIDER_MODELS['claude-opus-5-5']['provider'] == 'anthropic'
    assert admission.provider_of('claude-opus-5-5') == 'anthropic'


# ---- guardrail hooks on /v1/messages (offline: reuse the stubbed-LiteLLM guardrail fixture) ----
from test_chat_agent_admission import guardrail as _chat_guardrail, make, ServiceUnavailable, Internal  # noqa: E402,F401


@pytest.fixture
def guardrail(_chat_guardrail, monkeypatch):
    module, g, key, settled = _chat_guardrail

    def fake_settle(reservation, identity, actual):
        settled.append((reservation, identity, actual))
        return True
    monkeypatch.setattr(module.settle_messages, '__defaults__', (fake_settle,))
    return module, g, key, settled


def msg_data(stream=True, reservation='m' * 32, model='claude-sonnet-5-5'):
    return {'model': model, 'stream': stream, 'litellm_metadata': {'gateway_reservation': reservation,
                                                                     'gateway_route': 'messages'},
            'metadata': {'user_id': 'cg-x'}}


def drive_bytes(g, key, data, chunks, fail_after=None):
    async def source():
        for i, c in enumerate(chunks):
            if fail_after is not None and i == fail_after:
                raise ConnectionError('upstream cut')
            yield c

    async def run():
        return [c async for c in g.async_post_call_streaming_iterator_hook(key, source(), data)]
    return asyncio.run(run())


def test_hook_settles_streamed_messages_after_message_stop(guardrail):
    module, g, key, settled = guardrail
    raw = sse(START, *BLOCK, DELTA, STOP)
    chunks = [raw[i:i + 50] for i in range(0, len(raw), 50)]
    assert drive_bytes(g, key, msg_data(), chunks) == chunks  # bytes pass through untouched
    expected = ma.actual_cost_micro('claude-sonnet-5-5', dict(usage(output_tokens=321)))
    assert settled == [('m' * 32, key.api_key, expected)]


def test_hook_keeps_messages_reservation_without_stop_or_on_cut(guardrail):
    module, g, key, settled = guardrail
    drive_bytes(g, key, msg_data(), [sse(START, *BLOCK, DELTA)])
    with pytest.raises(ConnectionError):
        drive_bytes(g, key, msg_data(), [sse(START), sse(DELTA, STOP)], fail_after=1)
    drive_bytes(g, key, msg_data(), [sse(START, {'type': 'error', 'error': {}}, DELTA, STOP)])
    assert settled == []


def test_success_hook_settles_non_stream_messages_only(guardrail):
    module, g, key, settled = guardrail
    body = {'id': 'msg', 'type': 'message', 'content': [], 'usage': usage()}
    asyncio.run(g.async_post_call_success_hook(msg_data(stream=False), key, body))
    asyncio.run(g.async_post_call_success_hook(msg_data(stream=True, reservation='n' * 32), key, body))
    assert settled == [('m' * 32, key.api_key, ma.actual_cost_micro('claude-sonnet-5-5', usage()))]


def test_messages_reservation_is_refundable_only_when_admitted(guardrail):
    module, g, key, settled = guardrail
    data = msg_data(stream=False, reservation='q' * 32)
    asyncio.run(g.async_post_call_failure_hook(data, make(ServiceUnavailable, 503), key))  # never admitted here
    module.remember_admitted('q' * 32, key.api_key)
    asyncio.run(g.async_post_call_failure_hook(data, make(Internal, 500), key))           # 500: kept, eligibility ends
    asyncio.run(g.async_post_call_failure_hook(data, make(ServiceUnavailable, 503), key))
    assert settled == []
    data2 = msg_data(stream=False, reservation='w' * 32)
    module.remember_admitted('w' * 32, key.api_key)
    asyncio.run(g.async_post_call_failure_hook(data2, make(ServiceUnavailable, 503), key))
    assert settled == [('w' * 32, key.api_key, 0)]


def test_client_metadata_reservation_never_survives_admission(guardrail):
    module, g, key, settled = guardrail
    data = data_for(turn(metadata={'user_id': 'u', 'gateway_reservation': 'z' * 32}))
    ma.validate_messages(data, H)
    assert set(data['metadata']) == {'user_id'} and module.admitted_reservation(data) is None


def test_admitted_messages_data_has_only_the_server_reservation(guardrail):
    module, g, key, settled = guardrail
    data = data_for(turn())
    data['proxy_server_request']['body']['metadata'] = data['metadata'] = {'user_id': 'z' * 32}
    out, _ = run_admit(data)
    assert out['metadata'] == {'user_id': out['metadata']['user_id']} and 'gateway_reservation' not in out['metadata']
    assert module.admitted_reservation(out) == 'r' * 32
