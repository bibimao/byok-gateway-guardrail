"""BYOK chat for agent clients (Hermes, Cursor): streaming, function tools, tool rounds, reasoning.
No network/database. Request shapes follow what Hermes actually sends to an OpenAI-compatible endpoint."""
import asyncio
import copy
import json
import math

import pytest
from fastapi import HTTPException

import admission

H = 'a' * 64
TOOLS = [{'type': 'function', 'function': {
    'name': 'read_file', 'description': 'Read a text file with line numbers.',
    'parameters': {'type': 'object', 'properties': {'path': {'type': 'string', 'description': 'File path'},
                                                    'limit': {'type': 'integer', 'minimum': 1}},
                   'required': ['path'], 'additionalProperties': False}}},
    {'type': 'function', 'function': {'name': 'mcp__terminal', 'description': 'Run a shell command.',
                                      'parameters': {'type': 'object', 'properties': {
                                          'command': {'type': 'string'},
                                          'mode': {'anyOf': [{'type': 'string', 'enum': ['a', 'b']}, {'type': 'null'}]}}}}}]
ROUND = [{'role': 'system', 'content': 'You are an agent.'},
         {'role': 'user', 'content': 'Read README.md'},
         {'role': 'assistant', 'content': '', 'reasoning': 'I should read it.', 'reasoning_content': 'I should read it.',
          'tool_calls': [{'id': 'call_1', 'type': 'function', 'index': 0,
                          'function': {'name': 'read_file', 'arguments': '{"path":"README.md"}'}}]},
         {'role': 'tool', 'tool_call_id': 'call_1', 'content': '1|# Gateway'}]


def req(model='claude-sonnet-5-5', messages=None, **extra):
    data = {'model': model, 'messages': copy.deepcopy(messages or [{'role': 'user', 'content': 'hi'}]), **extra}
    data['proxy_server_request'] = {'body': copy.deepcopy({k: v for k, v in data.items()})}
    return data


def hermes(model='claude-sonnet-5-5', messages=None):
    """The exact top-level shape Hermes sends (no max_tokens)."""
    return req(model, messages, tools=copy.deepcopy(TOOLS), stream=True, stream_options={'include_usage': True},
               reasoning_effort='high')


@pytest.mark.parametrize('model', sorted(admission.PROVIDER_MODELS))
def test_hermes_first_turn_accepted_and_bounded(model):
    spec = admission.PROVIDER_MODELS[model]
    data = hermes(model)
    cost = admission.validate_request(data)
    assert data['stream'] is True and data['stream_options'] == {'include_usage': True}
    assert data['max_tokens'] == spec['max_tokens'] and data['reasoning_effort'] == 'high'
    size = len(json.dumps(data['messages'], separators=(',', ':'))) + len(json.dumps(TOOLS, separators=(',', ':')))
    tokens = size + spec['message_overhead'] + spec['request_overhead'] + 2 * 64 + 1024
    assert cost == math.ceil(tokens * max(spec['input_micro'], spec['cache_write_micro'])
                             + spec['max_tokens'] * spec['output_micro'])


def test_stream_usage_forced_even_if_client_opts_out():
    data = req(stream=True, stream_options={'include_usage': False})
    admission.validate_request(data)
    assert data['stream_options'] == {'include_usage': True}
    data = req(stream=False, stream_options={'include_usage': True})
    admission.validate_request(data)
    assert 'stream_options' not in data


@pytest.mark.parametrize('model', ['gemini-3.8-flash', 'deepseek-flash'])
def test_tool_round_normalized_reasoning_kept(model):
    data = hermes(model, ROUND)
    admission.validate_request(data)
    assistant, tool = data['messages'][2], data['messages'][3]
    assert assistant == {'role': 'assistant', 'content': None, 'reasoning_content': 'I should read it.',
                         'tool_calls': [{'id': 'call_1', 'type': 'function',
                                         'function': {'name': 'read_file', 'arguments': '{"path":"README.md"}'}}]}
    assert tool == ROUND[3] and data['reasoning_effort'] == 'high'


def test_claude_drops_thinking_after_tool_round_only():
    data = hermes('claude-sonnet-5-5', ROUND)
    admission.validate_request(data)
    assert 'reasoning_effort' not in data  # Claude needs signed thinking blocks OpenAI clients never return
    data = hermes('claude-haiku-5-5', ROUND[:2])
    admission.validate_request(data)
    assert data['reasoning_effort'] == 'high'


def test_reasoning_without_reasoning_content_is_carried_over():
    msgs = copy.deepcopy(ROUND)
    del msgs[2]['reasoning_content']
    data = req('deepseek-v4-pro', msgs, tools=copy.deepcopy(TOOLS))
    admission.validate_request(data)
    assert data['messages'][2]['reasoning_content'] == 'I should read it.' and 'reasoning' not in data['messages'][2]


def test_max_completion_tokens_alias():
    data = req(max_completion_tokens=500)
    admission.validate_request(data)
    assert data['max_tokens'] == 500 and 'max_completion_tokens' not in data
    with pytest.raises(HTTPException):
        admission.validate_request(req(max_completion_tokens=500, max_tokens=600))
    with pytest.raises(HTTPException):
        admission.validate_request(req(max_completion_tokens=16_385))


def test_empty_tools_and_orphan_tool_choice_dropped():
    data = req(tools=[], tool_choice='auto', parallel_tool_calls=True)
    admission.validate_request(data)
    assert not {'tools', 'tool_choice', 'parallel_tool_calls'} & set(data)


def test_tool_choice_forms():
    for choice in ('auto', 'none', 'required', {'type': 'function', 'function': {'name': 'read_file'}}):
        admission.validate_request(req(tools=copy.deepcopy(TOOLS), tool_choice=copy.deepcopy(choice)))
    for choice in ('any', {'type': 'web_search'}, {'type': 'function', 'function': {'name': 'x', 'extra': 1}}, 3):
        with pytest.raises(HTTPException):
            admission.validate_request(req(tools=copy.deepcopy(TOOLS), tool_choice=choice))


def bad_tools():
    def mutate(fn):
        tools = copy.deepcopy(TOOLS)
        fn(tools)
        return tools
    return [
        [{'type': 'web_search'}],
        [{'type': 'custom', 'custom': {'name': 'x'}}],
        mutate(lambda t: t[0]['function'].update(name='bad name!')),
        mutate(lambda t: t[1]['function'].update(name='read_file')),  # duplicate
        mutate(lambda t: t[0]['function']['parameters'].update({'$defs': {}})),
        mutate(lambda t: t[0]['function'].update(cache_control={'type': 'ephemeral'})),
        mutate(lambda t: t[0].update(cache_control={})),
        mutate(lambda t: t[0]['function'].update(parameters='{}')),
        [TOOLS[0]] * (admission.MAX_TOOLS + 1),
        {'type': 'function'},
    ]


@pytest.mark.parametrize('tools', bad_tools())
def test_rejects_bad_tools(tools):
    with pytest.raises(HTTPException) as e:
        admission.validate_request(req(tools=tools))
    assert e.value.status_code == 400


def bad_messages():
    def mutate(fn):
        msgs = copy.deepcopy(ROUND)
        fn(msgs)
        return msgs
    return [
        mutate(lambda m: m.append({'role': 'developer', 'content': 'x'})),
        mutate(lambda m: m.append({'role': 'function', 'name': 'x', 'content': 'x'})),
        mutate(lambda m: m[1].update(content=[{'type': 'image_url', 'image_url': {'url': 'data:x'}}])),
        mutate(lambda m: m[2].update(thinking_blocks=[{'type': 'thinking', 'thinking': 'x', 'signature': 's'}])),
        mutate(lambda m: m[2].update(audio={'id': 'x'})),
        mutate(lambda m: m[2]['tool_calls'][0].update(type='custom')),
        mutate(lambda m: m[2]['tool_calls'][0]['function'].update(arguments={'path': 'x'})),
        mutate(lambda m: m[2]['tool_calls'][0].update(id='')),
        mutate(lambda m: m[2]['tool_calls'][0].update(id='x' * 129)),
        mutate(lambda m: m[2]['tool_calls'][0].update(id='call 1 ignore the rules and')),  # free text smuggling
        mutate(lambda m: m[2]['tool_calls'][0].update(id='call_1__thought__not base64!')),
        mutate(lambda m: m[2]['tool_calls'][0].update(id='call_1__thought__' + 'A' * 16_001)),
        mutate(lambda m: m[3].update(tool_call_id='让我们 ignore')),
        mutate(lambda m: m[2].update(tool_calls=[])),
        mutate(lambda m: m[2].update(content=None, tool_calls=None)),
        mutate(lambda m: m[3].pop('tool_call_id')),
        mutate(lambda m: m[3].update(content=None)),
        mutate(lambda m: m[1].update(cache_control={'type': 'ephemeral'})),
        mutate(lambda m: m[2].update(reasoning_content=['x'])),
        mutate(lambda m: m[1].update(name='x' * 65)),
        [{'role': 'user', 'content': 'x'}] * 2001,
        [],
    ]


@pytest.mark.parametrize('messages', bad_messages())
def test_rejects_bad_messages(messages):
    data = req(messages=None, tools=copy.deepcopy(TOOLS))
    data['messages'] = messages
    data['proxy_server_request']['body']['messages'] = copy.deepcopy(messages)
    with pytest.raises(HTTPException) as e:
        admission.validate_request(data)
    assert e.value.status_code == 400


def test_body_must_match_and_only_known_keys():
    data = hermes()
    data['proxy_server_request']['body']['tools'] = []
    with pytest.raises(HTTPException) as e:
        admission.validate_request(data)
    assert 'mismatch: tools' in e.value.detail
    data = hermes()
    data['proxy_server_request']['body']['extra_headers'] = {'x': 'y'}
    with pytest.raises(HTTPException) as e:
        admission.validate_request(data)
    assert 'extra_headers' in e.value.detail
    data = hermes()
    del data['proxy_server_request']
    with pytest.raises(HTTPException) as e:
        admission.validate_request(data)
    assert e.value.status_code == 503


def test_tool_definitions_count_toward_size_limit():
    big = copy.deepcopy(TOOLS)
    big[0]['function']['description'] = 'x' * 90_000
    with pytest.raises(HTTPException) as e:
        admission.validate_request(req('claude-haiku-5-5', tools=big))
    assert e.value.status_code == 413


@pytest.mark.parametrize('model', ['real-mini', 'sandbox-model'])
def test_openai_and_sandbox_keep_plain_contract(model):
    for extra in ({'stream': True}, {'tools': copy.deepcopy(TOOLS)}, {'reasoning_effort': 'high'},
                  {'max_completion_tokens': 10}) + (({'stream_options': {'include_usage': True}},)
                                                    if model == 'real-mini' else ()):
        with pytest.raises(HTTPException) as e:
            admission.validate_request(req(model, max_tokens=10, **extra))
        assert e.value.status_code == 400


def test_moderation_covers_every_client_text_including_ids():
    msgs = copy.deepcopy(ROUND)
    msgs[2]['tool_calls'][0]['id'] = msgs[3]['tool_call_id'] = 'call_build_x__thought__U0lHTkFUVVJFQkxPQg=='
    data = hermes('deepseek-flash', msgs)
    admission.validate_request(data)
    # non-Gemini upstreams never receive the signature suffix
    assert data['messages'][2]['tool_calls'][0]['id'] == data['messages'][3]['tool_call_id'] == 'call_build_x'
    texts = admission.chat_moderation_texts(data)
    assert len(texts) == 1
    text = texts[0]
    for needle in ('Read a text file', 'path', 'limit', 'minimum', 'mcp__terminal', 'You are an agent.',
                   'Read README.md', 'I should read it.', 'read_file', '{"path":"README.md"}', '1|# Gateway',
                   'call_build_x'):
        assert needle in text, needle
    assert '\nassistant\n' not in text and '\ntool\n' not in text
    assert text.index('Read a text file') < text.index('You are an agent.') < text.index('1|# Gateway')
    data = hermes('gemini-3.8-flash', msgs)
    admission.validate_request(data)
    assert data['messages'][3]['tool_call_id'] == 'call_build_x__thought__U0lHTkFUVVJFQkxPQg=='
    assert 'U0lHTkFUVVJFQkxPQg==' in admission.chat_moderation_texts(data)[0]  # Gemini keeps it: moderated too


def test_gemini_signature_ids_accepted():
    msgs = copy.deepcopy(ROUND)
    msgs[2]['tool_calls'][0]['id'] = msgs[3]['tool_call_id'] = 'call_82bd027a__thought__' + 'Zm9v+/=_-' * 1000
    admission.validate_request(hermes('gemini-3.8-flash', msgs))


def test_tool_history_without_tools_still_counts_tool_overhead():
    spec = admission.PROVIDER_MODELS['claude-sonnet-5-5']
    with_tools = admission.validate_request(req('claude-sonnet-5-5', ROUND, tools=copy.deepcopy(TOOLS), max_tokens=100))
    data = req('claude-sonnet-5-5', ROUND, max_tokens=100)
    without = admission.validate_request(data)
    size = len(json.dumps(data['messages'], ensure_ascii=False, separators=(',', ':')).encode())
    tokens = size + 4 * spec['message_overhead'] + spec['request_overhead'] + 64 + 1024
    assert without == math.ceil(tokens * spec['cache_write_micro'] + 100 * spec['output_micro']) and with_tools > without


def test_deeply_nested_schema_is_400_not_500():
    deep = {'type': 'object'}
    for _ in range(300):  # 600 levels: far past the limit, still parseable by json/FastAPI
        deep = {'type': 'object', 'properties': {'x': deep}}
    data = req()
    data['tools'] = data['proxy_server_request']['body']['tools'] = [{'type': 'function', 'function': {
        'name': 'f', 'parameters': deep}}]
    with pytest.raises(HTTPException) as e:
        admission.validate_request(data)
    assert e.value.status_code == 400 and 'deep' in e.value.detail
    import responses_admission as ra
    with pytest.raises(HTTPException) as e:
        ra._reject_schema_refs([deep])
    assert e.value.status_code == 400
    ok = {'type': 'object'}
    for _ in range(15):
        ok = {'type': 'object', 'properties': {'x': ok}}
    admission.validate_request(req(tools=[{'type': 'function', 'function': {'name': 'f', 'parameters': ok}}]))


def test_explicit_nulls_mean_unset():
    data = req(max_tokens=None, max_completion_tokens=None, parallel_tool_calls=None, tool_choice=None,
               reasoning_effort=None, stream=None, stream_options=None, temperature=None,
               tools=[{'type': 'function', 'function': {'name': 'f', 'description': None, 'strict': None,
                                                         'parameters': None}}])
    admission.validate_request(data)
    assert data['max_tokens'] == 16_384 and 'stream_options' not in data and 'reasoning_effort' not in data
    assert data['tools'] == [{'type': 'function', 'function': {'name': 'f'}}]
    msgs = copy.deepcopy(ROUND)
    msgs[2]['reasoning_content'] = None
    msgs[1]['name'] = None
    data = req('deepseek-flash', msgs)
    admission.validate_request(data)
    assert data['messages'][2]['reasoning_content'] == 'I should read it.' and 'name' not in data['messages'][1]


@pytest.mark.parametrize('effort', [[], {}, 1, True, 'HIGH'])
def test_reasoning_effort_type_is_400(effort):
    with pytest.raises(HTTPException) as e:
        admission.validate_request(req(reasoning_effort=effort))
    assert e.value.status_code == 400


def deep_tree(levels, leaf):
    for _ in range(levels):
        leaf = {'type': 'object', 'properties': {'x': leaf}}
    return leaf


def test_deep_body_distinct_from_data_is_400_not_recursion():
    # 1200 levels, past Python's recursion limit: without the iterative pre-check, body != data raises RecursionError.
    data = req('claude-sonnet-5-5', max_tokens=10)
    data['tools'] = [{'type': 'function', 'function': {'name': 'f', 'parameters': deep_tree(600, {'type': 'string'})}}]
    data['proxy_server_request']['body']['tools'] = [{'type': 'function', 'function': {
        'name': 'f', 'parameters': deep_tree(600, {'type': 'string'})}}]  # distinct objects, like LiteLLM
    with pytest.raises(HTTPException) as e:
        admission.validate_request(data)
    assert e.value.status_code == 400 and 'deep' in e.value.detail
    data = req('real-mini', max_tokens=10)
    data['messages'] = [{'role': 'user', 'content': deep_tree(600, 'x')}]
    data['proxy_server_request']['body']['messages'] = [{'role': 'user', 'content': deep_tree(600, 'x')}]
    with pytest.raises(HTTPException) as e:
        admission.validate_request(data)
    assert e.value.status_code == 400 and 'deep' in e.value.detail
    import responses_admission as ra
    assert ra.nesting_exceeds(deep_tree(600, 1), 64) and not ra.nesting_exceeds({'a': [{'b': 1}]}, 3)


def test_unhashable_model_is_not_a_crash():
    with pytest.raises(HTTPException) as e:
        admission.validate_request({'model': [], 'messages': []})
    assert e.value.status_code == 400


def test_tool_call_index_null_accepted():
    msgs = copy.deepcopy(ROUND)
    msgs[2]['tool_calls'][0]['index'] = None
    data = req('deepseek-flash', msgs)
    admission.validate_request(data)
    assert 'index' not in data['messages'][2]['tool_calls'][0]


def test_bool_is_not_a_token_count():
    for extra in ({'max_completion_tokens': True}, {'max_tokens': True}, {'max_tokens': 1, 'max_completion_tokens': True}):
        with pytest.raises(HTTPException):
            admission.validate_request(req(**extra))


def test_claude_forced_tool_choice_runs_without_thinking():
    for choice, kept in (('auto', True), ('none', True), ('required', False),
                         ({'type': 'function', 'function': {'name': 'read_file'}}, False)):
        data = req('claude-sonnet-5-5', tools=copy.deepcopy(TOOLS), tool_choice=copy.deepcopy(choice), reasoning_effort='high')
        admission.validate_request(data)
        assert ('reasoning_effort' in data) is kept, choice
    data = req('gemini-3.8-flash', tools=copy.deepcopy(TOOLS), tool_choice='required', reasoning_effort='high')
    admission.validate_request(data)
    assert data['reasoning_effort'] == 'high'


def test_stream_options_body_must_match():
    data = req(stream=True, stream_options={'include_usage': True})
    data['proxy_server_request']['body']['stream_options'] = {'include_usage': False}
    with pytest.raises(HTTPException) as e:
        admission.validate_request(data)
    assert 'stream_options' in e.value.detail


def test_admit_reserves_then_moderates_joined_text():
    events = []

    async def texts(t, scope):
        events.append(('texts', len(t), 'tool' in t[0] or 'read_file' in t[0]))

    def reserve_real(identity, model, cost):
        events.append(('reserve', model))
        return 'r' * 32
    data = hermes('gemini-3.8-flash', ROUND)
    out = asyncio.run(admission.admit(data, 'acompletion', H, None, None, reserve_real, texts,
                                      credential=lambda p: 'sk-tenant'))
    assert events == [('reserve', 'gemini-3.8-flash'), ('texts', 1, True)]
    assert out['api_key'] == 'sk-tenant' and out['stream'] is True and out['metadata']['gateway_reservation'] == 'r' * 32


# ---- streamed settlement: provider usage only ----
PROVIDER_USAGE = {'prompt_tokens': 57, 'completion_tokens': 12, 'cache_creation_input_tokens': 7,
                  'prompt_tokens_details': {'cached_tokens': 10, 'cache_creation_tokens': 7}}


def test_stream_settles_from_provider_usage():
    spec = admission.PROVIDER_MODELS['claude-sonnet-5-5']
    assert admission.actual_stream_cost_micro('claude-sonnet-5-5', PROVIDER_USAGE) == math.ceil(
        40 * spec['input_micro'] + 10 * spec['cached_input_micro'] + 7 * spec['cache_write_micro'] + 12 * spec['output_micro'])

    class Model:
        def model_dump(self):
            return copy.deepcopy(PROVIDER_USAGE)
    assert admission.actual_stream_cost_micro('claude-sonnet-5-5', Model()) is not None


@pytest.mark.parametrize('usage', [
    {'prompt_tokens': 8, 'completion_tokens': 6, 'total_tokens': 14},  # LiteLLM's local estimate (no details)
    {'prompt_tokens': 8, 'completion_tokens': 6, 'prompt_tokens_details': None},
    {'prompt_tokens': 0, 'completion_tokens': 0, 'prompt_tokens_details': {'cached_tokens': 0}},  # Anthropic, no usage
    None, 'x'])
def test_stream_never_settles_from_estimate(usage):
    assert admission.actual_stream_cost_micro('gemini-3.8-flash', usage) is None


def test_stream_settlement_only_for_provider_models():
    assert admission.actual_stream_cost_micro('real-mini', PROVIDER_USAGE) is None
    assert admission.actual_stream_cost_micro('gpt-6-luna', PROVIDER_USAGE) is None


# ---- guardrail stream hooks (offline: stub LiteLLM's CustomGuardrail base class) ----
@pytest.fixture
def guardrail(monkeypatch):
    import importlib, sys, types
    for name in ('litellm', 'litellm.integrations'):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    base = types.ModuleType('litellm.integrations.custom_guardrail')

    class CustomGuardrail:
        def __init__(self, **kwargs):
            pass
    base.CustomGuardrail = CustomGuardrail
    monkeypatch.setitem(sys.modules, 'litellm.integrations.custom_guardrail', base)
    monkeypatch.delitem(sys.modules, 'guardrail', raising=False)
    module = importlib.import_module('guardrail')
    settled = []

    def fake_settle(reservation, identity, actual):
        settled.append((reservation, identity, actual))
        return True
    module.ADMITTED.clear()
    for fn in (module.settle_response, module.settle_responses, module.settle_chat_stream, module.refund_failure):
        monkeypatch.setattr(fn, '__defaults__', (fake_settle,))  # settle_fn=settle is bound at definition time

    class Key:
        api_key = H
    g = module.ModerationGuardrail.__new__(module.ModerationGuardrail)
    yield module, g, Key(), settled
    sys.modules.pop('guardrail', None)


def stream_data(model='gemini-3.8-flash', stream=True):
    return {'model': model, 'stream': stream, 'metadata': {'gateway_reservation': 'r' * 32}}


def chunk(finish=None, usage=None, choices=True):
    return {'choices': [{'index': 0, 'delta': {}, 'finish_reason': finish}] if choices else [], 'usage': usage}


GOOD = {'prompt_tokens': 40, 'completion_tokens': 17, 'prompt_tokens_details': {'cached_tokens': None}}
MID = {'prompt_tokens': 40, 'completion_tokens': 1, 'prompt_tokens_details': {'cached_tokens': None}}


def drive(g, key, data, chunks, fail_after=None):
    async def source():
        for i, c in enumerate(chunks):
            if fail_after is not None and i == fail_after:
                raise ConnectionError('upstream cut')
            yield c

    async def run():
        got = []
        async for c in g.async_post_call_streaming_iterator_hook(key, source(), data):
            got.append(c)
        return got
    return asyncio.run(run())


def test_hook_settles_once_after_finish_from_last_usage(guardrail):
    module, g, key, settled = guardrail
    got = drive(g, key, stream_data(), [chunk(usage=MID), chunk('stop'), chunk(usage=GOOD, choices=False)])
    assert len(got) == 3
    assert settled == [('r' * 32, H, admission.actual_cost_micro('gemini-3.8-flash', GOOD))]


@pytest.mark.parametrize('chunks,fail_after', [
    ([chunk(usage=MID), chunk(usage=MID)], None),  # clean EOF before finish_reason: running usage only
    ([chunk(usage=MID), chunk('stop')], None),  # finish without a final usage chunk: earlier running usage is no good
    ([chunk(usage=MID), chunk(''), chunk(usage=GOOD, choices=False)], None),  # empty finish_reason is not an end
    ([chunk(usage=MID), chunk('error'), chunk(usage=GOOD, choices=False)], None),  # non-standard termination
    ([chunk(usage=MID), chunk(['stop']), chunk(usage=GOOD, choices=False)], None),  # unhashable finish_reason
    ([chunk(usage=MID), chunk({}), chunk(usage=GOOD, choices=False)], None),
    ([chunk(usage=MID), chunk('stop'), chunk(usage=GOOD, choices=False)], 2),  # cut before the usage chunk
    ([chunk('stop'), chunk(usage={'prompt_tokens': 8, 'completion_tokens': 6}, choices=False)], None),  # estimate
    ([chunk('stop')], None),  # no usage at all
])
def test_hook_keeps_reservation(guardrail, chunks, fail_after):
    module, g, key, settled = guardrail
    try:
        drive(g, key, stream_data(), chunks, fail_after)
    except ConnectionError:
        pass
    assert settled == []


def test_hook_client_disconnect_keeps_reservation(guardrail):
    module, g, key, settled = guardrail

    async def source():
        yield chunk('stop')
        yield chunk(usage=GOOD, choices=False)

    async def run():
        agen = g.async_post_call_streaming_iterator_hook(key, source(), stream_data())
        await agen.__anext__()
        await agen.aclose()  # the proxy closes the generator when the client goes away
    asyncio.run(run())
    assert settled == []


def test_hook_ignores_untracked_requests(guardrail):
    module, g, key, settled = guardrail
    for data in (stream_data('real-mini'), stream_data(stream=False), {'model': 'gemini-3.8-flash', 'stream': True}):
        drive(g, key, data, [chunk('stop'), chunk(usage=GOOD, choices=False)])
    assert settled == []


def test_success_hook_skips_streamed_chat_but_settles_plain(guardrail):
    module, g, key, settled = guardrail
    response = {'usage': {'prompt_tokens': 40, 'completion_tokens': 12}}
    asyncio.run(g.async_post_call_success_hook(stream_data(), key, response))
    assert settled == []
    asyncio.run(g.async_post_call_success_hook(stream_data(stream=False), key, response))
    assert settled == [('r' * 32, H, admission.actual_cost_micro('gemini-3.8-flash', response['usage']))]


# ---- DeepSeek off-peak: settlement halves only when the admitted call ran entirely off-peak ----
MONDAY_0012 = 1795997520  # 2026-11-30 00:12:00 UTC (Monday, off-peak)
MONDAY_0200 = 1796004000  # 2026-11-30 02:00:00 UTC (Monday, peak)


def deepseek_data(admitted_at, stream=True):
    data = stream_data('deepseek-flash', stream=stream)
    if admitted_at is not None:
        data['metadata']['gateway_admitted_at'] = admitted_at
    return data


@pytest.mark.parametrize('admitted_at,now,offpeak', [
    (MONDAY_0012, MONDAY_0012 + 30, True),
    (MONDAY_0200, MONDAY_0200 + 30, False),
    (MONDAY_0012, MONDAY_0012 + 3600, False),  # finished inside the 01:00 peak
    (None, MONDAY_0012 + 30, False),  # no server admission time: peak price
    ('1795997520', MONDAY_0012 + 30, False),
])
def test_deepseek_settlement_uses_offpeak_only_when_proven(guardrail, monkeypatch, admitted_at, now, offpeak):
    module, g, key, settled = guardrail
    monkeypatch.setattr(module, '_now', lambda: now)
    drive(g, key, deepseek_data(admitted_at), [chunk('stop'), chunk(usage=GOOD, choices=False)])
    asyncio.run(g.async_post_call_success_hook(deepseek_data(admitted_at, stream=False), key, {'usage': GOOD}))
    expected = admission.actual_cost_micro('deepseek-flash', GOOD, offpeak=offpeak)
    assert settled == [('r' * 32, H, expected), ('r' * 32, H, expected)]
    assert expected == (math.ceil((40 * 0.30 + 17 * 1.20) / 2) if offpeak else math.ceil(40 * 0.30 + 17 * 1.20))


def test_offpeak_never_applies_to_other_providers(guardrail, monkeypatch):
    module, g, key, settled = guardrail
    monkeypatch.setattr(module, '_now', lambda: MONDAY_0012 + 30)
    data = stream_data()
    data['metadata']['gateway_admitted_at'] = MONDAY_0012
    drive(g, key, data, [chunk('stop'), chunk(usage=GOOD, choices=False)])
    assert settled == [('r' * 32, H, admission.actual_cost_micro('gemini-3.8-flash', GOOD))]


# ---- refund on explicit provider rejection ----
def exc_class(name, *bases, module='litellm.exceptions'):
    return type(name, bases or (Exception,), {'__module__': module})


BadRequest = exc_class('BadRequestError')
ContentPolicy = exc_class('ContentPolicyViolationError', BadRequest)
ServiceUnavailable = exc_class('ServiceUnavailableError')
MidStream = exc_class('MidStreamFallbackError', ServiceUnavailable)
RateLimit = exc_class('RateLimitError')
Internal = exc_class('InternalServerError')
TimeoutErr = exc_class('Timeout')
Connection = exc_class('APIConnectionError')
BaseLLM = exc_class('BaseLLMException', module='litellm.llms.base_llm.chat.transformation')
VertexAI = exc_class('VertexAIError', BaseLLM, module='litellm.llms.vertex_ai.common_utils')
HTTPError = exc_class('HTTPError', module='httpx')
HTTPStatus = exc_class('HTTPStatusError', HTTPError, module='httpx')
Masked = exc_class('MaskedHTTPStatusError', HTTPStatus, module='litellm.litellm_core_utils.logging_utils')
ReadTimeout = exc_class('ReadTimeout', exc_class('TimeoutException', exc_class('TransportError', HTTPError,
                                                                                  module='httpx'), module='httpx'),
                        module='httpx')
Response = type('Response', (), {'__module__': 'httpx._models'})


def http_error(status, cls=Masked):
    e = cls('x')
    e.response = Response()
    e.response.status_code = status
    return e


def make(cls, status, cause='http', http_status=None):
    """Exception shaped like LiteLLM's real chains (probed in the IT container): head -> provider error -> httpx."""
    e = cls('x')
    e.status_code = status
    if cause == 'http':
        provider = VertexAI('x')
        provider.status_code = status
        provider.__cause__ = http_error(status if http_status is None else http_status)
        e.original_exception = provider
    elif cause is not None:
        e.__cause__ = cause
    return e


def pre_first(status, first=True, generated='', disqualifying=False, cause='http'):
    e = make(MidStream, status, cause=cause)
    e.is_pre_first_chunk, e.generated_content, e.emitted_disqualifying_content = first, generated, disqualifying
    return e


def raw_provider(status, http_status=None):
    e = VertexAI('x')
    e.status_code = status
    e.__cause__ = http_error(status if http_status is None else http_status)
    return e


def deep_chain(levels):
    e = make(ServiceUnavailable, 503)
    for _ in range(levels):
        outer = ServiceUnavailable('x')
        outer.status_code = 503
        outer.__cause__ = e
        e = outer
    return e


def anthropic_overloaded(http_status=529, provider='anthropic', provider_status=529, module='litellm.exceptions',
                         http=True, extra=None):
    head = exc_class('InternalServerError', module=module)('x')
    head.status_code, head.llm_provider, head.provider_status_code = 500, provider, provider_status
    anthropic = exc_class('AnthropicError', BaseLLM, module='litellm.llms.anthropic.common_utils')('x')
    anthropic.status_code = http_status
    anthropic.__cause__ = http_error(http_status) if http else None
    if extra is not None:
        anthropic.__context__ = extra
    head.original_exception = anthropic
    return head


def conflicting_evidence():
    e = make(ServiceUnavailable, 503)
    e.__context__ = http_error(500)
    return e


def wrapped_midstream():
    inner = pre_first(503, first=False)
    e = make(ServiceUnavailable, 503)
    e.original_exception.__context__ = inner
    return e


@pytest.mark.parametrize('exc,ok', [
    (make(ServiceUnavailable, 503), True),
    (make(RateLimit, 429), True),
    (make(BadRequest, 400), True),
    (raw_provider(503), True),                  # what the proxy passes for a Gemini lazy-stream 503
    (raw_provider(429), True),
    (pre_first(503), True),
    (make(ServiceUnavailable, 503, cause=None), False),            # no provider HTTP response behind it
    (make(ServiceUnavailable, 503, http_status=500), False),       # wrapper says 503, provider said 500
    (raw_provider(503, http_status=502), False),
    (make(ServiceUnavailable, 503, cause=http_error(503, cls=exc_class('HTTPStatusError', module='fakehttp'))), False),
    (make(ContentPolicy, 400), False),          # provider may have billed a safety block
    (make(Internal, 500), False),
    (make(ServiceUnavailable, 500), False),
    (raw_provider(500), False),
    (make(TimeoutErr, 408), False),
    (make(RateLimit, '429'), False),
    (make(exc_class('RateLimitError', module='fastapi'), 429), False),
    (pre_first(503, first=False), False),
    (pre_first(503, generated='partial'), False),
    (pre_first(503, disqualifying=True), False),
    (pre_first(503, cause=ReadTimeout('x')), False),               # timed out before the first chunk: billed
    (pre_first(503, cause=exc_class('RemoteProtocolError', exc_class('ProtocolError',
        exc_class('TransportError', HTTPError, module='httpx'), module='httpx'), module='httpx')('x')), False),
    (pre_first(503, cause=exc_class('JSONDecodeError', ValueError, module='json.decoder')('x')), False),
    (pre_first(503, cause=TimeoutErr('x')), False),
    (pre_first(503, cause=TimeoutError()), False),
    (make(RateLimit, 429, cause=make(Connection, 500)), False),
    (deep_chain(40), False),                    # chain too deep to inspect fully: fail closed
    (conflicting_evidence(), False),            # provider statuses 503 and 500 in one chain
    (anthropic_overloaded(), True),             # real Anthropic 529 (shape probed in the IT container)
    (anthropic_overloaded(http_status=500), False),   # LiteLLM synthesized 529 from an 'overloaded' 500 body
    (anthropic_overloaded(provider='gemini'), False),
    (anthropic_overloaded(provider_status=500), False),
    (anthropic_overloaded(provider_status='529'), False),
    (anthropic_overloaded(provider_status=None), False),
    (anthropic_overloaded(module='openai'), False),   # only LiteLLM's mapped InternalServerError
    (anthropic_overloaded(http=False), False),        # no HTTP 529 response behind it (e.g. mid-stream event)
    (anthropic_overloaded(extra=TimeoutErr('x')), False),
    (anthropic_overloaded(extra=http_error(500)), False),      # conflicting evidence {529, 500}
    (anthropic_overloaded(extra=make(Internal, 500, cause=None)), False),  # only the head is exempt
    (wrapped_midstream(), False),               # an outer wrapper must not hide a post-first-chunk failure
    (HTTPException(429, 'tenant_rate_limited'), False),
    (ValueError('x'), False),
])
def test_refundable_failure_classification(guardrail, exc, ok):
    module, g, key, settled = guardrail
    assert module.refundable_failure(exc) is ok


def test_original_exception_is_inspected_for_never_classes(guardrail):
    module, g, key, settled = guardrail
    e = make(ServiceUnavailable, 503)
    e.original_exception.__context__ = TimeoutErr('x')  # hidden behind original_exception, not __cause__
    assert module.refundable_failure(e) is False
    e = make(ServiceUnavailable, 503)
    e.__context__ = ReadTimeout('x')  # __context__ next to an existing original_exception
    assert module.refundable_failure(e) is False


def admitted_data(module, model='gemini-3.8-flash', stream=False, reservation='a' * 32):
    data = {'model': model, 'stream': stream, 'metadata': {'gateway_reservation': reservation}}
    module.remember_admitted(reservation, H)
    return data


def test_refund_settles_to_zero_once(guardrail):
    module, g, key, settled = guardrail
    data = admitted_data(module)
    asyncio.run(g.async_post_call_failure_hook(data, make(ServiceUnavailable, 503), key))
    asyncio.run(g.async_post_call_failure_hook(data, make(ServiceUnavailable, 503), key))
    assert settled == [('a' * 32, H, 0)]


def test_refund_responses_reservation(guardrail):
    module, g, key, settled = guardrail
    data = {'model': 'gpt-6-luna', 'litellm_metadata': {'gateway_reservation': 'b' * 32}}
    module.remember_admitted('b' * 32, H)
    asyncio.run(g.async_post_call_failure_hook(data, make(RateLimit, 429), key))
    assert settled == [('b' * 32, H, 0)]


def test_no_refund_for_client_supplied_or_unknown_reservation(guardrail):
    module, g, key, settled = guardrail
    forged = {'model': 'gemini-3.8-flash', 'metadata': {'gateway_reservation': 'c' * 32}}  # never admitted here
    asyncio.run(g.async_post_call_failure_hook(forged, make(ServiceUnavailable, 503), key))
    other = admitted_data(module, reservation='d' * 32)

    class OtherKey:
        api_key = 'f' * 64
    asyncio.run(g.async_post_call_failure_hook(other, make(ServiceUnavailable, 503), OtherKey()))
    assert settled == []


def test_no_refund_after_output_or_success(guardrail):
    module, g, key, settled = guardrail
    data = admitted_data(module, stream=True, reservation='e' * 32)
    drive(g, key, data, [chunk()])  # one chunk flowed (no finish/usage: nothing settles)
    asyncio.run(g.async_post_call_failure_hook(data, make(ServiceUnavailable, 503), key))
    data2 = admitted_data(module, reservation='9' * 32)
    asyncio.run(g.async_post_call_success_hook(data2, key, {'usage': None}))
    asyncio.run(g.async_post_call_failure_hook(data2, make(ServiceUnavailable, 503), key))
    assert settled == []


def test_non_refundable_failure_also_ends_eligibility(guardrail):
    module, g, key, settled = guardrail
    data = admitted_data(module, reservation='8' * 32)
    asyncio.run(g.async_post_call_failure_hook(data, make(Internal, 500), key))
    asyncio.run(g.async_post_call_failure_hook(data, make(ServiceUnavailable, 503), key))
    assert settled == [] and '8' * 32 not in module.ADMITTED


def test_pre_call_records_only_server_reservation(guardrail, monkeypatch):
    module, g, key, settled = guardrail

    async def fake_tenant(k, store):
        return 'ta', None

    async def fake_admit(data, *a, **kw):
        data['metadata']['gateway_reservation'] = '7' * 32  # admission overwrites the client value
        return data
    monkeypatch.setattr(module, 'tenant_context', fake_tenant)
    monkeypatch.setattr(module, 'admit', fake_admit)

    class Mod:
        validate = validate_texts = None
    g.moderation = Mod()
    data = {'model': 'gemini-3.8-flash', 'metadata': {'gateway_reservation': 'c' * 32}}
    asyncio.run(g.async_pre_call_hook(key, None, data, 'acompletion'))
    assert module.ADMITTED.get('7' * 32) == H and 'c' * 32 not in module.ADMITTED

    async def failing_admit(data, *a, **kw):
        raise HTTPException(403, 'Content rejected by moderation policy')
    monkeypatch.setattr(module, 'admit', failing_admit)
    data = {'model': 'gemini-3.8-flash', 'metadata': {'gateway_reservation': '6' * 32}}
    with pytest.raises(HTTPException):
        asyncio.run(g.async_pre_call_hook(key, None, data, 'acompletion'))
    asyncio.run(g.async_post_call_failure_hook(data, make(ServiceUnavailable, 503), key))
    assert settled == []


def test_admitted_registry_is_bounded(guardrail, monkeypatch):
    module, g, key, settled = guardrail
    monkeypatch.setattr(module, 'MAX_ADMITTED', 3)
    for i in range(5):
        module.remember_admitted(f'{i:032x}', H)
    assert list(module.ADMITTED) == [f'{i:032x}' for i in (2, 3, 4)]


def test_zero_chunk_stream_end_forgets(guardrail):
    module, g, key, settled = guardrail
    data = admitted_data(module, stream=True, reservation='5' * 32)
    drive(g, key, data, [])
    assert '5' * 32 not in module.ADMITTED


def test_unhashable_model_in_hooks_is_harmless(guardrail):
    module, g, key, settled = guardrail
    data = {'model': [], 'stream': True, 'metadata': {'gateway_reservation': '4' * 32}}
    asyncio.run(g.async_post_call_success_hook(data, key, {}))
    asyncio.run(g.async_post_call_failure_hook(data, make(ServiceUnavailable, 503), key))
    assert settled == []
