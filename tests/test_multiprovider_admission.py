"""BYOK chat models: bound, settlement, credential injection, ordering. No network/database."""
import asyncio
import math

import pytest
from fastapi import HTTPException

import admission
from upstream_keys import UpstreamKeyError

H = 'a' * 64
KEY = 'sk-provider-secret-value-1234'


def req(model='claude-sonnet-5-5', **extra):
    data = {'model': model, 'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': 100, **extra}
    body = {k: v for k, v in data.items()}
    data['proxy_server_request'] = {'body': __import__('copy').deepcopy(body)}
    return data


@pytest.mark.parametrize('model', sorted(admission.PROVIDER_MODELS))
def test_bound_uses_highest_input_price_and_overheads(model):
    spec = admission.PROVIDER_MODELS[model]
    data = req(model)
    cost = admission.validate_request(data)
    tokens = len('[{"role":"user","content":"hi"}]') + spec['message_overhead'] + spec['request_overhead']
    assert cost == math.ceil(tokens * max(spec['input_micro'], spec['cache_write_micro']) + 100 * spec['output_micro'])
    assert spec['provider'] in ('anthropic', 'gemini', 'deepseek')


def test_text_parts_normalized_and_bytes_counted():
    data = req(messages=[{'role': 'user', 'content': [{'type': 'text', 'text': '你好'}, {'type': 'text', 'text': 'x'}]}])
    admission.validate_request(data)
    assert data['messages'][0]['content'] == '你好\nx'
    for bad in ([{'type': 'image_url', 'image_url': {'url': 'x'}}], [{'type': 'text', 'text': 'a', 'cache_control': {}}], []):
        with pytest.raises(HTTPException):
            admission.validate_request(req(messages=[{'role': 'user', 'content': bad}]))


@pytest.mark.parametrize('extra', [{'api_key': 'x'}, {'api_base': 'http://evil'}, {'tools': [{'type': 'web_search'}]},
                                   {'stream': 'yes'}, {'max_tokens': 16_385}, {'thinking': {}},
                                   {'reasoning_effort': 'max'}, {'custom_llm_provider': 'openai'},
                                   {'response_format': {'type': 'json_schema', 'json_schema': {}}}, {'functions': []},
                                   {'stream_options': {'include_usage': True, 'x': 1}}, {'service_tier': 'auto'}])
def test_rejects_overrides(extra):
    with pytest.raises(HTTPException) as e:
        admission.validate_request(req(**extra))
    assert e.value.status_code == 400


def test_size_limits():
    with pytest.raises(HTTPException) as e:
        admission.validate_request(req('claude-haiku-5-5', messages=[{'role': 'user', 'content': 'x' * 90_001}]))
    assert e.value.status_code == 413  # agent clients (Hermes) compact the conversation on 413
    assert admission.validate_request(req('claude-haiku-5-5', messages=[{'role': 'user', 'content': 'x' * 89_000}])) > 0
    worst = admission.validate_request(req('gemini-4-carbon', max_tokens=16_384,
                                           messages=[{'role': 'user', 'content': 'x' * 399_000}]))
    assert worst < 2_100_000  # < USD 2.10 for the largest admitted request


def test_settlement_anthropic_cache_fields():
    spec = admission.PROVIDER_MODELS['claude-sonnet-5-5']
    usage = {'prompt_tokens': 1000, 'completion_tokens': 50, 'cache_creation_input_tokens': 300,
             'prompt_tokens_details': {'cached_tokens': 200}}
    assert admission.actual_cost_micro('claude-sonnet-5-5', usage) == math.ceil(
        500 * spec['input_micro'] + 200 * spec['cached_input_micro'] + 300 * spec['cache_write_micro'] + 50 * spec['output_micro'])
    assert admission.actual_cost_micro('claude-sonnet-5-5', {'prompt_tokens': 10, 'completion_tokens': 1}) == math.ceil(
        10 * 2.0 + 10.0)
    for bad in ({'prompt_tokens': 10, 'completion_tokens': 1, 'cache_creation_input_tokens': 11},
                {'prompt_tokens': 10, 'completion_tokens': 1, 'cache_creation_input_tokens': '1'},
                {'prompt_tokens': 10, 'completion_tokens': 1, 'cache_creation_input_tokens': 6,
                 'prompt_tokens_details': {'cached_tokens': 5}}, {'prompt_tokens': 0, 'completion_tokens': 1}):
        assert admission.actual_cost_micro('claude-sonnet-5-5', bad) is None


class Recorder:
    def __init__(self):
        self.events = []

    async def moderate(self, data, call_type):
        self.events.append('moderate-chat')

    async def moderate_texts(self, texts, scope):
        self.events.append(('texts', tuple(texts)))

    def reserve_real(self, identity, model, cost):
        self.events.append(('reserve', model))
        return 'r' * 32

    def credential(self, provider):
        self.events.append(('cred', provider))
        return KEY


def run(coro):
    return asyncio.run(coro)


def test_admit_injects_key_after_reserve_and_uses_text_moderation():
    r = Recorder()
    data = req('deepseek-flash', metadata={'gateway_reservation': 'client-value'})
    out = run(admission.admit(data, 'acompletion', H, r.moderate, None, r.reserve_real, r.moderate_texts,
                              credential=r.credential))
    assert out['api_key'] == KEY and out['metadata']['gateway_reservation'] == 'r' * 32
    assert r.events == [('cred', 'deepseek'), ('reserve', 'deepseek-flash'), ('texts', ('hi',))]


def test_missing_key_is_503_before_moderation_or_reserve():
    r = Recorder()
    r.credential = lambda p: (r.events.append('cred'), None)[1]
    with pytest.raises(HTTPException) as e:
        run(admission.admit(req('gemini-3.8-flash'), 'acompletion', H, r.moderate, None, r.reserve_real,
                            r.moderate_texts, credential=r.credential))
    assert e.value.status_code == 503 and e.value.detail == 'upstream_key_not_configured: gemini'
    assert r.events == ['cred']


@pytest.mark.parametrize('exc', [UpstreamKeyError('upstream_key_unreadable'), OSError('postgresql://u:pw@db')])
def test_store_errors_are_safe_503(exc):
    r = Recorder()
    def boom(p):
        raise exc
    with pytest.raises(HTTPException) as e:
        run(admission.admit(req(), 'acompletion', H, r.moderate, None, r.reserve_real, r.moderate_texts, credential=boom))
    assert e.value.status_code == 503 and 'pw' not in e.value.detail and r.events == []
    with pytest.raises(HTTPException) as e:
        run(admission.admit(req(), 'acompletion', H, r.moderate, None, r.reserve_real, r.moderate_texts))
    assert e.value.status_code == 503


def test_moderation_block_releases_reservation_and_exhausted_key_skips_moderation():
    import budget
    r = Recorder()
    settled = []
    async def block(texts, scope):
        raise HTTPException(403, 'Content rejected by moderation policy')
    with pytest.raises(HTTPException) as e:
        run(admission.admit(req(), 'acompletion', H, r.moderate, None, r.reserve_real, block, credential=r.credential,
                            settle_fn=lambda rid, ident, amt: settled.append((rid, ident, amt)) or True))
    assert e.value.status_code == 403 and settled == [('r' * 32, H, 0)]

    r2 = Recorder()
    def exhausted(*a):
        raise budget.BudgetError(402, 'hard_budget_exceeded')
    with pytest.raises(HTTPException) as e:
        run(admission.admit(req(), 'acompletion', H, r2.moderate, None, exhausted, r2.moderate_texts,
                            credential=r2.credential))
    assert e.value.status_code == 402 and r2.events == [('cred', 'anthropic')]


def test_openai_chat_model_gets_tenant_openai_key():
    r = Recorder()
    data = req('real-mini')
    data['max_tokens'] = 10
    data['proxy_server_request']['body']['max_tokens'] = 10
    out = run(admission.admit(data, 'acompletion', H, r.moderate, None, r.reserve_real, r.moderate_texts,
                              credential=r.credential))
    assert out['api_key'] == KEY and r.events == [('cred', 'openai'), ('reserve', 'real-mini'), 'moderate-chat']


def test_negative_cache_write_fails_closed():
    assert admission.actual_cost_micro('claude-sonnet-5-5', {'prompt_tokens': 10, 'completion_tokens': 1,
                                                             'cache_creation_input_tokens': -5}) is None


class FakeStore:
    def __init__(self, status, keys):
        self.status, self.keys, self.reads = status, keys, []

    def tenant_active(self, tenant):
        if self.status == 'boom':
            raise UpstreamKeyError('upstream_key_unavailable')
        return self.status.get(tenant) == 'active'

    def get(self, tenant, provider):
        self.reads.append((tenant, provider))
        return self.keys.get((tenant, provider))


class KeyDict:
    def __init__(self, metadata):
        self.metadata = metadata


@pytest.mark.parametrize('metadata', [None, {}, {'tenant_id': ''}, {'tenant_id': 'Bad'}, {'tenant_id': ['a']},
                                      {'customer_id': 'acme'}])
def test_tenant_required(metadata):
    with pytest.raises(HTTPException) as e:
        run(admission.tenant_context(KeyDict(metadata), FakeStore({'acme': 'active'}, {})))
    assert e.value.status_code == 403 and e.value.detail == 'tenant_required'


def test_disabled_unknown_and_unavailable_tenants():
    for status in ({'acme': 'disabled'}, {}):
        with pytest.raises(HTTPException) as e:
            run(admission.tenant_context(KeyDict({'tenant_id': 'acme'}), FakeStore(status, {})))
        assert e.value.status_code == 403 and e.value.detail == 'tenant_disabled'
    with pytest.raises(HTTPException) as e:
        run(admission.tenant_context(KeyDict({'tenant_id': 'acme'}), FakeStore('boom', {})))
    assert e.value.status_code == 503


def test_credential_reads_only_own_tenant():
    store = FakeStore({'a': 'active', 'b': 'active'}, {('a', 'openai'): 'sk-a-' + 'x' * 20, ('b', 'openai'): 'sk-b-' + 'y' * 20})
    cid, cred = run(admission.tenant_context(KeyDict({'tenant_id': 'a'}), store))
    assert cid == 'tenant:a' and cred('openai').startswith('sk-a-') and cred('gemini') is None
    assert store.reads == [('a', 'openai'), ('a', 'gemini')]


def test_responses_needs_tenant_openai_key_before_reserve():
    r = Recorder()
    import test_responses_admission as tr
    with pytest.raises(HTTPException) as e:
        run(admission.admit(tr.req(), 'aresponses', H, None, None, r.reserve_real, r.moderate_texts,
                            credential=lambda p: (r.events.append(('cred', p)), None)[1]))
    assert e.value.detail == 'upstream_key_not_configured: openai' and r.events == [('cred', 'openai')]


def test_tenant_rate_limit_is_per_tenant():
    clock = {'t': 0.0}
    lim = admission.TenantRateLimiter(per_minute=3, clock=lambda: clock['t'])
    store = FakeStore({'a': 'active', 'b': 'active'}, {})
    for _ in range(3):
        run(admission.tenant_context(KeyDict({'tenant_id': 'a'}), store, lim))
    with pytest.raises(HTTPException) as e:
        run(admission.tenant_context(KeyDict({'tenant_id': 'a'}), store, lim))
    assert e.value.status_code == 429
    run(admission.tenant_context(KeyDict({'tenant_id': 'b'}), store, lim))  # other tenant unaffected
    clock['t'] += 61
    run(admission.tenant_context(KeyDict({'tenant_id': 'a'}), store, lim))
