import asyncio
import importlib
import math
import sys
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1]))
admission = importlib.import_module('admission')


def req(**extra):
    data = {'model': 'real-mini', 'messages': [{'role': 'user', 'content': 'hi'}], **extra}
    return with_body(data)


def with_body(data):
    body = {k: v for k, v in data.items() if k != 'proxy_server_request'}
    data['proxy_server_request'] = {'body': dict(body)}
    return data


def test_worst_case_bound_counts_bytes_overhead_and_max_tokens():
    data = req()
    cost = admission.validate_request(data)
    assert data['max_tokens'] == 256 and data['stream'] is False and data['n'] == 1
    input_tokens = (2 + 4) + 8 + 16
    assert cost == math.ceil(input_tokens * 0.15 + 256 * 0.60)


def test_multibyte_text_counted_by_utf8_bytes():
    small = admission.validate_request(req(max_tokens=1))
    big = admission.validate_request(with_body({'model': 'real-mini', 'max_tokens': 1,
                                      'messages': [{'role': 'user', 'content': '你好' * 100}]}))
    assert big - small >= math.floor((600 - 2) * 0.15)


def test_maximum_request_cost_is_bounded():
    data = with_body({'model': 'real-mini', 'max_tokens': 256,
            'messages': [{'role': 'user', 'content': 'x' * (8000 - 4)}]})
    assert admission.validate_request(data) < 2000  # < USD 0.002 per request


@pytest.mark.parametrize('bad', [
    req(max_tokens=257), req(max_tokens=0), req(max_tokens=True), req(stream=True), req(n=2),
    req(service_tier='priority'), req(store=True), req(audio={}), req(modalities=['audio']),
    req(prediction={}), req(web_search_options={}), req(reasoning_effort='high'),
    req(logprobs=True), req(tools=[]), req(max_completion_tokens=10), req(api_base='http://x'),
    {'model': 'real-mini', 'messages': [{'role': 'user', 'content': [{'type': 'image_url'}]}]},
    {'model': 'real-mini', 'messages': [{'role': 'tool', 'content': 'x'}]},
    {'model': 'real-mini', 'messages': [{'role': 'user', 'content': 'x', 'name': 'n'}]},
    {'model': 'real-mini', 'messages': []},
    {'model': 'real-mini', 'messages': [{'role': 'user', 'content': 'x'}] * 17},
    {'model': 'real-mini', 'messages': [{'role': 'user', 'content': 'x' * 8000}]},
    {'model': 'gpt-4o', 'messages': [{'role': 'user', 'content': 'x'}]},
])
def test_rejects_unbounded_or_price_changing_requests(bad):
    if 'proxy_server_request' not in bad:
        bad = with_body(dict(bad))
    with pytest.raises(HTTPException) as caught:
        admission.validate_request(bad)
    assert caught.value.status_code == 400


def test_actual_cost_requires_integer_usage():
    assert admission.actual_cost_micro('real-mini', {'prompt_tokens': 10, 'completion_tokens': 5}) == math.ceil(1.5 + 3.0)
    assert admission.actual_cost_micro('real-mini', SimpleNamespace(prompt_tokens=1, completion_tokens=0)) == 1
    for usage in (None, {}, {'prompt_tokens': '1', 'completion_tokens': 1}, {'prompt_tokens': -1, 'completion_tokens': 0},
                  {'prompt_tokens': 0, 'completion_tokens': 0}, {'prompt_tokens': 0, 'completion_tokens': 5}):
        assert admission.actual_cost_micro('real-mini', usage) is None
    assert admission.actual_cost_micro('sandbox-model', {'prompt_tokens': 1, 'completion_tokens': 1}) is None


async def test_admit_reserves_worst_case_and_overwrites_client_reservation():
    calls = []
    async def moderate(data, call_type):
        calls.append('moderate')
    def reserve_real(identity, model, cost):
        calls.append(('reserve', model, cost))
        return 'f' * 32
    data = req()
    data['metadata'] = {admission.RESERVATION_FIELD: 'forged'}  # proxy-side metadata
    await admission.admit(data, 'completion', 'a' * 64, moderate, lambda i: None, reserve_real, credential=lambda p: 'sk-test-tenant-key-000000')
    assert calls[0][0] == 'reserve' and calls[0][1] == 'real-mini' and calls[0][2] > 150 and calls[1] == 'moderate'
    assert data['metadata'][admission.RESERVATION_FIELD] == 'f' * 32


async def test_real_model_without_reserver_fails_closed():
    async def moderate(data, call_type):
        raise AssertionError('must not moderate')
    with pytest.raises(HTTPException) as caught:
        await admission.admit(req(), 'completion', 'a' * 64, moderate, lambda i: None)
    assert caught.value.status_code == 503


async def test_budget_error_maps_to_http_without_reservation_metadata():
    budget = importlib.import_module('budget')
    async def moderate(data, call_type):
        pass
    def reserve_real(identity, model, cost):
        raise budget.BudgetError(402, 'hard_budget_exceeded')
    data = req()
    with pytest.raises(HTTPException) as caught:
        await admission.admit(data, 'completion', 'a' * 64, moderate, None, reserve_real, credential=lambda p: 'sk-test-tenant-key-000000')
    assert caught.value.status_code == 402 and 'metadata' not in data


def test_budget_rejects_invalid_or_oversized_cost():
    budget = importlib.import_module('budget')
    for cost in (0, -1, 1.5, True, 1_000_001):
        with pytest.raises(budget.BudgetError):
            budget.PostgresBudget().reserve('a' * 64, cost, 'real-mini')


def test_settle_rejects_bad_inputs_without_database():
    budget = importlib.import_module('budget')
    b = budget.PostgresBudget()
    assert b.settle('bad', 'a' * 64, 1) is False
    assert b.settle('f' * 32, 'bad', 1) is False
    assert b.settle('f' * 32, 'a' * 64, -1) is False
    assert b.settle('f' * 32, 'a' * 64, 1.0) is False


def test_cached_prompt_tokens_use_discounted_price():
    usage = {'prompt_tokens': 2000, 'completion_tokens': 100, 'prompt_tokens_details': {'cached_tokens': 1024}}
    assert admission.actual_cost_micro('real-mini', usage) == math.ceil(976 * 0.15 + 1024 * 0.075 + 100 * 0.6)
    obj = SimpleNamespace(prompt_tokens=10, completion_tokens=0, prompt_tokens_details=SimpleNamespace(cached_tokens=None))
    assert admission.actual_cost_micro('real-mini', obj) == 2
    for bad in (11, -1, '1', 1.0):
        assert admission.actual_cost_micro('real-mini', {'prompt_tokens': 10, 'completion_tokens': 0,
                                                         'prompt_tokens_details': {'cached_tokens': bad}}) is None


@pytest.mark.parametrize('extra', ['extra_headers', 'extra_query', 'content_policy_fallbacks',
                                   'cache_read_input_token_cost', 'prompt_cache_retention',
                                   'max_output_tokens', 'verbosity', 'safety_identifier', 'litellm_anything'])
def test_client_body_allowlist_rejects_unknown_fields(extra):
    data = req()
    data['proxy_server_request']['body'][extra] = {}
    with pytest.raises(HTTPException) as caught:
        admission.validate_request(data)
    assert caught.value.status_code == 400


def test_missing_client_body_fails_closed():
    data = {'model': 'real-mini', 'messages': [{'role': 'user', 'content': 'hi'}]}
    with pytest.raises(HTTPException) as caught:
        admission.validate_request(data)
    assert caught.value.status_code == 503


def test_body_and_effective_request_must_agree():
    data = req(max_tokens=5)
    data['max_tokens'] = 6
    with pytest.raises(HTTPException):
        admission.validate_request(data)


async def test_settlement_keeps_reservation_on_bad_or_missing_usage():
    guardrail = pytest.importorskip('guardrail')
    calls = []
    def settle(reservation, identity, actual):
        calls.append(actual)
        return True
    data = {'model': 'real-mini', 'metadata': {admission.RESERVATION_FIELD: 'f' * 32}}
    for response in ({}, {'usage': None}, {'usage': {'prompt_tokens': 0, 'completion_tokens': 9}},
                     SimpleNamespace(usage=SimpleNamespace(prompt_tokens=None, completion_tokens=1))):
        assert await guardrail.settle_response(data, 'a' * 64, response, settle) is False
    assert calls == []
    assert await guardrail.settle_response(data, 'a' * 64, {'usage': {'prompt_tokens': 10, 'completion_tokens': 1}}, settle) is True
    assert calls == [math.ceil(1.5 + 0.6)]
    assert await guardrail.settle_response({'model': 'sandbox-model', 'metadata': data['metadata']}, 'a' * 64,
                                           {'usage': {'prompt_tokens': 10, 'completion_tokens': 1}}, settle) is False
