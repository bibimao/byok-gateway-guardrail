import importlib.util
from pathlib import Path
import pytest
from fastapi import HTTPException


def policy():
    path = Path(__file__).resolve().parents[1] / 'admission.py'
    assert path.exists(), 'Admission policy not implemented'
    spec = importlib.util.spec_from_file_location('admission', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_enforces_fixed_sandbox_output_and_identity():
    p = policy()
    data = {'model': 'sandbox-model', 'messages': [{'role': 'user', 'content': 'hi'}]}
    p.validate_request(data)
    assert data['max_tokens'] == 100
    assert data['stream'] is False and data['n'] == 1
    assert p.key_hash('a' * 64) == 'a' * 64
    with pytest.raises(HTTPException):
        p.key_hash(None)


@pytest.mark.parametrize('extra', [
    {'model': 'openai/gpt-4o'}, {'stream': True}, {'n': 2}, {'max_tokens': 101},
    {'max_tokens': 0}, {'max_completion_tokens': 100}, {'api_base': 'https://example.com'},
    {'api_key': 'fake'}, {'mock_response': 'bypass'}, {'tools': []},
    {'litellm_params': {}}, {'model_list': []}, {'response_format': {}},
])
def test_rejects_unsupported_or_price_changing_options(extra):
    p = policy()
    data = {'model': 'sandbox-model', 'messages': [{'role': 'user', 'content': 'hi'}], **extra}
    with pytest.raises(HTTPException) as caught:
        p.validate_request(data)
    assert caught.value.status_code == 400


@pytest.mark.asyncio
async def test_moderate_then_reserve_and_reject_without_reservation():
    p = policy()
    calls = []
    async def moderate(data, call_type):
        calls.append('moderate')
    def reserve(identity):
        assert identity == 'b' * 64
        calls.append('reserve')
    data = {'model': 'sandbox-model', 'messages': [{'role': 'user', 'content': 'hi'}]}
    assert hasattr(p, 'admit'), 'Admission orchestration not implemented'
    await p.admit(data, 'completion', 'b' * 64, moderate, reserve)
    assert calls == ['moderate', 'reserve']
    calls.clear()
    async def blocked(data, call_type):
        raise HTTPException(403, 'blocked')
    with pytest.raises(HTTPException):
        await p.admit(data, 'completion', 'b' * 64, blocked, reserve)
    assert calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize('status,code', [(402, 'hard_budget_exceeded'), (403, 'budget_key_denied'), (503, 'budget_unavailable')])
async def test_budget_errors_become_safe_http_errors(status, code):
    from budget import BudgetError
    p = policy()
    async def moderate(data, call_type):
        return None
    def reserve(identity):
        raise BudgetError(status, code)
    with pytest.raises(HTTPException) as caught:
        await p.admit({'model': 'sandbox-model'}, 'completion', 'b' * 64, moderate, reserve)
    assert caught.value.status_code == status
    assert caught.value.detail == code
