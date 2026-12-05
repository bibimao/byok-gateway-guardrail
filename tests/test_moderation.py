import json

import httpx
import pytest
from fastapi import HTTPException


@pytest.fixture(autouse=True)
def sandbox_env(monkeypatch):
    monkeypatch.setenv("MODERATION_MODE", "sandbox")
    monkeypatch.delenv("MODERATION_API_BASE", raising=False)
    monkeypatch.delenv("COMPLIANCE_MODERATION_OPENAI_KEY", raising=False)


def safe_response():
    return {"results": [{"flagged": False, "categories": {"violence": False}}]}


@pytest.mark.asyncio
async def test_benign_all_roles_and_text_blocks_are_submitted(monkeypatch):
    from moderation import ModerationService

    monkeypatch.setenv("MODERATION_MODE", "sandbox")
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-leak")
    monkeypatch.setenv("COMPLIANCE_MODERATION_OPENAI_KEY", "moderation-must-not-leak")
    monkeypatch.delenv("MODERATION_API_BASE", raising=False)
    seen = []

    def provider(request):
        seen.append(request)
        return httpx.Response(200, json=safe_response())

    service = ModerationService(transport=httpx.MockTransport(provider))
    data = {"messages": [
        {"role": "system", "content": "system text"},
        {"role": "user", "content": [{"type": "text", "text": "first"}, {"type": "text", "text": "second"}]},
        {"role": "assistant", "content": "answer"},
    ]}
    await service.validate(data)
    assert len(seen) == 1
    assert str(seen[0].url) == "http://sandbox-provider:8080/v1/moderations"
    assert "authorization" not in seen[0].headers
    assert json.loads(seen[0].content)["input"] == "system text\nfirst\nsecond\nanswer"


@pytest.mark.asyncio
@pytest.mark.parametrize("flagged,categories", [(True, {"violence": False}), (False, {"violence": True})])
async def test_policy_rejects_any_flagged_result_or_category(flagged, categories):
    from moderation import ModerationService

    def provider(request):
        assert "[SANDBOX_BLOCK]" in json.loads(request.content)["input"]
        return httpx.Response(200, json={"results": [safe_response()["results"][0], {"flagged": flagged, "categories": categories}]})

    service = ModerationService(transport=httpx.MockTransport(provider))
    with pytest.raises(HTTPException) as error:
        await service.validate({"messages": [{"role": "user", "content": "[SANDBOX_BLOCK]"}]})
    assert error.value.status_code == 403


@pytest.mark.asyncio
@pytest.mark.parametrize("length,expected", [(20000, None), (20001, 400)])
async def test_full_input_length_limit_rejects_without_truncation(length, expected):
    from moderation import ModerationService
    seen = []

    def provider(request):
        seen.append(json.loads(request.content)["input"])
        return httpx.Response(200, json=safe_response())

    service = ModerationService(transport=httpx.MockTransport(provider))
    data = {"messages": [{"role": "user", "content": "x" * length}]}
    if expected:
        with pytest.raises(HTTPException) as error:
            await service.validate(data)
        assert error.value.status_code == expected
        assert seen == []
    else:
        await service.validate(data)
        assert seen == ["x" * length]


@pytest.mark.asyncio
@pytest.mark.parametrize("data,call_type", [
    ({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://invalid/image"}}]}]}, "completion"),
    ({"messages": [{"role": "user", "content": [{"type": "text", "text": "ok", "image_url": "hidden"}]}]}, "completion"),
    ({"messages": [{"role": "assistant", "content": "ok", "tool_calls": []}]}, "completion"),
    ({"messages": [{"role": "tool", "content": "ok"}]}, "completion"),
    ({"messages": [{"role": "user", "content": None}]}, "completion"),
    ({"messages": []}, "completion"),
    ({"messages": "bad"}, "completion"),
    ({}, "embedding"),
    ({"messages": [{"role": "user", "content": "ok"}], "tools": []}, "completion"),
    ({"messages": [{"role": "user", "content": "ok"}], "audio": {}}, "completion"),
    ({"messages": [{"role": "user", "content": "ok"}], "modalities": ["audio"]}, "completion"),
    ({"messages": [{"role": "user", "content": "ok"}], "functions": []}, "completion"),
    ({"messages": [{"role": "user", "content": "ok"}], "input": "hidden"}, "completion"),
    ({"messages": [{"role": "user", "content": "ok"}], "extra_body": {"messages": []}}, "completion"),
    ({"messages": [{"role": "user", "content": "ok"}], "tool_calls": []}, "completion"),
    ({"messages": [{"role": "user", "content": "ok"}], "input_audio": {}}, "completion"),
])
async def test_unsupported_content_is_rejected_before_network(data, call_type):
    from moderation import ModerationService
    seen = []
    service = ModerationService(transport=httpx.MockTransport(lambda request: seen.append(request) or httpx.Response(200, json=safe_response())))
    with pytest.raises(HTTPException) as error:
        await service.validate(data, call_type)
    assert error.value.status_code == 400
    assert seen == []


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["timeout", "connect", "http500", "redirect", "json", "empty", "no_results", "not_list", "bad_result", "flag_missing", "flag_string", "categories_missing", "categories_empty", "category_string", "later_bad"])
async def test_provider_failure_or_malformed_verdict_fails_closed(scenario):
    from moderation import ModerationService

    def provider(request):
        if scenario == "timeout":
            raise httpx.ReadTimeout("secret upstream text")
        if scenario == "connect":
            raise httpx.ConnectError("secret upstream text")
        if scenario == "http500":
            return httpx.Response(500, json=safe_response())
        if scenario == "redirect":
            return httpx.Response(307, headers={"location": "https://invalid"})
        if scenario == "json":
            return httpx.Response(200, content="not json")
        bodies = {
            "empty": {"results": []}, "no_results": {}, "not_list": {"results": {}},
            "bad_result": {"results": [None]},
            "flag_missing": {"results": [{"categories": {"violence": False}}]},
            "flag_string": {"results": [{"flagged": "false", "categories": {"violence": False}}]},
            "categories_missing": {"results": [{"flagged": False}]},
            "categories_empty": {"results": [{"flagged": False, "categories": {}}]},
            "category_string": {"results": [{"flagged": False, "categories": {"violence": "false"}}]},
            "later_bad": {"results": [safe_response()["results"][0], {}]},
        }
        return httpx.Response(200, json=bodies[scenario])

    service = ModerationService(transport=httpx.MockTransport(provider))
    with pytest.raises(HTTPException) as error:
        await service.validate({"messages": [{"role": "user", "content": "private prompt"}]})
    assert error.value.status_code == 503
    assert "private" not in error.value.detail
    assert "secret" not in error.value.detail


@pytest.mark.parametrize("mode,base,key", [
    ("unknown", None, None), ("", None, None),
    ("openai", "http://sandbox-provider:8080/v1", "private-key"),
    ("openai", "https://api.openai.com.evil/v1", "private-key"),
    ("openai", None, None),
    ("sandbox", "https://api.openai.com/v1", "private-key"),
    ("sandbox", "http://user:password@localhost/v1", None),
])
def test_invalid_modes_and_unsafe_endpoints_fail_at_startup(monkeypatch, mode, base, key):
    from moderation import ModerationService
    monkeypatch.setenv("MODERATION_MODE", mode)
    for name, value in [("MODERATION_API_BASE", base), ("COMPLIANCE_MODERATION_OPENAI_KEY", key)]:
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    with pytest.raises(ValueError):
        ModerationService()


@pytest.mark.asyncio
async def test_openai_uses_only_official_endpoint_and_own_key(monkeypatch):
    from moderation import ModerationService
    monkeypatch.setenv("MODERATION_MODE", "openai")
    monkeypatch.setenv("COMPLIANCE_MODERATION_OPENAI_KEY", "test-private-key")
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-provider-key")
    seen = []

    def provider(request):
        seen.append(request)
        return httpx.Response(200, json=safe_response())

    await ModerationService(transport=httpx.MockTransport(provider)).validate({"messages": [{"role": "user", "content": "hello"}]})
    assert str(seen[0].url) == "https://api.openai.com/v1/moderations"
    assert seen[0].headers["authorization"] == "Bearer test-private-key"


@pytest.mark.parametrize("dedicated_key", [None, "", "   "])
def test_openai_never_falls_back_to_standard_provider_key(monkeypatch, dedicated_key):
    from moderation import ModerationService
    monkeypatch.setenv("MODERATION_MODE", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-provider-key")
    if dedicated_key is not None:
        monkeypatch.setenv("COMPLIANCE_MODERATION_OPENAI_KEY", dedicated_key)
    with pytest.raises(ValueError, match="COMPLIANCE_MODERATION_OPENAI_KEY"):
        ModerationService()


@pytest.mark.asyncio
async def test_openai_does_not_publish_credential_for_other_provider_branches(monkeypatch):
    import os
    from moderation import ModerationService
    monkeypatch.setenv("MODERATION_MODE", "openai")
    monkeypatch.setenv("COMPLIANCE_MODERATION_OPENAI_KEY", "test-private-key")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    def provider(request):
        assert "OPENAI_API_KEY" not in os.environ
        assert request.headers["authorization"] == "Bearer test-private-key"
        return httpx.Response(200, json=safe_response())

    await ModerationService(transport=httpx.MockTransport(provider)).validate(
        {"messages": [{"role": "user", "content": "hello"}]})
    assert "OPENAI_API_KEY" not in os.environ


@pytest.mark.asyncio
async def test_default_sandbox_mode_ignores_dedicated_credential(monkeypatch):
    from moderation import ModerationService
    monkeypatch.delenv("MODERATION_MODE", raising=False)
    monkeypatch.setenv("COMPLIANCE_MODERATION_OPENAI_KEY", "test-private-key")
    seen = []

    def provider(request):
        seen.append(request)
        assert "authorization" not in request.headers
        return httpx.Response(200, json=safe_response())

    await ModerationService(transport=httpx.MockTransport(provider)).validate(
        {"messages": [{"role": "user", "content": "hello"}]})
    assert len(seen) == 1
    assert str(seen[0].url) == "http://sandbox-provider:8080/v1/moderations"


def test_adapter_is_minimal_unconditional_pre_call_bridge():
    """Static contract only; actual LiteLLM loading is a container acceptance test."""
    import ast
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "guardrail.py"
    assert path.is_file(), "The actual LiteLLM adapter must exist"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls, = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ModerationGuardrail"]
    assert cls.name == "ModerationGuardrail"
    assert [ast.unparse(base) for base in cls.bases] == ["CustomGuardrail"]
    hook = next(node for node in cls.body if isinstance(node, ast.AsyncFunctionDef) and node.name == "async_pre_call_hook")
    assert [ast.unparse(node) for node in hook.body] == [
        "customer_id, credential = await tenant_context(user_api_key_dict, STORE)",
        "out = await admit(data, call_type, user_api_key_dict.api_key, self.moderation.validate, reserve, reserve_real, self.moderation.validate_texts, customer_id=customer_id, credential=credential)",
        "reservation = admitted_reservation(out)",
        "if reservation is not None:\n    remember_admitted(reservation, user_api_key_dict.api_key)",
        "return out"]
    init = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
    assert "kwargs['default_on'] = True" in [ast.unparse(node) for node in init.body]
