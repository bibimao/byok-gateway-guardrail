"""Admission policy: fixed-price sandbox plus allow-listed real models (OpenAI + BYOK providers).

Real-model cost is bounded before the call: every text byte counts as at most
one token (o200k tokens are never shorter than one UTF-8 byte) plus a generous
per-message/request overhead, and output is capped by max_tokens. The bound is
reserved atomically; settlement after success may only replace it with actual
provider usage. Failures, timeouts and missing usage keep the full reservation.
"""
import re
import math
import time
import asyncio
from fastapi import HTTPException

SANDBOX_MODEL = 'sandbox-model'
SANDBOX_COST_MICRO_USD = 3000
# Price per token in micro-USD (USD 0.15 / 0.60 per 1M tokens, gpt-4o-mini).
REAL_MODELS = {
    'real-mini': {'input_micro': 0.15, 'cached_input_micro': 0.075, 'output_micro': 0.60, 'max_tokens': 256,
                  'max_bytes': 8000, 'max_messages': 16},
}


def _chat_spec(provider, inp, cached, write, out, max_bytes=400_000, max_tokens=16_384):
    """Third-party (BYOK) chat model: USD per 1M tokens == micro-USD per token."""
    return {'provider': provider, 'input_micro': inp, 'cached_input_micro': cached, 'cache_write_micro': write,
            'output_micro': out, 'max_tokens': max_tokens, 'max_bytes': max_bytes, 'max_messages': 2000,
            'message_overhead': 32, 'request_overhead': 256}


# Prices read 2026-11-20 from the official pages; where a rise is announced (Gemini) the HIGHER
# price is used for both bound and settlement. DeepSeek (re-read 2026-11-30) bills off-peak at half
# the peak rate: the bound always uses peak, settlement halves only a call entirely off-peak
# (deepseek_offpeak). Anthropic: 5-minute cache write. Haiku 5.5 is capped below its 100K-token
# price tier (>100K prompt tokens); per the same pages Sonnet 5.5 bills its full 1M context at
# standard rates and the Gemini 4 Carbon / 3.8 Flash tables have no long-context tier, so their
# 400 KB cap stays on one price. Re-check these tiers before adding or repricing a model.
# Tokens <= UTF-8 bytes for byte-level / byte-fallback tokenizers.
#   https://platform.claude.com/docs/en/about-claude/pricing
#   https://ai.google.dev/gemini-api/docs/pricing
#   https://api-docs.deepseek.com/quick_start/pricing
PROVIDER_MODELS = {
    'claude-opus-5-5': _chat_spec('anthropic', 4.00, 0.20, 5.00, 20.00),
    'claude-sonnet-5-5': _chat_spec('anthropic', 2.00, 0.10, 2.50, 10.00),
    'claude-haiku-5-5': _chat_spec('anthropic', 0.10, 0.01, 0.125, 0.50, max_bytes=90_000),
    'gemini-4-carbon': _chat_spec('gemini', 4.00, 0.20, 4.00, 20.00),
    'gemini-3.8-flash': _chat_spec('gemini', 1.50, 0.15, 1.50, 7.50),
    'gemini-3.5-flash-lite': _chat_spec('gemini', 0.30, 0.03, 0.30, 2.50),  # on Google's free tier too
    'deepseek-flash': _chat_spec('deepseek', 0.30, 0.006, 0.30, 1.20),
    'deepseek-v4-pro': _chat_spec('deepseek', 1.32, 0.044, 1.32, 3.96),
}
for _spec in PROVIDER_MODELS.values():
    if _spec['provider'] == 'deepseek':
        _spec['offpeak_factor'] = 0.5
REAL_MODELS.update(PROVIDER_MODELS)
# Server-set admission time (epoch seconds) of a BYOK chat call; settlement uses it for DeepSeek off-peak.
ADMITTED_AT_FIELD = 'gateway_admitted_at'
# DeepSeek peak hours, UTC, Monday-Friday: [start, end) in seconds of the day. Everything else is off-peak.
# Chinese public holidays are also off-peak upstream; they are not modelled here, so a holiday call settles
# at the (higher) peak price - never below what DeepSeek charges.
DEEPSEEK_PEAK_UTC = ((1 * 3600, 4 * 3600), (6 * 3600, 10 * 3600))
MAX_OFFPEAK_CALL_SECONDS = 86400
# Our clock vs DeepSeek's: within this many seconds of a peak window edge counts as peak (never under-settle).
OFFPEAK_SKEW_SECONDS = 60


def deepseek_offpeak(start, end):
    """True only if the whole interval [start, end] (epoch seconds, UTC) avoids every DeepSeek peak window.

    Each window is widened by OFFPEAK_SKEW_SECONDS on both sides. Anything untrusted (missing, non-float,
    reversed, too long) is False, i.e. settles at the peak price."""
    if any(type(v) not in (int, float) for v in (start, end)):
        return False
    if not (math.isfinite(start) and math.isfinite(end)) or not 0 <= end - start <= MAX_OFFPEAK_CALL_SECONDS:
        return False
    first_day = int(start // 86400) - 1
    for day in range(first_day, int(end // 86400) + 1):
        if (day + 3) % 7 >= 5:  # 1970-01-01 was a Thursday: 0=Mon ... 5=Sat, 6=Sun
            continue
        base = day * 86400
        for lo, hi in DEEPSEEK_PEAK_UTC:
            lo, hi = base + lo - OFFPEAK_SKEW_SECONDS, base + hi + OFFPEAK_SKEW_SECONDS
            if start < hi and end >= lo:  # [lo, hi) half-open after widening
                return False
    return True
MESSAGE_OVERHEAD_TOKENS = 8
REQUEST_OVERHEAD_TOKENS = 16
RESERVATION_FIELD = 'gateway_reservation'
# Real models: LiteLLM's proxy_server_request.body may contain only these keys.
# Anything else (LiteLLM extensions, extra_headers/extra_query, new OpenAI
# options) is rejected. LiteLLM itself injects `metadata` there, so it is
# allowed; the reservation field inside it is always overwritten server-side.
REAL_CLIENT_KEYS = {'model', 'messages', 'max_tokens', 'temperature', 'top_p', 'stream', 'n',
                    'user', 'stop', 'seed', 'presence_penalty', 'frequency_penalty', 'metadata'}

FORBIDDEN = {
    'api_base', 'base_url', 'api_key', 'api_version', 'custom_llm_provider',
    'mock_response', 'mock_tool_calls', 'mock_timeout', 'model_list', 'litellm_params',
    'deployment_id', 'fallbacks', 'context_window_fallbacks', 'num_retries',
    'max_retries', 'retry_policy', 'response_format', 'tools', 'functions',
    'tool_choice', 'function_call', 'max_completion_tokens', 'extra_body',
    'input_cost_per_token', 'output_cost_per_token', 'litellm_proxy',
    # Options that change OpenAI pricing or add billable side channels.
    'audio', 'modalities', 'prediction', 'web_search_options', 'service_tier',
    'store', 'reasoning_effort', 'logprobs', 'top_logprobs', 'parallel_tool_calls',
}

# BYOK provider chat models (Claude / Gemini / DeepSeek) additionally accept streaming and function tools,
# so agent clients (Hermes, Cursor, ...) work. Each of these options is validated below; everything else in
# FORBIDDEN stays rejected. real-mini and the sandbox keep the plain non-streaming contract.
PROVIDER_ALLOWED = {'tools', 'tool_choice', 'parallel_tool_calls', 'max_completion_tokens', 'reasoning_effort',
                    'response_format'}
PROVIDER_CLIENT_KEYS = REAL_CLIENT_KEYS | PROVIDER_ALLOWED | {'stream_options'}
PROVIDER_CONSISTENT = ('model', 'messages', 'max_tokens', 'max_completion_tokens', 'stream', 'n', 'tools',
                       'tool_choice', 'parallel_tool_calls', 'reasoning_effort', 'stream_options', 'response_format')
# JSON mode ({"type": "json_object"}) is native for DeepSeek and Gemini only; LiteLLM would emulate it for Claude
# with an injected tool call, which changes the output and the tool-token bound, so Claude refuses it.
JSON_MODE_PROVIDERS = {'deepseek', 'gemini'}
# Explicit nulls (common from SDK/Pydantic clients such as Cursor) mean "not set".
NULLABLE_FIELDS = ('max_tokens', 'max_completion_tokens', 'parallel_tool_calls', 'tool_choice', 'tools', 'stream_options',
                   'reasoning_effort', 'stream', 'n', 'temperature', 'top_p', 'stop', 'seed', 'user',
                   'presence_penalty', 'frequency_penalty', 'response_format')
REASONING_EFFORTS = {'none', 'minimal', 'low', 'medium', 'high'}
MESSAGE_KEYS = {
    'system': {'role', 'content', 'name'},
    'user': {'role', 'content', 'name'},
    'assistant': {'role', 'content', 'name', 'tool_calls', 'reasoning_content', 'reasoning'},
    'tool': {'role', 'content', 'tool_call_id', 'name'},
}
TOOL_NAME_RE = re.compile(r'[A-Za-z0-9_.:-]{1,128}')
MAX_TOOLS = 128
MAX_TOOL_CALLS = 128
# Tool-call IDs are short opaque tokens; pinned LiteLLM appends a Gemini thought signature (base64) after
# THOUGHT_SIGNATURE_SEPARATOR. The whole ID is moderated like any other text. The signature is kept only for
# Gemini (which verifies it) and stripped for every other provider.
THOUGHT_SIGNATURE_SEPARATOR = '__thought__'
TOOL_CALL_ID_RE = re.compile(r'[A-Za-z0-9_.:-]{1,128}')
THOUGHT_SIGNATURE_RE = re.compile(r'[A-Za-z0-9+/=_-]{1,16000}')
FINISH_REASONS = {'stop', 'length', 'tool_calls', 'content_filter', 'function_call'}
MAX_SCHEMA_DEPTH = 64  # Hermes tools nest 12 deep
TOOL_OVERHEAD_TOKENS = 64
TOOLS_REQUEST_OVERHEAD_TOKENS = 1024  # provider-side tool-use system prompt (Anthropic adds one for tool history too)
SCHEMA_FORBIDDEN_KEYS = {'$ref', '$defs', 'definitions', '$dynamicRef', '$recursiveRef'}


def key_hash(value):
    if not isinstance(value, str) or not re.fullmatch(r'[0-9a-f]{64}', value):
        raise HTTPException(403, 'A metered virtual key is required')
    return value


def customer_identity(user_api_key_dict):
    """Customer ID for abuse attribution, from server-set values only.

    Single-tenant deployments set GATEWAY_TENANT_ID (a malformed value fails
    closed with 503 instead of silently reverting to per-key attribution).
    Otherwise the first VALID key-metadata field wins: customer_id, then the
    billing order ID, which Key rotation preserves. Client fields are never used.
    """
    import os
    from responses_admission import valid_customer_id
    tenant = os.getenv('GATEWAY_TENANT_ID', '').strip()
    if tenant:
        if not valid_customer_id('tenant:' + tenant):
            raise HTTPException(503, 'gateway_misconfigured')
        return 'tenant:' + tenant
    metadata = getattr(user_api_key_dict, 'metadata', None)
    if isinstance(metadata, dict):
        for field, prefix in (('customer_id', 'customer:'), ('billing_order_id', 'order:')):
            value = metadata.get(field)
            if isinstance(value, str) and valid_customer_id(prefix + value.strip()) and value.strip():
                return prefix + value.strip()
    return None


class TenantRateLimiter:
    """In-process sliding-window request limit per tenant (LiteLLM runs one worker). Noisy-neighbour guard that
    runs before moderation, so one team cannot exhaust the shared moderation key or the gateway."""

    def __init__(self, per_minute=None, clock=None):
        import os, threading, time
        self.per_minute = per_minute if per_minute is not None else int(os.environ.get('TENANT_RPM', '300'))
        self.clock = clock or time.monotonic
        self.hits, self.lock = {}, threading.Lock()

    def allow(self, tenant):
        now = self.clock()
        with self.lock:
            window = [t for t in self.hits.get(tenant, []) if t > now - 60]
            if len(window) >= self.per_minute:
                self.hits[tenant] = window
                return False
            window.append(now)
            self.hits[tenant] = window
            return True


TENANT_LIMITER = TenantRateLimiter()


async def tenant_context(user_api_key_dict, store, limiter=None):
    """(customer_id, credential) for an ACTIVE tenant; 403 unknown/disabled, 402 over its plan's member-key or
    monthly-spend cap, 503 if state unknown.

    Runs first in pre-call: nothing (moderation, reservation, upstream) happens for a key that does not
    belong to an active tenant, and the credential can only ever read that tenant's own keys."""
    from upstream_keys import UpstreamKeyError
    tenant = tenant_of(user_api_key_dict)
    state_of = getattr(store, 'tenant_state', None)
    try:
        state = await asyncio.to_thread(state_of or store.tenant_active, tenant)
    except UpstreamKeyError:
        raise HTTPException(503, 'tenant_state_unavailable') from None
    except Exception:
        raise HTTPException(503, 'tenant_state_unavailable') from None
    if state == 'gateway_frozen':
        raise HTTPException(503, 'gateway_frozen')
    if state == 'over_limit':
        # more live member keys than the team's plan allows (e.g. the subscription ended): revoke or upgrade
        raise HTTPException(402, 'plan_limit_exceeded')
    if state == 'spend_limit':
        # free plan: this month's provider spend through the gateway reached the plan limit: upgrade or wait
        raise HTTPException(402, 'plan_spend_limit_reached')
    if state is not True and state != 'active':
        raise HTTPException(403, 'tenant_disabled')
    if not (limiter or TENANT_LIMITER).allow(tenant):
        raise HTTPException(429, 'tenant_rate_limited')
    return 'tenant:' + tenant, (lambda provider: store.get(tenant, provider))


def _real_client_body(data):
    request = data.get('proxy_server_request')
    body = request.get('body') if isinstance(request, dict) else None
    if not isinstance(body, dict):
        raise HTTPException(503, 'budget_unavailable')  # cannot prove the client contract
    from responses_admission import nesting_exceeds
    if nesting_exceeds(body, MAX_SCHEMA_DEPTH + 8):
        raise HTTPException(400, 'Request nested too deeply')
    extra = sorted(str(k)[:40] for k in set(body) - REAL_CLIENT_KEYS)[:10]
    if extra:
        raise HTTPException(400, 'Unsupported request fields: ' + ', '.join(extra))
    for name in ('model', 'messages', 'max_tokens', 'stream', 'n'):
        if name in body and body[name] != data.get(name):
            raise HTTPException(400, 'Request field mismatch: ' + name)


def _real_upper_bound(data, spec):
    messages = data.get('messages')
    if not isinstance(messages, list) or not 1 <= len(messages) <= spec['max_messages']:
        raise HTTPException(400, 'Invalid messages')
    total = 0
    for message in messages:
        if isinstance(message, dict) and 'provider' in spec:
            _join_text_parts(message)
        if (not isinstance(message, dict) or set(message) - {'role', 'content'}
                or message.get('role') not in {'system', 'user', 'assistant'}
                or not isinstance(message.get('content'), str)):
            raise HTTPException(400, 'Only plain text system/user/assistant messages are supported')
        total += len(message['content'].encode('utf-8')) + len(message['role'])
    if total > spec['max_bytes']:
        raise HTTPException(400, 'Request text too large')
    max_tokens = data.get('max_tokens', spec['max_tokens'])
    if type(max_tokens) is not int or not 1 <= max_tokens <= spec['max_tokens']:
        raise HTTPException(400, 'max_tokens out of range')
    data['max_tokens'] = max_tokens
    input_tokens = (total + spec.get('message_overhead', MESSAGE_OVERHEAD_TOKENS) * len(messages)
                    + spec.get('request_overhead', REQUEST_OVERHEAD_TOKENS))
    input_price = max(spec['input_micro'], spec.get('cache_write_micro', 0))
    return math.ceil(input_tokens * input_price + max_tokens * spec['output_micro'])


def _join_text_parts(message):
    """Normalize OpenAI text-part lists ([{type:text,text}]) to one string, in place."""
    content = message.get('content')
    if isinstance(content, list) and content and all(
            isinstance(b, dict) and set(b) == {'type', 'text'} and b['type'] == 'text' and isinstance(b['text'], str)
            for b in content):
        message['content'] = '\n'.join(b['text'] for b in content)


def _bad(message, status=400):
    return HTTPException(status, message)


def _json_bytes(value):
    import json
    try:
        return len(json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode('utf-8'))
    except (UnicodeEncodeError, TypeError, ValueError):
        raise _bad('Invalid text encoding') from None


def _reject_schema_refs(value, depth=0):
    """Reject JSON-schema references (unbounded expansion) and nesting deeper than MAX_SCHEMA_DEPTH (400, not a
    RecursionError 500)."""
    if depth > MAX_SCHEMA_DEPTH:
        raise _bad('Schema nested too deeply')
    if isinstance(value, dict):
        if SCHEMA_FORBIDDEN_KEYS.intersection(value):
            raise _bad('Schema references are not supported')
        for v in value.values():
            _reject_schema_refs(v, depth + 1)
    elif isinstance(value, list):
        for v in value:
            _reject_schema_refs(v, depth + 1)


def _short_str(value, limit, allow_empty=False):
    return isinstance(value, str) and (allow_empty or value != '') and len(value) <= limit


def split_tool_call_id(value):
    """(base, signature) of a tool-call ID, or None if invalid. Base: short opaque token. Signature: the Gemini
    thought signature pinned LiteLLM appends after THOUGHT_SIGNATURE_SEPARATOR (base64)."""
    if not isinstance(value, str):
        return None
    base, sep, signature = value.partition(THOUGHT_SIGNATURE_SEPARATOR)
    if not TOOL_CALL_ID_RE.fullmatch(base) or (sep and not THOUGHT_SIGNATURE_RE.fullmatch(signature)):
        return None
    return base, signature


def _drop_nulls(obj, names):
    for name in names:
        if name in obj and obj[name] is None:
            del obj[name]


def _provider_tools(tools):
    """OpenAI function tools only. Returns the tool count."""
    if tools is None:
        return 0
    if not isinstance(tools, list) or len(tools) > MAX_TOOLS:
        raise _bad('Invalid tools')
    names = set()
    for tool in tools:
        function = tool.get('function') if isinstance(tool, dict) else None
        if (not isinstance(tool, dict) or set(tool) != {'type', 'function'} or tool['type'] != 'function'
                or not isinstance(function, dict) or set(function) - {'name', 'description', 'parameters', 'strict'}):
            raise _bad('Only function tools are supported')
        _drop_nulls(function, ('description', 'parameters', 'strict'))
        name = function.get('name')
        if not isinstance(name, str) or not TOOL_NAME_RE.fullmatch(name) or name in names:
            raise _bad('Invalid tool name')
        names.add(name)
        if 'description' in function and not isinstance(function['description'], str):
            raise _bad('Invalid tool description')
        if 'parameters' in function and not isinstance(function['parameters'], dict):
            raise _bad('Invalid tool parameters')
        if 'strict' in function and type(function['strict']) is not bool:
            raise _bad('Invalid tool strict flag')
    _reject_schema_refs(tools)
    return len(tools)


def _provider_tool_choice(choice):
    if choice is None or choice in ('auto', 'none', 'required'):
        return
    function = choice.get('function') if isinstance(choice, dict) else None
    if (isinstance(choice, dict) and set(choice) == {'type', 'function'} and choice['type'] == 'function'
            and isinstance(function, dict) and set(function) == {'name'} and isinstance(function['name'], str)
            and TOOL_NAME_RE.fullmatch(function['name'])):
        return
    raise _bad('Unsupported tool_choice')


def _normalize_tool_call_id(value, provider):
    """Validated ID; the Gemini thought signature suffix survives only on Gemini requests."""
    parts = split_tool_call_id(value)
    if parts is None:
        return None
    return value if provider == 'gemini' else parts[0]


def _provider_tool_calls(calls, provider):
    if not isinstance(calls, list) or not 1 <= len(calls) <= MAX_TOOL_CALLS:
        raise _bad('Invalid tool_calls')
    for call in calls:
        if isinstance(call, dict):
            _drop_nulls(call, ('index', 'type'))
        function = call.get('function') if isinstance(call, dict) else None
        if (not isinstance(call, dict) or set(call) - {'id', 'type', 'function', 'index'}
                or call.get('type', 'function') != 'function' or split_tool_call_id(call.get('id')) is None
                or ('index' in call and type(call['index']) is not int)
                or not isinstance(function, dict) or set(function) != {'name', 'arguments'}
                or not isinstance(function['name'], str) or not TOOL_NAME_RE.fullmatch(function['name'])
                or not isinstance(function['arguments'], str)):
            raise _bad('Invalid tool_calls')
        call['type'] = 'function'
        call['id'] = _normalize_tool_call_id(call['id'], provider)
        call.pop('index', None)


def _provider_messages(messages, spec):
    """Text-only system/user/assistant/tool messages; assistant tool calls allowed. Normalizes in place."""
    if not isinstance(messages, list) or not 1 <= len(messages) <= spec['max_messages']:
        raise _bad('Invalid messages')
    for message in messages:
        role = message.get('role') if isinstance(message, dict) else None
        allowed = MESSAGE_KEYS.get(role) if isinstance(role, str) else None
        if allowed is None:
            raise _bad('Only system/user/assistant/tool messages are supported')
        if set(message) - allowed:
            raise _bad('Unsupported message fields: ' + ', '.join(sorted(str(k)[:40] for k in set(message) - allowed)[:5]))
        _drop_nulls(message, ('name', 'reasoning', 'reasoning_content', 'tool_calls'))
        if 'name' in message and not _short_str(message['name'], 64):
            raise _bad('Invalid message name')
        _join_text_parts(message)
        content = message.get('content')
        if role == 'assistant':
            reasoning = message.pop('reasoning', None)  # Hermes duplicates reasoning_content here
            if reasoning is not None and not isinstance(reasoning, str):
                raise _bad('Invalid reasoning')
            if 'reasoning_content' in message and not isinstance(message['reasoning_content'], str):
                raise _bad('Invalid reasoning_content')
            if 'reasoning_content' not in message and reasoning:
                message['reasoning_content'] = reasoning
            if 'tool_calls' in message:
                _provider_tool_calls(message['tool_calls'], spec['provider'])
                if content == '':
                    message['content'] = content = None  # empty text blocks are invalid upstream (Anthropic)
            if content is None and 'tool_calls' in message:
                continue
        elif role == 'tool':
            message['tool_call_id'] = _normalize_tool_call_id(message.get('tool_call_id'), spec['provider'])
            if message['tool_call_id'] is None:
                raise _bad('Invalid tool_call_id')
        if not isinstance(content, str):
            raise _bad('Only text message content is supported')


def _provider_client_body(data):
    request = data.get('proxy_server_request')
    body = request.get('body') if isinstance(request, dict) else None
    if not isinstance(body, dict):
        raise _bad('budget_unavailable', 503)  # cannot prove the client contract
    from responses_admission import nesting_exceeds
    if nesting_exceeds(body, MAX_SCHEMA_DEPTH + 8):  # iterative: before any recursive comparison or walk
        raise _bad('Request nested too deeply')
    extra = sorted(str(k)[:40] for k in set(body) - PROVIDER_CLIENT_KEYS)[:10]
    if extra:
        raise _bad('Unsupported request fields: ' + ', '.join(extra))
    for name in PROVIDER_CONSISTENT:
        if name in body and body[name] != data.get(name):
            raise _bad('Request field mismatch: ' + name)


def _validate_provider_chat(data, spec):
    """BYOK chat (Claude / Gemini / DeepSeek): plain text, function tools, optional streaming.

    Worst case input tokens <= UTF-8 bytes of the JSON messages/tools/tool_choice plus per-message,
    per-tool and request overheads, priced at the highest input rate (cache write); output (including
    thinking, which every provider counts inside max_tokens) is bounded by max_tokens."""
    if (FORBIDDEN - PROVIDER_ALLOWED).intersection(data):
        raise _bad('Only the fixed request contract is supported')
    _provider_client_body(data)
    _drop_nulls(data, NULLABLE_FIELDS)
    stream = data.get('stream', False)
    if type(stream) is not bool:
        raise _bad('Invalid stream')
    if type(data.get('n', 1)) is not int or data.get('n', 1) != 1:
        raise _bad('Requires n=1')
    options = data.pop('stream_options', None)
    if options is not None and (not isinstance(options, dict) or set(options) - {'include_usage'}
                                or any(type(v) is not bool for v in options.values())):
        raise _bad('Invalid stream_options')
    if stream:
        data['stream_options'] = {'include_usage': True}  # settlement needs the provider's final usage
    if 'max_completion_tokens' in data:
        alias = data.pop('max_completion_tokens')
        if type(alias) is not int or ('max_tokens' in data and (type(data['max_tokens']) is not int
                                                                or data['max_tokens'] != alias)):
            raise _bad('max_tokens and max_completion_tokens differ')
        data['max_tokens'] = alias
    effort = data.get('reasoning_effort')
    if effort is not None and (not isinstance(effort, str) or effort not in REASONING_EFFORTS):
        raise _bad('Invalid reasoning_effort')
    if 'parallel_tool_calls' in data and type(data['parallel_tool_calls']) is not bool:
        raise _bad('Invalid parallel_tool_calls')
    if 'response_format' in data:
        fmt = data['response_format']
        if not isinstance(fmt, dict) or set(fmt) != {'type'} or fmt['type'] not in ('text', 'json_object'):
            raise _bad('Only response_format {"type": "json_object"} is supported')
        if fmt['type'] == 'text':
            data.pop('response_format')  # the default
        elif spec['provider'] not in JSON_MODE_PROVIDERS:
            raise _bad('response_format json_object is not supported for Claude models; ask for JSON in the prompt')
    tool_count = _provider_tools(data.get('tools'))
    _provider_tool_choice(data.get('tool_choice'))
    if not data.get('tools'):
        data.pop('tools', None)  # an empty list is rejected by OpenAI-compatible upstreams
        data.pop('tool_choice', None)  # meaningless without tools, and an upstream error
        data.pop('parallel_tool_calls', None)
    messages = data.get('messages')
    _provider_messages(messages, spec)
    tool_history = any(m['role'] == 'tool' or 'tool_calls' in m for m in messages)
    if spec['provider'] == 'anthropic' and 'reasoning_effort' in data and (
            tool_history or data.get('tool_choice') not in (None, 'auto', 'none')):
        # Claude requires the signed thinking blocks of earlier tool turns, which OpenAI-format clients do not
        # return, and refuses forced tool_choice with thinking; both would fail upstream. Run without thinking.
        data.pop('reasoning_effort')
    size = sum(_json_bytes(data[k]) for k in ('messages', 'tools', 'tool_choice', 'response_format')
               if data.get(k) is not None)
    if size > spec['max_bytes']:
        raise _bad('Request context too large; compact the conversation', 413)
    max_tokens = data.get('max_tokens', spec['max_tokens'])
    if type(max_tokens) is not int or not 1 <= max_tokens <= spec['max_tokens']:
        raise _bad('max_tokens out of range')
    data['max_tokens'] = max_tokens
    data['n'] = 1
    # Tool history without `tools` still makes LiteLLM add a dummy tool and the provider its tool prompt.
    tool_tokens = (TOOL_OVERHEAD_TOKENS * max(tool_count, 1) + TOOLS_REQUEST_OVERHEAD_TOKENS
                   if tool_count or tool_history else 0)
    input_tokens = size + spec['message_overhead'] * len(messages) + spec['request_overhead'] + tool_tokens
    input_price = max(spec['input_micro'], spec.get('cache_write_micro', 0))
    return math.ceil(input_tokens * input_price + max_tokens * spec['output_micro'])


MODERATION_SKIP_KEYS = {'role', 'type', 'index'}  # validated enumerations, no client prose


def chat_moderation_texts(data):
    """All client-controlled text a provider chat model will read, as ONE stream in prompt order
    (tool definitions incl. schema property names, tool_choice, then every message: content,
    reasoning, tool-call IDs incl. any signature suffix, names/arguments, tool results).
    Chunked with overlap in ModerationService."""
    out = []

    def strings(value, schema):
        if isinstance(value, str):
            if value.strip():
                out.append(value)
        elif isinstance(value, list):
            for v in value:
                strings(v, schema)
        elif isinstance(value, dict):
            for k, v in value.items():
                if schema:
                    out.append(str(k))
                elif k in MODERATION_SKIP_KEYS:
                    continue
                strings(v, schema)
    strings(data.get('tools'), True)
    strings(data.get('tool_choice'), True)
    strings(data.get('messages'), False)
    joined = '\n'.join(out)
    return [joined] if joined.strip() else []


def validate_request(data):
    """Validate in place; return the micro-USD worst case to reserve."""
    if isinstance(data, dict) and isinstance(data.get('model'), str) and data['model'] in PROVIDER_MODELS:
        return _validate_provider_chat(data, PROVIDER_MODELS[data['model']])
    if not isinstance(data, dict) or FORBIDDEN.intersection(data):
        raise HTTPException(400, 'Only the fixed request contract is supported')
    if (data.get('stream', False) is not False or type(data.get('n', 1)) is not int
            or data.get('n', 1) != 1):
        raise HTTPException(400, 'Requires non-streaming n=1')
    model = data.get('model')
    if model == SANDBOX_MODEL:
        if type(data.get('max_tokens', 100)) is not int or not 1 <= data.get('max_tokens', 100) <= 100:
            raise HTTPException(400, 'Sandbox requires max_tokens between 1 and 100')
        data.setdefault('max_tokens', 100)
        cost = SANDBOX_COST_MICRO_USD
    elif isinstance(model, str) and model in REAL_MODELS:
        _real_client_body(data)
        cost = _real_upper_bound(data, REAL_MODELS[model])
    else:
        raise HTTPException(400, 'Only the fixed request contract is supported')
    data['stream'] = False
    data['n'] = 1
    return cost


def actual_cost_micro(model, usage, offpeak=False):
    """Actual cost from provider usage, or None when usage cannot be trusted.

    offpeak=True (see deepseek_offpeak) applies the model's offpeak_factor; models without one ignore it."""
    spec = REAL_MODELS.get(model)
    if spec is None or usage is None:
        return None
    def field(obj, name):
        return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
    prompt, completion = field(usage, 'prompt_tokens'), field(usage, 'completion_tokens')
    # A real chat request always has prompt tokens; 0 means usage is untrustworthy.
    if type(prompt) is not int or type(completion) is not int or prompt < 1 or completion < 0:
        return None
    details = field(usage, 'prompt_tokens_details')
    cached = field(details, 'cached_tokens') if details is not None else None
    if cached is None:
        cached = 0
    if type(cached) is not int or not 0 <= cached <= prompt:
        return None
    if 'provider' not in spec:
        return math.ceil((prompt - cached) * spec['input_micro'] + cached * spec['cached_input_micro']
                         + completion * spec['output_micro'])
    # LiteLLM folds Anthropic cache reads AND writes into prompt_tokens (Gemini: implicit reads only).
    written = [field(usage, 'cache_creation_input_tokens'),
               field(details, 'cache_creation_tokens') if details is not None else None]
    if any(w is not None and (type(w) is not int or w < 0) for w in written):
        return None
    created = max([w for w in written if w is not None] + [0])
    if cached + created > prompt:
        return None
    factor = spec.get('offpeak_factor', 1) if offpeak is True else 1
    return math.ceil(((prompt - cached - created) * spec['input_micro'] + cached * spec['cached_input_micro']
                      + created * spec['cache_write_micro'] + completion * spec['output_micro']) * factor)


def actual_stream_cost_micro(model, usage, offpeak=False):
    """Cost from the final usage chunk of a streamed BYOK chat call, or None.

    When a provider streams no usage, pinned LiteLLM synthesizes a local token-count estimate for the
    final chunk (Gemini, DeepSeek) or reports zero prompt tokens (Anthropic). The estimate carries no
    prompt_tokens_details while provider usage always does, so usage without details never settles."""
    if model not in PROVIDER_MODELS:
        return None
    if usage is not None and hasattr(usage, 'model_dump'):
        usage = usage.model_dump()
    if not isinstance(usage, dict) or not isinstance(usage.get('prompt_tokens_details'), dict):
        return None
    return actual_cost_micro(model, usage, offpeak=offpeak)


def provider_of(model):
    """Upstream whose tenant key must be injected; None only for the local sandbox model."""
    spec = PROVIDER_MODELS.get(model)
    if spec:
        return spec['provider']
    import responses_admission as ra
    if model in REAL_MODELS or model in ra.RESPONSES_MODELS:
        return 'openai'
    return None


def tenant_of(user_api_key_dict):
    """Tenant of a member key: metadata.tenant_id, set only by the operator (master key). Else 403."""
    from upstream_keys import valid_tenant
    metadata = getattr(user_api_key_dict, 'metadata', None)
    tenant = metadata.get('tenant_id') if isinstance(metadata, dict) else None
    if not valid_tenant(tenant):
        raise HTTPException(403, 'tenant_required')
    return tenant


RESPONSES_CALL_TYPE = 'aresponses'
MESSAGES_CALL_TYPE = 'anthropic_messages'


async def admit_responses(data, identity, moderate_texts, reserve_real, settle_fn=None, customer_id=None,
                          credential=None):
    """POST /v1/responses on an allow-listed real model (see responses_admission).

    Order: validate -> reserve (exhausted/blocked keys stop here with 402/403, before any
    moderation call) -> moderate -> on rejection release the reservation to zero."""
    import responses_admission as ra
    from budget import BudgetError
    identity = key_hash(identity)
    if not isinstance(data, dict) or reserve_real is None or moderate_texts is None:
        raise HTTPException(503, 'budget_unavailable')
    cost = ra.validate_responses(data, identity, customer_id)
    texts = ra.moderation_texts(data)
    upstream_key = await _upstream_key(credential, 'openai')  # before reserving or moderating
    try:
        reservation = await asyncio.to_thread(reserve_real, identity, data['model'], cost)
    except BudgetError as error:
        raise HTTPException(error.status_code, error.code) from None
    try:
        await moderate_texts(texts, identity)
    except BaseException:
        if settle_fn is None:
            from budget import settle as settle_fn
        try:
            await asyncio.to_thread(settle_fn, reservation, identity, 0)  # nothing was sent upstream
        except Exception:
            pass  # keep the reservation (fail closed)
        raise
    metadata = data.get(ra.METADATA_FIELD) if isinstance(data.get(ra.METADATA_FIELD), dict) else {}
    metadata[ra.RESERVATION_FIELD] = reservation  # server-side value overwrites any client value
    data[ra.METADATA_FIELD] = metadata
    data['api_key'] = upstream_key  # server-side only; clients cannot send api_key
    return data


async def admit_messages(data, identity, moderate_texts, reserve_real, settle_fn=None, customer_id=None,
                         credential=None):
    """POST /v1/messages (Anthropic format, Claude Code) on a BYOK Claude model (see messages_admission).

    Same order as Responses: validate -> tenant's Anthropic key -> reserve -> moderate -> on rejection release."""
    import messages_admission as ma
    from budget import BudgetError
    identity = key_hash(identity)
    if not isinstance(data, dict) or reserve_real is None or moderate_texts is None:
        raise HTTPException(503, 'budget_unavailable')
    cost = ma.validate_messages(data, identity, customer_id)
    texts = ma.moderation_texts(data)
    upstream_key = await _upstream_key(credential, 'anthropic')  # before reserving or moderating
    try:
        reservation = await asyncio.to_thread(reserve_real, identity, data['model'], cost)
    except BudgetError as error:
        raise HTTPException(error.status_code, error.code) from None
    try:
        await moderate_texts(texts, identity)
    except BaseException:
        if settle_fn is None:
            from budget import settle as settle_fn
        try:
            await asyncio.to_thread(settle_fn, reservation, identity, 0)  # nothing was sent upstream
        except Exception:
            pass  # keep the reservation (fail closed)
        raise
    metadata = data.get(ma.METADATA_FIELD) if isinstance(data.get(ma.METADATA_FIELD), dict) else {}
    metadata[ma.RESERVATION_FIELD] = reservation  # server-side values overwrite any client value
    metadata[ma.ROUTE_FIELD] = ma.ROUTE
    data[ma.METADATA_FIELD] = metadata
    data['api_key'] = upstream_key  # server-side only; clients cannot send api_key
    return data


async def admit(data, call_type, identity, moderate, reserve, reserve_real=None, moderate_texts=None,
                customer_id=None, credential=None, settle_fn=None):
    if call_type == RESPONSES_CALL_TYPE:
        return await admit_responses(data, identity, moderate_texts, reserve_real, settle_fn=settle_fn,
                                     customer_id=customer_id, credential=credential)
    if call_type == MESSAGES_CALL_TYPE:
        return await admit_messages(data, identity, moderate_texts, reserve_real, settle_fn=settle_fn,
                                    customer_id=customer_id, credential=credential)
    if call_type not in {'completion', 'acompletion'}:
        raise HTTPException(400, 'Only /v1/chat/completions, /v1/messages and POST /v1/responses are supported')
    cost = validate_request(data)
    identity = key_hash(identity)
    real = data.get('model') in REAL_MODELS
    if real and reserve_real is None:
        raise HTTPException(503, 'budget_unavailable')
    provider_model = data.get('model') in PROVIDER_MODELS
    if provider_model and moderate_texts is None:
        raise HTTPException(503, 'moderation_unavailable')
    provider = provider_of(data.get('model'))
    upstream_key = None
    if provider is not None:
        upstream_key = await _upstream_key(credential, provider)
    from budget import BudgetError
    if real:
        # Match Responses/Messages: reserve before moderation so exhausted/blocked keys stop at 402/403
        # instead of consuming the shared moderation rate limit; release to zero on moderation failure.
        try:
            reservation = await asyncio.to_thread(reserve_real, identity, data['model'], cost)
        except BudgetError as error:
            raise HTTPException(error.status_code, error.code) from None
        try:
            if provider_model:
                # Same chunked text moderation as Responses: tools, tool calls/results and messages as one stream.
                await moderate_texts(chat_moderation_texts(data), identity)
            else:
                await moderate(data, call_type)
        except BaseException:
            if settle_fn is None:
                from budget import settle as settle_fn
            try:
                await asyncio.to_thread(settle_fn, reservation, identity, 0)  # nothing was sent upstream
            except Exception:
                pass  # keep the reservation (fail closed)
            raise
        # Server-side values overwrite anything the client may have sent.
        metadata = data.get('metadata') if isinstance(data.get('metadata'), dict) else {}
        metadata[RESERVATION_FIELD] = reservation
        if provider_model:
            metadata[ADMITTED_AT_FIELD] = time.time()  # after reserving: the upstream call starts after this
        data['metadata'] = metadata
    else:
        await moderate(data, call_type)
        # Commit admission before the upstream call. Cancellation/timeout never refunds.
        try:
            await asyncio.to_thread(reserve, identity)
        except BudgetError as error:
            raise HTTPException(error.status_code, error.code) from None
    if upstream_key is not None:
        data['api_key'] = upstream_key  # server-side only: clients cannot send api_key (FORBIDDEN)
    return data


async def _upstream_key(credential, provider):
    """Decrypted BYOK key for provider; safe 503s, never the key or a DB error in the message."""
    if credential is None:
        raise HTTPException(503, 'upstream_key_unavailable')
    from upstream_keys import UpstreamKeyError
    try:
        value = await asyncio.to_thread(credential, provider)
    except UpstreamKeyError as error:
        raise HTTPException(503, str(error)) from None
    except Exception:
        raise HTTPException(503, 'upstream_key_unavailable') from None
    if not value:
        raise HTTPException(503, f'upstream_key_not_configured: {provider}')
    return value
