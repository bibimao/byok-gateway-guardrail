"""Admission for OpenAI Responses API (/v1/responses) on allow-listed real models.

Contract (fail closed):
- Only `aresponses` (POST /v1/responses over HTTP). Retrieval, delete, cancel,
  compact and input-token routes are rejected; WebSocket frames carry no
  proxy_server_request body and are therefore rejected with 503.
- The client body (proxy_server_request.body) may only contain RESPONSES_CLIENT_KEYS.
  Pricing-changing options (service_tier, background, prompt cache TTL/retention,
  previous_response_id, conversation, hosted tools, images/files) are rejected.
  Hosted web search tools are stripped (Codex sends one by default).
- store is forced false so the full context is always in the request and can be bounded.
- Worst case input tokens <= UTF-8 bytes of the JSON input/tools/instructions plus
  per-item, per-tool and request overheads. Every input token is priced at the
  30-minute cache-write rate (the most expensive input rate reachable), long-context
  multipliers apply when the bound exceeds 272K, output is bounded by max_output_tokens
  (which includes reasoning tokens).
- Settlement uses the provider usage exactly (ordinary / cached / 30m write / 12h write / output).
"""
import hashlib
import re
import json
import math

from fastapi import HTTPException

LONG_CONTEXT_THRESHOLD = 272_000
ITEM_OVERHEAD_TOKENS = 32
TOOL_OVERHEAD_TOKENS = 64
REQUEST_OVERHEAD_TOKENS = 1024
RESERVATION_FIELD = 'gateway_reservation'
METADATA_FIELD = 'litellm_metadata'  # stays inside LiteLLM; `metadata` would be forwarded upstream


def _spec(inp, cached, out, max_output, max_reservation_usd):
    return {'input_micro': inp, 'cached_micro': cached, 'write30_micro': inp * 1.25, 'write12_micro': inp * 2.5,
            'output_micro': out, 'max_output_tokens': max_output, 'max_request_bytes': 1_000_000,
            'max_reservation_micro': int(max_reservation_usd * 1_000_000)}


# micro-USD per token == USD per 1M tokens (official standard short-context rates).
RESPONSES_MODELS = {
    'gpt-6-luna': _spec(0.10, 0.01, 0.50, 32_768, 1.0),
    'gpt-6.1-terra': _spec(1.00, 0.05, 5.00, 32_768, 5.0),
    'gpt-6.2-sol': _spec(2.00, 0.10, 10.00, 32_768, 8.0),
    'gpt-6.2-astra': _spec(8.00, 0.40, 40.00, 32_768, 25.0),
}

RESPONSES_CLIENT_KEYS = {
    'model', 'input', 'instructions', 'tools', 'tool_choice', 'parallel_tool_calls', 'include', 'reasoning',
    'store', 'stream', 'max_output_tokens', 'prompt_cache_key', 'text', 'temperature', 'top_p', 'truncation',
    'client_metadata', 'user', 'safety_identifier',
    # Injected by LiteLLM itself (never forwarded upstream).
    'litellm_metadata', 'litellm_session_id', 'litellm_trace_id',
}
CLIENT_TOOL_TYPES = {'function', 'custom'}
STRIPPED_TOOL_TYPES = {'web_search', 'web_search_preview'}
ITEM_TYPES = {'message', 'additional_tools', 'function_call', 'function_call_output', 'custom_tool_call',
              'custom_tool_call_output'}
# Encrypted reasoning cannot be bounded by its ciphertext size, so it is never forwarded:
# 'reasoning' input items are dropped and include=['reasoning.encrypted_content'] is removed.
DROPPED_ITEM_TYPES = {'reasoning'}
CONTENT_TYPES = {'input_text', 'output_text', 'refusal', 'summary_text', 'reasoning_text'}
MESSAGE_ROLES = {'user', 'assistant', 'system', 'developer'}
TOOL_CHOICE_STRINGS = {'auto', 'none', 'required'}
SCHEMA_FORBIDDEN_KEYS = {'$ref', '$defs', 'definitions', '$dynamicRef', '$recursiveRef'}
METADATA_FORBIDDEN_KEYS = {'guardrails', 'guardrail_config', 'policies', RESERVATION_FIELD}
MAX_METADATA_BYTES = 8192
CONSISTENT_FIELDS = ('model', 'stream', 'input', 'tools', 'max_output_tokens', 'store', 'instructions', 'text',
                     'tool_choice', 'include', 'reasoning', 'prompt_cache_key')


def _bad(message, status=400):
    return HTTPException(status, message)


def _client_body(data):
    request = data.get('proxy_server_request')
    body = request.get('body') if isinstance(request, dict) else None
    if not isinstance(body, dict):
        raise _bad('budget_unavailable', 503)  # e.g. WebSocket frames: cannot prove the client contract
    if nesting_exceeds(body, MAX_NESTING + 8):
        raise _bad('Input nested too deeply')
    extra = sorted(str(k)[:40] for k in set(body) - RESPONSES_CLIENT_KEYS)[:10]
    if extra:
        raise _bad('Unsupported request fields: ' + ', '.join(extra))
    for name in CONSISTENT_FIELDS:
        if name in body and body[name] != data.get(name):
            raise _bad('Request field mismatch: ' + name)
    for meta in (body.get('litellm_metadata'), data.get('litellm_metadata')):
        if meta is not None and (not isinstance(meta, dict) or METADATA_FORBIDDEN_KEYS.intersection(meta)
                                 or _metadata_bytes(meta) > MAX_METADATA_BYTES):
            raise _bad('Unsupported litellm_metadata')
    extra = sorted(str(k)[:40] for k in set(data) - RESPONSES_CLIENT_KEYS - {
        'proxy_server_request', 'litellm_call_id', 'litellm_logging_obj', 'secret_fields', 'metadata',
        'drop_params'})[:10]  # LiteLLM-internal keys never accepted from the client body
    if extra:
        raise _bad('Unsupported request fields: ' + ', '.join(extra))
    return body


def _check_tool(tool, nested=False):
    if not isinstance(tool, dict):
        raise _bad('Invalid tool')
    kind = tool.get('type')
    if kind == 'namespace' and not nested:
        inner = tool.get('tools')
        if not isinstance(inner, list) or len(inner) > 64:
            raise _bad('Invalid tool namespace')
        for sub in inner:
            _check_tool(sub, nested=True)
        return 1 + len(inner)
    if kind not in CLIENT_TOOL_TYPES:
        raise _bad('Unsupported tool type: ' + str(kind)[:40])
    return 1


def _clean_tools(tools):
    if tools is None:
        return [], 0
    if not isinstance(tools, list) or len(tools) > 128:
        raise _bad('Invalid tools')
    kept, count = [], 0
    for tool in tools:
        if isinstance(tool, dict) and tool.get('type') in STRIPPED_TOOL_TYPES:
            continue  # hosted, separately billed; the model simply does not get it
        count += _check_tool(tool)
        kept.append(tool)
    return kept, count


def _check_content(content):
    if isinstance(content, str):
        return
    if not isinstance(content, list):
        raise _bad('Invalid message content')
    for part in content:
        if not isinstance(part, dict) or part.get('type') not in CONTENT_TYPES:
            raise _bad('Only text content is supported')


def _check_items(items):
    if isinstance(items, str):
        return 1, 0
    if not isinstance(items, list) or not items or len(items) > 4096:
        raise _bad('Invalid input')
    tools = 0
    for item in items:
        if not isinstance(item, dict):
            raise _bad('Invalid input item')
        kind = item.get('type', 'message')
        if kind not in ITEM_TYPES:
            raise _bad('Unsupported input item: ' + str(kind)[:40])
        if kind == 'message':
            if item.get('role') not in MESSAGE_ROLES:
                raise _bad('Invalid message role')
            _check_content(item.get('content'))
        elif kind == 'additional_tools':
            if item.get('role', 'developer') != 'developer':
                raise _bad('Invalid additional_tools role')
            inner, n = _clean_tools(item.get('tools'))
            item['tools'] = inner
            tools += n
        elif kind in ('function_call_output', 'custom_tool_call_output'):
            _check_content(item.get('output'))
    return len(items), tools


def _json_bytes(value):
    try:
        return len(json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode('utf-8'))
    except (UnicodeEncodeError, TypeError, ValueError):
        raise _bad('Invalid text encoding') from None


def _metadata_bytes(meta):
    # LiteLLM's own metadata may hold non-JSON objects; size it leniently (never forwarded upstream).
    return len(json.dumps(meta, default=lambda o: repr(o)[:200], ensure_ascii=False).encode('utf-8', 'surrogatepass'))


MAX_NESTING = 64


def nesting_exceeds(value, limit):
    """True if dict/list nesting is deeper than limit. Iterative, so it is safe on hostile input before any
    recursive comparison (body != data) or walk could raise RecursionError."""
    stack = [(value, 0)]
    while stack:
        item, depth = stack.pop()
        if depth > limit:
            return True
        if isinstance(item, dict):
            stack.extend((v, depth + 1) for v in item.values())
        elif isinstance(item, list):
            stack.extend((v, depth + 1) for v in item)
    return False


def _reject_schema_refs(value, depth=0):
    if depth > MAX_NESTING:
        raise _bad('Input nested too deeply')  # 400 instead of a RecursionError 500 (here and in moderation_texts)
    if isinstance(value, dict):
        if SCHEMA_FORBIDDEN_KEYS.intersection(value):
            raise _bad('Schema references are not supported')
        for v in value.values():
            _reject_schema_refs(v, depth + 1)
    elif isinstance(value, list):
        for v in value:
            _reject_schema_refs(v, depth + 1)


def _check_tool_choice(choice):
    if choice is None or (isinstance(choice, str) and choice in TOOL_CHOICE_STRINGS):
        return
    if (isinstance(choice, dict) and choice.get('type') in CLIENT_TOOL_TYPES and set(choice) <= {'type', 'name'}
            and isinstance(choice.get('name'), str)):
        return
    raise _bad('Unsupported tool_choice')


def scoped_value(key_hash, value):
    return 'cg-' + hashlib.sha256((key_hash + '\0' + value).encode('utf-8')).hexdigest()[:40]


CUSTOMER_ID_RE = re.compile(r'[A-Za-z0-9_.:-]{1,128}')


def valid_customer_id(value):
    return isinstance(value, str) and CUSTOMER_ID_RE.fullmatch(value) is not None


def customer_scope(key_hash, customer_id=None):
    """Stable abuse-attribution namespace: per customer when known, else per key.

    A customer ID survives key rotation, so OpenAI's safety_identifier keeps one
    history per customer instead of resetting whenever a Key is replaced."""
    if valid_customer_id(customer_id):
        return 'customer\0' + customer_id
    return key_hash


def validate_responses(data, key_hash, customer_id=None):
    """Validate/normalize in place. Returns the micro-USD worst case to reserve."""
    model = data.get('model')
    spec = RESPONSES_MODELS.get(model)
    if spec is None:
        raise _bad('Model not available on /v1/responses')
    _client_body(data)
    stream = data.get('stream', False)
    if type(stream) is not bool:
        raise _bad('Invalid stream')
    if data.get('store', False) is not False:
        raise _bad('store must be false')
    data['store'] = False
    include = data.get('include', [])
    if not isinstance(include, list) or any(not isinstance(i, str) for i in include) \
            or set(include) - {'reasoning.encrypted_content'}:
        raise _bad('Unsupported include')
    data.pop('include', None)  # encrypted reasoning is never requested (see DROPPED_ITEM_TYPES)
    if data.get('truncation', 'disabled') not in ('disabled', 'auto'):
        raise _bad('Invalid truncation')
    reasoning = data.get('reasoning')
    if reasoning is not None and (not isinstance(reasoning, dict) or set(reasoning) - {'effort', 'summary', 'context'}):
        raise _bad('Invalid reasoning options')
    text = data.get('text')
    if text is not None and (not isinstance(text, dict) or set(text) - {'verbosity', 'format'}):
        raise _bad('Invalid text options')
    instructions = data.get('instructions')
    if instructions is not None and not isinstance(instructions, str):
        raise _bad('Invalid instructions')
    max_output = data.get('max_output_tokens', spec['max_output_tokens'])
    if type(max_output) is not int or not 16 <= max_output <= spec['max_output_tokens']:
        raise _bad('max_output_tokens out of range')
    data['max_output_tokens'] = max_output

    _check_tool_choice(data.get('tool_choice'))
    if reasoning is not None and 'summary' in reasoning and not isinstance(reasoning['summary'], str):
        raise _bad('Invalid reasoning options')
    tools, tool_count = _clean_tools(data.get('tools'))
    if 'tools' in data:
        data['tools'] = tools
    if isinstance(data.get('input'), list):
        data['input'] = [i for i in data['input'] if not (isinstance(i, dict) and i.get('type') in DROPPED_ITEM_TYPES)]
    items, item_tools = _check_items(data.get('input'))
    _reject_schema_refs(tools)
    _reject_schema_refs(data.get('input'))
    _reject_schema_refs(text)
    tool_count += item_tools

    # Isolate prompt-cache namespaces per customer key; attribute abuse per key.
    cache_key = data.get('prompt_cache_key')
    if cache_key is not None and (not isinstance(cache_key, str) or len(cache_key) > 256):
        raise _bad('Invalid prompt_cache_key')
    if cache_key is not None:
        _json_bytes(cache_key)  # lone surrogates -> 400
    data['prompt_cache_key'] = scoped_value(key_hash, cache_key or '')
    data['safety_identifier'] = scoped_value(customer_scope(key_hash, customer_id), 'safety')
    data.pop('user', None)
    data.pop('client_metadata', None)

    size = (_json_bytes(data.get('input')) + _json_bytes(tools) + _json_bytes(instructions or '')
            + _json_bytes(text) + _json_bytes(data.get('tool_choice')) + _json_bytes(reasoning))
    if size > spec['max_request_bytes']:
        raise _bad('Request context too large; compact the conversation', 413)
    bound = size + ITEM_OVERHEAD_TOKENS * items + TOOL_OVERHEAD_TOKENS * tool_count + REQUEST_OVERHEAD_TOKENS
    long = bound > LONG_CONTEXT_THRESHOLD
    cost = math.ceil(bound * spec['write30_micro'] * (2 if long else 1)
                     + max_output * spec['output_micro'] * (1.5 if long else 1))
    if cost > spec['max_reservation_micro']:
        raise _bad('Request exceeds the per-request cost limit; compact the conversation', 413)
    return cost


def _field(obj, name):
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def _int(value):
    return value if type(value) is int and value >= 0 else None


def actual_cost_micro(model, usage, service_tier=None):
    """Actual cost from Responses usage, or None when usage cannot be trusted."""
    spec = RESPONSES_MODELS.get(model)
    if spec is None or usage is None or service_tier != 'default':
        return None  # unknown or non-standard processing tier: keep the reservation
    total_in, out = _int(_field(usage, 'input_tokens')), _int(_field(usage, 'output_tokens'))
    if total_in is None or out is None or total_in < 1:
        return None
    # OpenAI always reports token details. LiteLLM synthesizes a bare estimate when a stream
    # ends without usage; such estimates must never replace the worst-case reservation.
    details, out_details = _field(usage, 'input_tokens_details'), _field(usage, 'output_tokens_details')
    if details is None or out_details is None or _int(_field(out_details, 'reasoning_tokens')) is None:
        return None
    cached, writes = _int(_field(details, 'cached_tokens')), _int(_field(details, 'cache_write_tokens'))
    if cached is None or writes is None:
        return None  # GPT-5.6+ always report both; absence means a stripped or synthetic usage
    write_details = _field(details, 'cache_write_tokens_details')
    if write_details is None:
        if writes:
            return None
        ttl30 = ttl12 = 0
    else:
        ttl30, ttl12 = _int(_field(write_details, 'ttl_30m_tokens')), _int(_field(write_details, 'ttl_12h_tokens'))
        if ttl30 is None or ttl12 is None or ttl30 + ttl12 != writes:
            return None
    ordinary = total_in - cached - writes
    if ordinary < 0:
        return None
    long = total_in > LONG_CONTEXT_THRESHOLD
    inp = (ordinary * spec['input_micro'] + cached * spec['cached_micro']
           + ttl30 * spec['write30_micro'] + ttl12 * spec['write12_micro']) * (2 if long else 1)
    return math.ceil(inp + out * spec['output_micro'] * (1.5 if long else 1))


MESSAGE_ENUM_KEYS = {'type', 'role'}  # validated enumerations; their values carry no client text


def moderation_texts(data):
    """All client-controlled text the model will read, as ONE stream in prompt order.

    Instructions, tool definitions (including schema property names), text/tool_choice options and
    every input item are concatenated, so content split across parts/items/fields is moderated
    together. Chunking with overlap happens in ModerationService; chunk boundaries start at the
    beginning, so an appended conversation keeps its earlier chunks (and cached verdicts) stable."""
    def strings(value, out, schema):
        if isinstance(value, str):
            if value.strip():
                out.append(value)
        elif isinstance(value, list):
            for v in value:
                strings(v, out, schema)
        elif isinstance(value, dict):
            for k, v in value.items():
                if schema:
                    out.append(str(k))
                elif k in MESSAGE_ENUM_KEYS and isinstance(v, str):
                    continue
                strings(v, out, schema or k == 'tools')
        return out

    out = []
    strings(data.get('instructions'), out, False)
    strings(data.get('tools'), out, True)
    strings(data.get('text'), out, True)
    strings(data.get('tool_choice'), out, True)
    inp = data.get('input')
    strings(inp, out, False)
    joined = '\n'.join(out)
    return [joined] if joined.strip() else []
