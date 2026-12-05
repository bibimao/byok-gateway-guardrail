"""Admission for the Anthropic Messages API (POST /v1/messages) on BYOK Claude models, for Claude Code.

Contract (fail closed):
- Only call_type `anthropic_messages` with an HTTP body (proxy_server_request.body). Client body keys are
  allow-listed (MESSAGES_CLIENT_KEYS); every option that changes Anthropic pricing beyond tokens is rejected:
  speed=fast, inference_geo, container, mcp_servers, server tools (web search/fetch, code execution, ...),
  images/documents/search results. service_tier is forced to standard_only.
- anthropic-beta flags reach Anthropic only if allow-listed (ALLOWED_BETAS); LiteLLM re-adds the betas a
  validated body feature needs (context_management, mid-conversation system messages).
- Worst case input tokens <= UTF-8 bytes of the JSON system/messages/tools/tool_choice/output format plus
  per-message, per-tool and request overheads, priced at the most expensive input rate the request can reach
  (1-hour cache write if any cache_control asks for ttl 1h, else 5-minute write) x1.1 (US-only inference
  geo, which a workspace default can select). Replayed thinking is billed as input although Claude Code asks
  for display=omitted: its signature carries it, and measured signatures are 2.6-9 chars per billed thinking
  token (16000 tokens -> 42348 chars), so one token per byte still bounds it. Haiku 5.5 uses its >100K
  prompt tier when the bound crosses 100K. Output is bounded by max_tokens (thinking included), which is
  clamped to MAX_OUTPUT_CAP.
- Settlement uses Anthropic usage exactly (uncached / cache read / 5m write / 1h write / output, geo, tier).
"""

import json
import math
import re

from fastapi import HTTPException

from responses_admission import (nesting_exceeds, customer_scope, scoped_value, METADATA_FORBIDDEN_KEYS,
                                 MAX_METADATA_BYTES, _metadata_bytes)

MESSAGES_CALL_TYPE = 'anthropic_messages'
RESERVATION_FIELD = 'gateway_reservation'
ROUTE_FIELD, ROUTE = 'gateway_route', 'messages'  # server-set: hooks never infer the route from the model
METADATA_FIELD = 'litellm_metadata'  # stays inside LiteLLM; `metadata` is Anthropic's own (forwarded) field
MAX_OUTPUT_CAP = 64_000  # Claude Code asks for 128K; a smaller hold keeps member budgets usable
MESSAGE_OVERHEAD_TOKENS = 16
TOOL_OVERHEAD_TOKENS = 64
REQUEST_OVERHEAD_TOKENS = 2048  # tool-use system prompt, thinking scaffolding, mid-conversation system wrappers
GEO_MULTIPLIER = 1.1  # inference_geo "us" (Claude 4.6+), the only non-standard geo price on the first-party API
HAIKU_TIER_TOKENS = 100_000


def _spec(inp, write5, write1h, read, out, max_reservation_usd, high=None):
    return {'input_micro': inp, 'write5_micro': write5, 'write1h_micro': write1h, 'read_micro': read,
            'output_micro': out, 'max_request_bytes': 4_000_000, 'max_reservation_micro': int(max_reservation_usd * 1e6),
            'high_tier': high}


# USD per 1M tokens == micro-USD per token. https://platform.claude.com/docs/en/about-claude/pricing (2026-11-23):
# Opus/Sonnet 5.5 bill the full 1M context at one rate; Haiku 5.5 switches to a higher tier above 100K prompt tokens
# (prompt = uncached + cache reads + cache writes); cache reads on Opus/Sonnet 5.5 are 0.05x input.
MESSAGES_MODELS = {
    'claude-opus-5-5': _spec(4.00, 5.00, 8.00, 0.20, 20.00, 40.0),
    'claude-sonnet-5-5': _spec(2.00, 2.50, 4.00, 0.10, 10.00, 20.0),
    'claude-haiku-5-5': _spec(0.10, 0.125, 0.20, 0.01, 0.50, 8.0,
                              high={'input_micro': 0.50, 'write5_micro': 0.625, 'write1h_micro': 1.00,
                                    'read_micro': 0.05, 'output_micro': 2.50}),
}

MESSAGES_CLIENT_KEYS = {
    'model', 'messages', 'system', 'max_tokens', 'stream', 'metadata', 'stop_sequences', 'temperature', 'top_p',
    'top_k', 'tools', 'tool_choice', 'thinking', 'output_config', 'context_management', 'cache_control', 'speed',
    'service_tier', 'diagnostics',
    # Injected by LiteLLM itself (never forwarded upstream).
    'litellm_metadata', 'litellm_session_id', 'litellm_trace_id',
}
LITELLM_DATA_KEYS = {'proxy_server_request', 'litellm_call_id', 'litellm_logging_obj', 'secret_fields', 'drop_params',
                     'provider_specific_header'}
CONSISTENT_FIELDS = ('model', 'messages', 'system', 'max_tokens', 'stream', 'tools', 'tool_choice', 'thinking',
                     'output_config', 'context_management', 'cache_control', 'stop_sequences', 'speed', 'service_tier')
# Betas that change nothing about price (features are validated in the body). Everything else is dropped.
ALLOWED_BETAS = {
    'claude-code-20250219', 'interleaved-thinking-2025-05-14', 'context-management-2025-06-27',
    'per-turn-control-2026-07-01', 'mid-conversation-tool-changes-2026-07-01', 'thinking-token-count-2026-05-13',
    'advanced-tool-use-2025-11-20', 'effort-2025-11-24', 'fine-grained-tool-streaming-2025-05-14',
    'token-efficient-tools-2025-02-19', 'prompt-caching-2024-07-31', 'extended-cache-ttl-2025-04-11',
    # context-1m: harmless ONLY because every MESSAGES_MODELS entry bills its full 1M context at one rate (Haiku's
    # 100K tier is priced explicitly). Re-check before adding a model with a long-context surcharge.
    'context-1m-2025-08-07', 'structured-outputs-2025-11-13',
}
TOOL_KEYS = {'type', 'name', 'description', 'input_schema', 'cache_control', 'defer_loading', 'eager_input_streaming',
             'input_examples', 'strict'}
TOOL_NAME_RE = re.compile(r'[A-Za-z0-9_-]{1,128}')
TOOL_USE_ID_RE = re.compile(r'[A-Za-z0-9_-]{1,128}')
SCHEMA_FORBIDDEN_KEYS = {'$ref', '$defs', 'definitions', '$dynamicRef', '$recursiveRef'}
MAX_SCHEMA_DEPTH = 64
MAX_TOOLS = 256
MAX_MESSAGES = 10_000
EFFORTS = {'low', 'medium', 'high', 'xhigh', 'max'}
CONTEXT_EDIT_TYPES = {'clear_thinking_20251015', 'clear_tool_uses_20250919'}


def _bad(message, status=400):
    return HTTPException(status, message)


def _json_bytes(value):
    try:
        return len(json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode('utf-8'))
    except (UnicodeEncodeError, TypeError, ValueError):
        raise _bad('Invalid text encoding') from None


def _client_body(data):
    request = data.get('proxy_server_request')
    body = request.get('body') if isinstance(request, dict) else None
    if not isinstance(body, dict):
        raise _bad('budget_unavailable', 503)  # cannot prove the client contract
    if nesting_exceeds(body, MAX_SCHEMA_DEPTH + 8):  # iterative: before any recursive comparison or walk
        raise _bad('Request nested too deeply')
    extra = sorted(str(k)[:40] for k in set(body) - MESSAGES_CLIENT_KEYS)[:10]
    if extra:
        raise _bad('Unsupported request fields: ' + ', '.join(extra))
    for name in CONSISTENT_FIELDS:
        if name in body and body[name] != data.get(name):
            raise _bad('Request field mismatch: ' + name)
    for name in ('litellm_session_id', 'litellm_trace_id'):
        for value in (body.get(name), data.get(name)):
            if value is not None and not (isinstance(value, str) and len(value) <= 128 and TOOL_USE_ID_RE.fullmatch(value)):
                raise _bad('Invalid ' + name)
    for meta in (body.get(METADATA_FIELD), data.get(METADATA_FIELD)):
        if meta is not None and (not isinstance(meta, dict) or (METADATA_FORBIDDEN_KEYS | {ROUTE_FIELD}).intersection(meta)
                                 or _metadata_bytes(meta) > MAX_METADATA_BYTES):
            raise _bad('Unsupported litellm_metadata')
    extra = sorted(str(k)[:40] for k in set(data) - MESSAGES_CLIENT_KEYS - LITELLM_DATA_KEYS)[:10]
    if extra:
        raise _bad('Unsupported request fields: ' + ', '.join(extra))


def _cache_ttl(value, where):
    """Validate a cache_control object; returns its TTL ('5m' / '1h') or None when absent."""
    if value is None:
        return None
    if (not isinstance(value, dict) or value.get('type') != 'ephemeral' or set(value) - {'type', 'ttl'}
            or value.get('ttl', '5m') not in ('5m', '1h')):
        raise _bad('Invalid cache_control in ' + where)
    return value.get('ttl', '5m')


def _reject_schema_refs(value, depth=0):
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


class _Walk:
    def __init__(self):
        self.ttls = set()


def _text_block(block, walk, where):
    if set(block) - {'type', 'text', 'cache_control', 'citations'} or not isinstance(block.get('text'), str):
        raise _bad('Invalid text block in ' + where)
    if block.get('citations') not in (None, []):
        raise _bad('Citations are not supported')
    block.pop('citations', None)
    walk.ttls.add(_cache_ttl(block.get('cache_control'), where))


def _tool_result_content(content, walk):
    if isinstance(content, str) or content is None:
        return
    if not isinstance(content, list) or len(content) > 4096:
        raise _bad('Invalid tool_result content')
    for part in content:
        kind = part.get('type') if isinstance(part, dict) else None
        if kind == 'text':
            _text_block(part, walk, 'tool_result')
        elif kind == 'tool_reference':
            if set(part) - {'type', 'tool_name', 'cache_control'} or not isinstance(part.get('tool_name'), str) \
                    or not TOOL_NAME_RE.fullmatch(part['tool_name']):
                raise _bad('Invalid tool_reference')
            walk.ttls.add(_cache_ttl(part.get('cache_control'), 'tool_reference'))
        else:
            raise _bad('Only text tool results are supported (images/documents are not)')


def _content(role, content, walk):
    if isinstance(content, str):
        return
    if not isinstance(content, list) or len(content) > 4096:
        raise _bad('Invalid message content')
    for block in content:
        kind = block.get('type') if isinstance(block, dict) else None
        if kind == 'text':
            _text_block(block, walk, role)
        elif kind == 'tool_use' and role == 'assistant':
            if (set(block) - {'type', 'id', 'name', 'input', 'cache_control', 'caller'}
                    or not isinstance(block.get('id'), str) or not TOOL_USE_ID_RE.fullmatch(block['id'])
                    or not isinstance(block.get('name'), str) or not TOOL_NAME_RE.fullmatch(block['name'])
                    or not isinstance(block.get('input'), dict)
                    or block.get('caller') not in (None, {'type': 'direct'})):
                raise _bad('Invalid tool_use block')
            block.pop('caller', None)
            walk.ttls.add(_cache_ttl(block.get('cache_control'), 'tool_use'))
        elif kind == 'tool_result' and role == 'user':
            if (set(block) - {'type', 'tool_use_id', 'content', 'is_error', 'cache_control'}
                    or not isinstance(block.get('tool_use_id'), str) or not TOOL_USE_ID_RE.fullmatch(block['tool_use_id'])
                    or type(block.get('is_error', False)) is not bool):
                raise _bad('Invalid tool_result block')
            _tool_result_content(block.get('content'), walk)
            walk.ttls.add(_cache_ttl(block.get('cache_control'), 'tool_result'))
        elif kind == 'thinking' and role == 'assistant':
            if set(block) - {'type', 'thinking', 'signature'} or not isinstance(block.get('thinking'), str) \
                    or not isinstance(block.get('signature'), str):
                raise _bad('Invalid thinking block')
        elif kind == 'redacted_thinking' and role == 'assistant':
            if set(block) != {'type', 'data'} or not isinstance(block.get('data'), str):
                raise _bad('Invalid redacted_thinking block')
        else:
            raise _bad('Unsupported content block: ' + str(kind)[:40] + ' (only text, tool use/results and thinking)')


def _messages(messages, walk):
    if not isinstance(messages, list) or not 1 <= len(messages) <= MAX_MESSAGES:
        raise _bad('Invalid messages')
    for message in messages:
        role = message.get('role') if isinstance(message, dict) else None
        allowed = {'role', 'content', 'output_config'} if role == 'system' else {'role', 'content'}
        if role not in ('user', 'assistant', 'system') or set(message) - allowed:
            raise _bad('Only user/assistant/system messages with role and content are supported')
        if role == 'system':
            _output_config(message.get('output_config'))  # per-turn control (Claude Code): effort / format
        _content(role, message.get('content'), walk)


def _system(system, walk):
    if system is None or isinstance(system, str):
        return
    if not isinstance(system, list) or len(system) > 256:
        raise _bad('Invalid system')
    for block in system:
        if not isinstance(block, dict) or block.get('type') != 'text':
            raise _bad('Only text system blocks are supported')
        _text_block(block, walk, 'system')


def _tools(tools, walk):
    if tools is None:
        return 0
    if not isinstance(tools, list) or len(tools) > MAX_TOOLS:
        raise _bad('Invalid tools')
    names = set()
    for tool in tools:
        if not isinstance(tool, dict) or tool.get('type', 'custom') not in ('custom', None):
            raise _bad('Only custom (client) tools are supported; server tools are billed separately')
        if set(tool) - TOOL_KEYS:
            raise _bad('Unsupported tool fields: ' + ', '.join(sorted(str(k)[:40] for k in set(tool) - TOOL_KEYS)[:5]))
        name = tool.get('name')
        if not isinstance(name, str) or not TOOL_NAME_RE.fullmatch(name) or name in names:
            raise _bad('Invalid tool name')
        names.add(name)
        if not isinstance(tool.get('input_schema'), dict):
            raise _bad('Invalid tool input_schema')
        if 'description' in tool and not isinstance(tool['description'], str):
            raise _bad('Invalid tool description')
        for flag in ('defer_loading', 'strict', 'eager_input_streaming'):
            if tool.get(flag) is not None and type(tool[flag]) is not bool:
                raise _bad('Invalid tool ' + flag)
        if 'input_examples' in tool and not (isinstance(tool['input_examples'], list) and len(tool['input_examples']) <= 16
                                              and all(isinstance(x, dict) for x in tool['input_examples'])):
            raise _bad('Invalid tool input_examples')
        walk.ttls.add(_cache_ttl(tool.get('cache_control'), 'tools'))
    _reject_schema_refs(tools)
    return len(tools)


def _tool_choice(choice, tool_names):
    if choice is None:
        return
    kind = choice.get('type') if isinstance(choice, dict) else None
    allowed = {'auto': {'type', 'disable_parallel_tool_use'}, 'any': {'type', 'disable_parallel_tool_use'},
               'tool': {'type', 'name', 'disable_parallel_tool_use'}, 'none': {'type'}}.get(kind if isinstance(kind, str) else '')
    if (allowed is None or set(choice) - allowed
            or type(choice.get('disable_parallel_tool_use', False)) is not bool
            or (kind == 'tool' and (not isinstance(choice.get('name'), str) or choice['name'] not in tool_names))):
        raise _bad('Unsupported tool_choice')


def _thinking(thinking):
    if thinking is None:
        return
    kind = thinking.get('type') if isinstance(thinking, dict) else None
    if kind == 'enabled':
        budget = thinking.get('budget_tokens')
        if set(thinking) - {'type', 'budget_tokens', 'display'} or type(budget) is not int or budget < 1:
            raise _bad('Invalid thinking')
    elif kind == 'adaptive':
        if set(thinking) - {'type', 'display'}:
            raise _bad('Invalid thinking')
    elif kind in ('disabled', 'between_tools'):
        if set(thinking) != {'type'}:
            raise _bad('Invalid thinking')
    else:
        raise _bad('Invalid thinking')
    if thinking.get('display') not in (None, 'summarized', 'omitted'):
        raise _bad('Invalid thinking display')


def _output_config(config):
    if config is None:
        return
    if not isinstance(config, dict) or set(config) - {'effort', 'format'}:
        raise _bad('Invalid output_config')
    if config.get('effort') not in (None, *EFFORTS):
        raise _bad('Invalid output_config.effort')
    fmt = config.get('format')
    if fmt is not None:
        if not isinstance(fmt, dict) or set(fmt) != {'type', 'schema'} or fmt['type'] != 'json_schema' \
                or not isinstance(fmt['schema'], dict):
            raise _bad('Invalid output_config.format')
        _reject_schema_refs(fmt['schema'])


def _counter(value, kinds):
    """{type: <one of kinds>, value: non-negative int} as used by context-edit trigger/keep/clear_at_least."""
    return (isinstance(value, dict) and set(value) == {'type', 'value'} and isinstance(value['type'], str)
            and value['type'] in kinds
            and type(value['value']) is int and 0 <= value['value'] <= 100_000_000)


def _context_management(value):
    """Only the two server-side clearing strategies, with their documented options (they only remove context)."""
    if value is None:
        return
    edits = value.get('edits') if isinstance(value, dict) else None
    if not isinstance(value, dict) or set(value) != {'edits'} or not isinstance(edits, list) or len(edits) > 8:
        raise _bad('Invalid context_management')
    for edit in edits:
        kind = edit.get('type') if isinstance(edit, dict) else None
        if kind == 'clear_thinking_20251015':
            ok = set(edit) <= {'type', 'keep'} and (
                'keep' not in edit or edit['keep'] == 'all' or _counter(edit['keep'], {'thinking_turns'}))
        elif kind == 'clear_tool_uses_20250919':
            excluded = edit.get('exclude_tools', [])
            ok = (set(edit) <= {'type', 'trigger', 'keep', 'clear_at_least', 'exclude_tools', 'clear_tool_inputs'}
                  and ('trigger' not in edit or _counter(edit['trigger'], {'input_tokens', 'tool_uses'}))
                  and ('keep' not in edit or _counter(edit['keep'], {'tool_uses'}))
                  and ('clear_at_least' not in edit or _counter(edit['clear_at_least'], {'input_tokens'}))
                  and type(edit.get('clear_tool_inputs', False)) is bool
                  and isinstance(excluded, list) and len(excluded) <= MAX_TOOLS
                  and all(isinstance(t, str) and TOOL_NAME_RE.fullmatch(t) for t in excluded))
        else:
            ok = False
        if not ok:
            raise _bad('Only clear_thinking / clear_tool_uses context edits with their documented options are supported')


def filter_betas(data):
    """Keep only allow-listed anthropic-beta flags in the headers LiteLLM forwards; drop every other client header."""
    entries = data.get('provider_specific_header')
    if entries is None:
        return
    for entry in (entries if isinstance(entries, list) else [entries]):
        if not isinstance(entry, dict):
            raise _bad('budget_unavailable', 503)
        headers = entry.get('extra_headers')
        if headers is None:
            continue
        if not isinstance(headers, dict):
            raise _bad('budget_unavailable', 503)
        betas = []
        for name, value in headers.items():
            if isinstance(name, str) and name.lower() == 'anthropic-beta' and isinstance(value, str):
                betas += [b.strip() for b in value.split(',') if b.strip() in ALLOWED_BETAS]
        kept = {'anthropic-version': '2023-06-01'}
        if betas:
            kept['anthropic-beta'] = ','.join(dict.fromkeys(betas))
        entry['extra_headers'] = kept


def validate_messages(data, key_hash, customer_id=None):
    """Validate/normalize in place. Returns the micro-USD worst case to reserve."""
    model = data.get('model')
    spec = MESSAGES_MODELS.get(model) if isinstance(model, str) else None
    if spec is None:
        raise _bad('Model not available on /v1/messages')
    _client_body(data)
    stream = data.get('stream', False)
    if type(stream) is not bool:
        raise _bad('Invalid stream')
    if data.get('speed') not in (None, 'standard'):
        raise _bad('Fast mode is not supported')
    if data.get('service_tier') not in (None, 'standard_only'):
        raise _bad('Only standard service tier is supported')
    if data.get('diagnostics') is not None:
        diag = data['diagnostics']
        if not isinstance(diag, dict) or set(diag) - {'previous_message_id'} or not (
                diag.get('previous_message_id') is None or (isinstance(diag['previous_message_id'], str)
                                                            and len(diag['previous_message_id']) <= 256)):
            raise _bad('Invalid diagnostics')
    max_tokens = data.get('max_tokens')
    if type(max_tokens) is not int or max_tokens < 1:
        raise _bad('max_tokens is required')
    max_tokens = min(max_tokens, MAX_OUTPUT_CAP)
    for name in ('temperature', 'top_p'):
        if data.get(name) is not None and (type(data[name]) not in (int, float) or not 0 <= data[name] <= 1):
            raise _bad('Invalid ' + name)
    if data.get('top_k') is not None and (type(data['top_k']) is not int or data['top_k'] < 0):
        raise _bad('Invalid top_k')
    stops = data.get('stop_sequences')
    if stops is not None and (not isinstance(stops, list) or len(stops) > 16
                              or any(not isinstance(s, str) or not s or len(s) > 256 for s in stops)):
        raise _bad('Invalid stop_sequences')
    walk = _Walk()
    walk.ttls.add(_cache_ttl(data.get('cache_control'), 'request'))
    _system(data.get('system'), walk)
    _messages(data.get('messages'), walk)
    tool_count = _tools(data.get('tools'), walk)
    _tool_choice(data.get('tool_choice'), {t['name'] for t in data.get('tools') or []})
    _thinking(data.get('thinking'))
    if (data.get('thinking') or {}).get('type') == 'enabled' and data['thinking']['budget_tokens'] >= max_tokens:
        data['thinking']['budget_tokens'] = max(1024, max_tokens - 1)  # after clamping max_tokens
        if data['thinking']['budget_tokens'] >= max_tokens:
            raise _bad('max_tokens too small for thinking')
    _output_config(data.get('output_config'))
    _context_management(data.get('context_management'))
    filter_betas(data)

    data['max_tokens'] = max_tokens
    data['service_tier'] = 'standard_only'  # never priority capacity (different, committed pricing)
    data.pop('speed', None)
    data.pop('diagnostics', None)
    # Abuse attribution per customer (Anthropic's metadata.user_id), replacing the client's device/session JSON.
    data['metadata'] = {'user_id': scoped_value(customer_scope(key_hash, customer_id), 'anthropic-user')}

    fmt = (data.get('output_config') or {}).get('format')
    size = sum(_json_bytes(data.get(k)) for k in ('system', 'messages', 'tools', 'tool_choice') if data.get(k) is not None)
    size += _json_bytes(fmt) if fmt is not None else 0
    size += sum(_json_bytes(s) for s in stops or [])
    if size > spec['max_request_bytes']:
        raise _bad('Request context too large; compact the conversation', 413)
    bound = (size + MESSAGE_OVERHEAD_TOKENS * len(data['messages']) + TOOL_OVERHEAD_TOKENS * tool_count
             + REQUEST_OVERHEAD_TOKENS)
    prices = spec['high_tier'] if spec['high_tier'] and bound > HAIKU_TIER_TOKENS else spec
    input_rate = prices['write1h_micro'] if '1h' in walk.ttls else prices['write5_micro']
    input_rate = max(input_rate, prices['input_micro'])
    cost = math.ceil((bound * input_rate + max_tokens * prices['output_micro']) * GEO_MULTIPLIER)
    if cost > spec['max_reservation_micro']:
        raise _bad('Request exceeds the per-request cost limit; compact the conversation', 413)
    return cost


def _field(obj, name):
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def _count(value):
    return value if type(value) is int and value >= 0 else None


def actual_cost_micro(model, usage):
    """Actual cost from Anthropic Messages usage, or None when usage cannot be trusted (keep the reservation)."""
    spec = MESSAGES_MODELS.get(model)
    if spec is None or usage is None:
        return None
    if hasattr(usage, 'model_dump'):
        usage = usage.model_dump()
    if not isinstance(usage, dict):
        return None
    def zero_if_null(v):
        return 0 if v is None else _count(v)  # only a missing/null count means 0; False/''/0.0 are untrusted
    uncached, out = _count(usage.get('input_tokens')), _count(usage.get('output_tokens'))
    read = zero_if_null(usage.get('cache_read_input_tokens'))
    written = zero_if_null(usage.get('cache_creation_input_tokens'))
    if uncached is None or out is None or read is None or written is None or uncached + read + written < 1:
        return None
    if usage.get('service_tier') not in (None, 'standard') or usage.get('speed') not in (None, 'standard'):
        return None  # priority / fast processing: unknown price
    tools = usage.get('server_tool_use')
    if tools is not None:
        if hasattr(tools, 'model_dump'):
            tools = tools.model_dump()
        if not isinstance(tools, dict) or any(not (type(v) is int and v == 0) for v in tools.values()):
            return None  # server tools are never admitted; any use (or an unreadable count) is unexplained
    breakdown = usage.get('cache_creation')
    if hasattr(breakdown, 'model_dump'):
        breakdown = breakdown.model_dump()
    if breakdown is None:
        w5, w1h = 0, written  # no TTL split: price every write at the 1-hour rate (never under-charge)
    else:
        if not isinstance(breakdown, dict) or set(breakdown) - {'ephemeral_5m_input_tokens', 'ephemeral_1h_input_tokens'}:
            return None  # unknown TTL category
        w5 = zero_if_null(breakdown.get('ephemeral_5m_input_tokens'))
        w1h = zero_if_null(breakdown.get('ephemeral_1h_input_tokens'))
        if w5 is None or w1h is None or w5 + w1h != written:
            return None
    prompt = uncached + read + written
    prices = spec['high_tier'] if spec['high_tier'] and prompt > HAIKU_TIER_TOKENS else spec
    cost = (uncached * prices['input_micro'] + read * prices['read_micro'] + w5 * prices['write5_micro']
            + w1h * prices['write1h_micro'] + out * prices['output_micro'])
    if usage.get('inference_geo') != 'global':
        cost *= GEO_MULTIPLIER  # "us" (or unreported): the 1.1x data-residency price
    return math.ceil(cost)


class StreamUsage:
    """Accumulates Anthropic SSE frames (bytes chunks from pinned LiteLLM) into the final usage.

    message_start carries the full usage (input, cache, tier, geo) with a provisional output count; message_delta
    carries cumulative counts (and may update any usage field). Settlement needs both plus message_stop, no error
    event, no corrupt frame and nothing but pings after the stop; see settled_usage()."""
    MAX_BUFFER = 1_000_000

    DELTA_FIELDS = ('input_tokens', 'output_tokens', 'cache_read_input_tokens', 'cache_creation_input_tokens',
                    'cache_creation', 'server_tool_use', 'service_tier', 'inference_geo', 'speed')

    def __init__(self):
        self.buffer = b''
        self.usage = None
        self.stopped = False
        self.failed = False
        self.delta = False  # a message_delta with a valid cumulative output_tokens arrived

    def feed(self, chunk):
        if self.failed:
            return
        if not isinstance(chunk, (bytes, bytearray)):
            self.failed = True  # unexpected shape: never settle from it
            return
        self.buffer = (self.buffer + bytes(chunk)).replace(b'\r\n', b'\n')  # CRLF may straddle two chunks
        while b'\n\n' in self.buffer and not self.failed:
            frame, self.buffer = self.buffer.split(b'\n\n', 1)
            self._frame(frame)
        if self.failed:
            self.buffer = b''
        if len(self.buffer) > self.MAX_BUFFER:
            self.failed = True
            self.buffer = b''

    def _frame(self, frame):
        lines = frame.split(b'\n')
        if any(line.startswith(b'event:') and line[6:].strip() == b'error' for line in lines):
            self.failed = True
            return
        data = [line[5:].lstrip() for line in lines if line.startswith(b'data:')]
        if not data:
            return  # comment-only keep-alive frame (":" lines) or an event name without data
        try:
            event = json.loads(b'\n'.join(data))
        except ValueError:
            self.failed = True  # a corrupt or truncated frame may be the one carrying usage or an error
            return
        kind = event.get('type') if isinstance(event, dict) else None
        if kind == 'error' or (self.stopped and kind != 'ping'):
            self.failed = True
            return
        if kind == 'message_start':
            usage = _field(event.get('message'), 'usage')
            if self.usage is not None or not isinstance(usage, dict):
                self.failed = True
                return
            self.usage = dict(usage)
        elif kind == 'message_delta':
            usage = event.get('usage')
            if self.usage is None or not isinstance(usage, dict) or _count(usage.get('output_tokens')) is None:
                self.failed = True
                return
            if usage.get('cache_creation_input_tokens') is not None and usage.get('cache_creation') is None:
                self.usage.pop('cache_creation', None)  # a stale TTL split must not price new writes (-> 1h rate)
            for name in self.DELTA_FIELDS:
                if usage.get(name) is not None:
                    self.usage[name] = usage[name]  # cumulative values replace the running ones
            self.delta = True
        elif kind == 'message_stop':
            self.stopped = True

    def settled_usage(self):
        """Final usage only after message_start, >=1 message_delta (final output count) and message_stop."""
        tail = [l for l in self.buffer.split(b'\n') if l.strip() and not l.startswith(b':')]
        ok = self.stopped and self.delta and not self.failed and self.usage is not None and not tail
        return self.usage if ok else None


def moderation_texts(data):
    """All client-controlled text Claude will read, as ONE stream in prompt order: system, tool definitions
    (incl. schema property names), tool_choice, output format schema, stop sequences, then every message block
    (text, tool_use name/input incl. keys, tool results, visible thinking text, tool references). Thinking
    signatures and redacted thinking are Anthropic-signed ciphertext (verified upstream), not client prose."""
    out = []

    def strings(value, keys):
        if isinstance(value, str):
            if value.strip():
                out.append(value)
        elif isinstance(value, list):
            for v in value:
                strings(v, keys)
        elif isinstance(value, dict):
            for k, v in value.items():
                if keys:
                    out.append(str(k))
                strings(v, keys)

    def block(b):
        if isinstance(b, str):
            strings(b, False)
            return
        kind = b.get('type')
        if kind == 'text':
            strings(b.get('text'), False)
        elif kind == 'tool_use':
            strings(b.get('id'), False)
            strings(b.get('name'), False)
            strings(b.get('input'), True)
        elif kind == 'tool_result':
            strings(b.get('tool_use_id'), False)
            content = b.get('content')
            for part in content if isinstance(content, list) else [content]:
                if isinstance(part, dict):
                    strings(part.get('text') if part.get('type') == 'text' else part.get('tool_name'), False)
                else:
                    strings(part, False)
        elif kind == 'thinking':
            strings(b.get('thinking'), False)

    system = data.get('system')
    for b in system if isinstance(system, list) else [system]:
        if b is not None:
            block(b)
    strings(data.get('tools'), True)
    strings(data.get('tool_choice'), True)
    strings((data.get('output_config') or {}).get('format'), True)
    strings(data.get('stop_sequences'), False)
    for edit in (data.get('context_management') or {}).get('edits') or []:
        strings(edit.get('exclude_tools'), False)
    for message in data.get('messages') or []:
        strings((message.get('output_config') or {}).get('format'), True)
        content = message.get('content')
        for b in content if isinstance(content, list) else [content]:
            if b is not None:
                block(b)
    joined = '\n'.join(out)
    return [joined] if joined.strip() else []
