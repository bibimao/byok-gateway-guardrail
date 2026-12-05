"""Minimal LiteLLM adapter. Requires the real LiteLLM runtime, not a stub.

Configure mode: pre_call and default_on: true. The core raises FastAPI
HTTPException (400 unsupported, 403 policy, 503 moderation unavailable).
Real-model reservations are settled to provider usage after success only:
chat and non-streaming Responses in the success hook, streaming Responses when
the terminal response.completed / response.incomplete event carries usage,
streaming BYOK chat from the final usage chunk once the stream has ended,
/v1/messages (Claude Code) from the Anthropic usage (streams: message_start + message_delta, after message_stop).
A stream that ends without usage (client disconnect, upstream error) keeps the
full worst-case reservation. Settlement is exactly-once in budget.settle.

Refund (settle to 0) happens only when the provider explicitly REJECTED the call before any output
(see refundable_failure): providers do not bill rejected requests. Only reservations this process
created in admission and that have not produced output yet are eligible (ADMITTED); timeouts,
disconnects, mid-stream failures, content-policy blocks and 5xx other than 503 keep the reservation
(exception: Anthropic's 529 overloaded, proven by the provider's HTTP 529 response; see _anthropic_overloaded).
"""
import asyncio
import logging
import re
import time
from collections import OrderedDict

from litellm.integrations.custom_guardrail import CustomGuardrail

from moderation import ModerationService
from admission import (admit, actual_cost_micro, actual_stream_cost_micro, tenant_context, RESERVATION_FIELD,
                       REAL_MODELS, PROVIDER_MODELS, FINISH_REASONS, ADMITTED_AT_FIELD, deepseek_offpeak)
import responses_admission as ra
import messages_admission as ma
from budget import reserve, reserve_real, settle
from upstream_keys import STORE

TERMINAL_EVENTS = {'response.completed', 'response.incomplete'}

# Provider error bodies can quote the request (Gemini echoes invalid values, OpenAI echoes tool schemas), and
# LiteLLM logs them with tracebacks. In this process every LiteLLM / uvicorn log record is reduced to its logger,
# level, exception type and call id. Records from child loggers are caught at the root handlers they reach.
_LOG_NAMES = ('LiteLLM', 'LiteLLM Proxy', 'LiteLLM Router', 'litellm', 'uvicorn', 'uvicorn.error', 'uvicorn.access')
_CALL_ID = re.compile(r'litellm_call_id=([0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12})\b')
_SAFE_KINDS = frozenset({'BadRequestError','ProxyException','Timeout','RateLimitError','InternalServerError',
                         'HTTPException','AuthenticationError','PermissionDeniedError','ServiceUnavailableError'})
_LITELLM_EXC = re.compile(r'\blitellm\.(?:exceptions\.)?([A-Z][A-Za-z]{2,60})\b')


class ContentFreeLogFilter(logging.Filter):
    def filter(self, record):
        if getattr(record, 'cg_content_free', False):
            return True
        try:
            text = record.getMessage()
        except Exception:
            text = ''
        exc = record.exc_info[1] if record.exc_info else None
        found = _LITELLM_EXC.search(text)
        kind = type(exc).__name__ if exc is not None else (found.group(1) if found else 'event')
        kind = kind if kind in _SAFE_KINDS else 'event'
        call = _CALL_ID.search(text)
        record.msg = f'{kind}' + (f' call_id={call.group(1)}' if call else '') + ' (details withheld: may quote content)'
        record.args = None
        record.exc_info = record.exc_text = record.stack_info = None
        record.cg_content_free = True
        return True


def install_log_redaction():
    shared = next((f for f in logging.getLogger('LiteLLM Proxy').filters if isinstance(f, ContentFreeLogFilter)),
                  None) or ContentFreeLogFilter()
    loggers = [logging.getLogger(name) for name in _LOG_NAMES] + [logging.getLogger()]
    for target in loggers[:-1] + [h for logger in loggers for h in logger.handlers]:
        if not any(isinstance(f, ContentFreeLogFilter) for f in target.filters):
            target.addFilter(shared)


install_log_redaction()

# Provider rejections that are not billed (no output was produced). All of these must hold:
# a litellm/openai exception of one of REFUND_CLASSES (or the raw provider BaseLLMException the proxy passes
# for a lazy stream), an allow-listed status, nothing timeout/connection/decoding/policy anywhere in the chain,
# and direct evidence: an httpx HTTPStatusError in the chain whose provider response has that same status.
# Sole 5xx exception besides 503: Anthropic 529 overloaded (_anthropic_overloaded).
REFUND_CLASSES = {'RateLimitError', 'ServiceUnavailableError', 'AuthenticationError', 'PermissionDeniedError',
                  'NotFoundError', 'BadRequestError', 'UnprocessableEntityError', 'ContextWindowExceededError',
                  'PaymentRequiredError', 'BaseLLMException'}
NEVER_REFUND_CLASSES = {
    'ContentPolicyViolationError', 'RejectedRequestError', 'InternalServerError', 'BadGatewayError',
    'APIResponseValidationError', 'JSONSchemaValidationError', 'JSONDecodeError',
    'Timeout', 'APITimeoutError', 'TotalTimeoutExpired', 'TimeoutError', 'CancelledError',
    'APIConnectionError', 'ConnectionError',
    'TimeoutException', 'TransportError', 'DecodingError', 'StreamError',  # httpx (HTTPStatusError is separate)
    'ServerDisconnectedError', 'ClientConnectionError', 'ClientPayloadError', 'ServerTimeoutError',  # aiohttp
}
REFUND_STATUS = {400, 401, 402, 403, 404, 413, 422, 429, 503}
MAX_CHAIN = 32
MAX_ADMITTED = 100_000
ADMITTED = OrderedDict()  # reservation id -> key identity, for calls that have not produced output yet


def _exception_chain(exc):
    """(nodes, complete): breadth-first over __cause__, __context__ and LiteLLM's original_exception."""
    nodes, queue = [], [exc]
    while queue:
        e = queue.pop(0)
        if not isinstance(e, BaseException) or any(e is n for n in nodes):
            continue
        if len(nodes) >= MAX_CHAIN:
            return nodes, False
        nodes.append(e)
        queue.extend((e.__cause__, e.__context__, getattr(e, 'original_exception', None)))
    return nodes, True


def _names(e):
    return {cls.__name__ for cls in type(e).__mro__}


def _provider_http_status(e):
    """Status of the provider's HTTP error response if e is an httpx HTTPStatusError carrying one."""
    if not any(cls.__name__ == 'HTTPStatusError' and cls.__module__.split('.')[0] == 'httpx' for cls in type(e).__mro__):
        return None
    response = getattr(e, 'response', None)
    status = getattr(response, 'status_code', None)
    return status if type(response).__module__.split('.')[0] == 'httpx' and type(status) is int else None


ANTHROPIC_OVERLOADED = 529  # Anthropic's "overloaded" HTTP status; failed requests are not billed


def _anthropic_overloaded(head):
    """LiteLLM maps Anthropic 500/529 to InternalServerError with status_code fixed at 500 and the provider's status
    in provider_status_code (it also synthesizes 529 for a >=500 response whose body says overloaded, so the real
    HTTP status must still be proven by the httpx evidence)."""
    return (type(head).__module__.split('.')[0] == 'litellm' and type(head).__name__ == 'InternalServerError'
            and getattr(head, 'llm_provider', None) == 'anthropic'
            and type(provider_status := getattr(head, 'provider_status_code', None)) is int
            and provider_status == ANTHROPIC_OVERLOADED)


def refundable_failure(exc):
    """True only for an explicit provider rejection (non-2xx HTTP response, no output) that is not billed."""
    chain, complete = _exception_chain(exc)
    if not chain or not complete:
        return False
    head = chain[0]
    overloaded = _anthropic_overloaded(head)
    head_names = _names(head) - ({'InternalServerError'} if overloaded else set())
    if head_names & NEVER_REFUND_CLASSES or any(_names(e) & NEVER_REFUND_CLASSES for e in chain[1:]):
        return False
    if type(head).__module__.split('.')[0] not in ('litellm', 'openai') or not (head_names & REFUND_CLASSES
                                                                               or overloaded):
        return False
    for e in chain:
        if 'MidStreamFallbackError' in _names(e) and (
                getattr(e, 'is_pre_first_chunk', None) is not True or getattr(e, 'generated_content', None) != ''
                or getattr(e, 'emitted_disqualifying_content', None) is not False):
            # Lazy streams (Gemini) raise the provider's HTTP error on first read wrapped like this, wherever it
            # sits in the chain. Only a failure before the first chunk with nothing generated can be a rejection.
            return False
    status = ANTHROPIC_OVERLOADED if overloaded else getattr(head, 'status_code', None)
    if type(status) is not int or not (status in REFUND_STATUS or overloaded):
        return False
    evidence = {_provider_http_status(e) for e in chain[1:]} - {None}
    return evidence == {status}  # present and unanimous; conflicting provider statuses fail closed


def admitted_reservation(data):
    """The server-set reservation id of an admitted real-model call (chat, Responses or Messages), or None."""
    if not isinstance(data, dict):
        return None
    reservation = _responses_reservation(data)
    if reservation is None:
        reservation = _messages_reservation(data)
    if reservation is None and isinstance(data.get('model'), str) and data['model'] in REAL_MODELS:
        metadata = data.get('metadata')
        reservation = metadata.get(RESERVATION_FIELD) if isinstance(metadata, dict) else None
    return reservation if isinstance(reservation, str) and reservation else None


def remember_admitted(reservation, identity):
    ADMITTED[reservation] = identity
    while len(ADMITTED) > MAX_ADMITTED:
        ADMITTED.popitem(last=False)  # forgetting only removes refund eligibility (fail closed)


def forget_admitted(data):
    reservation = admitted_reservation(data)
    if reservation is not None:
        ADMITTED.pop(reservation, None)


async def refund_failure(data, identity, exc, settle_fn=settle):
    """Settle the reservation to 0 if this process admitted it, it produced no output and the provider
    rejected it. One attempt; anything else keeps the full worst-case reservation."""
    reservation = admitted_reservation(data)
    if reservation is None or ADMITTED.get(reservation) != identity:
        return False
    ADMITTED.pop(reservation, None)
    if not refundable_failure(exc):
        return False
    return await asyncio.to_thread(settle_fn, reservation, identity, 0)


def _now():
    return time.time()


def _offpeak(data):
    """DeepSeek off-peak settlement applies only from the server-set admission time to now (see admission)."""
    metadata = data.get('metadata') if isinstance(data, dict) else None
    admitted_at = metadata.get(ADMITTED_AT_FIELD) if isinstance(metadata, dict) else None
    return deepseek_offpeak(admitted_at, _now())


async def settle_response(data, identity, response, settle_fn=settle):
    metadata = data.get('metadata') if isinstance(data, dict) else None
    reservation = metadata.get(RESERVATION_FIELD) if isinstance(metadata, dict) else None
    model = data.get('model') if isinstance(data, dict) else None
    if not isinstance(reservation, str) or not reservation or not isinstance(model, str) or model not in REAL_MODELS:
        return False
    usage = getattr(response, 'usage', None)
    if usage is None and isinstance(response, dict):
        usage = response.get('usage')
    actual = actual_cost_micro(model, usage, offpeak=_offpeak(data))
    if actual is None:
        return False  # keep the full worst-case reservation
    return await asyncio.to_thread(settle_fn, reservation, identity, actual)


def _responses_reservation(data):
    if not isinstance(data, dict) or not isinstance(data.get('model'), str) or data['model'] not in ra.RESPONSES_MODELS:
        return None
    metadata = data.get(ra.METADATA_FIELD)
    reservation = metadata.get(ra.RESERVATION_FIELD) if isinstance(metadata, dict) else None
    return reservation if isinstance(reservation, str) and reservation else None


def _messages_reservation(data):
    """Reservation of an admitted /v1/messages call: model in MESSAGES_MODELS, id inside litellm_metadata."""
    if not isinstance(data, dict) or not isinstance(data.get('model'), str) or data['model'] not in ma.MESSAGES_MODELS:
        return None
    metadata = data.get(ma.METADATA_FIELD)
    if not isinstance(metadata, dict) or metadata.get(ma.ROUTE_FIELD) != ma.ROUTE:
        return None
    reservation = metadata.get(ma.RESERVATION_FIELD)
    return reservation if isinstance(reservation, str) and reservation else None


async def settle_messages(data, identity, usage, settle_fn=settle):
    """Settle one /v1/messages reservation from Anthropic usage (non-stream body or accumulated stream)."""
    reservation = _messages_reservation(data)
    actual = ma.actual_cost_micro(data['model'], usage) if reservation else None
    if actual is None:
        return False  # keep the full worst-case reservation
    return await asyncio.to_thread(settle_fn, reservation, identity, actual)


def _get(obj, name):
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def _usage(obj):
    usage = _get(obj, 'usage')
    if usage is not None and hasattr(usage, 'model_dump'):
        usage = usage.model_dump()
    return usage


async def settle_responses(data, identity, response_obj, settle_fn=settle):
    """Settle one Responses reservation from a final response object."""
    reservation = _responses_reservation(data)
    if reservation is None or response_obj is None:
        return False
    actual = ra.actual_cost_micro(data['model'], _usage(response_obj), _get(response_obj, 'service_tier'))
    if actual is None:
        return False  # keep the full worst-case reservation
    return await asyncio.to_thread(settle_fn, reservation, identity, actual)


def event_type(chunk):
    kind = _get(chunk, 'type')
    return getattr(kind, 'value', kind)


def _chat_stream_reservation(data):
    if (not isinstance(data, dict) or not isinstance(data.get('model'), str) or data['model'] not in PROVIDER_MODELS
            or data.get('stream') is not True):
        return None
    metadata = data.get('metadata')
    reservation = metadata.get(RESERVATION_FIELD) if isinstance(metadata, dict) else None
    return reservation if isinstance(reservation, str) and reservation else None


def chat_stream_progress(chunk, last_usage, finished):
    """(usage, finished) after one streamed chat chunk. Usage counts only from the chunk carrying a standard
    finish_reason onwards: running usage sent earlier (Gemini, Anthropic) must never become the settlement."""
    for choice in _get(chunk, 'choices') or []:
        reason = _get(choice, 'finish_reason')
        if isinstance(reason, str) and reason in FINISH_REASONS:
            finished = True
    usage = _get(chunk, 'usage') if finished else None
    return (usage if usage is not None else last_usage), finished


async def settle_chat_stream(data, identity, usage, settle_fn=settle):
    """Settle a streamed BYOK chat call from its final usage chunk (see admission.actual_stream_cost_micro)."""
    reservation = _chat_stream_reservation(data)
    actual = actual_stream_cost_micro(data['model'], usage, offpeak=_offpeak(data)) if reservation else None
    if actual is None:
        return False  # keep the full worst-case reservation
    return await asyncio.to_thread(settle_fn, reservation, identity, actual)


class ModerationGuardrail(CustomGuardrail):
    use_native_lifecycle_hooks = True

    def __init__(self, **kwargs):
        kwargs["default_on"] = True
        super().__init__(**kwargs)
        self.moderation = ModerationService()

    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        customer_id, credential = await tenant_context(user_api_key_dict, STORE)
        out = await admit(data, call_type, user_api_key_dict.api_key, self.moderation.validate,
                          reserve, reserve_real, self.moderation.validate_texts,
                          customer_id=customer_id, credential=credential)
        reservation = admitted_reservation(out)  # server-set: admit overwrites any client value
        if reservation is not None:
            remember_admitted(reservation, user_api_key_dict.api_key)
        return out

    async def async_post_call_failure_hook(self, request_data, original_exception, user_api_key_dict,
                                           traceback_str=None):
        try:
            await refund_failure(request_data, user_api_key_dict.api_key, original_exception)
        except Exception:
            pass  # a failed refund keeps the reservation (fail closed)
        return None

    async def async_post_call_success_hook(self, data, user_api_key_dict, response):
        forget_admitted(data)  # the provider answered: never refundable
        try:
            if _responses_reservation(data) is not None:
                await settle_responses(data, user_api_key_dict.api_key, response)
            elif _messages_reservation(data) is not None:
                if data.get('stream') is not True:  # streamed messages settle only in the iterator hook
                    await settle_messages(data, user_api_key_dict.api_key, _usage(response))
            elif _chat_stream_reservation(data) is None:  # streamed chat settles only in the iterator hook
                await settle_response(data, user_api_key_dict.api_key, response)
        except Exception:
            pass  # settlement failure keeps the reservation (fail closed)
        return response

    async def async_post_call_streaming_iterator_hook(self, user_api_key_dict, response, request_data):
        tracked = _responses_reservation(request_data) is not None
        chat_tracked = _chat_stream_reservation(request_data) is not None
        messages_stream = (ma.StreamUsage() if _messages_reservation(request_data) is not None
                           and request_data.get('stream') is True else None)
        settled = False
        last_usage, finished = None, False
        started = False
        async for chunk in response:
            if not started:
                started = True
                forget_admitted(request_data)  # output has started flowing: never refundable
            if tracked and not settled and event_type(chunk) in TERMINAL_EVENTS:
                settled = True  # one attempt only; a failed settlement keeps the reservation
                try:
                    await settle_responses(request_data, user_api_key_dict.api_key, _get(chunk, 'response'))
                except Exception:
                    pass
            if chat_tracked:
                last_usage, finished = chat_stream_progress(chunk, last_usage, finished)
            if messages_stream is not None:
                messages_stream.feed(chunk)
            yield chunk
        forget_admitted(request_data)  # normal end, even with zero chunks: no longer refundable
        # Reached only when the stream ended normally. Settle only after the provider's finish_reason: Gemini and
        # Anthropic send running usage mid-stream, so a clean early EOF must keep the full reservation too.
        if chat_tracked and finished and last_usage is not None:
            try:
                await settle_chat_stream(request_data, user_api_key_dict.api_key, last_usage)
            except Exception:
                pass
        usage = messages_stream.settled_usage() if messages_stream is not None else None
        if usage is not None:  # only after message_stop with no error event; otherwise keep the reservation
            try:
                await settle_messages(request_data, user_api_key_dict.api_key, usage)
            except Exception:
                pass
