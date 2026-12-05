"""Text-only pre-call moderation, independent of LiteLLM. Never logs content."""
import asyncio
import hashlib
import os
from collections import OrderedDict

import httpx
from fastapi import HTTPException


CHUNK_CHARS = 8000
CHUNK_OVERLAP = 400  # text split across a chunk boundary is still seen whole by one chunk
BATCH_CHUNKS = 2  # <= 16000 characters per moderation call
MAX_BATCHES = 80
MAX_RESPONSES_TEXT_CHARS = 1_200_000
CACHE_ENTRIES = 50_000


def extract_text(data, call_type="completion"):
    """Reject unsupported input rather than silently omitting content."""
    invalid = HTTPException(400, "Only text chat completions are supported")
    if call_type not in {"completion", "acompletion"} or not isinstance(data, dict):
        raise invalid
    forbidden = {
        "tools", "tool_choice", "tool_calls", "functions", "function_call",
        "audio", "input_audio", "modalities", "input", "prompt", "images",
        "image", "file", "files", "attachments", "extra_body", "prediction",
        "response_format",
    }
    if forbidden.intersection(data):
        raise invalid
    messages = data.get("messages")
    if not isinstance(messages, list) or not messages:
        raise invalid
    parts = []
    for message in messages:
        if not isinstance(message, dict) or set(message) - {"role", "content"}:
            raise invalid
        if message.get("role") not in {"system", "user", "assistant", "developer"}:
            raise invalid
        content = message.get("content")
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list) and content:
            for block in content:
                if not isinstance(block, dict) or set(block) != {"type", "text"} or block["type"] != "text" or not isinstance(block["text"], str):
                    raise invalid
                parts.append(block["text"])
        else:
            raise invalid
    text = "\n".join(parts)
    if not text.strip():
        raise invalid
    if len(text) > 20000:
        raise HTTPException(400, "Text input exceeds 20000 characters")
    return text


class ModerationService:
    def __init__(self, *, transport=None):
        self.transport = transport
        self._client = None
        self._client_loop = None
        self.clean_cache = OrderedDict()  # sha256(chunk) -> clean; never stores text
        self.mode = os.environ.get("MODERATION_MODE", "sandbox")
        self.headers = {}
        if self.mode == "openai":
            self.api_base = os.environ.get("MODERATION_API_BASE", "https://api.openai.com/v1")
            # Never publish this credential under LiteLLM/OpenAI's default key name.
            # Only this service may use it, at the fixed moderation endpoint below.
            key = os.environ.get("COMPLIANCE_MODERATION_OPENAI_KEY", "")
            if self.api_base != "https://api.openai.com/v1" or not key.strip():
                raise ValueError("OpenAI moderation requires official API base and COMPLIANCE_MODERATION_OPENAI_KEY")
            self.headers = {"Authorization": "Bearer " + key}
        elif self.mode == "sandbox":
            self.api_base = os.environ.get("MODERATION_API_BASE", "http://sandbox-provider:8080/v1")
            url = httpx.URL(self.api_base)
            if url.scheme not in {"http", "https"} or url.host not in {"sandbox-provider", "localhost", "127.0.0.1", "::1"} or url.userinfo or url.query or url.fragment or url.path != "/v1":
                raise ValueError("Sandbox moderation requires a local provider /v1 URL")
        else:
            raise ValueError("MODERATION_MODE must be sandbox or openai")

    async def validate_texts(self, texts, scope=''):
        """Moderate many texts (Responses API). Chunks are moderated once and clean
        verdicts are cached by SHA-256, so repeated agent context costs no new calls."""
        chunks = []
        for text in texts:
            if not isinstance(text, str):
                raise HTTPException(400, "Only text input is supported")
            step = CHUNK_CHARS - CHUNK_OVERLAP
            for start in range(0, max(len(text) - CHUNK_OVERLAP, 1), step):
                chunks.append(text[start:start + CHUNK_CHARS])
        if not chunks:
            raise HTTPException(400, "Text input is required")
        if sum(len(c) for c in chunks) > MAX_RESPONSES_TEXT_CHARS:
            raise HTTPException(413, "Text input too large; compact the conversation")
        pending, seen = [], set()
        for chunk in chunks:
            # Verdict cache is scoped per customer key (no cross-customer timing side channel).
            digest = hashlib.sha256((scope + "\0" + chunk).encode("utf-8", "surrogatepass")).digest()
            if digest in self.clean_cache or digest in seen or not chunk.strip():
                if digest in self.clean_cache:
                    self.clean_cache.move_to_end(digest)
                continue
            seen.add(digest)
            pending.append((digest, chunk))
        batches, current, size = [], [], 0
        for entry in pending:  # pack by characters (<= CHUNK_CHARS * BATCH_CHUNKS per call)
            if current and (size + len(entry[1]) > CHUNK_CHARS * BATCH_CHUNKS or len(current) >= 32):
                batches.append(current)
                current, size = [], 0
            current.append(entry)
            size += len(entry[1])
        if current:
            batches.append(current)
        if len(batches) > MAX_BATCHES:
            raise HTTPException(413, "Too much new text in one request")
        semaphore = asyncio.Semaphore(4)

        async def run(batch):
            async with semaphore:
                await self._moderate([chunk for _, chunk in batch])
        await asyncio.gather(*(run(batch) for batch in batches))
        for digest, _ in pending:
            self.clean_cache[digest] = True
        while len(self.clean_cache) > CACHE_ENTRIES:
            self.clean_cache.popitem(last=False)
        return len(batches)

    async def validate(self, data, call_type="completion"):
        text = extract_text(data, call_type)
        await self._moderate(text)

    def _http_client(self):
        loop = asyncio.get_running_loop()
        old, old_loop = self._client, self._client_loop
        if old is not None and not old.is_closed and old_loop is loop:
            return old
        if old is not None and not old.is_closed and old_loop is not None and not old_loop.is_closed():
            try:
                old_loop.call_soon_threadsafe(lambda c=old: asyncio.ensure_future(c.aclose()))
            except RuntimeError:
                pass
        self._client = httpx.AsyncClient(
            transport=self.transport, timeout=5.0, follow_redirects=False, trust_env=False
        )
        self._client_loop = loop
        return self._client

    async def _moderate(self, text):
        try:
            response = await self._http_client().post(
                self.api_base + "/moderations", headers=self.headers, json={"model": "omni-moderation-latest", "input": text}
            )
            response.raise_for_status()
            body = response.json()
            results = body.get("results") if isinstance(body, dict) else None
            if not isinstance(results, list) or not results:
                raise ValueError("Invalid moderation response")
            if isinstance(text, list) and len(results) != len(text):
                raise ValueError("Moderation result count mismatch")
            blocked = False
            for result in results:
                if not isinstance(result, dict) or type(result.get("flagged")) is not bool:
                    raise ValueError("Invalid moderation verdict")
                categories = result.get("categories")
                if not isinstance(categories, dict) or not categories or any(type(value) is not bool for value in categories.values()):
                    raise ValueError("Invalid moderation categories")
                blocked = blocked or result["flagged"] or any(categories.values())
        except (httpx.HTTPError, ValueError, TypeError):
            raise HTTPException(503, "Moderation unavailable; request rejected") from None
        if blocked:
            raise HTTPException(403, "Content rejected by moderation policy")
