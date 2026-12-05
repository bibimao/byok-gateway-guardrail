# BYOK Gateway Guardrail

Fail-closed pre-flight admission, worst-case cost reservation, content moderation, and per-tenant BYOK (Bring Your Own Key) encryption middleware for LiteLLM proxies.

Extracted from the core safety and accounting engine powering [Lukaitec](https://lukaitec.com).

## Why This Exists

Standard proxy spend limits often react *after* an expensive LLM call or long stream finishes—leaving teams exposed to concurrent burst overruns, unpriced parameters (like reasoning/thinking tokens or cache writes), and cross-tenant credential leaks.

This library enforces **fail-closed admission before any upstream request is sent**:

- **Worst-Case Pre-Flight Cost Bounding (`admission.py`, `responses_admission.py`, `messages_admission.py`)**  
  Bounds maximum input tokens conservatively from UTF-8 byte length plus per-message/tool overheads, caps output via `max_tokens`, and rejects unallowlisted pricing-altering parameters. Supports OpenAI Chat Completions, OpenAI `/v1/responses`, and Anthropic `/v1/messages`.
- **Atomic PostgreSQL Micro-USD Ledger (`budget.py`)**  
  Maintains a `BIGINT` micro-USD ledger synchronized with LiteLLM's token budget lock. Reserves the worst-case bound atomically before the call and settles down to exact provider usage **at most once** upon completion. Incomplete streams, timeouts, and disconnects retain the reservation.
- **LiteLLM `CustomGuardrail` Adapter (`guardrail.py`)**  
  Hooks into LiteLLM `pre_call`, `success`, and failure paths to handle streaming usage settlement and safe refunds when an upstream provider explicitly rejects a request before producing output.
- **Zero-Content-Logging Text Moderation (`moderation.py`)**  
  Overlapping-chunk text moderation with bounded LRU caching—never logs prompt payloads and fails closed (`503`) if moderation is unavailable.
- **Tenant-Isolated BYOK Key Store (`upstream_keys.py`)**  
  AES-256-GCM encryption at rest with AAD bound to `(version, tenant_id, provider)` so ciphertexts cannot be transplanted across tenants or providers.

## Architecture Overview

```text
Client Request (/v1/chat/completions | /v1/responses | /v1/messages)
  │
  ▼
[1. Protocol & Parameter Allowlist] ──► 400 on unsupported / unpriced options
  │
  ▼
[2. Pre-Call Text Moderation]       ──► 403 policy / 503 fail-closed
  │
  ▼
[3. Worst-Case Cost Bound & Reserve]──► 402 if balance < worst-case bound
  │
  ▼
[4. Tenant BYOK Key Decryption]     ──► Inject per-tenant upstream key in memory
  │
  ▼
[5. Upstream Model Call & Settle]   ──► Settle micro-USD ledger once on actual usage
```

## Running Tests

The unit and policy test suite runs completely offline using stubbed LiteLLM and moderation hooks:

```bash
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\activate on Windows
pip install -r requirements.txt -r requirements-dev.txt
pytest -q
```

## Roadmap

- [ ] Native **xAI / Grok** provider routing, pricing specs, and Grok Build / Responses parity
- [ ] Configurable worst-case token multipliers for reasoning-heavy agent loops

## License

MIT
