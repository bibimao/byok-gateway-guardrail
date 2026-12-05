"""Per-tenant, per-provider upstream API keys (BYOK), AES-256-GCM encrypted at rest in PostgreSQL.

Multi-tenant model (one server, many small teams):
- gateway_tenants(id, name, status): managed by scripts/tenants.py. A member key belongs to exactly one
  tenant through LiteLLM key metadata.tenant_id, which only the operator (master key) can set.
- gateway_upstream_keys(tenant_id, provider): written ONLY by the dashboard through SECURITY DEFINER
  functions (scripts/init_public.sh); the dashboard role never reads ciphertext.
- Read and decrypted ONLY inside the LiteLLM process (guardrail pre-call) for the request's own tenant,
  then injected as the request's api_key. No model has a usable fallback credential in config/env, so a
  tenant without its own key gets 503 and never spends someone else's key.
- AAD = version + tenant + provider: a ciphertext copied to another tenant's or provider's row fails.
- UPSTREAM_KEY_SECRET (>= 32 url-safe chars, from .env) is the key-encryption secret.
- Never logs or returns plaintext or ciphertext; errors are generic codes.
"""
import hashlib
import os
import re
import secrets
import threading
import time

PROVIDERS = {'openai': 'OpenAI', 'anthropic': 'Anthropic (Claude)', 'gemini': 'Google Gemini', 'deepseek': 'DeepSeek'}
VERSION = b'v2'
NONCE_BYTES = 12
MAX_KEY_CHARS = 400
CACHE_SECONDS = 15
KEY_RE = re.compile(r'[\x21-\x7e]{16,%d}' % MAX_KEY_CHARS)  # printable ASCII, no spaces
TENANT_RE = re.compile(r'[a-z0-9][a-z0-9-]{0,31}')


class UpstreamKeyError(Exception):
    """Safe public error code only."""


def valid_tenant(tenant):
    return isinstance(tenant, str) and TENANT_RE.fullmatch(tenant) is not None


def _secret(secret=None):
    value = secret if secret is not None else os.environ.get('UPSTREAM_KEY_SECRET', '')
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_-]{32,}', value):
        raise UpstreamKeyError('upstream_secret_unconfigured')
    return hashlib.sha256(b'cg-upstream-key-v1\0' + value.encode()).digest()


def _aad(tenant, provider):
    return VERSION + b'\0' + tenant.encode() + b'\0' + provider.encode()


def valid_key(provider, plaintext):
    return provider in PROVIDERS and isinstance(plaintext, str) and KEY_RE.fullmatch(plaintext) is not None


def encrypt(tenant, provider, plaintext, secret=None):
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    if not valid_tenant(tenant) or not valid_key(provider, plaintext):
        raise UpstreamKeyError('invalid_upstream_key')
    nonce = secrets.token_bytes(NONCE_BYTES)
    return VERSION + nonce + AESGCM(_secret(secret)).encrypt(nonce, plaintext.encode(), _aad(tenant, provider))


def decrypt(tenant, provider, blob, secret=None):
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    blob = bytes(blob) if isinstance(blob, (bytes, bytearray, memoryview)) else b''
    if (not valid_tenant(tenant) or provider not in PROVIDERS
            or len(blob) < len(VERSION) + NONCE_BYTES + 16 or not blob.startswith(VERSION)):
        raise UpstreamKeyError('upstream_key_unreadable')
    nonce = blob[len(VERSION):len(VERSION) + NONCE_BYTES]
    keys = [_secret(secret)]  # unconfigured secret surfaces as its own error code
    old = os.environ.get('UPSTREAM_KEY_SECRET_OLD', '') if secret is None else ''
    if old:
        keys.append(_secret(old))  # during rotation (tenants.py rotate-upstream-secret) both decrypt
    plaintext = None
    for key in keys:
        try:
            plaintext = AESGCM(key).decrypt(nonce, blob[len(VERSION) + NONCE_BYTES:], _aad(tenant, provider))
            break
        except Exception:
            continue
    if plaintext is None:
        raise UpstreamKeyError('upstream_key_unreadable')
    value = plaintext.decode('ascii', 'replace')
    if not valid_key(provider, value):
        raise UpstreamKeyError('upstream_key_unreadable')
    return value


def last4(plaintext):
    return plaintext[-4:]


SQL_GET = 'SELECT ciphertext FROM public.gateway_upstream_keys WHERE tenant_id = %s AND provider = %s'
SQL_TENANT = 'SELECT status FROM public.gateway_tenants WHERE id = %s'
SQL_TENANT_KEYS = ('SELECT t.status, public.gateway_tenant_plan(t.id), public.gateway_tenant_live_keys(t.id) '
                   'FROM public.gateway_tenants t WHERE t.id = %s')
# With billing (init_public.sh): plan, live member keys and (free plan only) this month's admitted spend, so a team
# above its plan's caps is refused (402).
SQL_TENANT_ACCESS = ('SELECT x.status, x.plan, public.gateway_tenant_live_keys(x.id), '
                     "CASE WHEN x.plan IN ('pro', 'team') THEN 0 ELSE public.gateway_tenant_month_spend(x.id) END "
                     'FROM (SELECT t.id, t.status, public.gateway_tenant_plan(t.id) AS plan '
                     'FROM public.gateway_tenants t WHERE t.id = %s) x')


class KeyStore:
    """LiteLLM-side reader with short positive/negative caches (dashboard/tenant edits apply within 15 s)."""

    def __init__(self, fetch=None, tenant_status=None, secret=None, clock=time.monotonic):
        self._fetch = fetch or self._db_fetch
        self._status = tenant_status or self._db_status
        self._secret = secret
        self._clock = clock
        self._cache = {}
        self._lock = threading.Lock()

    @staticmethod
    def _connect():
        from budget import PostgresBudget
        return PostgresBudget()._connect()

    @classmethod
    def _db_fetch(cls, tenant, provider):
        with cls._connect() as connection:
            if connection.execute("SELECT to_regclass('public.gateway_upstream_keys')").fetchone()[0] is None:
                return None
            row = connection.execute(SQL_GET, (tenant, provider)).fetchone()
            return bytes(row[0]) if row else None

    @classmethod
    def _db_status(cls, tenant):
        """'active', 'over_limit' (live member keys above the plan cap), 'spend_limit' (free plan's monthly spend
        reached), another tenant status, or None."""
        import billing_plans as bp
        with cls._connect() as connection:
            freeze = connection.execute('SELECT frozen FROM public.gateway_emergency_freeze WHERE singleton').fetchone()
            if freeze is None:
                raise UpstreamKeyError('tenant_state_unavailable')
            if freeze[0]:
                return 'gateway_frozen'
            if connection.execute("SELECT to_regclass('public.gateway_tenants')").fetchone()[0] is None:
                return None
            if connection.execute("SELECT to_regprocedure('public.gateway_tenant_plan(text)')").fetchone()[0] is None:
                row = connection.execute(SQL_TENANT, (tenant,)).fetchone()  # billing SQL not installed yet
                return row[0] if row else None
            if connection.execute("SELECT to_regprocedure('public.gateway_tenant_month_spend(text)')").fetchone()[0] is None:
                row = connection.execute(SQL_TENANT_KEYS, (tenant,)).fetchone()  # older billing SQL: key cap only
                row = row + (0,) if row else None
            else:
                row = connection.execute(SQL_TENANT_ACCESS, (tenant,)).fetchone()
            if not row:
                return None
            status, plan, live, month = row
            if status != 'active':
                return status
            if bp.over_cap(plan, int(live)):
                return 'over_limit'
            return 'spend_limit' if bp.over_spend(plan, int(month)) else 'active'

    def _cached(self, slot, loader):
        now = self._clock()
        with self._lock:
            hit = self._cache.get(slot)
            if hit and hit[0] > now:
                return hit[1]
        try:
            value = loader()
        except UpstreamKeyError:
            raise
        except Exception:
            raise UpstreamKeyError('upstream_key_unavailable') from None
        with self._lock:
            self._cache[slot] = (now + CACHE_SECONDS, value)
        return value

    def tenant_state(self, tenant):
        """'active', 'over_limit', 'spend_limit', 'disabled', ... or None (unknown tenant). Raises UpstreamKeyError
        if unreadable."""
        if not valid_tenant(tenant):
            return None
        return self._cached(('tenant', tenant), lambda: self._status(tenant))

    def tenant_active(self, tenant):
        """True only for an existing tenant with status 'active'. Raises UpstreamKeyError if unknown state."""
        return self.tenant_state(tenant) == 'active'

    def get(self, tenant, provider):
        """Plaintext key for (tenant, provider); None if not configured. Raises UpstreamKeyError otherwise."""
        if not valid_tenant(tenant) or provider not in PROVIDERS:
            raise UpstreamKeyError('upstream_key_unreadable')

        def load():
            blob = self._fetch(tenant, provider)
            return None if blob is None else decrypt(tenant, provider, blob, self._secret)
        return self._cached(('key', tenant, provider), load)


STORE = KeyStore()
