"""Per-tenant BYOK key store: encryption, AAD binding (tenant+provider), caches, validation. No DB."""
import pytest

import upstream_keys as uk

S = 'x' * 43
KEY = 'sk-ant-test-' + 'A' * 40 + 'WXYZ'


def test_roundtrip_and_ciphertext_hides_key():
    blob = uk.encrypt('acme', 'anthropic', KEY, S)
    assert KEY.encode() not in blob and blob.startswith(b'v2')
    assert uk.decrypt('acme', 'anthropic', blob, S) == KEY
    assert uk.last4(KEY) == 'WXYZ'
    assert uk.encrypt('acme', 'anthropic', KEY, S) != blob


@pytest.mark.parametrize('tenant,provider', [('other', 'anthropic'), ('acme', 'gemini'), ('acme', 'openai')])
def test_ciphertext_bound_to_tenant_and_provider(tenant, provider):
    blob = uk.encrypt('acme', 'anthropic', KEY, S)
    with pytest.raises(uk.UpstreamKeyError):
        uk.decrypt(tenant, provider, blob, S)


def test_tampering_and_wrong_secret_fail():
    blob = uk.encrypt('acme', 'openai', KEY, S)
    with pytest.raises(uk.UpstreamKeyError):
        uk.decrypt('acme', 'openai', blob, 'y' * 43)
    bad = bytearray(blob); bad[-1] ^= 1
    with pytest.raises(uk.UpstreamKeyError):
        uk.decrypt('acme', 'openai', bytes(bad), S)
    with pytest.raises(uk.UpstreamKeyError):
        uk.decrypt('acme', 'openai', b'v1' + blob[2:], S)  # old version prefix refused


@pytest.mark.parametrize('value', ['short', 'has space ' + 'a' * 20, 'a' * 401, 'ключ' * 10, '', None])
def test_invalid_keys_rejected(value):
    assert not uk.valid_key('anthropic', value)
    with pytest.raises(uk.UpstreamKeyError):
        uk.encrypt('acme', 'anthropic', value, S)


@pytest.mark.parametrize('tenant', ['', 'Acme', 'a' * 33, '-x', 'a/b', None, 'a b'])
def test_invalid_tenants_rejected(tenant):
    assert not uk.valid_tenant(tenant)
    with pytest.raises(uk.UpstreamKeyError):
        uk.encrypt(tenant, 'openai', KEY, S)
    assert uk.KeyStore(fetch=lambda t, p: None, tenant_status=lambda t: 'active', secret=S).tenant_active(tenant) is False


@pytest.mark.parametrize('secret', ['', 'short', 'bad chars!' * 5])
def test_secret_required(secret, monkeypatch):
    monkeypatch.delenv('UPSTREAM_KEY_SECRET', raising=False)
    with pytest.raises(uk.UpstreamKeyError) as e:
        uk.encrypt('acme', 'gemini', KEY, secret or None)
    assert str(e.value) == 'upstream_secret_unconfigured'


def test_decrypt_reports_unconfigured_secret(monkeypatch):
    blob = uk.encrypt('acme', 'gemini', KEY, S)
    monkeypatch.delenv('UPSTREAM_KEY_SECRET', raising=False)
    with pytest.raises(uk.UpstreamKeyError) as e:
        uk.decrypt('acme', 'gemini', blob)
    assert str(e.value) == 'upstream_secret_unconfigured'


def test_unknown_provider():
    assert not uk.valid_key('mistral', KEY)
    with pytest.raises(uk.UpstreamKeyError):
        uk.KeyStore(fetch=lambda t, p: None, secret=S).get('acme', 'mistral')


def test_store_isolates_tenants_and_caches():
    clock = {'t': 0.0}
    db = {('a', 'deepseek'): uk.encrypt('a', 'deepseek', KEY, S),
          ('b', 'deepseek'): uk.encrypt('b', 'deepseek', KEY[:-4] + 'BBBB', S)}
    calls = []
    def fetch(t, p):
        calls.append((t, p))
        return db.get((t, p))
    store = uk.KeyStore(fetch=fetch, tenant_status=lambda t: None, secret=S, clock=lambda: clock['t'])
    assert store.get('a', 'deepseek') == KEY and store.get('b', 'deepseek').endswith('BBBB')
    assert store.get('a', 'deepseek') == KEY and len(calls) == 2
    assert store.get('c', 'deepseek') is None
    del db[('a', 'deepseek')]; clock['t'] += uk.CACHE_SECONDS + 1
    assert store.get('a', 'deepseek') is None and store.get('b', 'deepseek').endswith('BBBB')


def test_tenant_status_cache_and_errors():
    clock = {'t': 0.0}
    status = {'a': 'active', 'd': 'disabled'}
    store = uk.KeyStore(fetch=lambda t, p: None, tenant_status=status.get, secret=S, clock=lambda: clock['t'])
    assert store.tenant_active('a') and not store.tenant_active('d') and not store.tenant_active('zz')
    status['a'] = 'disabled'; clock['t'] += uk.CACHE_SECONDS + 1
    assert not store.tenant_active('a')
    def boom(*a):
        raise OSError('postgresql://user:secret@db')
    with pytest.raises(uk.UpstreamKeyError) as e:
        uk.KeyStore(fetch=boom, tenant_status=boom, secret=S).tenant_active('a')
    assert str(e.value) == 'upstream_key_unavailable'
    with pytest.raises(uk.UpstreamKeyError):
        uk.KeyStore(fetch=boom, secret=S).get('a', 'openai')


def test_rotation_old_secret_still_decrypts(monkeypatch):
    old, new = 'o' * 43, 'n' * 43
    blob = uk.encrypt('acme', 'openai', KEY, old)
    monkeypatch.setenv('UPSTREAM_KEY_SECRET', new)
    with pytest.raises(uk.UpstreamKeyError):
        uk.decrypt('acme', 'openai', blob)
    monkeypatch.setenv('UPSTREAM_KEY_SECRET_OLD', old)
    assert uk.decrypt('acme', 'openai', blob) == KEY
    assert uk.decrypt('acme', 'openai', uk.encrypt('acme', 'openai', KEY), ) == KEY  # new rows use the new secret
    with pytest.raises(uk.UpstreamKeyError):
        uk.decrypt('acme', 'openai', blob, new)  # explicit secret: no fallback
