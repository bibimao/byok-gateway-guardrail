"""Thin database doubles; real PostgreSQL coverage lives in the container script."""
import importlib
import importlib.util

import pytest


def budget_module():
    assert importlib.util.find_spec('budget') is not None, 'budget admission module missing'
    return importlib.import_module('budget')


@pytest.mark.parametrize('identity', [None, '', 'sk-raw-secret', 'a' * 63, 'g' * 64, 'A' * 64])
def test_requires_normalized_sha256_identity(identity):
    module = budget_module()
    with pytest.raises(module.BudgetError) as exc:
        module.PostgresBudget().reserve(identity)
    assert (exc.value.status_code, exc.value.code) == (403, 'budget_key_denied')


class Connection:
    def __init__(self, row, ledger=None, failure=None):
        if row is not None:
            row = (*row, *((None,) * (8 - len(row))))
        self.rows = iter([('gateway_budget_accounts',), row, ledger])
        self.failure = failure
        self.writes = []

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def execute(self, query, parameters=None):
        from types import SimpleNamespace
        if self.failure:
            raise self.failure
        if query.startswith('SET '):
            return None
        if query.startswith('INSERT'):
            self.writes.append(parameters)
            return None
        return SimpleNamespace(fetchone=lambda: next(self.rows))


def inject_connection(monkeypatch, connection):
    import sys
    from types import SimpleNamespace
    monkeypatch.setenv('DATABASE_URL', 'postgresql://unused-test-connection')
    monkeypatch.setitem(sys.modules, 'psycopg', SimpleNamespace(connect=lambda *a, **kw: connection))


def test_top_level_reserve_commits_fixed_price(monkeypatch):
    module = budget_module()
    assert hasattr(module, 'reserve'), 'top-level reserve hook missing'
    connection = Connection((0.003, 0, None))
    inject_connection(monkeypatch, connection)
    assert module.reserve('a' * 64) == 3000
    assert connection.writes == [('a' * 64, 3000)]


def test_connections_have_bounded_waits(monkeypatch):
    import sys
    from types import SimpleNamespace
    module = budget_module()
    connection = Connection((0.003, 0, None))
    inject_connection(monkeypatch, connection)
    options = {}

    def connect(*args, **kwargs):
        options.update(kwargs)
        return connection

    monkeypatch.setitem(sys.modules, 'psycopg', SimpleNamespace(connect=connect))
    assert module.reserve('a' * 64) == 3000
    assert options.get('connect_timeout') == 5
    assert 'statement_timeout=5000' in options.get('options', '')
    assert 'lock_timeout=5000' in options.get('options', '')


@pytest.mark.parametrize('url', ['', 'sqlite:///budget.db', 'host=db dbname=litellm', 'postgresql+psycopg://db/litellm'])
def test_requires_explicit_postgresql_url(monkeypatch, url):
    module = budget_module()
    connection = Connection((1, 0, None))
    inject_connection(monkeypatch, connection)
    monkeypatch.setenv('DATABASE_URL', url)
    with pytest.raises(module.BudgetError) as exc:
        module.reserve('a' * 64)
    assert (exc.value.status_code, exc.value.code) == (503, 'budget_unavailable')
    assert connection.writes == []


@pytest.mark.parametrize('failure_point', ['missing_url', 'query', 'commit'])
def test_database_failures_are_safe_503(monkeypatch, failure_point):
    module = budget_module()
    connection = Connection((0.003, 0, None))
    inject_connection(monkeypatch, connection)
    if failure_point == 'missing_url':
        monkeypatch.delenv('DATABASE_URL')
    elif failure_point == 'query':
        connection.failure = RuntimeError('private connection details')
    else:
        class CommitFailure(Connection):
            def __exit__(self, *args):
                raise RuntimeError('private connection details')
        inject_connection(monkeypatch, CommitFailure((0.003, 0, None)))
    with pytest.raises(module.BudgetError) as exc:
        module.PostgresBudget().reserve('a' * 64)
    assert (exc.value.status_code, exc.value.code) == (503, 'budget_unavailable')
    assert 'private' not in str(exc.value)
    assert exc.value.__suppress_context__


@pytest.mark.parametrize('cap,spend,duration', [
    (None, 0, None), (-1, 0, None), ('NaN', 0, None), ('Infinity', 0, None),
    ('broken', 0, None), (True, 0, None), (1, None, None), (1, -1, None),
    (1, 'NaN', None), (1, 'Infinity', None), (1, True, None),
    (1, 0, '1mo'), (1, 0, ''), (1, 0, 0), (1e30, 0, None),
])
def test_invalid_authoritative_configuration_is_unavailable(monkeypatch, cap, spend, duration):
    module = budget_module()
    connection = Connection((cap, spend, duration))
    inject_connection(monkeypatch, connection)
    with pytest.raises(module.BudgetError) as exc:
        module.PostgresBudget().reserve('a' * 64)
    assert (exc.value.status_code, exc.value.code) == (503, 'budget_unavailable')
    assert connection.writes == []


def test_unknown_key_denied(monkeypatch):
    module = budget_module()
    inject_connection(monkeypatch, Connection(None))
    with pytest.raises(module.BudgetError) as exc:
        module.PostgresBudget().reserve('a' * 64)
    assert (exc.value.status_code, exc.value.code) == (403, 'budget_key_denied')


@pytest.mark.parametrize('cap,spend,ledger,status,total', [
    ('0.0029999999', 0, None, 402, None),
    ('0.0030000001', 0, None, 200, 3000),
    ('0.006', '0.00300000000000000000000000000001', None, 402, None),
    ('0.006001', '0.00300000000000000000000000000001', None, 200, 6001),
    ('0.009', '0.003', (6000,), 200, 9000),
    ('0.009', '0.006', (3000,), 200, 9000),
    (0, 0, None, 402, None),
])
def test_conservative_rounding_and_spend_maximum(monkeypatch, cap, spend, ledger, status, total):
    module = budget_module()
    connection = Connection((cap, spend, None), ledger)
    inject_connection(monkeypatch, connection)
    if status == 200:
        assert module.reserve('a' * 64) == 3000
        assert connection.writes == [('a' * 64, total)]
    else:
        with pytest.raises(module.BudgetError) as exc:
            module.reserve('a' * 64)
        assert exc.value.status_code == status
        assert connection.writes == []


@pytest.mark.parametrize('ledger', [-1, None, '3000', 1.5, True])
def test_corrupt_ledger_denied(monkeypatch, ledger):
    module = budget_module()
    inject_connection(monkeypatch, Connection((1, 0, None), (ledger,)))
    with pytest.raises(module.BudgetError) as exc:
        module.PostgresBudget().reserve('a' * 64)
    assert (exc.value.status_code, exc.value.code) == (503, 'budget_unavailable')
