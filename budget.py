"""Conservative pre-call admission: fixed sandbox price or a real-model worst case.

Real-model reservations are recorded and may be settled down to actual usage
exactly once after a successful response (see settle). Sandbox text follows.


Contract: the caller first validates sandbox-model, text, nonstream, n=1 and
rejects routing/provider overrides, then moderates, then calls reserve once per
upstream attempt (retries disabled). Fixed synthetic 100 input + 100 output tokens
cost USD 0.003. This module does not validate requests or cover paid models.

Only normalized SHA256 key identities are accepted/stored, never raw keys.
LiteLLM's token row is the authoritative cap and transaction lock. The separate
BIGINT ledger starts at ceil(existing spend * 1e6). Each admission advances
max(ledger, ceil(spend * 1e6)) by 3000, bounded by floor(max_budget * 1e6).
No refunds or automatic resets: timeouts, errors, cancellation and restart retain
committed reservations. A lost commit acknowledgement also fails closed, even
when the database committed. Reconciliation must be an explicit offline admin
operation after stopping in-flight attempts and settling LiteLLM usage; never
blindly clear this ledger or reset it from lagging spend. Quiesce legacy traffic
before enabling this gate. Recurring budgets are intentionally unsupported.
Authentication/expiry remains the caller's responsibility. No secrets are logged.
"""
import os
import re
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, localcontext

SANDBOX_COST_MICRO_USD = 3000
MAX_SINGLE_RESERVATION_MICRO = 25_000_000  # absolute sanity cap; per-model limits are tighter (admission)
MAX_MICRO_USD = 2**63 - 1


def _micro_usd(value, rounding):
    amount = Decimal(str(value))
    if not amount.is_finite() or amount < 0:
        raise BudgetError(503, 'budget_unavailable')
    with localcontext() as context:
        context.prec = max(28, len(amount.as_tuple().digits) + 6)
        scaled = amount * 1_000_000
        if scaled > MAX_MICRO_USD:
            raise BudgetError(503, 'budget_unavailable')
        return int(scaled.to_integral_value(rounding=rounding))


class BudgetError(Exception):
    """Safe public error: never contains keys or database connection details."""

    def __init__(self, status_code: int, code: str):
        self.status_code = status_code
        self.code = code
        super().__init__(code)


class PostgresBudget:
    def reserve(self, key_identity: str, cost_micro: int = SANDBOX_COST_MICRO_USD, model=None):
        if not isinstance(key_identity, str) or not re.fullmatch(r'[0-9a-f]{64}', key_identity):
            raise BudgetError(403, 'budget_key_denied')
        if type(cost_micro) is not int or not 0 < cost_micro <= MAX_SINGLE_RESERVATION_MICRO:
            raise BudgetError(503, 'budget_unavailable')
        try:
            return self._reserve_transaction(key_identity, cost_micro, model)
        except BudgetError:
            raise
        except Exception:
            raise BudgetError(503, 'budget_unavailable') from None

    def _connect(self):
        import psycopg
        database_url = os.environ['DATABASE_URL']
        if not database_url.startswith('postgresql://'):
            raise BudgetError(503, 'budget_unavailable')
        # LiteLLM adds Prisma pool options to its process environment at startup.
        # Preserve libpq parameters (including TLS), remove only Prisma-only ones.
        from urllib.parse import urlsplit, urlunsplit, parse_qsl, urlencode
        parsed = urlsplit(database_url)
        prisma_only = {'connection_limit', 'pool_timeout', 'max_idle_connection_lifetime'}
        query = [(k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=True) if k not in prisma_only]
        database_url = urlunsplit(parsed._replace(query=urlencode(query)))
        return psycopg.connect(
            database_url, connect_timeout=5,
            options='-c statement_timeout=5000 -c lock_timeout=5000',
        )

    @staticmethod
    def _ensure_reservations(connection):
        if connection.execute("SELECT to_regclass('public.gateway_budget_reservations')").fetchone()[0] is None:
            connection.execute('SELECT pg_advisory_xact_lock(761009310023)')
            connection.execute('''CREATE TABLE IF NOT EXISTS public.gateway_budget_reservations (
                id TEXT PRIMARY KEY CHECK (id ~ '^[0-9a-f]{32}$'),
                key_hash TEXT NOT NULL CHECK (key_hash ~ '^[0-9a-f]{64}$'),
                model TEXT NOT NULL,
                reserved_micro BIGINT NOT NULL CHECK (reserved_micro > 0),
                actual_micro BIGINT CHECK (actual_micro >= 0),
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                settled_at TIMESTAMPTZ
            )''')

    def _reserve_transaction(self, key_identity: str, cost_micro: int, model=None):
        with self._connect() as connection:
            if connection.execute("SELECT to_regclass('public.gateway_budget_accounts')").fetchone()[0] is None:
                # PostgreSQL IF NOT EXISTS alone does not prevent catalog races.
                connection.execute('SELECT pg_advisory_xact_lock(761009310022)')
                connection.execute('''CREATE TABLE IF NOT EXISTS public.gateway_budget_accounts (
                    key_hash TEXT PRIMARY KEY CHECK (key_hash ~ '^[0-9a-f]{64}$'),
                    admitted_total_micro BIGINT NOT NULL CHECK (admitted_total_micro >= 0)
                )''')
            row = connection.execute(
                'SELECT t.max_budget, t.spend, t.budget_duration, t.blocked, t.key_alias '
                'FROM "LiteLLM_VerificationToken" t WHERE t.token = %s FOR UPDATE OF t', (key_identity,)
            ).fetchone()
            if row is None or row[3] not in (None, False):
                raise BudgetError(403, 'budget_key_denied')
            # Key sales are archived: keys minted by the old billing service are no longer honoured.
            if len(row) > 4 and (row[4] or '').startswith('billing-'):
                raise BudgetError(403, 'budget_key_denied')
            if row[2] is not None:
                raise BudgetError(503, 'budget_unavailable')
            cap = _micro_usd(row[0], ROUND_FLOOR)
            spend = _micro_usd(row[1], ROUND_CEILING)
            account = connection.execute(
                'SELECT admitted_total_micro FROM public.gateway_budget_accounts WHERE key_hash = %s',
                (key_identity,),
            ).fetchone()
            if account and (type(account[0]) is not int or not 0 <= account[0] <= MAX_MICRO_USD):
                raise BudgetError(503, 'budget_unavailable')
            total = max(account[0] if account else 0, spend)
            total += cost_micro
            if total > cap:
                raise BudgetError(402, 'hard_budget_exceeded')
            connection.execute(
                'INSERT INTO public.gateway_budget_accounts (key_hash, admitted_total_micro) VALUES (%s, %s) '
                'ON CONFLICT (key_hash) DO UPDATE SET admitted_total_micro = EXCLUDED.admitted_total_micro',
                (key_identity, total),
            )
            if model is None:
                return cost_micro
            import secrets
            self._ensure_reservations(connection)
            reservation = secrets.token_hex(16)
            connection.execute(
                'INSERT INTO public.gateway_budget_reservations (id, key_hash, model, reserved_micro) '
                'VALUES (%s, %s, %s, %s)', (reservation, key_identity, model, cost_micro))
            return reservation

    def settle(self, reservation: str, key_identity: str, actual_micro: int) -> bool:
        """Replace one reservation by actual usage exactly once. Never raises."""
        if (not isinstance(reservation, str) or not re.fullmatch(r'[0-9a-f]{32}', reservation)
                or not isinstance(key_identity, str) or not re.fullmatch(r'[0-9a-f]{64}', key_identity)
                or type(actual_micro) is not int or not 0 <= actual_micro <= MAX_SINGLE_RESERVATION_MICRO * 4):
            return False
        try:
            with self._connect() as connection:
                if connection.execute("SELECT to_regclass('public.gateway_budget_reservations')").fetchone()[0] is None:
                    return False
                # Same lock order as reserve: token row, then ledger.
                if connection.execute('SELECT 1 FROM "LiteLLM_VerificationToken" WHERE token = %s FOR UPDATE',
                                      (key_identity,)).fetchone() is None:
                    return False
                row = connection.execute(
                    'SELECT reserved_micro FROM public.gateway_budget_reservations '
                    'WHERE id = %s AND key_hash = %s AND settled_at IS NULL FOR UPDATE',
                    (reservation, key_identity)).fetchone()
                if row is None:
                    return False
                delta = actual_micro - row[0]
                connection.execute(
                    'UPDATE public.gateway_budget_accounts SET admitted_total_micro = '
                    'GREATEST(admitted_total_micro + %s, 0) WHERE key_hash = %s', (delta, key_identity))
                connection.execute(
                    'UPDATE public.gateway_budget_reservations SET actual_micro = %s, settled_at = now() '
                    'WHERE id = %s', (actual_micro, reservation))
                return True
        except Exception:
            return False


def reserve(key_identity: str) -> int:
    """Commit one 3000 microUSD admission; safe to run via asyncio.to_thread."""
    return PostgresBudget().reserve(key_identity)


def reserve_real(key_identity: str, model: str, cost_micro: int) -> str:
    """Commit a worst-case real-model reservation; returns its settlement id."""
    if not isinstance(model, str) or not model:
        raise BudgetError(503, 'budget_unavailable')
    return PostgresBudget().reserve(key_identity, cost_micro, model)


def settle(reservation: str, key_identity: str, actual_micro: int) -> bool:
    return PostgresBudget().settle(reservation, key_identity, actual_micro)
