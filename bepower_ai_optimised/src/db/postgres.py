"""
postgres.py
-----------
Async Postgres connection pool using asyncpg.
All three store files import get_pool() from here — one pool, shared.

Also contains the schema creation SQL so you can initialise the DB
by running: python -c "import asyncio; from src.db.postgres import create_tables; asyncio.run(create_tables())"
"""

import logging
import os
from typing import Optional
from dotenv import load_dotenv

import asyncpg

logger = logging.getLogger(__name__)

load_dotenv()

DATABASE_URL  = os.getenv("DATABASE_URL")  # postgres://user:pass@host:port/dbname
POOL_MIN_SIZE = 2
POOL_MAX_SIZE = 10

_pool: Optional[asyncpg.Pool] = None


async def get_pool() -> asyncpg.Pool:
    """Return the shared connection pool, creating it on first call."""
    global _pool
    if _pool is None:
        _pool = await asyncpg.create_pool(
            dsn=DATABASE_URL,
            min_size=POOL_MIN_SIZE,
            max_size=POOL_MAX_SIZE,
        )
        logger.info("Postgres connection pool created.")
    return _pool


async def close_pool() -> None:
    """Call on application shutdown."""
    global _pool
    if _pool:
        await _pool.close()
        _pool = None
        logger.info("Postgres connection pool closed.")


# ── Schema ────────────────────────────────────────────────────────────────────

CREATE_TABLES_SQL = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id      TEXT        PRIMARY KEY,
    user_id         TEXT,
    status          TEXT        NOT NULL DEFAULT 'active',
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_active     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS transactions (
    transaction_id  TEXT        PRIMARY KEY,
    session_id      TEXT        NOT NULL REFERENCES sessions(session_id),
    user_id         TEXT,
    intent          TEXT        NOT NULL,
    status          TEXT        NOT NULL DEFAULT 'idle',
    slots           JSONB       NOT NULL DEFAULT '{}',
    support_ref     TEXT,
    failure_reason  TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at    TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS conversation_turns (
    turn_id             TEXT        PRIMARY KEY,
    session_id          TEXT        NOT NULL REFERENCES sessions(session_id),
    transaction_id      TEXT        REFERENCES transactions(transaction_id),
    role                TEXT        NOT NULL,
    user_message        TEXT        NOT NULL,
    bot_response        TEXT        NOT NULL,
    intent              TEXT,
    intent_confidence   TEXT,
    context_used        BOOLEAN     NOT NULL DEFAULT FALSE,
    latency_ms          INTEGER     NOT NULL DEFAULT 0,
    is_timeout_prompt   BOOLEAN     NOT NULL DEFAULT FALSE,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS purchases (
    purchase_id     TEXT        PRIMARY KEY,
    transaction_id  TEXT        NOT NULL REFERENCES transactions(transaction_id),
    user_id         TEXT,
    service_type    TEXT        NOT NULL,
    amount          NUMERIC,
    recipient       TEXT,
    provider        TEXT,
    token           TEXT,
    api_response    JSONB,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_sessions_user_id
    ON sessions(user_id);

CREATE INDEX IF NOT EXISTS idx_transactions_session_id
    ON transactions(session_id);

CREATE INDEX IF NOT EXISTS idx_transactions_user_status
    ON transactions(user_id, status);

CREATE INDEX IF NOT EXISTS idx_turns_transaction_id
    ON conversation_turns(transaction_id);

CREATE INDEX IF NOT EXISTS idx_turns_session_id
    ON conversation_turns(session_id);
"""


async def create_tables() -> None:
    """
    Create all tables if they don't exist.
    Safe to run multiple times — uses IF NOT EXISTS throughout.
    """
    pool = await get_pool()
    async with pool.acquire() as conn:
        await conn.execute(CREATE_TABLES_SQL)
    logger.info("Database tables created / verified.")