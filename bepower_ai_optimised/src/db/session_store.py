"""
session_store.py
----------------
CRUD for the sessions table.
Handles creation, retrieval, last_active updates, and status changes.
"""

import logging
from datetime import datetime, timezone, timedelta
from typing import Optional

from src.db.postgres import get_pool

logger = logging.getLogger(__name__)


class SessionStore:

    async def create(self, session_id: str, user_id: Optional[str] = None) -> dict:
        """Create a new session row and return it as a dict."""
        pool = await get_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO sessions (session_id, user_id, status, created_at, last_active)
                VALUES ($1, $2, 'active', NOW(), NOW())
                RETURNING *
                """,
                session_id, user_id,
            )
        session = dict(row)
        logger.debug(f"Session created: {session_id}")
        return session

    async def get(self, session_id: str) -> Optional[dict]:
        """Fetch a session by ID. Returns None if not found."""
        pool = await get_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM sessions WHERE session_id = $1",
                session_id,
            )
        return dict(row) if row else None

    async def touch(self, session_id: str) -> None:
        """Update last_active to now. Called on every turn."""
        pool = await get_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                "UPDATE sessions SET last_active = NOW() WHERE session_id = $1",
                session_id,
            )

    async def close(self, session_id: str) -> None:
        """Mark session as closed (user explicitly ended conversation)."""
        pool = await get_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                "UPDATE sessions SET status = 'closed' WHERE session_id = $1",
                session_id,
            )

    async def is_timed_out(self, session_id: str, timeout_minutes: int = 30) -> bool:
        """Check if a session has been inactive longer than timeout_minutes."""
        session = await self.get(session_id)
        if not session:
            return False
        last_active = session.get("last_active")
        if not last_active:
            return False
        delta = (datetime.now(timezone.utc) - last_active).total_seconds() / 60
        return delta >= timeout_minutes