"""
turn_writer.py
--------------
Write and read conversation turns from the conversation_turns table.
Every message exchange — user and assistant — gets a row here.
"""

import logging
from typing import Optional

from db.postgres import get_pool

logger = logging.getLogger(__name__)


class TurnWriter:

    async def write(
        self,
        turn_id:            str,
        session_id:         str,
        user_message:       str,
        bot_response:       str,
        transaction_id:     Optional[str]  = None,
        intent:             Optional[str]  = None,
        intent_confidence:  Optional[str]  = None,
        context_used:       bool           = False,
        latency_ms:         int            = 0,
        is_timeout_prompt:  bool           = False,
    ) -> None:
        """
        Insert a completed turn (user message + bot response) into the DB.
        Called at the end of every orchestrator turn regardless of outcome.
        Both user and assistant sides are stored in the same row for simplicity —
        this avoids the complexity of separate role rows while still giving us
        full turn history for context reconstruction.
        """
        pool = await get_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO conversation_turns (
                    turn_id, session_id, transaction_id,
                    role, user_message, bot_response,
                    intent, intent_confidence, context_used,
                    latency_ms, is_timeout_prompt, created_at
                ) VALUES (
                    $1, $2, $3,
                    'user', $4, $5,
                    $6, $7, $8,
                    $9, $10, NOW()
                )
                ON CONFLICT (turn_id) DO NOTHING
                """,
                turn_id, session_id, transaction_id,
                user_message, bot_response,
                intent, intent_confidence, context_used,
                latency_ms, is_timeout_prompt,
            )
        logger.debug(
            f"Turn written: {turn_id[:8]}... | "
            f"session={session_id[:8]}... | "
            f"intent={intent} | latency={latency_ms}ms"
        )

    async def get_turns_for_transaction(self, transaction_id: str) -> list[dict]:
        """
        Fetch all turns for a transaction, ordered chronologically.
        Used by the orchestrator to rebuild conversation history for
        the context window. Returns both user and assistant sides
        as separate entries so the prompt builder can interleave them.
        """
        pool = await get_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT
                    turn_id, session_id, transaction_id,
                    user_message, bot_response,
                    intent, created_at
                FROM conversation_turns
                WHERE transaction_id = $1
                ORDER BY created_at ASC
                """,
                transaction_id,
            )

        # Expand each row into two turns (user then assistant)
        # so the prompt builder gets a clean alternating history
        turns = []
        for row in rows:
            turns.append({
                "role":         "user",
                "user_message": row["user_message"],
                "bot_response": "",
                "intent":       row["intent"],
            })
            turns.append({
                "role":         "assistant",
                "user_message": "",
                "bot_response": row["bot_response"],
                "intent":       row["intent"],
            })
        return turns

    async def get_turns_for_session(
        self,
        session_id: str,
        limit:      int = 50,
    ) -> list[dict]:
        """
        Fetch recent turns for a session, expanded into alternating
        user/assistant pairs — same format as get_turns_for_transaction.
        Used both for history/audit and as the context fallback in _load_history.
        """
        pool = await get_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT *
                FROM conversation_turns
                WHERE session_id = $1
                  AND is_timeout_prompt = false
                ORDER BY created_at DESC
                LIMIT $2
                """,
                session_id, limit,
            )

        turns = []
        for row in reversed(rows):
            turns.append({
                "role":         "user",
                "user_message": row["user_message"],
                "bot_response": "",
                "intent":       row.get("intent"),
                "created_at":   row["created_at"],
            })
            turns.append({
                "role":         "assistant",
                "user_message": "",
                "bot_response": row["bot_response"],
                "intent":       row.get("intent"),
                "created_at":   row["created_at"],
            })
        return turns

    async def get_last_intent(self, session_id: str) -> Optional[str]:
        """
        Return the intent from the most recent turn in a session.
        Used by the orchestrator to detect buy-again patterns when
        the user starts a new session after completing a transaction.
        """
        pool = await get_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT intent FROM conversation_turns
                WHERE session_id = $1
                  AND intent IS NOT NULL
                ORDER BY created_at DESC
                LIMIT 1
                """,
                session_id,
            )
        return row["intent"] if row else None