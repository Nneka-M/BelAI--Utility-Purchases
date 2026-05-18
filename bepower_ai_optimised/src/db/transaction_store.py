"""
transaction_store.py
--------------------
CRUD for the transactions and purchases tables.
Handles creation, slot updates, status transitions, and purchase writes.
"""

import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Optional

from src.db.postgres import get_pool

logger = logging.getLogger(__name__)


class TransactionStore:

    # ── Transactions ──────────────────────────────────────────────────────────

    async def create(self, session_id: str, intent: str, user_id: Optional[str] = None) -> dict:
        """
        Create a new transaction row in the 'active' status.
        Called by the orchestrator on the first slot-bearing turn of a new intent.
        """
        tx_id = str(uuid.uuid4())
        pool  = await get_pool()

        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO transactions
                    (transaction_id, session_id, user_id, intent, status, slots, created_at)
                VALUES ($1, $2, $3, $4, 'active', '{}', NOW())
                RETURNING *
                """,
                tx_id, session_id, user_id, intent,
            )

        tx = dict(row)
        tx["slots"] = {}   # JSONB comes back as str in some drivers — normalise
        logger.debug(f"Transaction created: {tx_id} ({intent})")
        return tx

    async def get(self, transaction_id: str) -> Optional[dict]:
        """Fetch a transaction by ID."""
        pool = await get_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM transactions WHERE transaction_id = $1",
                transaction_id,
            )
        if not row:
            return None
        tx = dict(row)
        tx["slots"] = _parse_jsonb(tx.get("slots"))
        return tx

    async def get_active(self, session_id: str) -> Optional[dict]:
        """
        Return the most recent active or confirming transaction for a session.
        Returns None if the session is idle.
        """
        pool = await get_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT * FROM transactions
                WHERE session_id = $1
                  AND status IN ('active', 'confirming')
                ORDER BY created_at DESC
                LIMIT 1
                """,
                session_id,
            )
        if not row:
            return None
        tx = dict(row)
        tx["slots"] = _parse_jsonb(tx.get("slots"))
        return tx

    async def get_last_completed(self, user_id: str) -> Optional[dict]:
        """
        Return the most recent completed transaction for a user.
        Used for buy-again pre-filling.
        """
        pool = await get_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT * FROM transactions
                WHERE user_id = $1
                  AND status = 'completed'
                ORDER BY completed_at DESC
                LIMIT 1
                """,
                user_id,
            )
        if not row:
            return None
        tx = dict(row)
        tx["slots"] = _parse_jsonb(tx.get("slots"))
        return tx

    async def update_slots(
        self,
        transaction_id: str,
        intent:         str,
        slots:          dict,
        slots_meta:     dict,
    ) -> None:
        """
        Persist the current slot state JSONB to the transaction row.
        Called after every slot merge and validation step.
        """
        slot_payload = json.dumps({
            "intent":     intent,
            "slots":      slots,
            "slots_meta": slots_meta,
        })
        pool = await get_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE transactions
                SET slots = $1::jsonb
                WHERE transaction_id = $2
                """,
                slot_payload, transaction_id,
            )

    async def update_status(self, transaction_id: str, status: str) -> None:
        """
        Update the transaction FSM status.
        Sets completed_at when status becomes 'completed' or 'failed'.
        """
        pool = await get_pool()
        async with pool.acquire() as conn:
            if status in ("completed", "failed", "cancelled"):
                await conn.execute(
                    """
                    UPDATE transactions
                    SET status = $1, completed_at = NOW()
                    WHERE transaction_id = $2
                    """,
                    status, transaction_id,
                )
            else:
                await conn.execute(
                    "UPDATE transactions SET status = $1 WHERE transaction_id = $2",
                    status, transaction_id,
                )
        logger.debug(f"Transaction {transaction_id[:8]}... → {status}")

    async def set_failure(self, transaction_id: str, reason: str) -> None:
        """Mark a transaction as failed with a reason and generate support ref."""
        support_ref = f"BEL-{transaction_id[:8].upper()}"
        pool = await get_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE transactions
                SET status = 'failed',
                    failure_reason = $1,
                    support_ref = $2,
                    completed_at = NOW()
                WHERE transaction_id = $3
                """,
                reason, support_ref, transaction_id,
            )
        logger.warning(f"Transaction {transaction_id[:8]}... failed. Ref: {support_ref}")

    # ── Purchases ─────────────────────────────────────────────────────────────

    async def write_purchase(
        self,
        transaction_id: str,
        slot_state:     Optional[object],   # SlotState dataclass
        intent:         str,
        token:          Optional[str] = None,
        api_response:   Optional[dict] = None,
    ) -> dict:
        """
        Write a completed purchase record.
        Called by the orchestrator FSM when status transitions to 'completed'.
        Extracts the relevant fields from slot_state based on intent.
        """
        purchase_id = str(uuid.uuid4())
        slots       = slot_state.slots if slot_state else {}

        # Extract fields by intent
        amount    = _slot_val(slots, "amount") or _slot_val(slots, "bundle_amount") or _slot_val(slots, "bouquet_amount")
        recipient = _slot_val(slots, "phone_number") or _slot_val(slots, "meter_number") or _slot_val(slots, "smartcard_number")
        provider  = _slot_val(slots, "network") or _slot_val(slots, "disco") or _slot_val(slots, "provider")

        pool = await get_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO purchases
                    (purchase_id, transaction_id, service_type, amount,
                     recipient, provider, token, api_response, created_at)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8::jsonb, NOW())
                RETURNING *
                """,
                purchase_id,
                transaction_id,
                intent,
                float(amount) if amount else None,
                str(recipient) if recipient else None,
                str(provider) if provider else None,
                token,
                json.dumps(api_response) if api_response else None,
            )

        purchase = dict(row)
        logger.info(
            f"Purchase written: {purchase_id[:8]}... | {intent} | "
            f"₦{amount} → {recipient}"
        )
        return purchase

    async def get_purchase_by_transaction(self, transaction_id: str) -> Optional[dict]:
        """Fetch the purchase record for a completed transaction."""
        pool = await get_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM purchases WHERE transaction_id = $1",
                transaction_id,
            )
        return dict(row) if row else None


# ── Helpers ───────────────────────────────────────────────────────────────────

def _parse_jsonb(value) -> dict:
    """asyncpg returns JSONB as a string in some configurations — normalise."""
    if value is None:
        return {}
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return {}
    return {}


def _slot_val(slots: dict, key: str) -> Optional[str]:
    """Safe accessor for a slot value from the slots dict."""
    return slots.get(key, {}).get("value")