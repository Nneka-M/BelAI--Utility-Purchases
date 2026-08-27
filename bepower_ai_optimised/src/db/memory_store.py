"""
memory_store.py
---------------
In-memory replacements for SessionStore, TransactionStore, and TurnWriter.
No database required — state lives in process memory for the demo.
"""

import json
import uuid
from datetime import datetime, timezone
from typing import Optional


# ── Shared in-memory state ────────────────────────────────────────────────────

_sessions: dict[str, dict] = {}
_transactions: dict[str, dict] = {}
_turns: list[dict] = []


def _now():
    return datetime.now(timezone.utc)


# ── SessionStore ──────────────────────────────────────────────────────────────

class SessionStore:

    async def create(self, session_id: str, user_id: Optional[str] = None) -> dict:
        session = {
            "session_id": session_id,
            "user_id": user_id,
            "status": "active",
            "created_at": _now(),
            "last_active": _now(),
        }
        _sessions[session_id] = session
        return session

    async def get(self, session_id: str) -> Optional[dict]:
        return _sessions.get(session_id)

    async def touch(self, session_id: str) -> None:
        if session_id in _sessions:
            _sessions[session_id]["last_active"] = _now()

    async def close(self, session_id: str) -> None:
        if session_id in _sessions:
            _sessions[session_id]["status"] = "closed"

    async def is_timed_out(self, session_id: str, timeout_minutes: int = 30) -> bool:
        session = await self.get(session_id)
        if not session:
            return False
        delta = (_now() - session["last_active"]).total_seconds() / 60
        return delta >= timeout_minutes


# ── TransactionStore ──────────────────────────────────────────────────────────

class TransactionStore:

    async def create(self, session_id: str, intent: str, user_id: Optional[str] = None) -> dict:
        tx_id = str(uuid.uuid4())
        tx = {
            "transaction_id": tx_id,
            "session_id": session_id,
            "user_id": user_id,
            "intent": intent,
            "status": "active",
            "slots": {},
            "support_ref": None,
            "failure_reason": None,
            "created_at": _now(),
            "completed_at": None,
        }
        _transactions[tx_id] = tx
        return tx

    async def get(self, transaction_id: str) -> Optional[dict]:
        return _transactions.get(transaction_id)

    async def get_active(self, session_id: str) -> Optional[dict]:
        active = [
            tx for tx in _transactions.values()
            if tx["session_id"] == session_id and tx["status"] in ("active", "confirming")
        ]
        if not active:
            return None
        return sorted(active, key=lambda t: t["created_at"], reverse=True)[0]

    async def get_last_completed(self, user_id: str) -> Optional[dict]:
        completed = [
            tx for tx in _transactions.values()
            if tx.get("user_id") == user_id and tx["status"] == "completed"
        ]
        if not completed:
            return None
        return sorted(completed, key=lambda t: t.get("completed_at") or t["created_at"], reverse=True)[0]

    async def update_slots(self, transaction_id: str, intent: str, slots: dict, slots_meta: dict) -> None:
        if transaction_id in _transactions:
            _transactions[transaction_id]["slots"] = {
                "intent": intent,
                "slots": slots,
                "slots_meta": slots_meta,
            }

    async def update_status(self, transaction_id: str, status: str) -> None:
        if transaction_id in _transactions:
            _transactions[transaction_id]["status"] = status
            if status in ("completed", "failed", "cancelled"):
                _transactions[transaction_id]["completed_at"] = _now()

    async def set_failure(self, transaction_id: str, reason: str) -> None:
        if transaction_id in _transactions:
            _transactions[transaction_id]["status"] = "failed"
            _transactions[transaction_id]["failure_reason"] = reason
            _transactions[transaction_id]["support_ref"] = f"BEL-{transaction_id[:8].upper()}"
            _transactions[transaction_id]["completed_at"] = _now()

    async def write_purchase(self, transaction_id: str, slot_state, intent: str,
                              token: Optional[str] = None, api_response: Optional[dict] = None) -> dict:
        # For demo — just mark it and return a stub
        return {"purchase_id": str(uuid.uuid4()), "transaction_id": transaction_id}


# ── TurnWriter ────────────────────────────────────────────────────────────────

class TurnWriter:

    async def write(self, turn_id: str, session_id: str, transaction_id: Optional[str],
                    user_message: str, bot_response: str, intent: Optional[str] = None,
                    intent_confidence: Optional[str] = None, context_used: bool = False,
                    latency_ms: int = 0, is_timeout_prompt: bool = False) -> None:
        _turns.append({
            "turn_id": turn_id,
            "session_id": session_id,
            "transaction_id": transaction_id,
            "role": "user",
            "user_message": user_message,
            "bot_response": bot_response,
            "intent": intent,
            "intent_confidence": intent_confidence,
            "context_used": context_used,
            "latency_ms": latency_ms,
            "is_timeout_prompt": is_timeout_prompt,
            "created_at": _now(),
        })

    async def get_turns_for_session(self, session_id: str, limit: int = 50) -> list[dict]:
        turns = [t for t in _turns if t["session_id"] == session_id]
        return turns[-limit:]

    async def get_turns_for_transaction(self, transaction_id: str) -> list[dict]:
        return [t for t in _turns if t.get("transaction_id") == transaction_id]
