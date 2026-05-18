"""
backend_api.py
--------------
Stub for all calls to the main BelPower backend API.
Every method has the correct interface, return shape, and error handling
so the orchestrator works unchanged when the real backend is wired up.

To activate real integration:
  1. Set BACKEND_API_URL in your .env
  2. Replace the _stub_* methods with real HTTP calls
  3. Nothing in the orchestrator needs to change

Covers:
  - User profile retrieval (saved numbers, wallet balance, payment methods)
  - Saving new user data (phone, meter, smartcard numbers)
  - Transaction reporting (completed, failed purchases)
"""

import logging
import os
from dataclasses import dataclass, field
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

BACKEND_API_URL    = os.getenv("BACKEND_API_URL", "")
BACKEND_API_KEY    = os.getenv("BACKEND_API_KEY", "")
BACKEND_TIMEOUT_S  = 10
STUB_MODE          = not BACKEND_API_URL   # True when no URL is configured


# ── Return types ──────────────────────────────────────────────────────────────

@dataclass
class UserProfile:
    user_id:              str
    display_name:         str = ""
    saved_phone_numbers:  list[str] = field(default_factory=list)
    saved_meter_numbers:  list[str] = field(default_factory=list)
    saved_smartcard_numbers: list[str] = field(default_factory=list)
    preferred_network:    Optional[str] = None
    preferred_disco:      Optional[str] = None
    wallet_balance:       float = 0.0
    preferred_payment:    str = "wallet"   # "wallet" | "card"


@dataclass
class SaveResult:
    success:      bool
    message:      str = ""
    error:        Optional[str] = None


@dataclass
class TransactionReport:
    success:      bool
    backend_ref:  Optional[str] = None
    error:        Optional[str] = None


# ── Client ────────────────────────────────────────────────────────────────────

class BackendAPI:

    def __init__(self):
        self._headers = {
            "Content-Type":  "application/json",
            "X-API-Key":     BACKEND_API_KEY,
        }

    # ── User profile ──────────────────────────────────────────────────────────

    async def get_user_profile(self, user_id: str) -> Optional[UserProfile]:
        """
        Fetch saved user data from the backend.
        Used by the orchestrator to pre-fill slots at transaction start.

        Real integration: GET /api/users/{user_id}/profile
        Returns None if user not found or backend unavailable.
        """
        if STUB_MODE:
            return self._stub_user_profile(user_id)

        try:
            async with httpx.AsyncClient(timeout=BACKEND_TIMEOUT_S) as client:
                resp = await client.get(
                    f"{BACKEND_API_URL}/api/users/{user_id}/profile",
                    headers=self._headers,
                )
                resp.raise_for_status()
                data = resp.json()
                return UserProfile(
                    user_id=user_id,
                    display_name=data.get("display_name", ""),
                    saved_phone_numbers=data.get("saved_phone_numbers", []),
                    saved_meter_numbers=data.get("saved_meter_numbers", []),
                    saved_smartcard_numbers=data.get("saved_smartcard_numbers", []),
                    preferred_network=data.get("preferred_network"),
                    preferred_disco=data.get("preferred_disco"),
                    wallet_balance=float(data.get("wallet_balance", 0)),
                    preferred_payment=data.get("preferred_payment", "wallet"),
                )
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                return None
            logger.error(f"Backend profile fetch failed for {user_id}: {e}")
            return None
        except Exception as e:
            logger.error(f"Backend profile fetch error for {user_id}: {e}")
            return None

    async def get_wallet_balance(self, user_id: str) -> Optional[float]:
        """
        Fetch current wallet balance.
        Called just before confirming a transaction to check sufficiency.

        Real integration: GET /api/users/{user_id}/wallet
        """
        if STUB_MODE:
            return 5000.00   # stub: always sufficient

        try:
            async with httpx.AsyncClient(timeout=BACKEND_TIMEOUT_S) as client:
                resp = await client.get(
                    f"{BACKEND_API_URL}/api/users/{user_id}/wallet",
                    headers=self._headers,
                )
                resp.raise_for_status()
                return float(resp.json().get("balance", 0))
        except Exception as e:
            logger.error(f"Wallet balance fetch failed for {user_id}: {e}")
            return None

    # ── Save user data ────────────────────────────────────────────────────────

    async def save_phone_number(self, user_id: str, phone: str, network: Optional[str] = None) -> SaveResult:
        """
        Save a new phone number to the user's profile.
        Called after a successful airtime/data purchase with a new number.

        Real integration: POST /api/users/{user_id}/phone-numbers
        """
        if STUB_MODE:
            logger.info(f"[STUB] Would save phone {phone} for user {user_id}")
            return SaveResult(success=True, message="Phone number saved (stub).")

        try:
            async with httpx.AsyncClient(timeout=BACKEND_TIMEOUT_S) as client:
                resp = await client.post(
                    f"{BACKEND_API_URL}/api/users/{user_id}/phone-numbers",
                    headers=self._headers,
                    json={"phone_number": phone, "network": network},
                )
                resp.raise_for_status()
                return SaveResult(success=True, message="Phone number saved.")
        except Exception as e:
            logger.error(f"Save phone failed for {user_id}: {e}")
            return SaveResult(success=False, error=str(e))

    async def save_meter_number(
        self,
        user_id: str,
        meter_number: str,
        disco: str,
        customer_name: str,
        meter_type: str,
    ) -> SaveResult:
        """
        Save a validated meter number to the user's profile.
        Called after successful meter validation, before the purchase.

        Real integration: POST /api/users/{user_id}/meter-numbers
        """
        if STUB_MODE:
            logger.info(f"[STUB] Would save meter {meter_number} for user {user_id}")
            return SaveResult(success=True, message="Meter number saved (stub).")

        try:
            async with httpx.AsyncClient(timeout=BACKEND_TIMEOUT_S) as client:
                resp = await client.post(
                    f"{BACKEND_API_URL}/api/users/{user_id}/meter-numbers",
                    headers=self._headers,
                    json={
                        "meter_number":  meter_number,
                        "disco":         disco,
                        "customer_name": customer_name,
                        "meter_type":    meter_type,
                    },
                )
                resp.raise_for_status()
                return SaveResult(success=True, message="Meter number saved.")
        except Exception as e:
            logger.error(f"Save meter failed for {user_id}: {e}")
            return SaveResult(success=False, error=str(e))

    async def save_smartcard_number(
        self,
        user_id: str,
        smartcard_number: str,
        provider: str,
        customer_name: str,
    ) -> SaveResult:
        """
        Save a validated smartcard number to the user's profile.

        Real integration: POST /api/users/{user_id}/smartcard-numbers
        """
        if STUB_MODE:
            logger.info(f"[STUB] Would save smartcard {smartcard_number} for user {user_id}")
            return SaveResult(success=True, message="Smart card number saved (stub).")

        try:
            async with httpx.AsyncClient(timeout=BACKEND_TIMEOUT_S) as client:
                resp = await client.post(
                    f"{BACKEND_API_URL}/api/users/{user_id}/smartcard-numbers",
                    headers=self._headers,
                    json={
                        "smartcard_number": smartcard_number,
                        "provider":         provider,
                        "customer_name":    customer_name,
                    },
                )
                resp.raise_for_status()
                return SaveResult(success=True, message="Smart card number saved.")
        except Exception as e:
            logger.error(f"Save smartcard failed for {user_id}: {e}")
            return SaveResult(success=False, error=str(e))

    # ── Transaction reporting ─────────────────────────────────────────────────

    async def report_completed_transaction(
        self,
        user_id:        str,
        transaction_id: str,
        intent:         str,
        slots:          dict,
        token:          Optional[str] = None,
        api_response:   Optional[dict] = None,
    ) -> TransactionReport:
        """
        Report a completed purchase to the main backend so it can update
        the user's transaction history and trigger any webhooks.

        Real integration: POST /api/transactions/completed
        """
        if STUB_MODE:
            logger.info(f"[STUB] Would report completed tx {transaction_id} for {user_id}")
            return TransactionReport(success=True, backend_ref=f"stub-ref-{transaction_id[:8]}")

        try:
            async with httpx.AsyncClient(timeout=BACKEND_TIMEOUT_S) as client:
                resp = await client.post(
                    f"{BACKEND_API_URL}/api/transactions/completed",
                    headers=self._headers,
                    json={
                        "user_id":        user_id,
                        "transaction_id": transaction_id,
                        "intent":         intent,
                        "slots":          slots,
                        "token":          token,
                        "api_response":   api_response,
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                return TransactionReport(
                    success=True,
                    backend_ref=data.get("reference"),
                )
        except Exception as e:
            logger.error(f"Report completed tx failed: {e}")
            return TransactionReport(success=False, error=str(e))

    async def report_failed_transaction(
        self,
        user_id:        str,
        transaction_id: str,
        intent:         str,
        reason:         str,
    ) -> TransactionReport:
        """
        Report a failed transaction to the backend.

        Real integration: POST /api/transactions/failed
        """
        if STUB_MODE:
            logger.info(f"[STUB] Would report failed tx {transaction_id}: {reason}")
            return TransactionReport(success=True)

        try:
            async with httpx.AsyncClient(timeout=BACKEND_TIMEOUT_S) as client:
                resp = await client.post(
                    f"{BACKEND_API_URL}/api/transactions/failed",
                    headers=self._headers,
                    json={
                        "user_id":        user_id,
                        "transaction_id": transaction_id,
                        "intent":         intent,
                        "reason":         reason,
                    },
                )
                resp.raise_for_status()
                return TransactionReport(success=True)
        except Exception as e:
            logger.error(f"Report failed tx error: {e}")
            return TransactionReport(success=False, error=str(e))

    # ── Stubs ─────────────────────────────────────────────────────────────────

    def _stub_user_profile(self, user_id: str) -> UserProfile:
        """
        Realistic stub data for development and testing.
        Simulates a user with some saved data already.
        """
        return UserProfile(
            user_id=user_id,
            display_name="Test User",
            saved_phone_numbers=["08012345678", "09087654321"],
            saved_meter_numbers=["12345678901"],
            saved_smartcard_numbers=["1234567890"],
            preferred_network="MTN",
            preferred_disco="IKEDC",
            wallet_balance=5000.00,
            preferred_payment="wallet",
        )