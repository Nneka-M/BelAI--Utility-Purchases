"""
backend_api.py
--------------
All calls to the BelPower backend API for AI integration.
Auth: X-AI-Token header (static token, not per-user JWT)
Base: {BACKEND_BASE_URL}/api/v1

Endpoints covered:
  User     : GET  /users/profile/me
             GET  /users/profile/dashboard      (wallet balance)
  Bills    : POST /bills/airtime
             POST /bills/data
             POST /bills/electricity
             POST /bills/cable
  Verify   : GET  /bills/verify/meter
  Plans    : GET  /bills/data/plans?network=
             GET  /bills/cable/plans?provider=
  Providers: GET  /bills/providers/electricity
             GET  /bills/providers/network
             GET  /bills/providers/cable
  Tx       : GET  /bills/transactions/history
             GET  /bills/transactions/{id}
             GET  /bills/requery/{reference}
"""

import logging
import os
from dataclasses import dataclass, field
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

BACKEND_BASE_URL = os.environ["BACKEND_BASE_URL"].rstrip("/")
AI_TOKEN         = os.environ["AI_TOKEN"]
API_V1           = f"{BACKEND_BASE_URL}/api/v1"
TIMEOUT_S        = 15


def _headers(session_id: Optional[str] = None) -> dict:
    h = {
        "Content-Type": "application/json",
        "X-AI-Token":   AI_TOKEN,
    }
    if session_id:
        h["X-AI-Session-Id"] = session_id
    return h


# ── Return types ──────────────────────────────────────────────────────────────

@dataclass
class UserProfile:
    user_id:        str
    first_name:     str   = ""
    last_name:      str   = ""
    email:          str   = ""
    phone:          str   = ""
    status:         str   = "active"
    wallet_balance: float = 0.0


@dataclass
class PlanItem:
    id:        str
    name:      str
    price:     float
    validity:  Optional[str] = None   # display string e.g. "1 day", "1 month"
    time_unit: Optional[str] = None   # raw timeUnit from backend: "day","week","month","year"
    duration:  Optional[int] = None   # numeric duration e.g. 1, 7, 30
    channels:  Optional[int] = None


@dataclass
class MeterVerification:
    is_valid:         bool
    customer_name:    str = ""
    customer_address: str = ""
    meter_number:     str = ""
    disco:            str = ""
    meter_type:       str = "prepaid"


@dataclass
class PurchaseResult:
    success:   bool
    reference: str            = ""
    status:    str            = ""
    message:   str            = ""
    token:     Optional[str]  = None   # electricity only
    units:     Optional[float]= None   # electricity only
    error:     Optional[str]  = None


@dataclass
class Provider:
    code:  str
    name:  str
    state: Optional[str] = None


# ── Helpers ──────────────────────────────────────────────────────────────────

def _build_validity_string(time_unit: str, duration) -> str:
    """Convert timeUnit + duration to a readable validity string."""
    if not time_unit:
        return ""
    label_map = {"day": "day", "week": "week", "month": "month", "year": "year"}
    unit = label_map.get(time_unit.lower(), time_unit)
    if duration and int(duration) > 1:
        return f"{duration} {unit}s"
    return f"1 {unit}"


# ── Client ────────────────────────────────────────────────────────────────────

class BackendAPI:

    # ── User ──────────────────────────────────────────────────────────────────

    async def get_user_profile(
        self,
        user_id:    str,
        session_id: Optional[str] = None,
    ) -> Optional[UserProfile]:
        """GET /users/profile/me"""
        try:
            async with httpx.AsyncClient(timeout=TIMEOUT_S) as client:
                resp = await client.get(
                    f"{API_V1}/users/profile/me",
                    headers=_headers(session_id),
                )
                resp.raise_for_status()
                data = resp.json()
                if not data.get("success"):
                    return None
                u = data["data"]["user"]
                return UserProfile(
                    user_id=    u.get("id", user_id),
                    first_name= u.get("first_name", ""),
                    last_name=  u.get("last_name", ""),
                    email=      u.get("email", ""),
                    phone=      u.get("phone", ""),
                    status=     u.get("status", "active"),
                )
        except Exception as e:
            logger.error(f"get_user_profile failed: {e}")
            return None

    async def get_wallet_balance(
        self,
        user_id:    str,
        session_id: Optional[str] = None,
    ) -> Optional[float]:
        """GET /users/profile/dashboard — returns wallet balance in NGN"""
        try:
            async with httpx.AsyncClient(timeout=TIMEOUT_S) as client:
                resp = await client.get(
                    f"{API_V1}/users/profile/dashboard",
                    headers=_headers(session_id),
                )
                resp.raise_for_status()
                data = resp.json()
                if not data.get("success"):
                    return None
                return float(data["data"]["wallet"]["balance"])
        except Exception as e:
            logger.error(f"get_wallet_balance failed: {e}")
            return None

    # ── Providers & plans ─────────────────────────────────────────────────────

    async def get_electricity_providers(
        self, session_id: Optional[str] = None
    ) -> list[Provider]:
        """GET /bills/providers/electricity"""
        return await self._get_providers("electricity", session_id)

    async def get_network_providers(
        self, session_id: Optional[str] = None
    ) -> list[Provider]:
        """GET /bills/providers/network"""
        return await self._get_providers("network", session_id)

    async def get_cable_providers(
        self, session_id: Optional[str] = None
    ) -> list[Provider]:
        """GET /bills/providers/cable"""
        return await self._get_providers("cable", session_id)

    async def _get_providers(
        self, provider_type: str, session_id: Optional[str]
    ) -> list[Provider]:
        try:
            async with httpx.AsyncClient(timeout=TIMEOUT_S) as client:
                resp = await client.get(
                    f"{API_V1}/bills/providers/{provider_type}",
                    headers=_headers(session_id),
                )
                resp.raise_for_status()
                data = resp.json()
                return [
                    Provider(code=p["code"], name=p["name"], state=p.get("state"))
                    for p in data["data"]["providers"]
                ]
        except Exception as e:
            logger.error(f"get_providers({provider_type}) failed: {e}")
            return []

    async def get_data_plans(
        self,
        network:    str,
        session_id: Optional[str] = None,
    ) -> list[PlanItem]:
        """
        GET /bills/data/plans?network=MTN
        Live data plans — replaces Pinecone for data bundle retrieval.
        """
        try:
            async with httpx.AsyncClient(timeout=TIMEOUT_S) as client:
                resp = await client.get(
                    f"{API_V1}/bills/data/plans",
                    headers=_headers(session_id),
                    params={"network": network.upper()},
                )
                resp.raise_for_status()
                data = resp.json()
                if not data.get("success"):
                    return []
                # Handle both flat and nested plan structures
                plans_data = data.get("data", {})
                if isinstance(plans_data.get("plans"), dict):
                    plans_list = plans_data["plans"].get("data", [])
                else:
                    plans_list = plans_data.get("plans", [])
                return [
                    PlanItem(
                        id=        p.get("code") or p.get("id", ""),
                        name=      p.get("desc") or p.get("name", ""),
                        price=     float(p["price"]),
                        time_unit= p.get("timeUnit", ""),
                        duration=  int(p["duration"]) if p.get("duration") else None,
                        validity=  _build_validity_string(
                                       p.get("timeUnit",""), p.get("duration")),
                    )
                    for p in plans_list if p.get("code") or p.get("id")
                ]
        except Exception as e:
            logger.error(f"get_data_plans({network}) failed: {e}")
            return []

    async def get_cable_plans(
        self,
        provider:   str,
        session_id: Optional[str] = None,
    ) -> list[PlanItem]:
        """
        GET /bills/cable/plans?provider=DSTV
        Live cable plans — replaces Pinecone for bouquet retrieval.
        """
        try:
            async with httpx.AsyncClient(timeout=TIMEOUT_S) as client:
                resp = await client.get(
                    f"{API_V1}/bills/cable/plans",
                    headers=_headers(session_id),
                    params={"provider": provider.upper()},
                )
                resp.raise_for_status()
                data = resp.json()
                if not data.get("success"):
                    return []
                plans_data = data.get("data", {})
                if isinstance(plans_data.get("plans"), dict):
                    plans_list = plans_data["plans"].get("data", [])
                else:
                    plans_list = plans_data.get("plans", [])
                return [
                    PlanItem(
                        id=        p.get("code") or p.get("id", ""),
                        name=      p.get("desc") or p.get("name", ""),
                        price=     float(p["price"]),
                        time_unit= p.get("timeUnit", ""),
                        duration=  int(p["duration"]) if p.get("duration") else None,
                        validity=  _build_validity_string(
                                       p.get("timeUnit",""), p.get("duration")),
                        channels=  p.get("channels"),
                    )
                    for p in plans_list if p.get("code") or p.get("id")
                ]
        except Exception as e:
            logger.error(f"get_cable_plans({provider}) failed: {e}")
            return []

    # ── Validation ────────────────────────────────────────────────────────────

    async def verify_meter(
        self,
        meter:      str,
        disco:      str,
        session_id: Optional[str] = None,
    ) -> MeterVerification:
        """GET /bills/verify/meter?meter=12345678910&disco=IKEDC"""
        try:
            async with httpx.AsyncClient(timeout=TIMEOUT_S) as client:
                resp = await client.get(
                    f"{API_V1}/bills/verify/meter",
                    headers=_headers(session_id),
                    params={"meter": meter, "disco": disco.upper()},
                )
                if resp.status_code == 404:
                    return MeterVerification(is_valid=False)
                resp.raise_for_status()
                data = resp.json()
                if not data.get("success"):
                    return MeterVerification(is_valid=False)
                d = data["data"]
                return MeterVerification(
                    is_valid=         d.get("is_valid", False),
                    customer_name=    d.get("customer_name", ""),
                    customer_address= d.get("customer_address", ""),
                    meter_number=     d.get("meter_number", meter),
                    disco=            d.get("disco", disco),
                    meter_type=       d.get("meter_type", "prepaid").lower(),
                )
        except httpx.TimeoutException:
            logger.error("verify_meter timed out")
            return MeterVerification(is_valid=False)
        except Exception as e:
            logger.error(f"verify_meter failed: {e}")
            return MeterVerification(is_valid=False)

    # ── Purchases ─────────────────────────────────────────────────────────────

    async def buy_airtime(
        self,
        user_id:    str,
        phone:      str,
        network:    str,
        amount:     float,
        session_id: Optional[str] = None,
    ) -> PurchaseResult:
        """POST /bills/airtime"""
        return await self._post_bill(
            "/bills/airtime",
            {
                "user_id":     user_id,
                "phone":       phone,
                "network":     network.upper(),
                "amount":      amount,
                "paymentType": "wallet",
            },
            session_id,
        )

    async def buy_data(
        self,
        user_id:     str,
        phone:       str,
        network:     str,
        data_bundle: str,     # plan ID e.g. "MTN-1GB"
        amount:      float,
        session_id:  Optional[str] = None,
    ) -> PurchaseResult:
        """POST /bills/data"""
        return await self._post_bill(
            "/bills/data",
            {
                "user_id":     user_id,
                "phone":       phone,
                "network":     network.upper(),
                "amount":      amount,
                "dataBundle":  data_bundle,
                "paymentType": "wallet",
            },
            session_id,
        )

    async def buy_electricity(
        self,
        user_id:    str,
        meter:      str,
        disco:      str,
        amount:     float,
        session_id: Optional[str] = None,
    ) -> PurchaseResult:
        """POST /bills/electricity"""
        return await self._post_bill(
            "/bills/electricity",
            {
                "user_id":     user_id,
                "meter":       meter,
                "disco":       disco.upper(),
                "amount":      amount,
                "paymentType": "wallet",
            },
            session_id,
        )

    async def buy_cable(
        self,
        user_id:      str,
        smartcard:    str,
        provider:     str,
        package_name: str,    # plan ID e.g. "DSTV-COMPACT"
        amount:       float,
        session_id:   Optional[str] = None,
    ) -> PurchaseResult:
        """
        POST /bills/cable
        Note: backend uses 'meter' as the field name for smartcard number.
        """
        return await self._post_bill(
            "/bills/cable",
            {
                "user_id":     user_id,
                "meter":       smartcard,    # API quirk — smartcard goes in 'meter'
                "provider":    provider.upper(),
                "packageName": package_name,
                "amount":      amount,
                "paymentType": "wallet",
            },
            session_id,
        )

    # ── Transactions ──────────────────────────────────────────────────────────

    async def get_transaction(
        self,
        transaction_id: str,
        session_id:     Optional[str] = None,
    ) -> Optional[dict]:
        """GET /bills/transactions/{id}"""
        try:
            async with httpx.AsyncClient(timeout=TIMEOUT_S) as client:
                resp = await client.get(
                    f"{API_V1}/bills/transactions/{transaction_id}",
                    headers=_headers(session_id),
                )
                resp.raise_for_status()
                data = resp.json()
                return data["data"]["transaction"] if data.get("success") else None
        except Exception as e:
            logger.error(f"get_transaction({transaction_id}) failed: {e}")
            return None

    async def get_transaction_history(
        self,
        user_id:    str,
        page:       int = 1,
        limit:      int = 20,
        session_id: Optional[str] = None,
    ) -> dict:
        """GET /bills/transactions/history?page=1&limit=20"""
        try:
            async with httpx.AsyncClient(timeout=TIMEOUT_S) as client:
                resp = await client.get(
                    f"{API_V1}/bills/transactions/history",
                    headers=_headers(session_id),
                    params={"page": page, "limit": limit},
                )
                resp.raise_for_status()
                data = resp.json()
                return data.get("data", {})
        except Exception as e:
            logger.error(f"get_transaction_history failed: {e}")
            return {"transactions": [], "pagination": {}}

    async def requery_transaction(
        self,
        reference:  str,
        session_id: Optional[str] = None,
    ) -> Optional[PurchaseResult]:
        """
        GET /bills/requery/{reference}
        Called when a purchase returns status='pending'.
        Poll this until status is 'completed' or 'failed'.
        """
        try:
            async with httpx.AsyncClient(timeout=TIMEOUT_S) as client:
                resp = await client.get(
                    f"{API_V1}/bills/requery/{reference}",
                    headers=_headers(session_id),
                )
                resp.raise_for_status()
                data = resp.json()
                if not data.get("success"):
                    return None
                d = data["data"]
                return PurchaseResult(
                    success=   d.get("status") == "completed",
                    reference= d.get("reference", reference),
                    status=    d.get("status", ""),
                    token=     d.get("token"),
                    units=     d.get("units"),
                )
        except Exception as e:
            logger.error(f"requery_transaction({reference}) failed: {e}")
            return None

    # ── Internal ──────────────────────────────────────────────────────────────

    async def _post_bill(
        self,
        endpoint:   str,
        payload:    dict,
        session_id: Optional[str],
    ) -> PurchaseResult:
        try:
            async with httpx.AsyncClient(timeout=TIMEOUT_S) as client:
                resp = await client.post(
                    f"{API_V1}{endpoint}",
                    headers=_headers(session_id),
                    json=payload,
                )
                try:
                    data = resp.json()
                except Exception:
                    data = {}

                if resp.status_code == 402 or (
                    not data.get("raw", data).get("success", True)
                    and "insufficient" in str(data.get("raw", data).get("message", "")).lower()
                ):
                    d = data.get("raw", data)
                    required  = d.get("required", "")
                    available = d.get("available", "")
                    detail    = (
                        f" You need ₦{required:,.0f} but your wallet has ₦{available:,.0f}."
                        if required and available else ""
                    )
                    return PurchaseResult(
                        success=False,
                        error="insufficient_balance",
                        message=f"Your wallet balance is insufficient for this transaction.{detail}",
                    )

                if not resp.is_success:
                    msg = data.get("message", f"Request failed ({resp.status_code})")
                    logger.error(f"{endpoint} → {resp.status_code}: {msg}")
                    return PurchaseResult(success=False, error="api_error", message=msg)

                if not data.get("success"):
                    return PurchaseResult(
                        success=False,
                        error="api_error",
                        message=data.get("message", "Purchase failed."),
                    )

                d = data.get("data", {})
                return PurchaseResult(
                    success=   True,
                    reference= d.get("reference", ""),
                    status=    d.get("status", "completed"),
                    message=   data.get("message", ""),
                    token=     d.get("token"),
                    units=     d.get("units"),
                )

        except httpx.TimeoutException:
            logger.error(f"{endpoint} timed out")
            return PurchaseResult(
                success=False, error="timeout",
                message="The request timed out. Please try again.",
            )
        except Exception as e:
            logger.error(f"{endpoint} unexpected error: {e}")
            return PurchaseResult(
                success=False, error="unknown",
                message="Something went wrong. Please try again.",
            )