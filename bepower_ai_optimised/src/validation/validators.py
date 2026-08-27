"""
validators.py
-------------
Slot validation. Called by the orchestrator when requires_validation
contains slot names.

Meter number   — calls backend verify_meter API (real)
Smartcard      — format check only (no verify endpoint in AI integration docs)
Phone number   — regex + normalisation (client-side)
Amount         — range check (client-side)
"""

import logging
import re
from typing import Optional

logger = logging.getLogger(__name__)


async def validate_slot(
    slot_name: str,
    value:     str,
    context:   dict,
    session_id: Optional[str] = None,
) -> dict:
    """
    Route to the correct validator.
    Returns: { valid, error_message, derived: {slot: value} }
    """
    handlers = {
        "meter_number":     _validate_meter_number,
        "smartcard_number": _validate_smartcard_number,
        "phone_number":     _validate_phone_number,
        "amount":           _validate_amount,
    }
    handler = handlers.get(slot_name)
    if not handler:
        logger.warning(f"No validator for '{slot_name}' — passing through")
        return _pass({})

    return await handler(value, context, session_id)


# ── Phone ─────────────────────────────────────────────────────────────────────

async def _validate_phone_number(value: str, context: dict, session_id: Optional[str]) -> dict:
    cleaned = re.sub(r"[\s\-]", "", value)
    if cleaned.startswith("+234"):
        cleaned = "0" + cleaned[4:]
    elif cleaned.startswith("234"):
        cleaned = "0" + cleaned[3:]

    if len(cleaned) != 11 or not cleaned.isdigit():
        return _fail("That phone number doesn't look right — it should be 11 digits.")

    valid_prefixes = ("070", "080", "081", "090", "091")
    if not cleaned.startswith(valid_prefixes):
        return _fail(
            "That doesn't look like a valid Nigerian mobile number. "
            "It should start with 070, 080, 081, 090, or 091."
        )

    network = _derive_network(cleaned)
    derived = {"phone_number": cleaned}
    if network:
        derived["network"] = network

    return _pass(derived)


def _derive_network(phone: str) -> Optional[str]:
    prefix_map = {
        "0703": "MTN",  "0706": "MTN",  "0803": "MTN",  "0806": "MTN",
        "0810": "MTN",  "0813": "MTN",  "0814": "MTN",  "0816": "MTN",
        "0903": "MTN",  "0906": "MTN",
        "0802": "AIRTEL", "0808": "AIRTEL", "0812": "AIRTEL",
        "0701": "AIRTEL", "0902": "AIRTEL", "0901": "AIRTEL", "0904": "AIRTEL",
        "0805": "GLO",  "0807": "GLO",  "0811": "GLO",  "0815": "GLO",
        "0905": "GLO",
        "0809": "9MOBILE", "0817": "9MOBILE", "0818": "9MOBILE",
        "0908": "9MOBILE", "0909": "9MOBILE",
    }
    return prefix_map.get(phone[:4])


# ── Amount ────────────────────────────────────────────────────────────────────

async def _validate_amount(value: str, context: dict, session_id: Optional[str]) -> dict:
    try:
        amount = float(str(value).replace(",", "").replace("₦", "").strip())
    except ValueError:
        return _fail("Please enter a valid amount — numbers only, e.g. 500.")

    if amount <= 0:
        return _fail("Amount must be greater than zero.")

    intent = context.get("_intent", "")
    minimums = {"buy_airtime": 50, "buy_electricity": 500}
    minimum = minimums.get(intent, 0)
    if amount < minimum:
        return _fail(f"The minimum amount for this service is ₦{minimum:,.0f}.")

    if amount > 1_000_000:
        return _fail("That amount seems too high. Please check and try again.")

    return _pass({"amount": amount})


# ── Meter number ──────────────────────────────────────────────────────────────

async def _validate_meter_number(value: str, context: dict, session_id: Optional[str]) -> dict:
    """
    Validates meter via GET /bills/verify/meter on the BelPower backend.
    Derives: customer_name, customer_address, meter_type, disco.
    """
    cleaned = re.sub(r"\s", "", value)
    if not cleaned.isdigit() or not (10 <= len(cleaned) <= 11):
        return _fail(
            "Meter numbers are 10 or 11 digits. Please check and try again."
        )

    disco = context.get("disco", {}).get("value", "")
    if not disco:
        return _fail("Please select your electricity provider (DISCO) first.")

    # Import here to avoid circular imports at module level
    from integrations.mock_backend_api import BackendAPI
    api    = BackendAPI()
    result = await api.verify_meter(
        meter=      cleaned,
        disco=      disco,
        session_id= session_id,
    )

    if not result.is_valid:
        return _fail(
            "That meter number wasn't found. Please double-check and try again."
        )

    return _pass({
        "customer_name":    result.customer_name,
        "customer_address": result.customer_address,
        "meter_type":       result.meter_type,
        "disco":            result.disco,
    })


# ── Smartcard number ──────────────────────────────────────────────────────────

async def _validate_smartcard_number(value: str, context: dict, session_id: Optional[str]) -> dict:
    """
    Format check only — no verify endpoint in the AI integration API.
    The backend validates it implicitly during the cable purchase call.
    """
    cleaned = re.sub(r"\s", "", value)
    if not cleaned.isdigit() or len(cleaned) < 8:
        return _fail(
            "Smart card numbers are usually 10 digits. Please check and try again."
        )
    return _pass({"smartcard_number": cleaned})


# ── Helpers ───────────────────────────────────────────────────────────────────

def _pass(derived: dict) -> dict:
    return {"valid": True, "error_message": None, "derived": derived}

def _fail(message: str) -> dict:
    return {"valid": False, "error_message": message, "derived": {}}