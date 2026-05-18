"""
validators.py
-------------
All slot-level validation logic. Called by the orchestrator after slot
extraction when requires_validation contains slot names.

Each validator returns a ValidationResult dict:
  {
    "valid":         bool,
    "error_message": str | None,
    "derived": {     # slots that can be auto-filled from this validation
      "slot_name": "value",
      ...
    }
  }

BuyPower / VTPass are stubbed — replace _buypower_validate_meter() and
_vtpass_validate_smartcard() with real HTTP calls when ready.
"""

import logging
import os
import re
from typing import Optional

import httpx

logger = logging.getLogger(__name__)

BUYPOWER_API_KEY  = os.getenv("BUYPOWER_API_KEY", "")
BUYPOWER_BASE_URL = os.getenv("BUYPOWER_BASE_URL", "https://api.buypower.ng/v1")
VTPASS_API_KEY    = os.getenv("VTPASS_API_KEY", "")
VTPASS_BASE_URL   = os.getenv("VTPASS_BASE_URL", "https://sandbox.vtpass.com/api")
STUB_MODE         = not BUYPOWER_API_KEY


# ── Main dispatch ─────────────────────────────────────────────────────────────

async def validate_slot(
    slot_name: str,
    value:     str,
    context:   dict,   # full current slot state for cross-slot validation
) -> dict:
    """
    Route to the correct validator based on slot name.
    Called by the orchestrator for every slot in requires_validation.
    """
    validators = {
        "meter_number":     _validate_meter_number,
        "smartcard_number": _validate_smartcard_number,
        "phone_number":     _validate_phone_number,
        "amount":           _validate_amount,
    }

    handler = validators.get(slot_name)
    if not handler:
        logger.warning(f"No validator registered for slot '{slot_name}' — passing through")
        return _pass(derived={})

    return await handler(value, context)


# ── Phone number ──────────────────────────────────────────────────────────────

async def _validate_phone_number(value: str, context: dict) -> dict:
    """
    Client-side validation only — no API call needed.
    Nigerian mobile numbers: 11 digits, starting with 070/080/081/090/091.
    """
    # Strip spaces, dashes, country code prefix
    cleaned = re.sub(r"[\s\-]", "", value)
    if cleaned.startswith("+234"):
        cleaned = "0" + cleaned[4:]
    elif cleaned.startswith("234"):
        cleaned = "0" + cleaned[3:]

    valid_prefixes = ("070", "080", "081", "090", "091")

    if len(cleaned) != 11:
        return _fail(f"That phone number doesn't look right — it should be 11 digits.")

    if not cleaned.startswith(valid_prefixes):
        return _fail(
            f"That doesn't look like a valid Nigerian mobile number. "
            f"It should start with 070, 080, 081, 090, or 091."
        )

    if not cleaned.isdigit():
        return _fail("Phone number should contain digits only.")

    # Derive network from prefix
    network = _derive_network(cleaned)
    derived = {"phone_number": cleaned}   # normalised value
    if network:
        derived["network"] = network

    return _pass(derived=derived)


def _derive_network(phone: str) -> Optional[str]:
    """Derive likely network from phone prefix. Not guaranteed — just a hint."""
    prefix_map = {
        "0703": "MTN",  "0706": "MTN",  "0803": "MTN",  "0806": "MTN",
        "0810": "MTN",  "0813": "MTN",  "0814": "MTN",  "0816": "MTN",
        "0903": "MTN",  "0906": "MTN",  "0703": "MTN",
        "0802": "Airtel", "0808": "Airtel", "0812": "Airtel",
        "0701": "Airtel", "0902": "Airtel", "0901": "Airtel", "0904": "Airtel",
        "0805": "Glo",  "0807": "Glo",  "0811": "Glo",  "0815": "Glo",
        "0905": "Glo",
        "0809": "9mobile", "0817": "9mobile", "0818": "9mobile", "0908": "9mobile",
        "0909": "9mobile",
    }
    return prefix_map.get(phone[:4])


# ── Amount ────────────────────────────────────────────────────────────────────

async def _validate_amount(value: str, context: dict) -> dict:
    """
    Validate that amount is a positive number within allowed bounds.
    Minimum varies by intent — read from context.
    """
    try:
        amount = float(str(value).replace(",", "").replace("₦", "").strip())
    except ValueError:
        return _fail("Please enter a valid amount (numbers only, e.g. 500).")

    if amount <= 0:
        return _fail("Amount must be greater than zero.")

    # Intent-specific minimums
    intent = context.get("_intent", "")
    minimums = {
        "buy_airtime":     50,
        "buy_electricity": 500,
    }
    minimum = minimums.get(intent, 0)
    if amount < minimum:
        return _fail(f"The minimum amount for this service is ₦{minimum:,.0f}.")

    # Maximum sanity check
    if amount > 1_000_000:
        return _fail("Amount seems too high. Please check and try again.")

    return _pass(derived={"amount": amount})


# ── Meter number (BuyPower) ───────────────────────────────────────────────────

async def _validate_meter_number(value: str, context: dict) -> dict:
    """
    Validate meter number via BuyPower API.
    On success, derives: customer_name, meter_type, disco.
    """
    # Basic format check first — saves an API call on obvious garbage
    cleaned = re.sub(r"\s", "", value)
    if not cleaned.isdigit() or len(cleaned) not in (11, 13):
        return _fail(
            "Meter numbers are usually 11 or 13 digits. "
            "Please check and try again."
        )

    if STUB_MODE:
        return _stub_meter_validation(cleaned, context)

    # Get DISCO from slot context — needed for BuyPower lookup
    disco = context.get("disco", {}).get("value", "")
    if not disco:
        return _fail("Please select your electricity provider (DISCO) first.")

    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(
                f"{BUYPOWER_BASE_URL}/customer/meter",
                headers={
                    "Authorization": f"Bearer {BUYPOWER_API_KEY}",
                    "Content-Type":  "application/json",
                },
                params={
                    "disco":        disco.upper(),
                    "meter_number": cleaned,
                    "meter_type":   "PREPAID",   # BuyPower determines actual type
                },
            )

            if resp.status_code == 404:
                return _fail(
                    "That meter number wasn't found. "
                    "Please double-check and try again."
                )

            resp.raise_for_status()
            data = resp.json()

            if not data.get("status"):
                return _fail(
                    data.get("message", "Meter validation failed. Please try again.")
                )

            return _pass(derived={
                "customer_name": data.get("name", ""),
                "meter_type":    data.get("meter_type", "PREPAID").lower(),
                "disco":         data.get("disco", disco),
            })

    except httpx.TimeoutException:
        logger.error("BuyPower meter validation timed out")
        return _fail(
            "Our meter validation service is taking too long to respond. "
            "Please try again in a moment."
        )
    except Exception as e:
        logger.error(f"BuyPower meter validation error: {e}")
        return _fail(
            "We couldn't validate that meter number right now. "
            "Please try again or contact support."
        )


def _stub_meter_validation(meter_number: str, context: dict) -> dict:
    """
    Realistic stub for development. Simulates BuyPower response.
    Numbers ending in '0' simulate a validation failure.
    """
    if meter_number.endswith("0"):
        return _fail(
            "That meter number wasn't found in our system. "
            "Please double-check and try again."
        )

    return _pass(derived={
        "customer_name": "JOHN DOE",
        "meter_type":    "prepaid",
        "disco":         context.get("disco", {}).get("value", "IKEDC"),
    })


# ── Smartcard number (VTPass) ─────────────────────────────────────────────────

async def _validate_smartcard_number(value: str, context: dict) -> dict:
    """
    Validate cable TV smartcard number via VTPass API.
    On success, derives: customer_name, current_bouquet, renewal_date.
    """
    cleaned = re.sub(r"\s", "", value)
    if not cleaned.isdigit() or len(cleaned) < 8:
        return _fail(
            "Smart card numbers are usually 10 digits. "
            "Please check and try again."
        )

    if STUB_MODE:
        return _stub_smartcard_validation(cleaned, context)

    provider = context.get("provider", {}).get("value", "")
    if not provider:
        return _fail("Please select your TV provider first.")

    # VTPass service ID mapping
    service_id_map = {
        "dstv":      "dstv",
        "gotv":      "gotv",
        "startimes": "startimes",
    }
    service_id = service_id_map.get(provider.lower())
    if not service_id:
        return _fail(f"Unknown provider '{provider}'.")

    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.post(
                f"{VTPASS_BASE_URL}/merchant-verify",
                headers={
                    "api-key":       VTPASS_API_KEY,
                    "Content-Type":  "application/json",
                },
                json={
                    "billersCode": cleaned,
                    "serviceID":   service_id,
                },
            )
            resp.raise_for_status()
            data = resp.json()

            if data.get("code") != "000":
                return _fail(
                    data.get("response_description",
                             "Smart card validation failed. Please try again.")
                )

            content = data.get("content", {}).get("Customer_Name", "")
            return _pass(derived={
                "customer_name":   content or "Unknown",
                "current_bouquet": data.get("content", {}).get("Current_Bouquet", ""),
                "renewal_date":    data.get("content", {}).get("Renewal_Date", ""),
            })

    except httpx.TimeoutException:
        logger.error("VTPass smartcard validation timed out")
        return _fail("Smart card validation is taking too long. Please try again.")
    except Exception as e:
        logger.error(f"VTPass smartcard validation error: {e}")
        return _fail(
            "We couldn't validate that smart card number right now. "
            "Please try again or contact support."
        )


def _stub_smartcard_validation(smartcard: str, context: dict) -> dict:
    """
    Stub smartcard validation. Numbers ending in '0' simulate failure.
    """
    if smartcard.endswith("0"):
        return _fail(
            "That smart card number wasn't found. Please check and try again."
        )

    provider = context.get("provider", {}).get("value", "DStv")
    return _pass(derived={
        "customer_name":   "JANE DOE",
        "current_bouquet": f"{provider} Compact",
        "renewal_date":    "2026-06-01",
    })


# ── Helpers ───────────────────────────────────────────────────────────────────

def _pass(derived: dict) -> dict:
    return {
        "valid":         True,
        "error_message": None,
        "derived":       derived,
    }


def _fail(message: str) -> dict:
    return {
        "valid":         False,
        "error_message": message,
        "derived":       {},
    }