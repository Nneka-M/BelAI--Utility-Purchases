"""
mock_backend_api.py
-------------------
Drop-in replacement for backend_api.py when DEMO_MODE=true.
Returns realistic Nigerian utility data without hitting any real API.
Simulates the full purchase flow including success, failure, and
insufficient balance paths.

Usage:
    Set DEMO_MODE=true in .env
    The orchestrator imports get_backend_api() which returns this
    instead of the real BackendAPI.

Demo user:
    user_id: demo-user-001
    name: Chukwuemeka Okonkwo
    wallet: ₦15,000
"""

import asyncio
import logging
import random
import string
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


# ── Shared return types (same as backend_api.py) ──────────────────────────────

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
    validity:  Optional[str] = None
    time_unit: Optional[str] = None
    duration:  Optional[int] = None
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
    token:     Optional[str]  = None
    units:     Optional[float]= None
    error:     Optional[str]  = None


@dataclass
class Provider:
    code:  str
    name:  str
    state: Optional[str] = None


# ── Mock data ─────────────────────────────────────────────────────────────────

DEMO_USER = UserProfile(
    user_id=        "demo-user-001",
    first_name=     "Chukwuemeka",
    last_name=      "Okonkwo",
    email=          "chukwuemeka@example.com",
    phone=          "+2348012345678",
    status=         "active",
    wallet_balance= 15000.00,
)

def _deduct(amount: float) -> None:
    DEMO_USER.wallet_balance = max(0.0, DEMO_USER.wallet_balance - amount)

ELECTRICITY_PROVIDERS = [
    Provider("IKEDC",  "Ikeja Electric",          "Lagos"),
    Provider("EKEDC",  "Eko Electric",             "Lagos"),
    Provider("AEDC",   "Abuja Electricity",        "Abuja"),
    Provider("PHED",   "Port Harcourt Electric",   "Rivers"),
    Provider("EEDC",   "Enugu Electricity",        "Enugu"),
    Provider("IBEDC",  "Ibadan Electricity",       "Oyo"),
    Provider("KEDCO",  "Kano Electricity",         "Kano"),
    Provider("BEDC",   "Benin Electricity",        "Edo"),
    Provider("JED",    "Jos Electricity",          "Plateau"),
    Provider("YEDC",   "Yola Electricity",         "Adamawa"),
    Provider("KAEDCO", "Kaduna Electricity",       "Kaduna"),
]

NETWORK_PROVIDERS = [
    Provider("MTN",     "MTN Nigeria"),
    Provider("GLO",     "Globacom"),
    Provider("AIRTEL",  "Airtel Nigeria"),
    Provider("9MOBILE", "9mobile"),
]

CABLE_PROVIDERS = [
    Provider("DSTV",      "DStv"),
    Provider("GOTV",      "GOtv"),
    Provider("STARTIMES", "StarTimes"),
]

DATA_PLANS = {
    "MTN": [
        PlanItem("mtn-d1",  "100MB",      75,    "1 day",   "day",   1),
        PlanItem("mtn-d2",  "200MB",      150,   "1 day",   "day",   1),
        PlanItem("mtn-d3",  "500MB",      300,   "1 day",   "day",   1),
        PlanItem("mtn-w1",  "1.5GB",      500,   "1 week",  "week",  7),
        PlanItem("mtn-w2",  "3GB",        1000,  "1 week",  "week",  7),
        PlanItem("mtn-m1",  "1GB",        350,   "1 month", "month", 30),
        PlanItem("mtn-m2",  "2GB",        600,   "1 month", "month", 30),
        PlanItem("mtn-m3",  "5GB",        1500,  "1 month", "month", 30),
        PlanItem("mtn-m4",  "10GB",       2500,  "1 month", "month", 30),
        PlanItem("mtn-m5",  "20GB",       5000,  "1 month", "month", 30),
        PlanItem("mtn-y1",  "120GB",      36000, "1 year",  "year",  365),
    ],
    "GLO": [
        PlanItem("glo-d1",  "100MB",      50,    "1 day",   "day",   1),
        PlanItem("glo-d2",  "500MB",      200,   "1 day",   "day",   1),
        PlanItem("glo-w1",  "2GB",        500,   "1 week",  "week",  7),
        PlanItem("glo-m1",  "2GB",        500,   "1 month", "month", 30),
        PlanItem("glo-m2",  "5GB",        1000,  "1 month", "month", 30),
        PlanItem("glo-m3",  "10GB",       2000,  "1 month", "month", 30),
        PlanItem("glo-m4",  "25GB",       5000,  "1 month", "month", 30),
        PlanItem("glo-y1",  "100GB",      30000, "1 year",  "year",  365),
    ],
    "AIRTEL": [
        PlanItem("air-d1",  "200MB",      100,   "1 day",   "day",   1),
        PlanItem("air-d2",  "1GB",        300,   "1 day",   "day",   1),
        PlanItem("air-w1",  "2GB",        500,   "1 week",  "week",  7),
        PlanItem("air-m1",  "1.5GB",      400,   "1 month", "month", 30),
        PlanItem("air-m2",  "4GB",        1000,  "1 month", "month", 30),
        PlanItem("air-m3",  "10GB",       2500,  "1 month", "month", 30),
        PlanItem("air-m4",  "20GB",       5000,  "1 month", "month", 30),
    ],
    "9MOBILE": [
        PlanItem("9mb-d1",  "150MB",      100,   "1 day",   "day",   1),
        PlanItem("9mb-w1",  "1GB",        400,   "1 week",  "week",  7),
        PlanItem("9mb-m1",  "1.5GB",      500,   "1 month", "month", 30),
        PlanItem("9mb-m2",  "4.5GB",      1500,  "1 month", "month", 30),
        PlanItem("9mb-m3",  "11GB",       3000,  "1 month", "month", 30),
    ],
}

CABLE_PLANS = {
    "DSTV": [
        PlanItem("DSTV-PADI",         "DStv Padi",         2950,  "1 month", "month", 30, 65),
        PlanItem("DSTV-YANGA",        "DStv Yanga",        3950,  "1 month", "month", 30, 75),
        PlanItem("DSTV-CONFAM",       "DStv Confam",       6200,  "1 month", "month", 30, 101),
        PlanItem("DSTV-COMPACT",      "DStv Compact",      11500, "1 month", "month", 30, 155),
        PlanItem("DSTV-COMPACT-PLUS", "DStv Compact Plus", 16600, "1 month", "month", 30, 195),
        PlanItem("DSTV-PREMIUM",      "DStv Premium",      24500, "1 month", "month", 30, 247),
    ],
    "GOTV": [
        PlanItem("GOTV-SMALLIE", "GOtv Smallie", 1575,  "1 month", "month", 30, 45),
        PlanItem("GOTV-JINJA",   "GOtv Jinja",   3300,  "1 month", "month", 30, 65),
        PlanItem("GOTV-JOLLI",   "GOtv Jolli",   4850,  "1 month", "month", 30, 95),
        PlanItem("GOTV-MAX",     "GOtv Max",     7200,  "1 month", "month", 30, 115),
        PlanItem("GOTV-SUPA",    "GOtv Supa",    9600,  "1 month", "month", 30, 145),
    ],
    "STARTIMES": [
        PlanItem("ST-NOVA",    "StarTimes Nova",    1200, "1 month", "month", 30, 40),
        PlanItem("ST-BASIC",   "StarTimes Basic",   2300, "1 month", "month", 30, 60),
        PlanItem("ST-CLASSIC", "StarTimes Classic", 3200, "1 month", "month", 30, 80),
        PlanItem("ST-SUPER",   "StarTimes Super",   4900, "1 month", "month", 30, 100),
    ],
}

# Meter numbers that will fail validation in demo mode (for testing failure path)
INVALID_METERS = {"0000000000", "1111111111", "9999999999"}


def _gen_ref() -> str:
    """Generate a realistic BelPower reference number."""
    chars = string.digits
    return "BP-" + "".join(random.choices(chars, k=10))


def _gen_token() -> str:
    """Generate a realistic electricity token."""
    parts = ["".join(random.choices(string.digits, k=4)) for _ in range(5)]
    return "-".join(parts)


# ── Mock client ───────────────────────────────────────────────────────────────

class MockBackendAPI:
    """
    Mimics BackendAPI exactly — same method signatures, same return types.
    All calls return realistic fixture data with a small simulated delay.
    """

    async def _delay(self):
        """Simulate network latency."""
        await asyncio.sleep(0.3)

    # ── User ──────────────────────────────────────────────────────────────────

    async def get_user_profile(
        self, user_id: str, session_id: Optional[str] = None
    ) -> Optional[UserProfile]:
        await self._delay()
        logger.info(f"[DEMO] get_user_profile({user_id})")
        return DEMO_USER

    async def get_wallet_balance(
        self, user_id: str, session_id: Optional[str] = None
    ) -> Optional[float]:
        await self._delay()
        logger.info(f"[DEMO] get_wallet_balance({user_id})")
        return DEMO_USER.wallet_balance

    # ── Providers ─────────────────────────────────────────────────────────────

    async def get_electricity_providers(
        self, session_id: Optional[str] = None
    ) -> list[Provider]:
        await self._delay()
        return ELECTRICITY_PROVIDERS

    async def get_network_providers(
        self, session_id: Optional[str] = None
    ) -> list[Provider]:
        await self._delay()
        return NETWORK_PROVIDERS

    async def get_cable_providers(
        self, session_id: Optional[str] = None
    ) -> list[Provider]:
        await self._delay()
        return CABLE_PROVIDERS

    # ── Plans ─────────────────────────────────────────────────────────────────

    async def get_data_plans(
        self, network: str, session_id: Optional[str] = None
    ) -> list[PlanItem]:
        await self._delay()
        plans = DATA_PLANS.get(network.upper(), [])
        logger.info(f"[DEMO] get_data_plans({network}) → {len(plans)} plans")
        return plans

    async def get_cable_plans(
        self, provider: str, session_id: Optional[str] = None
    ) -> list[PlanItem]:
        await self._delay()
        plans = CABLE_PLANS.get(provider.upper(), [])
        logger.info(f"[DEMO] get_cable_plans({provider}) → {len(plans)} plans")
        return plans

    # ── Validation ────────────────────────────────────────────────────────────

    async def verify_meter(
        self, meter: str, disco: str, session_id: Optional[str] = None
    ) -> MeterVerification:
        await self._delay()

        if meter in INVALID_METERS:
            logger.info(f"[DEMO] verify_meter({meter}) → INVALID")
            return MeterVerification(is_valid=False)

        # Generate realistic customer data
        names = [
            ("ADEBAYO", "OLUWAFEMI"),
            ("CHUKWU", "NGOZI"),
            ("IBRAHIM", "MUSA"),
            ("OKAFOR", "CHIDINMA"),
            ("HASSAN", "ABDULLAHI"),
        ]
        last, first = random.choice(names)
        addresses = [
            "14 Allen Avenue, Ikeja",
            "7 Admiralty Way, Lekki",
            "22 Wuse Zone 5, Abuja",
            "3 Aba Road, Port Harcourt",
            "19 Ring Road, Ibadan",
        ]

        logger.info(f"[DEMO] verify_meter({meter}) → VALID")
        return MeterVerification(
            is_valid=         True,
            customer_name=    f"{first} {last}",
            customer_address= random.choice(addresses),
            meter_number=     meter,
            disco=            disco.upper(),
            meter_type=       "prepaid",
        )

    # ── Purchases ─────────────────────────────────────────────────────────────

    async def buy_airtime(
        self,
        user_id: str,
        phone: str,
        network: str,
        amount: float,
        session_id: Optional[str] = None,
    ) -> PurchaseResult:
        await self._delay()
        logger.info(f"[DEMO] buy_airtime → {network} {phone} ₦{amount}")

        if amount > DEMO_USER.wallet_balance:
            return PurchaseResult(
                success=False, error="insufficient_balance",
                message=f"Your wallet balance is insufficient. "
                        f"You need ₦{amount:,.0f} but have ₦{DEMO_USER.wallet_balance:,.2f}.",
            )

        _deduct(amount)
        return PurchaseResult(
            success=   True,
            reference= _gen_ref(),
            status=    "completed",
            message=   "Airtime purchase successful",
        )

    async def buy_data(
        self,
        user_id: str,
        phone: str,
        network: str,
        data_bundle: str,
        amount: float,
        session_id: Optional[str] = None,
    ) -> PurchaseResult:
        await self._delay()
        logger.info(f"[DEMO] buy_data → {network} {data_bundle} {phone} ₦{amount}")

        if amount > DEMO_USER.wallet_balance:
            return PurchaseResult(
                success=False, error="insufficient_balance",
                message=f"Your wallet balance is insufficient. "
                        f"You need ₦{amount:,.0f} but have ₦{DEMO_USER.wallet_balance:,.2f}.",
            )

        _deduct(amount)
        return PurchaseResult(
            success=   True,
            reference= _gen_ref(),
            status=    "completed",
            message=   "Data purchase successful",
        )

    async def buy_electricity(
        self,
        user_id: str,
        meter: str,
        disco: str,
        amount: float,
        session_id: Optional[str] = None,
    ) -> PurchaseResult:
        await self._delay()
        logger.info(f"[DEMO] buy_electricity → {disco} {meter} ₦{amount}")

        if amount > DEMO_USER.wallet_balance:
            return PurchaseResult(
                success=False, error="insufficient_balance",
                message=f"Your wallet balance is insufficient. "
                        f"You need ₦{amount:,.0f} but have ₦{DEMO_USER.wallet_balance:,.2f}.",
            )

        # Calculate realistic units (approx 55 kWh per ₦1000 for IKEDC tariff band A)
        units = round((amount / 1000) * 55.2, 1)

        _deduct(amount)
        return PurchaseResult(
            success=   True,
            reference= _gen_ref(),
            status=    "completed",
            message=   "Electricity payment successful",
            token=     _gen_token(),
            units=     units,
        )

    async def buy_cable(
        self,
        user_id: str,
        smartcard: str,
        provider: str,
        package_name: str,
        amount: float,
        session_id: Optional[str] = None,
    ) -> PurchaseResult:
        await self._delay()
        logger.info(f"[DEMO] buy_cable → {provider} {package_name} {smartcard} ₦{amount}")

        if amount > DEMO_USER.wallet_balance:
            return PurchaseResult(
                success=False, error="insufficient_balance",
                message=f"Your wallet balance is insufficient. "
                        f"You need ₦{amount:,.0f} but have ₦{DEMO_USER.wallet_balance:,.2f}.",
            )

        _deduct(amount)
        return PurchaseResult(
            success=   True,
            reference= _gen_ref(),
            status=    "completed",
            message=   "Cable subscription successful",
        )

    # ── Transactions ──────────────────────────────────────────────────────────

    async def get_transaction_history(
        self,
        user_id: str,
        page: int = 1,
        limit: int = 20,
        session_id: Optional[str] = None,
    ) -> dict:
        await self._delay()
        # Return realistic looking transaction history
        return {
            "transactions": [
                {
                    "id":         "tx-001",
                    "reference":  "BP-9823741650",
                    "service":    "electricity",
                    "amount_paid": 5000,
                    "status":     "completed",
                    "created_at": "2026-07-28T10:00:00.000Z",
                },
                {
                    "id":         "tx-002",
                    "reference":  "BP-1234567890",
                    "service":    "data",
                    "amount_paid": 1500,
                    "status":     "completed",
                    "created_at": "2026-07-25T14:30:00.000Z",
                },
                {
                    "id":         "tx-003",
                    "reference":  "BP-5566778899",
                    "service":    "airtime",
                    "amount_paid": 500,
                    "status":     "completed",
                    "created_at": "2026-07-20T09:15:00.000Z",
                },
                {
                    "id":         "tx-004",
                    "reference":  "BP-1122334455",
                    "service":    "cable",
                    "amount_paid": 11500,
                    "status":     "completed",
                    "created_at": "2026-07-15T16:45:00.000Z",
                },
            ],
            "pagination": {"total": 4, "page": 1, "limit": 20, "totalPages": 1},
        }

    async def get_transaction(
        self, transaction_id: str, session_id: Optional[str] = None
    ) -> Optional[dict]:
        await self._delay()
        return {
            "id":         transaction_id,
            "reference":  _gen_ref(),
            "service":    "airtime",
            "amount_paid": 500,
            "status":     "completed",
            "created_at": "2026-07-28T10:00:00.000Z",
        }

    async def requery_transaction(
        self, reference: str, session_id: Optional[str] = None
    ) -> Optional[PurchaseResult]:
        await self._delay()
        return PurchaseResult(
            success=   True,
            reference= reference,
            status=    "completed",
        )