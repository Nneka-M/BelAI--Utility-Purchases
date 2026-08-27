"""
mock_backend.py
---------------
Static mock data replacing all BelPower backend API calls.
Returns realistic Nigerian utility data so the demo conversation flows naturally.
"""

import uuid
from dataclasses import dataclass
from typing import Optional


@dataclass
class UserProfile:
    user_id: str
    first_name: str = "Demo"
    last_name: str = "User"
    email: str = "demo@belpower.ng"
    phone: str = ""
    status: str = "active"
    wallet_balance: float = 0.0


@dataclass
class PlanItem:
    id: str
    name: str
    price: float
    validity: Optional[str] = None
    time_unit: Optional[str] = None
    duration: Optional[int] = None
    channels: Optional[int] = None


@dataclass
class MeterVerification:
    is_valid: bool
    customer_name: str = ""
    customer_address: str = ""
    meter_number: str = ""
    disco: str = ""
    meter_type: str = "prepaid"


@dataclass
class PurchaseResult:
    success: bool
    reference: str = ""
    status: str = ""
    message: str = ""
    token: Optional[str] = None
    units: Optional[float] = None
    error: Optional[str] = None


@dataclass
class Provider:
    code: str
    name: str
    state: Optional[str] = None


# ── Static data ───────────────────────────────────────────────────────────────

_ELECTRICITY_PROVIDERS = [
    Provider("IKEDC",  "Ikeja Electric",              "Lagos"),
    Provider("EKEDC",  "Eko Electric",                "Lagos"),
    Provider("AEDC",   "Abuja Electric",              "FCT"),
    Provider("PHEDC",  "Port Harcourt Electric",      "Rivers"),
    Provider("EEDC",   "Enugu Electric",              "Enugu"),
    Provider("IBEDC",  "Ibadan Electric",             "Oyo"),
    Provider("KEDCO",  "Kano Electric",               "Kano"),
    Provider("KAEDCO", "Kaduna Electric",             "Kaduna"),
    Provider("BEDC",   "Benin Electric",              "Edo"),
    Provider("YEDC",   "Yola Electric",               "Adamawa"),
    Provider("JED",    "Jos Electric",                "Plateau"),
]

_NETWORK_PROVIDERS = [
    Provider("MTN",    "MTN Nigeria"),
    Provider("AIRTEL", "Airtel Nigeria"),
    Provider("GLO",    "Glo Mobile"),
    Provider("9MOBILE","9mobile"),
]

_CABLE_PROVIDERS = [
    Provider("DSTV",       "DStv"),
    Provider("GOTV",       "GOtv"),
    Provider("STARTIMES",  "Startimes"),
]

_DATA_PLANS: dict[str, list[PlanItem]] = {
    "MTN": [
        PlanItem("mtn-d1",  "100MB",   100,  "1 day",   "day",   1),
        PlanItem("mtn-d2",  "200MB",   200,  "1 day",   "day",   1),
        PlanItem("mtn-w1",  "1GB",     350,  "1 week",  "week",  7),
        PlanItem("mtn-w2",  "2GB",     600,  "1 week",  "week",  7),
        PlanItem("mtn-m1",  "1.5GB",   1000, "1 month", "month", 30),
        PlanItem("mtn-m2",  "3GB",     1500, "1 month", "month", 30),
        PlanItem("mtn-m3",  "5GB",     2000, "1 month", "month", 30),
        PlanItem("mtn-m4",  "10GB",    3500, "1 month", "month", 30),
        PlanItem("mtn-m5",  "20GB",    5000, "1 month", "month", 30),
        PlanItem("mtn-y1",  "120GB",   36000,"1 year",  "year",  365),
    ],
    "AIRTEL": [
        PlanItem("air-d1",  "100MB",   100,  "1 day",   "day",   1),
        PlanItem("air-w1",  "1.5GB",   400,  "1 week",  "week",  7),
        PlanItem("air-m1",  "2GB",     1000, "1 month", "month", 30),
        PlanItem("air-m2",  "5GB",     2000, "1 month", "month", 30),
        PlanItem("air-m3",  "10GB",    3500, "1 month", "month", 30),
        PlanItem("air-y1",  "100GB",   30000,"1 year",  "year",  365),
    ],
    "GLO": [
        PlanItem("glo-d1",  "200MB",   100,  "1 day",   "day",   1),
        PlanItem("glo-w1",  "1.8GB",   350,  "1 week",  "week",  7),
        PlanItem("glo-m1",  "3.2GB",   1000, "1 month", "month", 30),
        PlanItem("glo-m2",  "7.5GB",   2000, "1 month", "month", 30),
        PlanItem("glo-m3",  "15GB",    3500, "1 month", "month", 30),
    ],
    "9MOBILE": [
        PlanItem("9m-d1",   "150MB",   100,  "1 day",   "day",   1),
        PlanItem("9m-w1",   "1GB",     350,  "1 week",  "week",  7),
        PlanItem("9m-m1",   "2.5GB",   1000, "1 month", "month", 30),
        PlanItem("9m-m2",   "5GB",     2000, "1 month", "month", 30),
    ],
}

_CABLE_PLANS: dict[str, list[PlanItem]] = {
    "DSTV": [
        PlanItem("dstv-padi",      "DStv Padi",        2950,  "1 month", "month", 30, 45),
        PlanItem("dstv-yanga",     "DStv Yanga",        4615,  "1 month", "month", 30, 65),
        PlanItem("dstv-confam",    "DStv Confam",       7900,  "1 month", "month", 30, 100),
        PlanItem("dstv-compact",   "DStv Compact",      15700, "1 month", "month", 30, 155),
        PlanItem("dstv-compact+",  "DStv Compact Plus", 24900, "1 month", "month", 30, 175),
        PlanItem("dstv-premium",   "DStv Premium",      37000, "1 month", "month", 30, 200),
    ],
    "GOTV": [
        PlanItem("gotv-smallie",   "GOtv Smallie",      1575,  "1 month", "month", 30, 45),
        PlanItem("gotv-jinja",     "GOtv Jinja",        2715,  "1 month", "month", 30, 60),
        PlanItem("gotv-jolli",     "GOtv Jolli",        4115,  "1 month", "month", 30, 75),
        PlanItem("gotv-max",       "GOtv Max",          7600,  "1 month", "month", 30, 100),
        PlanItem("gotv-supa",      "GOtv Supa",         9600,  "1 month", "month", 30, 120),
        PlanItem("gotv-supa+",     "GOtv Supa Plus",    12500, "1 month", "month", 30, 145),
    ],
    "STARTIMES": [
        PlanItem("st-nova",        "Startimes Nova",    900,   "1 month", "month", 30, 38),
        PlanItem("st-basic",       "Startimes Basic",   2200,  "1 month", "month", 30, 70),
        PlanItem("st-smart",       "Startimes Smart",   3000,  "1 month", "month", 30, 100),
        PlanItem("st-classic",     "Startimes Classic", 2500,  "1 month", "month", 30, 85),
        PlanItem("st-super",       "Startimes Super",   4900,  "1 month", "month", 30, 130),
    ],
}


# ── Mock BackendAPI ───────────────────────────────────────────────────────────

class BackendAPI:

    async def get_user_profile(self, user_id: str, session_id=None) -> Optional[UserProfile]:
        return None  # No user accounts in demo

    async def get_wallet_balance(self, user_id: str, session_id=None) -> Optional[float]:
        return None

    async def get_electricity_providers(self, session_id=None) -> list[Provider]:
        return _ELECTRICITY_PROVIDERS

    async def get_network_providers(self, session_id=None) -> list[Provider]:
        return _NETWORK_PROVIDERS

    async def get_cable_providers(self, session_id=None) -> list[Provider]:
        return _CABLE_PROVIDERS

    async def get_data_plans(self, network: str, session_id=None) -> list[PlanItem]:
        return _DATA_PLANS.get(network.upper(), [])

    async def get_cable_plans(self, provider: str, session_id=None) -> list[PlanItem]:
        return _CABLE_PLANS.get(provider.upper(), [])

    async def verify_meter(self, meter: str, disco: str, session_id=None) -> MeterVerification:
        # Simulate a valid meter for demo purposes
        return MeterVerification(
            is_valid=True,
            customer_name="DEMO CUSTOMER",
            customer_address="12 Demo Street, Lagos",
            meter_number=meter,
            disco=disco,
            meter_type="prepaid",
        )

    async def buy_airtime(self, user_id, phone, network, amount, session_id=None) -> PurchaseResult:
        ref = f"BEL-AIR-{uuid.uuid4().hex[:8].upper()}"
        return PurchaseResult(success=True, reference=ref, status="completed",
                              message=f"₦{amount:,.0f} airtime sent to {phone}.")

    async def buy_data(self, user_id, phone, network, data_bundle, amount, session_id=None) -> PurchaseResult:
        ref = f"BEL-DAT-{uuid.uuid4().hex[:8].upper()}"
        return PurchaseResult(success=True, reference=ref, status="completed",
                              message=f"Data bundle activated for {phone}.")

    async def buy_electricity(self, user_id, meter, disco, amount, session_id=None) -> PurchaseResult:
        ref = f"BEL-ELC-{uuid.uuid4().hex[:8].upper()}"
        token = f"{uuid.uuid4().int % 10**20:020d}"  # 20-digit token
        units = round(amount / 85, 1)  # rough kWh estimate
        return PurchaseResult(success=True, reference=ref, status="completed",
                              message="Electricity token generated.", token=token, units=units)

    async def buy_cable(self, user_id, smartcard, provider, package_name, amount, session_id=None) -> PurchaseResult:
        ref = f"BEL-CAB-{uuid.uuid4().hex[:8].upper()}"
        return PurchaseResult(success=True, reference=ref, status="completed",
                              message=f"{provider} subscription renewed.")

    async def get_transaction_history(self, user_id, page=1, limit=20, session_id=None) -> dict:
        return {"transactions": [], "pagination": {}}

    async def get_transaction(self, transaction_id, session_id=None):
        return None

    async def requery_transaction(self, reference, session_id=None):
        return None
