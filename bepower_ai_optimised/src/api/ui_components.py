"""
ui_components.py
----------------
Structured UI component models included in API responses alongside
the chatbot's text response. The frontend reads ui_component to decide
what to render — plain text, selection cards, receipt etc.

Component types:
  option_select   — scrollable card grid (bundles, bouquets, providers, DISCOs)
  category_select — pill/tab row (data bundle categories)
  confirm_buttons — Confirm / Cancel buttons (order summary)
  receipt         — styled receipt card (post-completion)
"""

from typing import Optional
from pydantic import BaseModel


class OptionItem(BaseModel):
    id:       str
    label:    str
    subtext:  Optional[str] = None
    price:    Optional[int] = None
    badge:    Optional[str] = None


class ReceiptLine(BaseModel):
    label: str
    value: str


class UIComponent(BaseModel):
    type:          str
    title:         str
    subtitle:      Optional[str]     = None
    options:       list[OptionItem]  = []
    slot_target:   Optional[str]     = None
    receipt_lines: list[ReceiptLine] = []
    confirm_label: str               = "Confirm"
    cancel_label:  str               = "Cancel"


# ── Builders ──────────────────────────────────────────────────────────────────

def build_option_select(
    title:       str,
    slot_target: str,
    results:     list,
    subtitle:    Optional[str] = None,
) -> UIComponent:
    options = []
    for r in results:
        meta  = r.metadata
        name  = meta.get("name") or r.text.strip()
        price = meta.get("price")
        options.append(OptionItem(
            id=      r.id,
            label=   name,
            subtext= _build_subtext(meta),
            price=   int(price) if price else None,
            badge=   _pick_badge(meta),
        ))
    return UIComponent(
        type=        "option_select",
        title=       title,
        subtitle=    subtitle,
        options=     options,
        slot_target= slot_target,
    )


def build_category_select(title: str, slot_target: str, results: list) -> UIComponent:
    return UIComponent(
        type=        "category_select",
        title=       title,
        options=     [OptionItem(id=r.id, label=r.metadata.get("name") or r.text.strip())
                      for r in results],
        slot_target= slot_target,
    )


def build_receipt(intent: str, slots: dict) -> UIComponent:
    return UIComponent(
        type=          "receipt",
        title=         "Order Summary",
        receipt_lines= _build_receipt_lines(intent, slots),
        confirm_label= "Confirm & Pay",
        cancel_label=  "Cancel",
    )


def build_confirm_buttons(title: str = "Ready to proceed?") -> UIComponent:
    return UIComponent(type="confirm_buttons", title=title)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _build_subtext(meta: dict) -> Optional[str]:
    parts = []
    volume = meta.get("volume_gb")
    if volume:
        parts.append(f"{volume/1024:.1f}TB" if volume >= 1024 else f"{volume}GB")
    validity = {
        "data_bundle_daily":    "1 day",
        "data_bundle_weekly":   "7 days",
        "data_bundle_monthly":  "30 days",
        "data_bundle_2-months": "60 days",
        "data_bundle_3-months": "90 days",
        "data_bundle_yearly":   "365 days",
    }.get(meta.get("option_group", ""))
    if validity:
        parts.append(validity)
    return " · ".join(parts) if parts else None


def _pick_badge(meta: dict) -> Optional[str]:
    price, volume = meta.get("price", 0), meta.get("volume_gb", 0)
    if price and volume and (volume / price) >= 0.003:
        return "Best Value"
    return None


def _build_receipt_lines(intent: str, slots: dict) -> list[ReceiptLine]:
    def v(key): return str(slots.get(key, {}).get("value", "—"))
    maps = {
        "buy_airtime":     [("Service","Airtime"),("Phone",v("phone_number")),
                            ("Network",v("network")),("Amount",f"₦{v('amount')}")],
        "buy_data":        [("Service","Data Bundle"),("Phone",v("phone_number")),
                            ("Network",v("network")),("Bundle",v("bundle_name")),
                            ("Amount",f"₦{v('bundle_amount')}")],
        "buy_electricity": [("Service","Electricity"),("Meter No",v("meter_number")),
                            ("Customer",v("customer_name")),("Type",v("meter_type").title()),
                            ("DISCO",v("disco")),("Amount",f"₦{v('amount')}")],
        "buy_cable":       [("Service","Cable TV"),("Smart Card",v("smartcard_number")),
                            ("Customer",v("customer_name")),("Provider",v("provider")),
                            ("Plan",v("bouquet_name")),("Amount",f"₦{v('bouquet_amount')}")],
    }
    return [ReceiptLine(label=l, value=val) for l, val in maps.get(intent, [])]