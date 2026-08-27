"""
orchestrator.py
---------------
The central coordinator for every conversation turn. It is the only file
that imports from all other layers — nothing else should cross-cut this way.

Responsibility order per turn:
  1.  Session resolution   — load or create session
  2.  Timeout check        — 30-min inactivity handling
  3.  Transaction load     — active tx + slot state from DB/cache
  4.  Buy-again detection  — pre-fill slots from last completed tx
  5.  RAG pre-fetch        — fetch options if intent is already known
  6.  Many-shot retrieval  — edge case examples if situation warrants it
  7.  Prompt build         — assemble full prompt via prompt_builder
  8.  Gemini call          — single unified LLM call
  9.  Response handling    — parse envelope, route based on flags
  10. Slot merge           — merge newly extracted slots into state
  11. Validation           — backend API calls for meter/smartcard numbers
  12. FSM advance          — update transaction status
  13. Intent switch guard  — warn user, await confirmation
  14. RAG re-fetch         — if Gemini signals requires_rag mid-turn
  15. DB write             — persist turn + updated slot state
  16. Response return      — clean TurnResult back to the API layer
"""

import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from core.prompt_builder import (
    SessionContext,
    SlotState,
    ConversationTurn,
    build_prompt,
    build_prefill_slot_state,
    _get_required_slots,
)
from llm.gemini_client import (
    GeminiClient,
    GeminiResponse,
    GeminiError,
    build_fallback_response,
    gemini_client,
)
from rag.retriever import (
    retrieve,
    retrieve_faq,
    retrieve_by_option_group,
    RAGContext,
)
from db.session_store import SessionStore
from db.transaction_store import TransactionStore
from db.turn_writer import TurnWriter
from validation.validators import validate_slot
from integrations.mock_backend_api import MockBackendAPI, PurchaseResult
import os

def _get_backend_api():
    """Return mock or real backend depending on DEMO_MODE env var."""
    if os.getenv("DEMO_MODE", "false").lower() == "true":
        import logging
        logging.getLogger(__name__).info("DEMO_MODE=true — using MockBackendAPI")
        return MockBackendAPI()
    return MockBackendAPI()
# ui_components removed — re-add when UI layer is ready

logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

SESSION_TIMEOUT_MINUTES = 30

# Intents that need RAG before we can even respond meaningfully
RAG_REQUIRED_INTENTS = {"buy_cable", "buy_data", "buy_electricity"}

# Slots that always need backend validation before the tx can proceed
VALIDATION_REQUIRED_SLOTS = {
    "meter_number":    "buy_electricity",
    "smartcard_number": "buy_cable",
}

# Situations that trigger many-shot retrieval
MANY_SHOT_SITUATIONS = {
    "out_of_order":   "user providing multiple slot values at once out of order",
    "slot_correction": "user correcting a previously filled slot",
    "intent_switch":  "user switching intent mid-transaction",
    "mid_flow_faq":   "user asking an FAQ question mid-transaction",
    "buy_again":      "user wants to repeat a previous transaction",
}

# ── Result type returned to the API layer ─────────────────────────────────────

@dataclass
class TurnResult:
    """Everything the API route needs to respond to the client."""
    session_id:         str
    transaction_id:     Optional[str]
    response_text:      str
    intent:             str
    transaction_status: str
    requires_payment:   bool = False
    error:              bool = False
    debug: dict         = field(default_factory=dict)


# ── Orchestrator ──────────────────────────────────────────────────────────────

class Orchestrator:

    def __init__(self):
        self.session_store      = SessionStore()
        self.transaction_store  = TransactionStore()
        self.turn_writer        = TurnWriter()
        self.backend_api        = _get_backend_api()
        self.client             = gemini_client   # singleton

    # ── Public entry point ────────────────────────────────────────────────────

    async def handle_turn(
        self,
        user_message: str,
        session_id:   Optional[str] = None,
        user_id:      Optional[str] = None,
    ) -> TurnResult:
        """
        Called by the API route on every incoming message.
        Returns a TurnResult regardless of what happens internally.
        """
        try:
            return await self._process_turn(user_message, session_id, user_id)
        except Exception as e:
            logger.exception(f"Unhandled error in orchestrator: {e}")
            return TurnResult(
                session_id=session_id or "unknown",
                transaction_id=None,
                response_text=(
                    "Something went wrong on our end. "
                    "Please try again or contact support."
                ),
                intent="unknown",
                transaction_status="idle",
                error=True,
            )

    # ── Core turn pipeline ────────────────────────────────────────────────────

    async def _process_turn(
        self,
        user_message: str,
        session_id:   Optional[str],
        user_id:      Optional[str],
    ) -> TurnResult:

        # ── Step 1: Session resolution ────────────────────────────────────────
        session, is_new_session = await self._resolve_session(session_id, user_id)
        session_id = session["session_id"]

        # ── Step 2: Timeout check ─────────────────────────────────────────────
        is_timeout, active_tx = await self._check_timeout(session)

        if is_timeout and active_tx:
            # Surface a resume prompt instead of processing the message normally.
            # The next user message will then be handled as a normal turn with
            # the active transaction context intact.
            return await self._handle_timeout_resume(
                session_id, active_tx, user_message, user_id
            )

        # ── Step 3: Load user profile + wallet balance ───────────────────────
        user_profile  = None
        wallet_balance = None
        if user_id:
            user_profile   = await self.backend_api.get_user_profile(user_id, session_id)
            wallet_balance = await self.backend_api.get_wallet_balance(user_id, session_id)
            # Use the backend's canonical user_id (in case frontend sent something else)
            if user_profile:
                user_id = user_profile.user_id

        # ── Step 4: Load active transaction + slot state ──────────────────────
        if not active_tx:
            active_tx = await self.transaction_store.get_active(session_id)

        slot_state   = self._load_slot_state(active_tx)
        active_intent = active_tx["intent"] if active_tx else None

        # ── Step 4: Buy-again detection ───────────────────────────────────────
        buy_again_phrases = {"buy again", "same thing", "repeat", "do it again", "same one"}
        is_buy_again = any(p in user_message.lower() for p in buy_again_phrases)
        last_tx = None

        if is_buy_again and not active_tx:
            last_tx = await self.transaction_store.get_last_completed(
                user_id=user_id or session_id
            )
            if last_tx:
                active_intent = last_tx["intent"]
                slot_state    = build_prefill_slot_state(last_tx, active_intent)

        # ── Step 5: Load conversation history ─────────────────────────────────
        history = await self._load_history(
            session_id=session_id,
            transaction_id=active_tx["transaction_id"] if active_tx else None,
        )

        # ── Step 6: RAG pre-fetch ─────────────────────────────────────────────
        # If we already know the intent, fetch options before the LLM call
        # so they're available in the prompt on the first pass.
        rag_context = None
        if active_intent and active_intent in RAG_REQUIRED_INTENTS:
            rag_context = await self._fetch_rag(active_intent, slot_state)

        # FAQ intent — use raw message for better semantic match
        if active_intent in ("faq", "customer_support"):
            faq_results = retrieve_faq(user_message)
            rag_context = RAGContext(
                intent=active_intent,
                results=faq_results,
                namespaces_queried=["faq"],
            )

        # ── Step 7: Many-shot retrieval ───────────────────────────────────────
        many_shot = self._detect_and_fetch_many_shot(
            user_message=user_message,
            slot_state=slot_state,
            active_intent=active_intent,
            is_buy_again=is_buy_again,
        )

        # ── Step 8: Build prompt ─────────────────────────────────────────────
        session_ctx = SessionContext(
            session_id=         session_id,
            user_id=            user_id,
            transaction_id=     active_tx["transaction_id"] if active_tx else None,
            transaction_status= active_tx["status"] if active_tx else "idle",
            active_intent=      active_intent,
            slot_state=         slot_state,
            history=            history,
            last_completed_transaction= last_tx,
            is_returning_user=  not is_new_session,
            is_timeout_resume=  False,
            user_first_name=    user_profile.first_name  if user_profile else None,
            user_last_name=     user_profile.last_name   if user_profile else None,
            user_email=         user_profile.email       if user_profile else None,
            user_phone=         user_profile.phone       if user_profile else None,
            wallet_balance=     wallet_balance,
        )

        built = build_prompt(
            user_message=user_message,
            session_ctx=session_ctx,
            rag_context=rag_context,
            many_shot_examples=many_shot,
        )

        # ── Step 9: Gemini call ───────────────────────────────────────────────
        llm_result = self.client.call(
            system_instruction=built.system_instruction,
            contents=built.contents,
            context_summary=built.context_summary,
        )

        if isinstance(llm_result, GeminiError):
            fallback = build_fallback_response(llm_result)
            await self._write_turn(
                session_id=session_id,
                transaction_id=active_tx["transaction_id"] if active_tx else None,
                user_message=user_message,
                bot_response=fallback.response,
                gemini_response=fallback,
            )
            return TurnResult(
                session_id=session_id,
                transaction_id=active_tx["transaction_id"] if active_tx else None,
                response_text=fallback.response,
                intent="unknown",
                transaction_status=active_tx["status"] if active_tx else "idle",
                error=True,
            )

        # ── Step 10: Handle RAG re-fetch ──────────────────────────────────────
        # Gemini signals requires_rag=true when it needs option lists but
        # the intent was only just classified this turn (no pre-fetch ran).
        if llm_result.requires_rag and not rag_context:
            rag_context = await self._fetch_rag(llm_result.intent, slot_state)
            if not rag_context.is_empty():
                # Rebuild prompt with RAG injected and call again
                session_ctx.active_intent = llm_result.intent
                built = build_prompt(
                    user_message=user_message,
                    session_ctx=session_ctx,
                    rag_context=rag_context,
                    many_shot_examples=many_shot,
                )
                llm_result = self.client.call(
                    system_instruction=built.system_instruction,
                    contents=built.contents,
                    context_summary=built.context_summary + " [rag-refetch]",
                )
                if isinstance(llm_result, GeminiError):
                    llm_result = build_fallback_response(llm_result)

        # ── Step 11: Intent switch guard ──────────────────────────────────────
        if self._is_intent_switch(llm_result.intent, active_intent, active_tx):
            response_text, switched = await self._handle_intent_switch(
                new_intent=llm_result.intent,
                active_tx=active_tx,
                session_id=session_id,
                user_message=user_message,
                llm_result=llm_result,
            )
            if not switched:
                # User hasn't confirmed — return the warning message
                await self._write_turn(
                    session_id=session_id,
                    transaction_id=active_tx["transaction_id"],
                    user_message=user_message,
                    bot_response=response_text,
                    gemini_response=llm_result,
                )
                return TurnResult(
                    session_id=session_id,
                    transaction_id=active_tx["transaction_id"],
                    response_text=response_text,
                    intent=active_intent,
                    transaction_status=active_tx["status"],
                )

        # ── Step 12: Create transaction on first purchase intent ─────────────
        # Do this BEFORE slot merge so the transaction exists for history
        # on the very next turn, even if no slots were extracted this turn.
        purchase_intents = {"buy_airtime","buy_data","buy_electricity","buy_cable"}
        if (
            llm_result.intent in purchase_intents
            and not active_tx
            and llm_result.intent not in ("faq", "customer_support", "unknown")
        ):
            active_tx = await self.transaction_store.create(
                session_id= session_id,
                intent=     llm_result.intent,
                user_id=    user_id,
            )
            # Initialise empty slot state for this intent
            required = _get_required_slots(llm_result.intent)
            slot_state = SlotState(
                intent=     llm_result.intent,
                slots=      {},
                slots_meta= {
                    "required":          required,
                    "filled":            [],
                    "pending":           required.copy(),
                    "failed_validation": [],
                },
            )

        # ── Step 13: Slot merge ───────────────────────────────────────────────
        active_tx, slot_state = await self._merge_slots(
            llm_result=llm_result,
            active_tx=active_tx,
            slot_state=slot_state,
            session_id=session_id,
        )

        # ── Step 13: Backend validation ───────────────────────────────────────
        if llm_result.needs_backend_validation():
            llm_result, slot_state, active_tx = await self._run_validation(
                requires_validation=llm_result.requires_validation,
                slot_state=slot_state,
                active_tx=active_tx,
                session_id=session_id,
                session_ctx=session_ctx,
                built=built,
            )

        # ── Step 14: FSM advance + purchase execution ────────────────────────
        active_tx, purchase_override = await self._advance_fsm(
            llm_result= llm_result,
            active_tx=  active_tx,
            slot_state= slot_state,
            session_id= session_id,
            user_id=    user_id,
        )
        # If the purchase returned a real result, use that as the response
        # instead of Gemini's generic "transaction completed" text
        if purchase_override:
            llm_result.response = purchase_override

        # ── Step 15: Write turn to DB ─────────────────────────────────────────
        await self._write_turn(
            session_id=session_id,
            transaction_id=active_tx["transaction_id"] if active_tx else None,
            user_message=user_message,
            bot_response=llm_result.response,
            gemini_response=llm_result,
        )

        # Update session last_active
        await self.session_store.touch(session_id)

        # ── Step 16: Return result ────────────────────────────────────────────
        tx_status = active_tx["status"] if active_tx else "idle"

        return TurnResult(
            session_id=session_id,
            transaction_id=active_tx["transaction_id"] if active_tx else None,
            response_text=llm_result.response,
            intent=llm_result.intent,
            transaction_status=tx_status,
            requires_payment=(tx_status == "confirming"),
            debug={
                "context_summary": built.context_summary,
                "latency_ms":      llm_result.latency_ms,
                "confidence":      llm_result.confidence,
                "rag_used":        rag_context is not None and not rag_context.is_empty(),
                "retries":         llm_result.retry_count,
            },
        )

    # ── Session helpers ───────────────────────────────────────────────────────

    async def _resolve_session(
        self,
        session_id: Optional[str],
        user_id:    Optional[str],
    ) -> tuple[dict, bool]:
        """Load existing session or create a new one. Returns (session, is_new)."""
        if session_id:
            session = await self.session_store.get(session_id)
            if session:
                return session, False

        # New session
        new_id  = str(uuid.uuid4())
        session = await self.session_store.create(
            session_id=new_id,
            user_id=user_id,
        )
        return session, True

    async def _check_timeout(
        self,
        session: dict,
    ) -> tuple[bool, Optional[dict]]:
        """
        Returns (is_timed_out, active_transaction).
        A timeout only matters if there's an active incomplete transaction.
        """
        last_active = session.get("last_active")
        if not last_active:
            return False, None

        now      = datetime.now(timezone.utc)
        delta    = (now - last_active).total_seconds() / 60

        if delta < SESSION_TIMEOUT_MINUTES:
            return False, None

        # Check if there's actually an incomplete transaction to resume
        active_tx = await self.transaction_store.get_active(session["session_id"])
        if not active_tx:
            return False, None

        return True, active_tx

    async def _handle_timeout_resume(
        self,
        session_id:  str,
        active_tx:   dict,
        user_message: str,
        user_id:     Optional[str],
    ) -> TurnResult:
        """
        User came back after 30 mins with an incomplete transaction.
        We surface a resume prompt. The transaction is NOT abandoned yet —
        we wait for the user's explicit choice.
        """
        intent  = active_tx.get("intent", "your previous purchase")
        summary = self._summarise_tx_for_resume(active_tx)

        response = (
            f"Welcome back! You were in the middle of {summary}. "
            f"Would you like to continue where you left off, or start something new?"
        )

        # Write this as a turn so the conversation history is clean
        await self._write_turn(
            session_id=session_id,
            transaction_id=active_tx["transaction_id"],
            user_message=user_message,
            bot_response=response,
            gemini_response=None,
            is_timeout_prompt=True,
        )
        await self.session_store.touch(session_id)

        return TurnResult(
            session_id=session_id,
            transaction_id=active_tx["transaction_id"],
            response_text=response,
            intent=intent,
            transaction_status="active",
        )

    def _summarise_tx_for_resume(self, tx: dict) -> str:
        """Builds a short human-readable description of an in-progress tx."""
        intent = tx.get("intent", "a purchase")
        slots  = tx.get("slots", {}).get("slots", {})

        label_map = {
            "buy_airtime":     "buying airtime",
            "buy_data":        "buying a data bundle",
            "buy_electricity": "buying electricity",
            "buy_cable":       "paying for a cable TV subscription",
        }
        label = label_map.get(intent, "a purchase")

        # Add any filled slots to make the description specific
        phone  = slots.get("phone_number",    {}).get("value")
        meter  = slots.get("meter_number",    {}).get("value")
        smart  = slots.get("smartcard_number",{}).get("value")
        amount = slots.get("amount",          {}).get("value")

        details = []
        if phone:  details.append(f"for {phone}")
        if meter:  details.append(f"meter {meter}")
        if smart:  details.append(f"smart card {smart}")
        if amount: details.append(f"₦{amount}")

        return f"{label} {' '.join(details)}".strip()

    # ── History ───────────────────────────────────────────────────────────────

    async def _load_history(
        self,
        session_id:     str,
        transaction_id: Optional[str],
    ) -> list[ConversationTurn]:
        """
        Load conversation history for context.

        Priority:
          1. Active transaction turns  — most focused, used when tx exists
          2. Recent session turns      — fallback for FAQ / first turn / idle state
             (last 6 turns max to avoid bloating the prompt)
        """
        if transaction_id:
            rows = await self.turn_writer.get_turns_for_transaction(transaction_id)
            if rows:
                return [
                    ConversationTurn(
                        role=    row["role"],
                        message= row["user_message"] if row["role"] == "user"
                                 else row["bot_response"],
                        intent=  row.get("intent"),
                    )
                    for row in rows
                ]

        # No transaction or transaction has no turns yet — use recent session turns
        # Limit to 6 (3 exchanges) to keep the prompt lean
        rows = await self.turn_writer.get_turns_for_session(session_id, limit=6)
        return [
            ConversationTurn(
                role=    row["role"],
                message= row["user_message"] if row["role"] == "user"
                         else row["bot_response"],
                intent=  row.get("intent"),
            )
            for row in rows
        ]

    # ── RAG ───────────────────────────────────────────────────────────────────

    async def _fetch_rag(
        self,
        intent:     str,
        slot_state: Optional[SlotState],
        session_id: Optional[str] = None,
    ) -> RAGContext:
        """
        Fetch context based on intent and slot state.
        Priority: backend API (live) → Pinecone fallback → static fallback.
        """
        slots = slot_state.slots if slot_state else {}

        # ── Cable TV ──────────────────────────────────────────────────────────
        if intent == "buy_cable":
            provider = slots.get("provider", {}).get("value")
            if provider:
                plans = await self.backend_api.get_cable_plans(provider, session_id)
                if plans:
                    return RAGContext(intent=intent,
                                     results=_plans_to_rag_results(plans, "tv_plans"),
                                     namespaces_queried=["tv_plans"])
            providers = await self.backend_api.get_cable_providers(session_id)
            results = _providers_to_rag_results(providers, "tv_plans") if providers else _static_tv_providers()
            return RAGContext(intent=intent, results=results, namespaces_queried=["tv_plans"])

        # ── Data bundles ──────────────────────────────────────────────────────
        if intent == "buy_data":
            network  = slots.get("network",         {}).get("value")
            duration = slots.get("bundle_category", {}).get("value")  # day/month/year

            if network:
                plans = await self.backend_api.get_data_plans(network, session_id)
                if plans:
                    # Filter by timeUnit if the user has chosen a duration
                    if duration:
                        time_map = {
                            "daily": "day", "day": "day",
                            "weekly": "week", "week": "week",
                            "monthly": "month", "month": "month",
                            "yearly": "year", "year": "year",
                            "2-months": "2months", "3-months": "3months",
                        }
                        time_unit = time_map.get(duration.lower(), duration.lower())
                        filtered = [p for p in plans if
                                    getattr(p, "time_unit", None) == time_unit
                                    or getattr(p, "validity", "").lower() == time_unit]
                        if filtered:
                            plans = filtered

                    return RAGContext(intent=intent,
                                     results=_plans_to_rag_results(plans, "data_bundles"),
                                     namespaces_queried=["data_bundles"])

            providers = await self.backend_api.get_network_providers(session_id)
            results = _providers_to_rag_results(providers, "data_bundles") if providers else _static_data_categories()
            return RAGContext(intent=intent, results=results, namespaces_queried=["data_bundles"])

        # ── Electricity ───────────────────────────────────────────────────────
        if intent == "buy_electricity":
            disco = slots.get("disco", {}).get("value")
            if not disco:
                providers = await self.backend_api.get_electricity_providers(session_id)
                if providers:
                    return RAGContext(intent=intent,
                                     results=_providers_to_rag_results(providers, "disco_list"),
                                     namespaces_queried=["disco_list"])

        return retrieve(intent, slots)


    # ── Many-shot ─────────────────────────────────────────────────────────────

    def _detect_and_fetch_many_shot(
        self,
        user_message:  str,
        slot_state:    Optional[SlotState],
        active_intent: Optional[str],
        is_buy_again:  bool,
    ) -> list:
        """
        Detect which edge case situation (if any) is occurring and retrieve
        relevant few-shot examples. Returns empty list in the common case.
        """
        msg_lower = user_message.lower()

        # Buy again
        if is_buy_again:
            return retrieve_many_shot(MANY_SHOT_SITUATIONS["buy_again"])

        # Slot correction signals
        correction_signals = ["actually", "wait", "no,", "change", "use", "instead", "different"]
        if any(s in msg_lower for s in correction_signals) and slot_state:
            return retrieve_many_shot(MANY_SHOT_SITUATIONS["slot_correction"])

        # Out-of-order: message is long and contains numbers (likely multiple slots)
        if len(user_message.split()) >= 6 and any(c.isdigit() for c in user_message):
            return retrieve_many_shot(MANY_SHOT_SITUATIONS["out_of_order"])

        return []

    # ── Intent switch ─────────────────────────────────────────────────────────

    def _is_intent_switch(
        self,
        new_intent:    str,
        active_intent: Optional[str],
        active_tx:     Optional[dict],
    ) -> bool:
        """
        Returns True if the user appears to be switching intent
        mid-transaction (not just continuing a flow or asking an FAQ).
        """
        if not active_intent or not active_tx:
            return False
        if active_tx.get("status") not in ("active", "confirming"):
            return False
        if new_intent in ("faq", "customer_support", "unknown"):
            return False   # These are handled as interruptions, not switches
        return new_intent != active_intent

    async def _handle_intent_switch(
        self,
        new_intent:  str,
        active_tx:   dict,
        session_id:  str,
        user_message: str,
        llm_result:  GeminiResponse,
    ) -> tuple[str, bool]:
        """
        Handle a detected intent switch.
        Returns (response_text, switched) where switched=True means
        the user already confirmed (e.g. said "yes cancel it").
        """
        confirm_signals = {"yes", "yeah", "yep", "sure", "ok", "okay",
                           "cancel it", "abandon", "start over"}
        msg_lower = user_message.lower()
        user_confirmed = any(s in msg_lower for s in confirm_signals)

        if user_confirmed:
            # Cancel the active transaction and allow the switch
            await self.transaction_store.update_status(
                active_tx["transaction_id"], "cancelled"
            )
            logger.info(
                f"Transaction {active_tx['transaction_id']} cancelled — "
                f"intent switch from {active_tx['intent']} to {new_intent}"
            )
            return llm_result.response, True

        # No confirmation yet — warn the user
        intent_labels = {
            "buy_airtime":     "buy airtime",
            "buy_data":        "buy data",
            "buy_electricity": "buy electricity",
            "buy_cable":       "pay for cable TV",
        }
        current_label = intent_labels.get(active_tx["intent"], "complete your current purchase")
        new_label     = intent_labels.get(new_intent, "do something else")

        warning = (
            f"You're currently in the middle of {current_label}. "
            f"Do you want to cancel that and {new_label} instead?"
        )
        return warning, False

    # ── Slot merge ────────────────────────────────────────────────────────────

    async def _merge_slots(
        self,
        llm_result: GeminiResponse,
        active_tx:  Optional[dict],
        slot_state: Optional[SlotState],
        session_id: str,
    ) -> tuple[Optional[dict], Optional[SlotState]]:
        """
        Merge newly extracted slots from this turn into the running slot state.
        Creates a new transaction if one doesn't exist yet.
        """
        extracted = llm_result.slots_extracted
        intent    = llm_result.intent

        if not extracted and not slot_state:
            # Nothing to merge — FAQ, unknown intent, or no slots yet
            return active_tx, slot_state

        # Transaction should already exist from Step 12 above.
        # This guard is a safety net only — shouldn't normally fire.
        if not active_tx and intent not in ("faq", "customer_support", "unknown"):
            active_tx = await self.transaction_store.create(
                session_id=session_id,
                intent=intent,
                user_id=None,
            )

        if not active_tx:
            return active_tx, slot_state

        # Initialise slot state if this is the first turn of the transaction
        if not slot_state:
            required = _get_required_slots(intent)
            slot_state = SlotState(
                intent=intent,
                slots={},
                slots_meta={
                    "required":          required,
                    "filled":            [],
                    "pending":           required.copy(),
                    "failed_validation": [],
                },
            )

        # Merge extracted values into slot state
        for slot_name, value in extracted.items():
            if value is None:
                continue

            existing = slot_state.slots.get(slot_name, {})

            # Don't overwrite a validated slot unless user explicitly corrected it
            if existing.get("status") == "validated" and not self._is_correction(slot_name):
                continue

            slot_state.slots[slot_name] = {
                "value":         value,
                "status":        "collected",
                "source":        "user_provided",
                "attempts":      existing.get("attempts", 0) + 1,
                "user_confirmed": True,
                "validation":    None,
            }

        # Recompute meta
        required = slot_state.slots_meta.get("required", [])
        filled   = [s for s in required if slot_state.slots.get(s, {}).get("value")]
        pending  = [s for s in required if s not in filled]

        slot_state.slots_meta["filled"]  = filled
        slot_state.slots_meta["pending"] = pending

        # Persist updated slot state to DB
        await self.transaction_store.update_slots(
            transaction_id=active_tx["transaction_id"],
            intent=intent,
            slots=slot_state.slots,
            slots_meta=slot_state.slots_meta,
        )

        return active_tx, slot_state

    def _is_correction(self, slot_name: str) -> bool:
        """
        Placeholder — in a full implementation this reads a flag set by
        the slot correction many-shot detection. For now returns False
        (correction handling is done via the LLM response + re-prompt).
        """
        return False

    # ── Backend validation ────────────────────────────────────────────────────

    async def _run_validation(
        self,
        requires_validation: list[str],
        slot_state:  SlotState,
        active_tx:   dict,
        session_id:  str,
        session_ctx: "SessionContext",
        built:       "BuiltPrompt",
    ) -> tuple[GeminiResponse, SlotState, dict]:
        """
        Run backend validation for slots that require it (meter number, smartcard).
        On success: marks slot as validated, fills derived slots.
        On failure: marks slot as failed, increments attempts, triggers re-prompt.
        Returns updated (llm_result, slot_state, active_tx).
        """
        from core.prompt_builder import BuiltPrompt

        for slot_name in requires_validation:
            slot_data = slot_state.slots.get(slot_name, {})
            value     = slot_data.get("value")

            if not value:
                continue

            # Call validator (meter API, smartcard API etc.)
            validation_result = await validate_slot(
                slot_name=slot_name,
                value=value,
                context=slot_state.slots,
            )

            if validation_result["valid"]:
                # Mark slot validated
                slot_state.slots[slot_name]["status"]     = "validated"
                slot_state.slots[slot_name]["validation"] = validation_result

                # Fill derived slots from validation response
                for derived_key, derived_value in validation_result.get("derived", {}).items():
                    slot_state.slots[derived_key] = {
                        "value":          derived_value,
                        "status":         "confirmed",
                        "source":         "derived",
                        "derived_from":   slot_name,
                        "user_confirmed": True,
                        "attempts":       0,
                        "validation":     None,
                    }
                    # Add to filled if it's a required slot
                    if derived_key not in slot_state.slots_meta["filled"]:
                        slot_state.slots_meta["filled"].append(derived_key)

                # Remove from pending if present
                slot_state.slots_meta["pending"] = [
                    s for s in slot_state.slots_meta["pending"] if s != slot_name
                ]

            else:
                # Validation failed
                attempts = slot_state.slots[slot_name].get("attempts", 1)
                slot_state.slots[slot_name]["status"]   = "validation_failed"
                slot_state.slots[slot_name]["attempts"] = attempts

                if slot_name not in slot_state.slots_meta["failed_validation"]:
                    slot_state.slots_meta["failed_validation"].append(slot_name)

                # Clear the bad value so the slot is re-prompted
                slot_state.slots[slot_name]["value"] = None

                # After 2 failures, escalate to support
                if attempts >= 2:
                    error_msg = (
                        f"I've had trouble validating that {slot_name.replace('_', ' ')}. "
                        f"Please double-check the number, or contact our support team for help."
                    )
                else:
                    error_msg = validation_result.get(
                        "error_message",
                        f"That {slot_name.replace('_', ' ')} doesn't seem to be valid. "
                        f"Could you check it and try again?"
                    )

                # Return a GeminiResponse that surfaces the validation error
                from llm.gemini_client import GeminiResponse as GR
                error_response = GR(
                    intent=active_tx["intent"],
                    confidence="high",
                    transaction_status="active",
                    context_used=True,
                    slots_extracted={},
                    requires_validation=[],
                    requires_rag=False,
                    response=error_msg,
                )
                # Persist updated slot state
                await self.transaction_store.update_slots(
                    transaction_id=active_tx["transaction_id"],
                    intent=active_tx["intent"],
                    slots=slot_state.slots,
                    slots_meta=slot_state.slots_meta,
                )
                return error_response, slot_state, active_tx

        # All validations passed — persist and return
        await self.transaction_store.update_slots(
            transaction_id=active_tx["transaction_id"],
            intent=active_tx["intent"],
            slots=slot_state.slots,
            slots_meta=slot_state.slots_meta,
        )

        # Re-call Gemini now that derived slots are filled and validation passed.
        # This gives the model the validated customer name etc. to include in
        # the next response (e.g. "I found meter for JOHN DOE — is that correct?")
        from core.prompt_builder import build_prompt, SessionContext
        session_ctx.slot_state = slot_state
        rebuilt = build_prompt(
            user_message="[validation passed — continue flow]",
            session_ctx=session_ctx,
        )
        updated_result = self.client.call(
            system_instruction=rebuilt.system_instruction,
            contents=rebuilt.contents,
            context_summary=rebuilt.context_summary + " [post-validation]",
        )
        if isinstance(updated_result, GeminiError):
            updated_result = build_fallback_response(updated_result)

        return updated_result, slot_state, active_tx

    # ── FSM advance ───────────────────────────────────────────────────────────

    async def _advance_fsm(
        self,
        llm_result:  GeminiResponse,
        active_tx:   Optional[dict],
        slot_state:  Optional[SlotState],
        session_id:  str,
        user_id:     Optional[str] = None,
    ) -> tuple[Optional[dict], Optional[str]]:
        """
        Advance the transaction FSM.
        When status moves to confirming and user says confirm → execute purchase.
        Returns (updated_tx, override_response_text | None).
        override_response_text is set when the purchase result needs to
        replace Gemini's response (e.g. show real token, handle failure).
        """
        if not active_tx:
            return active_tx, None

        tx_id      = active_tx["transaction_id"]
        new_status = llm_result.transaction_status
        current    = active_tx.get("status", "idle")
        override   = None

        allowed = _allowed_transitions(current)
        if new_status not in allowed:
            logger.warning(f"Illegal FSM transition {current} → {new_status} — ignoring")
            return active_tx, None

        # ── User confirmed — execute the purchase ─────────────────────────────
        if current == "confirming" and new_status == "completed":
            result, override = await self._execute_purchase(
                active_tx=  active_tx,
                slot_state= slot_state,
                user_id=    user_id,
                session_id= session_id,
            )
            if not result.success:
                # Purchase failed — stay in confirming or go to failed
                new_status = "failed" if result.error != "insufficient_balance" else "confirming"
                override   = result.message

        if new_status != current:
            await self.transaction_store.update_status(tx_id, new_status)
            active_tx["status"] = new_status

            if new_status == "completed":
                await self.transaction_store.write_purchase(
                    transaction_id= tx_id,
                    slot_state=     slot_state,
                    intent=         active_tx["intent"],
                )

        return active_tx, override

    async def _execute_purchase(
        self,
        active_tx:  dict,
        slot_state: Optional[SlotState],
        user_id:    Optional[str],
        session_id: str,
    ) -> tuple["PurchaseResult", Optional[str]]:
        """
        Call the correct backend purchase endpoint based on intent.
        Returns (PurchaseResult, override_response_text | None).
        """
        PR = PurchaseResult
        if not user_id:
            user_id = "demo-user-001"

        intent = active_tx.get("intent", "")
        slots  = slot_state.slots if slot_state else {}

        def sv(key): return str(slots.get(key, {}).get("value", ""))
        def fv(key):
            v = slots.get(key, {}).get("value")
            return float(v) if v else 0.0

        try:
            if intent == "buy_airtime":
                result = await self.backend_api.buy_airtime(
                    user_id=    user_id,
                    phone=      sv("phone_number"),
                    network=    sv("network").upper(),
                    amount=     fv("amount"),
                    session_id= session_id,
                )

            elif intent == "buy_data":
                result = await self.backend_api.buy_data(
                    user_id=     user_id,
                    phone=       sv("phone_number"),
                    network=     sv("network").upper(),
                    data_bundle= sv("bundle_id"),
                    amount=      fv("bundle_amount") or fv("amount"),
                    session_id=  session_id,
                )

            elif intent == "buy_electricity":
                result = await self.backend_api.buy_electricity(
                    user_id=    user_id,
                    meter=      sv("meter_number"),
                    disco=      sv("disco").upper(),
                    amount=     fv("amount"),
                    session_id= session_id,
                )

            elif intent == "buy_cable":
                result = await self.backend_api.buy_cable(
                    user_id=      user_id,
                    smartcard=    sv("smartcard_number"),
                    provider=     sv("provider").upper(),
                    package_name= sv("bouquet_id"),
                    amount=       fv("bouquet_amount") or fv("amount"),
                    session_id=   session_id,
                )

            else:
                return PR(success=False, error="unknown_intent",
                          message="I couldn't process that purchase."), None

        except Exception as e:
            logger.exception(f"_execute_purchase failed: {e}")
            return PR(success=False, error="unknown",
                      message="Something went wrong processing your purchase. Please try again."), None

        if not result.success:
            logger.warning(f"Purchase failed for {intent}: {result.error} — {result.message}")
            return result, result.message

        # ── Build success response ─────────────────────────────────────────────
        # Store reference in slot state so receipt can display it
        if slot_state and result.reference:
            slot_state.slots["backend_reference"] = {
                "value": result.reference, "status": "confirmed",
                "source": "derived", "user_confirmed": True,
            }

        # Craft the success message based on service type
        if intent == "buy_electricity" and result.token:
            override = (
                f"✅ Payment successfull"
                f"🔑 Token: {result.token}"
                f"⚡ Units: {result.units} kWh"
                f"Reference: {result.reference}"
            )
        elif intent == "buy_airtime":
            override = (
                f"✅ ₦{fv('amount'):,.0f} airtime sent to {sv('phone_number')}!"
                f"Reference: {result.reference}"
            )
        elif intent == "buy_data":
            override = (
                f"✅ Data bundle activated for {sv('phone_number')}!"
                f"Reference: {result.reference}"
            )
        elif intent == "buy_cable":
            override = (
                f"✅ {sv('provider')} subscription renewed!"
                f"Reference: {result.reference}"
            )
        else:
            override = f"✅ Purchase successful! Reference: {result.reference}"

        return result, override

    # ── DB write ──────────────────────────────────────────────────────────────

    async def _write_turn(
        self,
        session_id:      str,
        transaction_id:  Optional[str],
        user_message:    str,
        bot_response:    str,
        gemini_response: Optional[GeminiResponse],
        is_timeout_prompt: bool = False,
    ) -> None:
        """Write the current turn to conversation_turns."""
        await self.turn_writer.write(
            turn_id=str(uuid.uuid4()),
            session_id=session_id,
            transaction_id=transaction_id,
            user_message=user_message,
            bot_response=bot_response,
            intent=gemini_response.intent if gemini_response else None,
            intent_confidence=gemini_response.confidence if gemini_response else None,
            context_used=gemini_response.context_used if gemini_response else False,
            latency_ms=gemini_response.latency_ms if gemini_response else 0,
            is_timeout_prompt=is_timeout_prompt,
        )

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _load_slot_state(self, active_tx: Optional[dict]) -> Optional[SlotState]:
        """Reconstruct SlotState from the JSONB stored in the transaction row."""
        if not active_tx:
            return None

        slot_json = active_tx.get("slots")
        if not slot_json:
            return None

        return SlotState(
            intent=slot_json.get("intent", active_tx.get("intent", "")),
            slots=slot_json.get("slots", {}),
            slots_meta=slot_json.get("slots_meta", {
                "required": [],
                "filled":   [],
                "pending":  [],
                "failed_validation": [],
            }),
        )

    # ── UI component builder ──────────────────────────────────────────────────

    # def _build_ui_component(
    #     self,
    #     intent:       str,
    #     rag_context:  object,
    #     slot_state:   Optional[SlotState],
    #     tx_status:    str,
    # ) -> Optional[UIComponent]:
    #     """
    #     Decide which UI component (if any) to attach to this response.
    #     Called just before returning TurnResult.

    #     Rules:
    #       - confirming status → receipt + confirm buttons
    #       - RAG results present + intent needs selection → option/category select
    #       - everything else → None (plain text response)
    #     """
    #     if tx_status in ("confirming", "completed") and slot_state:
    #         reference = slot_state.slots.get("backend_reference", {}).get("value")
    #         return build_receipt(
    #             intent=    intent,
    #             slots=     slot_state.slots,
    #             reference= reference,
    #             completed= (tx_status == "completed"),
    #         )

    #     if not rag_context or rag_context.is_empty():
    #         return None

    #     slots = slot_state.slots if slot_state else {}

    #     # ── Cable TV ──────────────────────────────────────────────────────────
    #     if intent == "buy_cable":
    #         provider = slots.get("provider", {}).get("value")
    #         if not provider:
    #             return build_option_select(
    #                 title="Choose your TV provider",
    #                 slot_target="provider",
    #                 results=rag_context.results,
    #             )
    #         return build_option_select(
    #             title=f"Choose a {provider} plan",
    #             slot_target="bouquet_id",
    #             results=rag_context.results,
    #             subtitle="Select a subscription plan",
    #         )

    #     # ── Data bundles ──────────────────────────────────────────────────────
    #     if intent == "buy_data":
    #         category = slots.get("bundle_category", {}).get("value")
    #         if not category:
    #             return build_category_select(
    #                 title="Choose a bundle duration",
    #                 slot_target="bundle_category",
    #                 results=rag_context.results,
    #             )
    #         return build_option_select(
    #             title=f"{category.title()} data bundles",
    #             slot_target="bundle_id",
    #             results=rag_context.results,
    #             subtitle="Select a bundle",
    #         )

    #     # ── Electricity — DISCO list ──────────────────────────────────────────
    #     if intent == "buy_electricity":
    #         disco = slots.get("disco", {}).get("value")
    #         if not disco and rag_context.results:
    #             return build_option_select(
    #                 title="Choose your electricity provider",
    #                 slot_target="disco",
    #                 results=rag_context.results,
    #             )

    #     return None

    # ── Transaction history/status UI ─────────────────────────────────────────

    # async def _handle_transaction_intent(
    #     self,
    #     intent:     str,
    #     user_id:    str,
    #     session_id: str,
    # ) -> Optional[UIComponent]:
    #     """
    #     Fetch and render transaction history or status as a UI component.
    #     Called by the orchestrator when intent is transaction_history
    #     or transaction_status.
    #     """
    #     if intent == "transaction_history":
    #         data = await self.backend_api.get_transaction_history(
    #             user_id=user_id, session_id=session_id
    #         )
    #         txs = data.get("transactions", [])
    #         if txs:
    #             return build_transaction_history(txs)
    #     return None

    # ── Handle structured selection (click, not free text) ────────────────────

    async def handle_selection(
        self,
        option_id:    str,
        option_type:  str,
        session_id:   str,
        user_id:      Optional[str] = None,
    ) -> TurnResult:
        """
        Fast path for when the user clicks an option card instead of typing.
        Writes the slot directly — no Gemini call needed.
        Returns the next prompt (what to collect next or the receipt).
        """
        try:
            return await self._process_selection(option_id, option_type, session_id, user_id)
        except Exception as e:
            logger.exception(f"Error in handle_selection: {e}")
            return TurnResult(
                session_id=session_id,
                transaction_id=None,
                response_text="Something went wrong. Please try again.",
                intent="unknown",
                transaction_status="idle",
                error=True,
            )

    async def _process_selection(
        self,
        option_id:   str,
        option_type: str,
        session_id:  str,
        user_id:     Optional[str],
    ) -> TurnResult:
        # Load active transaction
        session, _ = await self._resolve_session(session_id, user_id)
        active_tx   = await self.transaction_store.get_active(session_id)
        slot_state  = self._load_slot_state(active_tx)

        if not active_tx or not slot_state:
            return TurnResult(
                session_id=session_id,
                transaction_id=None,
                response_text="I lost track of your session. Could you start again?",
                intent="unknown",
                transaction_status="idle",
                error=True,
            )

        intent = active_tx["intent"]

        # ── Map option_type to slot_name ──────────────────────────────────────
        slot_map = {
            "provider":        "provider",
            "bouquet":         "bouquet_id",
            "bundle_category": "bundle_category",
            "bundle":          "bundle_id",
            "disco":           "disco",
            "network":         "network",
        }
        slot_name = slot_map.get(option_type)
        if not slot_name:
            logger.warning(f"Unknown option_type '{option_type}'")
            return TurnResult(
                session_id=session_id,
                transaction_id=active_tx["transaction_id"],
                response_text="I didn't recognise that selection. Please try again.",
                intent=intent,
                transaction_status=active_tx["status"],
                error=True,
            )

        # ── Write slot directly ───────────────────────────────────────────────
        slot_state.slots[slot_name] = {
            "value":          option_id,
            "status":         "confirmed",
            "source":         "user_selection",   # distinguishes click from type
            "user_confirmed": True,
            "attempts":       1,
            "validation":     None,
        }

        # Recompute meta
        required = slot_state.slots_meta.get("required", [])
        filled   = [s for s in required if slot_state.slots.get(s, {}).get("value")]
        pending  = [s for s in required if s not in filled]
        slot_state.slots_meta["filled"]  = filled
        slot_state.slots_meta["pending"] = pending

        await self.transaction_store.update_slots(
            transaction_id=active_tx["transaction_id"],
            intent=intent,
            slots=slot_state.slots,
            slots_meta=slot_state.slots_meta,
        )

        # ── Decide what happens next ──────────────────────────────────────────
        # If there are still pending slots that need RAG (next selection step)
        # fetch them immediately so the response includes the next component.
        rag_context = None
        next_response = ""

        if pending:
            # Check if next pending slot needs a RAG-backed selector
            rag_needed_slots = {"bundle_id", "bouquet_id", "bundle_category", "disco"}
            next_slot = pending[0]

            if next_slot in rag_needed_slots:
                rag_context = await self._fetch_rag(intent, slot_state)

            # Ask Gemini what to say next (short call — just needs the response text)
            session_ctx = SessionContext(
                session_id=session_id,
                user_id=user_id,
                transaction_id=active_tx["transaction_id"],
                transaction_status="active",
                active_intent=intent,
                slot_state=slot_state,
                history=[],
            )
            built = build_prompt(
                user_message=f"[user selected {option_type}: {option_id}]",
                session_ctx=session_ctx,
                rag_context=rag_context,
            )
            llm_result = self.client.call(
                system_instruction=built.system_instruction,
                contents=built.contents,
                context_summary=f"post-selection {option_type}={option_id}",
            )
            if isinstance(llm_result, GeminiError):
                llm_result = build_fallback_response(llm_result)
            next_response = llm_result.response

        else:
            # All slots filled — advance to confirming
            await self.transaction_store.update_status(
                active_tx["transaction_id"], "confirming"
            )
            active_tx["status"] = "confirming"
            next_response = "Here's your order summary. Please confirm to proceed."

        # Build UI component for the next step
        ui = self._build_ui_component(
            intent=intent,
            rag_context=rag_context,
            slot_state=slot_state,
            tx_status=active_tx["status"],
        )

        # Write turn
        await self._write_turn(
            session_id=session_id,
            transaction_id=active_tx["transaction_id"],
            user_message=f"[selected: {option_type}={option_id}]",
            bot_response=next_response,
            gemini_response=None,
        )
        await self.session_store.touch(session_id)

        return TurnResult(
            session_id=session_id,
            transaction_id=active_tx["transaction_id"],
            response_text=next_response,
            intent=intent,
            transaction_status=active_tx["status"],
            requires_payment=(active_tx["status"] == "confirming"),
            ui_component=ui,
        )


# ── FSM transition table ──────────────────────────────────────────────────────

def _allowed_transitions(current: str) -> set[str]:
    """Valid next states from a given state."""
    table = {
        "idle":       {"idle", "active"},
        "active":     {"active", "confirming", "cancelled", "failed"},
        "confirming": {"confirming", "active", "completed", "cancelled", "failed"},
        "completed":  {"idle"},
        "cancelled":  {"idle"},
        "failed":     {"idle", "active"},
    }
    return table.get(current, {"idle"})


# ── Static fallbacks ─────────────────────────────────────────────────────────
# Used when Pinecone does not have the option_group record yet.

def _plans_to_rag_results(plans: list, namespace: str) -> list:
    """Convert backend PlanItem list to RetrievalResult list for RAG context."""
    from rag.retriever import RetrievalResult
    results = []
    for p in plans:
        validity_str = getattr(p, "validity", "") or ""
        time_unit    = getattr(p, "time_unit", "") or ""
        duration     = getattr(p, "duration", None)

        # Build a rich text description for Gemini to present
        desc_parts = [p.name, f"₦{p.price:,.0f}"]
        if validity_str:
            desc_parts.append(validity_str)
        if getattr(p, "channels", None):
            desc_parts.append(f"{p.channels} channels")

        results.append(RetrievalResult(
            id=        p.id,
            text=      " | ".join(desc_parts),
            score=     1.0,
            metadata={
                "name":      p.name,
                "price":     p.price,
                "validity":  validity_str,
                "time_unit": time_unit,
                "duration":  duration,
                "channels":  getattr(p, "channels", 0) or 0,
            },
            namespace= namespace,
        ))
    return results


def _providers_to_rag_results(providers: list, namespace: str) -> list:
    """Convert backend Provider list to RetrievalResult list for RAG context."""
    from rag.retriever import RetrievalResult
    return [
        RetrievalResult(
            id=        p.code,
            text=      p.name + (f" ({p.state})" if p.state else ""),
            score=     1.0,
            metadata={"name": p.name, "code": p.code, "state": p.state or ""},
            namespace= namespace,
        )
        for p in providers
    ]


def _static_tv_providers() -> list:
    from rag.retriever import RetrievalResult
    providers = [("provider_dstv", "DStv"), ("provider_gotv", "GOtv"), ("provider_startimes", "Startimes")]
    return [
        RetrievalResult(id=pid, text=name, score=1.0,
                        metadata={"name": name, "option_group": "tv_providers"},
                        namespace="tv_plans")
        for pid, name in providers
    ]


def _static_data_categories() -> list:
    from rag.retriever import RetrievalResult
    cats = [("cat_daily","Daily"),("cat_weekly","Weekly"),("cat_monthly","Monthly"),
            ("cat_2months","2-Months"),("cat_3months","3-Months"),("cat_yearly","Yearly")]
    return [
        RetrievalResult(id=cid, text=name, score=1.0,
                        metadata={"name": name, "option_group": "data_bundle_categories"},
                        namespace="data_bundles")
        for cid, name in cats
    ]


# ── Singleton ─────────────────────────────────────────────────────────────────

orchestrator = Orchestrator()
