"""
prompt_builder.py
-----------------
Assembles the complete per-turn prompt for Gemini. Called by the orchestrator
on every turn BEFORE the Gemini API call.

What it assembles (in order):
  1. Static system prompt (from system_prompt.py — always present)
  2. Session context block (user_id, session_id, transaction status, buy-again info)
  3. Active slot state block (what's been collected so far)
  4. RAG context block (options list or FAQ entries — only when relevant)
  5. Many-shot examples block (dynamically retrieved edge case examples)
  6. Conversation history (active transaction turns only — scoped by transaction_id)

The final output is:
  - system_instruction : str  → passed as Gemini system instruction
  - contents           : list → the conversation history in Gemini message format

Nothing in this file calls the Gemini API — it only builds what gets sent.
"""

from dataclasses import dataclass, field
from typing import Optional

from  knowledge.system_prompt import build_system_prompt
from  rag.retriever import RAGContext, RetrievalResult


# ── Data types ────────────────────────────────────────────────────────────────

@dataclass
class ConversationTurn:
    """A single turn from Postgres conversation_turns table."""
    role: str           # "user" or "assistant"
    message: str
    intent: Optional[str] = None


@dataclass
class SlotState:
    """
    The current slot state for the active transaction.
    Mirrors the structure stored in transactions.slots JSONB.
    """
    intent: str
    slots: dict                    # {slot_name: {value, status, source, ...}}
    slots_meta: dict               # {required, filled, pending, failed_validation}


@dataclass
class SessionContext:
    """Everything the prompt builder needs to know about the current session."""
    session_id: str
    user_id: Optional[str]
    transaction_id: Optional[str]
    transaction_status: str
    active_intent: Optional[str]
    slot_state: Optional[SlotState]
    history: list[ConversationTurn] = field(default_factory=list)
    last_completed_transaction: Optional[dict] = None
    is_returning_user: bool = False
    is_timeout_resume: bool = False
    # User profile fields — populated from backend API
    user_first_name:  Optional[str]   = None
    user_last_name:   Optional[str]   = None
    user_email:       Optional[str]   = None
    user_phone:       Optional[str]   = None
    wallet_balance:   Optional[float] = None


@dataclass
class BuiltPrompt:
    """The final assembled prompt ready for the Gemini client."""
    system_instruction: str
    contents: list[dict]           # Gemini message format: [{role, parts: [{text}]}]
    context_summary: str           # Human-readable summary for logging/debugging


# ── Section builders ──────────────────────────────────────────────────────────

def _build_session_block(ctx: SessionContext) -> str:
    """
    Injects session-level context so Gemini understands where in the
    conversation lifecycle this turn sits.
    """
    lines = ["## Current Session Context"]
    lines.append(f"Session ID       : {ctx.session_id}")
    lines.append(f"Transaction ID   : {ctx.transaction_id or 'none'}")
    lines.append(f"Transaction State: {ctx.transaction_status}")
    lines.append(f"Active Intent    : {ctx.active_intent or 'none'}")

    if ctx.user_id:
        lines.append(f"User ID          : {ctx.user_id}")

    # User profile
    if ctx.user_first_name:
        full_name = f"{ctx.user_first_name} {ctx.user_last_name or ''}".strip()
        lines.append(f"User Name        : {full_name}")
    if ctx.user_phone:
        lines.append(f"User Phone       : {ctx.user_phone}")

    # Wallet balance — shown so Gemini can warn user before confirming if low
    if ctx.wallet_balance is not None:
        lines.append(f"Wallet Balance   : ₦{ctx.wallet_balance:,.2f}")
        if ctx.slot_state:
            # Warn if balance may be insufficient for active transaction
            slots = ctx.slot_state.slots
            amount = (slots.get("amount") or slots.get("bundle_amount") or
                      slots.get("bouquet_amount") or {}).get("value")
            if amount:
                try:
                    if float(amount) > ctx.wallet_balance:
                        lines.append(
                            f"⚠ WALLET WARNING : Balance ₦{ctx.wallet_balance:,.2f} may be "
                            f"insufficient for ₦{float(amount):,.2f} transaction. "
                            f"Inform the user before proceeding to confirm."
                        )
                except (ValueError, TypeError):
                    pass

    if ctx.is_timeout_resume:
        lines.append(
            "\n⚠ The user has returned after a period of inactivity. "
            "Ask if they want to continue their in-progress transaction or start fresh."
        )

    if ctx.last_completed_transaction:
        tx = ctx.last_completed_transaction
        lines.append(
            f"\nLast completed transaction: {tx.get('intent')} — "
            f"{tx.get('summary', 'details in slots below')}. "
            "If the user says 'buy again' or 'same thing', use this to pre-fill slots."
        )

    return "\n".join(lines)


def _build_slot_block(slot_state: Optional[SlotState]) -> str:
    """
    Injects the current slot state so Gemini knows what has already been
    collected and what is still pending. Prevents re-asking filled slots.
    """
    if not slot_state:
        return ""

    meta = slot_state.slots_meta
    lines = ["## Active Transaction Slot State"]
    lines.append(f"Intent   : {slot_state.intent}")
    lines.append(f"Filled   : {', '.join(meta.get('filled', [])) or 'none'}")
    lines.append(f"Pending  : {', '.join(meta.get('pending', [])) or 'none'}")

    if meta.get("failed_validation"):
        lines.append(f"Failed   : {', '.join(meta['failed_validation'])} (do not re-suggest these values)")

    lines.append("\nSlot details:")
    for slot_name, slot_data in slot_state.slots.items():
        value  = slot_data.get("value")
        status = slot_data.get("status", "empty")
        source = slot_data.get("source", "user_provided")

        if value is None:
            lines.append(f"  {slot_name:<20} : [not yet collected]")
        else:
            confirmed = slot_data.get("user_confirmed", True)
            pre_fill_note = ""
            if source in ("pre_filled", "backend_saved") and not confirmed:
                pre_fill_note = " ← PRE-FILLED, awaiting user confirmation"
            lines.append(
                f"  {slot_name:<20} : {value}  [{status}]{pre_fill_note}"
            )

            # Surface derived slots so Gemini doesn't ask for them
            if slot_data.get("source") == "derived":
                lines.append(
                    f"    (derived from {slot_data.get('derived_from', 'validation')} — do not ask user)"
                )

    return "\n".join(lines)


def _build_rag_block(rag_context: Optional[RAGContext]) -> str:
    """
    Injects the RAG retrieval results into the prompt.
    Uses the RAGContext.to_prompt_block() formatter which handles
    FAQ vs option list formatting automatically.
    """
    if not rag_context or rag_context.is_empty():
        return ""

    return rag_context.to_prompt_block()


def _build_many_shot_block(examples: list[RetrievalResult]) -> str:
    """
    Injects dynamically retrieved few-shot examples for edge case handling.
    Only injected when the retriever finds relevant examples (score >= 0.55).
    """
    if not examples:
        return ""

    lines = ["## Relevant examples for handling this situation\n"]
    for ex in examples:
        lines.append(ex.text.strip())
        lines.append("")   # blank line between examples

    return "\n".join(lines)


def _build_history_block(history: list[ConversationTurn]) -> list[dict]:
    """
    Converts the active transaction's conversation turns into Gemini's
    content format: [{role: "user"|"model", parts: [{text: "..."}]}]

    Note: Gemini uses "model" not "assistant" for the assistant role.
    History is scoped to the active transaction only — prior transactions
    are excluded to prevent intent confusion.
    """
    contents = []
    for turn in history:
        gemini_role = "model" if turn.role == "assistant" else "user"
        contents.append({
            "role": gemini_role,
            "parts": [{"text": turn.message}],
        })
    return contents


# ── Main builder ──────────────────────────────────────────────────────────────

def build_prompt(
    user_message: str,
    session_ctx: SessionContext,
    rag_context: Optional[RAGContext] = None,
    many_shot_examples: Optional[list[RetrievalResult]] = None,
    ui_component_type: Optional[str] = None,
) -> BuiltPrompt:
    """
    Main entry point. Called by the orchestrator on every turn.

    Args:
        user_message       : The raw current user message
        session_ctx        : Full session + slot + history state
        rag_context        : Retrieved KB results (bundles, plans, FAQ)
        many_shot_examples : Retrieved edge case examples

    Returns:
        BuiltPrompt with system_instruction and contents ready for Gemini
    """

    # ── 1. Build context injection sections ───────────────────────────────────
    session_block   = _build_session_block(session_ctx)
    slot_block      = _build_slot_block(session_ctx.slot_state)
    rag_block       = _build_rag_block(rag_context)
    many_shot_block = _build_many_shot_block(many_shot_examples or [])

    # ── 2. Assemble the full system instruction ────────────────────────────────
    # Order matters: static rules first, then dynamic context.
    # Gemini attends more strongly to content earlier in the system prompt,
    # so the response format contract stays at the bottom of SYSTEM_PROMPT
    # and the dynamic context is injected as a separate suffix.

    context_sections = [s for s in [
        session_block,
        slot_block,
        rag_block,
        many_shot_block,
    ] if s]  # only include non-empty sections

    context_injection = "\n\n---\n\n".join(context_sections)

    system_prompt_text = build_system_prompt(ui_component_type=ui_component_type)
    system_instruction = (
        system_prompt_text
        + "\n\n---\n\n## Runtime Context (current turn)\n\n"
        + context_injection
        if context_injection
        else system_prompt_text
    )

    # ── 3. Build conversation history in Gemini format ─────────────────────────
    contents = _build_history_block(session_ctx.history)

    # Append the current user message as the final turn
    contents.append({
        "role": "user",
        "parts": [{"text": user_message}],
    })

    # ── 4. Build a debug summary ───────────────────────────────────────────────
    context_summary = (
        f"session={session_ctx.session_id[:8]}... | "
        f"tx={str(session_ctx.transaction_id)[:8] if session_ctx.transaction_id else 'none'}... | "
        f"intent={session_ctx.active_intent or 'unknown'} | "
        f"status={session_ctx.transaction_status} | "
        f"history_turns={len(session_ctx.history)} | "
        f"rag={'yes' if rag_context and not rag_context.is_empty() else 'no'} | "
        f"few_shot={len(many_shot_examples or [])} examples"
    )

    return BuiltPrompt(
        system_instruction=system_instruction,
        contents=contents,
        context_summary=context_summary,
    )


# ── Utility: format slot state for "buy again" pre-fill ───────────────────────

def build_prefill_slot_state(last_transaction: dict, intent: str) -> SlotState:
    """
    Reconstructs a SlotState from a completed transaction's stored slots JSONB.
    Used by the orchestrator when the user says "buy again".
    All slots are marked pre_filled + user_confirmed=False so the confirmation
    step surfaces them properly.
    """
    stored_slots = last_transaction.get("slots", {}).get("slots", {})
    prefilled = {}

    for slot_name, slot_data in stored_slots.items():
        # Only carry over slots that were confirmed and validated last time
        if slot_data.get("status") in ("confirmed", "validated"):
            prefilled[slot_name] = {
                **slot_data,
                "source":          "pre_filled",
                "pre_fill_origin": "previous_transaction",
                "user_confirmed":  False,   # must re-confirm
                "status":          "pending_confirmation",
            }

    required = _get_required_slots(intent)
    filled   = [s for s in required if s in prefilled]
    pending  = [s for s in required if s not in prefilled]

    return SlotState(
        intent=intent,
        slots=prefilled,
        slots_meta={
            "required": required,
            "filled":   filled,
            "pending":  pending,
            "failed_validation": [],
        },
    )


def _get_required_slots(intent: str) -> list[str]:
    """Returns the required slots for a given intent. Mirrors SLOT_DEFINITIONS."""
    mapping = {
        "buy_airtime":        ["phone_number", "amount"],
        "buy_data":           ["phone_number", "network", "bundle_id"],
        "buy_electricity":    ["meter_number", "disco", "amount"],
        "buy_cable":          ["smartcard_number", "provider", "bouquet_id"],
        "faq":                [],
        "customer_support":   [],
        "transaction_status": [],
        "transaction_history":[],
    }
    return mapping.get(intent, [])