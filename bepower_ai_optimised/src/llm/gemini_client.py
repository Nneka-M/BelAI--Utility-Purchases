"""
gemini_client.py
----------------
Thin wrapper around the Gemini API. Responsible for:
  - Making the API call with the built prompt
  - Enforcing JSON-only output mode
  - Parsing and validating the JSON envelope response
  - Retrying on transient failures (rate limits, timeouts)
  - Returning a typed GeminiResponse the orchestrator can work with cleanly

This file knows nothing about slots, sessions, or business logic.
It only knows: take a prompt, call Gemini, return a structured result.
"""

import json
import logging
import os
import time
from dataclasses import dataclass, field
from typing import Optional
from langsmith import wrappers
from google import genai
from google.genai import types
from google.api_core.exceptions import ResourceExhausted, ServiceUnavailable

logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────

GOOGLE_API_KEY  = os.environ["GOOGLE_API_KEY"]
GEMINI_MODEL    = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
# MAX_OUTPUT_TOKENS =
TEMPERATURE     = 0.2    # Low — we want consistent structured output, not creativity
MAX_RETRIES     = 3
RETRY_DELAY_S   = 2.0    # Base delay; doubles on each retry

# Valid values per the JSON envelope contract in system_prompt.py
VALID_INTENTS = {
    "buy_airtime", "buy_data", "buy_electricity",
    "buy_cable", "faq", "customer_support", "unknown",
}
VALID_CONFIDENCE   = {"high", "medium", "low"}
VALID_TX_STATUSES  = {"idle", "active", "confirming", "completed", "cancelled", "failed"}

# ── Response types ────────────────────────────────────────────────────────────

@dataclass
class GeminiResponse:
    """
    Parsed and validated response from the Gemini API.
    This is what the orchestrator receives — no raw JSON, no API objects.
    """
    # Core envelope fields
    intent: str
    confidence: str
    transaction_status: str
    context_used: bool
    slots_extracted: dict              # {slot_name: value} — this turn only
    requires_validation: list[str]
    requires_rag: bool
    response: str                      # user-facing reply text

    # Meta fields set by the client, not Gemini
    raw_json: dict = field(default_factory=dict, repr=False)
    model_used: str = ""
    latency_ms: int = 0
    retry_count: int = 0

    def is_low_confidence(self) -> bool:
        return self.confidence == "low"

    def needs_backend_validation(self) -> bool:
        return len(self.requires_validation) > 0

    def slot_value(self, name: str) -> Optional[str]:
        """Safe accessor for a specific extracted slot value."""
        return self.slots_extracted.get(name)


@dataclass
class GeminiError:
    """Returned instead of GeminiResponse when the call fails after all retries."""
    error_type: str      # "api_error" | "parse_error" | "validation_error" | "rate_limit"
    message: str
    raw_response: str = ""
    retry_count: int = 0

client= genai.Client(api_key=os.getenv(GOOGLE_API_KEY))
# ── Client ────────────────────────────────────────────────────────────────────

class GeminiClient:

    def __init__(self):
        self.client = client


    def call(
        self,
        system_instruction: str,
        contents: list[dict],
        context_summary: str = "",
    ) -> GeminiResponse | GeminiError:
        """
        Main entry point. Called by the orchestrator with the output of
        prompt_builder.build_prompt().

        Args:
            system_instruction : Full assembled system prompt
            contents           : Conversation history in Gemini message format
            context_summary    : Short string for logging (not sent to API)

        Returns:
            GeminiResponse on success, GeminiError on failure
        """
        from google.genai import types
        start_ms = _now_ms()
        last_error = None

        for attempt in range(1, MAX_RETRIES + 1):
            try:
                logger.debug(
                    f"Gemini call attempt {attempt}/{MAX_RETRIES} | {context_summary}"
                )

            #     client= wrappers.wrap_gemini(self.client,tracing_extra={
            # "tags": ["gemini", "python"],
            # "metadata": {
            #     "integration": "google-genai",
            # },
        # },)
                raw_response = self.client.models.generate_content(
                    contents=contents,
                    model= GEMINI_MODEL,
                    config= types.GenerateContentConfig(
                        system_instruction=system_instruction, 
                        temperature=TEMPERATURE,
                        response_mime_type="application/json")
                )

                latency_ms = _now_ms() - start_ms
                text = raw_response.text.strip()

                return self._parse_response(
                    text=text,
                    latency_ms=latency_ms,
                    retry_count=attempt - 1,
                )

            except ResourceExhausted as e:
                # Rate limit — wait longer before retrying
                last_error = e
                wait = RETRY_DELAY_S * (2 ** attempt)
                logger.warning(f"Rate limited. Waiting {wait}s before retry {attempt}.")
                time.sleep(wait)

            except ServiceUnavailable as e:
                # Transient API error — standard backoff
                last_error = e
                wait = RETRY_DELAY_S * attempt
                logger.warning(f"Gemini unavailable. Waiting {wait}s before retry {attempt}.")
                time.sleep(wait)

            except Exception as e:
                # Non-retryable error
                logger.error(f"Gemini call failed (non-retryable): {e}")
                return GeminiError(
                    error_type="api_error",
                    message=str(e),
                    retry_count=attempt - 1,
                )

        # Exhausted all retries
        logger.error(f"Gemini call failed after {MAX_RETRIES} retries: {last_error}")
        return GeminiError(
            error_type="rate_limit" if isinstance(last_error, ResourceExhausted) else "api_error",
            message=str(last_error),
            retry_count=MAX_RETRIES,
        )

    def _parse_response(
        self,
        text: str,
        latency_ms: int,
        retry_count: int,
    ) -> GeminiResponse | GeminiError:
        """
        Parse the raw JSON text from Gemini into a typed GeminiResponse.
        Validates all required fields and coerces types where safe.
        """

        # ── 1. Parse JSON ──────────────────────────────────────────────────────
        try:
            data = _safe_json_parse(text)
        except ValueError as e:
            logger.error(f"JSON parse failed: {e}\nRaw: {text[:300]}")
            return GeminiError(
                error_type="parse_error",
                message=f"Could not parse Gemini response as JSON: {e}",
                raw_response=text,
                retry_count=retry_count,
            )

        # ── 2. Validate required fields ────────────────────────────────────────
        missing = [f for f in _REQUIRED_FIELDS if f not in data]
        if missing:
            logger.error(f"Missing fields in Gemini response: {missing}")
            return GeminiError(
                error_type="validation_error",
                message=f"Gemini response missing required fields: {missing}",
                raw_response=text,
                retry_count=retry_count,
            )

        # ── 3. Coerce and validate field values ────────────────────────────────
        intent = str(data.get("intent", "unknown")).lower()
        if intent not in VALID_INTENTS:
            logger.warning(f"Unknown intent '{intent}' — defaulting to 'unknown'")
            intent = "unknown"

        confidence = str(data.get("confidence", "low")).lower()
        if confidence not in VALID_CONFIDENCE:
            confidence = "low"

        tx_status = str(data.get("transaction_status", "idle")).lower()
        if tx_status not in VALID_TX_STATUSES:
            tx_status = "idle"

        slots_extracted = data.get("slots_extracted", {})
        if not isinstance(slots_extracted, dict):
            slots_extracted = {}

        # Strip null values from slots — the orchestrator only wants extracted values
        slots_extracted = {
            k: v for k, v in slots_extracted.items()
            if v is not None and v != ""
        }

        requires_validation = data.get("requires_validation", [])
        if not isinstance(requires_validation, list):
            requires_validation = []

        response_text = str(data.get("response", "")).strip()
        if not response_text:
            logger.warning("Gemini returned an empty response text — using fallback.")
            response_text = (
                "I'm sorry, I didn't quite catch that. Could you please try again?"
            )

        return GeminiResponse(
            intent=intent,
            confidence=confidence,
            transaction_status=tx_status,
            context_used=bool(data.get("context_used", False)),
            slots_extracted=slots_extracted,
            requires_validation=requires_validation,
            requires_rag=bool(data.get("requires_rag", False)),
            response=response_text,
            raw_json=data,
            model_used=GEMINI_MODEL,
            latency_ms=latency_ms,
            retry_count=retry_count,
        )


# ── Helpers ───────────────────────────────────────────────────────────────────

_REQUIRED_FIELDS = [
    "intent",
    "confidence",
    "transaction_status",
    "context_used",
    "slots_extracted",
    "requires_validation",
    "requires_rag",
    "response",
]


def _safe_json_parse(text: str) -> dict:
    """
    Parse JSON from Gemini output defensively.
    Handles cases where the model wraps the JSON in markdown fences
    despite being told not to (it happens occasionally).
    """
    # Strip markdown code fences if present
    cleaned = text
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        # Remove first line (```json or ```) and last line (```)
        lines = [l for l in lines if not l.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as e:
        # Last resort: try to extract a JSON object with regex
        import re
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group())
            except json.JSONDecodeError:
                raise ValueError(f"Could not extract valid JSON: {e}")
        else:
            raise ValueError(f"No JSON object found in response: {e}")

    if not isinstance(parsed, dict):
        raise ValueError(f"Expected a JSON object, got {type(parsed).__name__}")

    return parsed


def _now_ms() -> int:
    return int(time.time() * 1000)


# ── Fallback response builder ─────────────────────────────────────────────────

def build_fallback_response(error: GeminiError) -> GeminiResponse:
    """
    When the Gemini call fails completely, the orchestrator calls this to
    get a safe fallback response rather than crashing.
    The user sees a friendly error; the error details are logged.
    """
    if error.error_type == "rate_limit":
        user_msg = (
            "I'm experiencing high demand right now. "
            "Please wait a moment and try again."
        )
    else:
        user_msg = (
            "I'm having a little trouble right now. "
            "Please try again in a moment, or contact our support team for help."
        )

    return GeminiResponse(
        intent="unknown",
        confidence="low",
        transaction_status="idle",
        context_used=False,
        slots_extracted={},
        requires_validation=[],
        requires_rag=False,
        response=user_msg,
        model_used=GEMINI_MODEL,
        latency_ms=0,
        retry_count=error.retry_count,
    )


# ── Singleton ─────────────────────────────────────────────────────────────────
# The orchestrator imports this instance directly rather than instantiating
# its own — one client, one connection pool.

gemini_client = GeminiClient()