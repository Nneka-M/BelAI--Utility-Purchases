"""
retriever.py
------------
Runtime RAG retrieval. Called by the orchestrator (prompt_builder.py) to
inject relevant KB records into the prompt before the Gemini LLM call.

Each intent maps to one or more namespaces. The retriever embeds the query
text, queries the correct namespace(s), and returns structured results the
prompt builder can format directly into the prompt.
"""

import os
import time
from dataclasses import dataclass
from typing import Optional

import google.generativeai as genai
from pinecone import Pinecone
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

# ── Config ────────────────────────────────────────────────────────────────────

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
GOOGLE_API_KEY   = os.getenv("GOOGLE_API_KEY")
INDEX_NAME       = os.getenv("PINECONE_INDEX_NAME", "utility-chatbot")
EMBED_MODEL      = "gemini-embedding-001"
EMBED_TASK_TYPE  = "RETRIEVAL_QUERY"   # different task type for queries vs docs
DEFAULT_TOP_K    = 10
PINECONE_DISABLED = os.getenv("PINECONE_DISABLED", "false").lower() == "true"
# ── Intent → namespace mapping ────────────────────────────────────────────────
#
# Some intents need multiple namespaces (e.g. buy_data needs both the bundle
# list and potentially a few-shot example for edge cases).
# many_shot is always a secondary namespace for edge case retrieval.
#
INTENT_NAMESPACES: dict[str, list[str]] = {
    "buy_cable_tv":      ["tv_plans"],
    "buy_data":          ["data_bundles"],
    "buy_electricity":   ["disco_list"],
    "buy_airtime":       [],           # no RAG needed — slots are simple
    "faq":               ["faq"],
    "customer_support":  ["faq"],
    "unknown":           [],
}

# Slot-level query overrides — used when we need very targeted retrieval
# e.g. user has selected a provider and we only want that provider's plans
SLOT_QUERY_TEMPLATES: dict[str, str] = {
    "buy_cable_tv":    "{provider} subscription plans",
    "buy_data":        "{network} {category} data bundles",
    "buy_electricity": "electricity distribution company {name}",
}

# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class RetrievalResult:
    id:        str
    text:      str
    score:     float
    metadata:  dict
    namespace: str


@dataclass
class RAGContext:
    intent:    str
    results:   list[RetrievalResult]
    namespaces_queried: list[str]

    def is_empty(self) -> bool:
        return len(self.results) == 0

    def to_prompt_block(self) -> str:
        """
        Formats retrieved records into a clean block for injection into the prompt.
        FAQ results get a different format from option list results.
        The prompt builder calls this directly.
        """
        if self.is_empty():
            return ""

        # FAQ results — return question + response template pairs
        if self.intent in ("faq", "customer_support"):
            lines = ["## Relevant FAQ entries\n"]
            for r in self.results:
                lines.append(f"Q: {r.metadata.get('question', '')}")
                lines.append(f"A: {r.metadata.get('response_template', '')}\n")
            return "\n".join(lines)

        # Standard option list results
        lines = ["## Available options (retrieved from knowledge base)\n"]
        for r in self.results:
            lines.append(f"- [{r.id}] {r.text.strip()}")
        return "\n".join(lines)

# ── Clients (lazy singleton) ──────────────────────────────────────────────────

_pinecone_index = None

def _get_index():
    global _pinecone_index
    if _pinecone_index is None:
        pc = Pinecone(api_key=PINECONE_API_KEY)
        _pinecone_index = pc.Index(INDEX_NAME)
    return _pinecone_index


def _embed_query(text: str) -> list[float]:
    genai.configure(api_key=GOOGLE_API_KEY)
    result = genai.embed_content(
        model=EMBED_MODEL,
        content=text,
        output_dimensionality=768,
        task_type=EMBED_TASK_TYPE,
    )
    return result["embedding"]

# ── Core retrieval ────────────────────────────────────────────────────────────

def _build_query_text(intent: str, slots: dict) -> str:
    """
    Build a focused query string from the active intent and filled slots.
    More specific queries = better retrieval precision.
    """
    if intent in SLOT_QUERY_TEMPLATES:
        template = SLOT_QUERY_TEMPLATES[intent]
        try:
            # Fill template with available slot values; fall back gracefully
            slot_values = {k: v.get("value", "") for k, v in slots.items() if v.get("value")}
            return template.format(**slot_values)
        except KeyError:
            pass  # Partial slots — fall through to intent-only query

    # Fallback: plain intent string is still useful for semantic search
    return intent.replace("_", " ")


def retrieve(
    intent: str,
    slots: dict,
    top_k: int = DEFAULT_TOP_K,
    score_threshold: float = 0.5,
    metadata_filter: Optional[dict] = None,
) -> RAGContext:
    """
    Main retrieval function called by the orchestrator.

    Args:
        intent:           Active transaction intent (e.g. 'buy_cable_tv')
        slots:            Current slot state dict (used to sharpen the query)
        top_k:            Max results per namespace query
        score_threshold:  Minimum cosine similarity to include a result
        metadata_filter:  Optional Pinecone metadata filter dict

    Returns:
        RAGContext with all matching results and a pre-formatted prompt block
    """
    namespaces = INTENT_NAMESPACES.get(intent, [])

    # No RAG needed for this intent (e.g. buy_airtime)
    if not namespaces:
        return RAGContext(intent=intent, results=[], namespaces_queried=[])

    query_text = _build_query_text(intent, slots)
    query_vector = _embed_query(query_text)
    index = _get_index()

    all_results: list[RetrievalResult] = []

    for namespace in namespaces:
        response = index.query(
            vector=query_vector,
            top_k=top_k,
            namespace=namespace,
            include_metadata=True,
            filter=metadata_filter,
        )

        for match in response.get("matches", []):
            if match["score"] < score_threshold:
                continue

            all_results.append(RetrievalResult(
                id=        match["id"],
                text=      match["metadata"].get("text", ""),
                score=     match["score"],
                metadata=  match["metadata"],
                namespace= namespace,
            ))

    # Sort by score descending across all namespaces
    all_results.sort(key=lambda r: r.score, reverse=True)

    return RAGContext(
        intent=intent,
        results=all_results,
        namespaces_queried=namespaces,
    )


# def retrieve_many_shot(situation: str, top_k: int = 3) -> list[RetrievalResult]:
#     """
#     Retrieve relevant few-shot examples for edge case handling.
#     Called separately from the main retrieve() so the prompt builder
#     can inject examples in the right position in the prompt.

#     Args:
#         situation: A short description of the current situation
#                    e.g. "user providing info out of order"
#                         "user correcting a slot mid-fill"
#                         "mid-flow intent switch"
#     """
#     query_vector = _embed_query(situation)
#     index = _get_index()

#     response = index.query(
#         vector=query_vector,
#         top_k=top_k,
#         namespace="many_shot",
#         include_metadata=True,
#     )

#     return [
#         RetrievalResult(
#             id=        m["id"],
#             text=      m["metadata"].get("text", ""),
#             score=     m["score"],
#             metadata=  m["metadata"],
#             namespace= "many_shot",
#         )
#         for m in response.get("matches", [])
#         if m["score"] >= 0.55
#     ]


def retrieve_faq(user_message: str, top_k: int = 3) -> list[RetrievalResult]:
    """
    Dedicated FAQ retrieval. Called when intent = 'faq' or 'customer_support'.
    Uses the raw user message as the query for best semantic match.

    Each result's metadata will contain:
      - question          (original FAQ question)
      - response_template (the answer to inject into the prompt)
      - keywords          (comma-separated string)
      - type, intent
    """
    query_vector = _embed_query(user_message)
    index = _get_index()

    response = index.query(
        vector=query_vector,
        top_k=top_k,
        namespace="faq",
        include_metadata=True,
    )

    return [
        RetrievalResult(
            id=        m["id"],
            text=      m["metadata"].get("text", ""),
            score=     m["score"],
            metadata=  m["metadata"],
            namespace= "faq",
        )
        for m in response.get("matches", [])
        if m["score"] >= 0.5
    ]


# ── Namespace-scoped filter helpers ───────────────────────────────────────────
#
# These are convenience wrappers for when you want to retrieve within a
# specific option_group (e.g. only DStv plans, only MTN bundles).
# The orchestrator uses these after the user selects a provider/network.
#

def retrieve_by_option_group(
    option_group: str,
    namespace: str,
    top_k: int = 15,
) -> list[RetrievalResult]:
    """
    Pull all records for a specific option_group.
    Used after provider/network selection to display the full plan list.

    Example:
        retrieve_by_option_group("dstv_tv_subscription_plans", "tv_plans")
        retrieve_by_option_group("data_bundle_monthly", "data_bundles")
    """
    index = _get_index()

    # Use a dummy query vector — we're filtering by metadata, score is irrelevant
    dummy_vector = [0.0] * 768

    response = index.query(
        vector=dummy_vector,
        top_k=top_k,
        namespace=namespace,
        include_metadata=True,
        filter={"option_group": {"$eq": option_group}},
    )

    results = [
        RetrievalResult(
            id=        m["id"],
            text=      m["metadata"].get("text", ""),
            score=     m["score"],
            metadata=  m["metadata"],
            namespace= namespace,
        )
        for m in response.get("matches", [])
    ]

    # Sort by price ascending for display
    results.sort(key=lambda r: r.metadata.get("price", 0))
    return results