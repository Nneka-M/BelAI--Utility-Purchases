"""
monitoring.py
-------------
Centralised setup for all observability tooling.

Sentry    — error tracking, unhandled exceptions, performance traces
LangSmith — LLM call tracing, prompt inspection, latency, token counts

Usage:
    # In main.py, call this before anything else:
    from src.monitoring import setup_monitoring
    setup_monitoring()

    # In gemini_client.py, the @traceable decorator handles LangSmith automatically.
    # Sentry is passive — it hooks into FastAPI and catches exceptions globally.

Environment variables needed:
    LANGCHAIN_API_KEY  — from smith.langchain.com (yes, it's LANGCHAIN not LANGSMITH)
    LANGCHAIN_PROJECT  — your project name in LangSmith, e.g. "belpower-chatbot"
    LANGCHAIN_TRACING_V2=true  — enables tracing
"""

import logging
import os

logger = logging.getLogger(__name__)


def setup_monitoring() -> None:
    """
    Call once at application startup.
    Safe to call even if env vars are missing — each tool degrades gracefully.
    """
    _setup_langsmith()
    logger.info("Monitoring setup complete.")


# ── LangSmith ─────────────────────────────────────────────────────────────────

def _setup_langsmith() -> None:
    api_key = os.getenv("LANGCHAIN_API_KEY", "")
    if not api_key:
        logger.info("LANGCHAIN_API_KEY not set — LangSmith tracing disabled.")
        return

    # LangSmith is activated purely via environment variables —
    # the @traceable decorator in gemini_client.py does the rest.
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    os.environ.setdefault("LANGCHAIN_PROJECT",    os.getenv("LANGSMITH_PROJECT"))

    try:
        from langsmith import Client
        client = Client()
        # Verify the API key works — raises if invalid
        list(client.list_projects())
        logger.info(
            f"LangSmith tracing enabled → "
            f"project: {os.getenv('LANGCHAIN_PROJECT')}"
        )
    except ImportError:
        logger.warning("langsmith not installed. Run: pip install langsmith")
    except Exception as e:
        logger.warning(f"LangSmith connection check failed: {e} — tracing may not work.")