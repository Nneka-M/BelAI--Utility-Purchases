"""
routes.py
---------
FastAPI application and all HTTP endpoints.
The orchestrator is the only business logic layer touched here —
routes are intentionally thin: validate input, call orchestrator, return response.

Endpoints:
  POST /chat              — main conversation turn
  POST /chat/session      — initialise a new session explicitly
  GET  /chat/session/{id} — fetch session info
  GET  /chat/history/{session_id} — fetch conversation history
  DELETE /chat/session/{id} — close a session
  GET  /health            — liveness check
  GET  /health/db         — db connectivity check

Swagger UI available at /docs when running.
ReDoc available at /redoc.
"""

import logging
import uuid
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Header, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.core.orchestrator import orchestrator
from src.api.ui_components import UIComponent
from src.db.postgres import create_tables, close_pool, get_pool
from src.db.session_store import SessionStore
from src.db.turn_writer import TurnWriter

logger = logging.getLogger(__name__)


# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Run startup and shutdown tasks."""
    logger.info("Starting up — creating DB tables...")
    await create_tables()
    logger.info("Startup complete.")
    yield
    logger.info("Shutting down — closing DB pool...")
    await close_pool()


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="BelPower Chatbot API",
    description="""
Conversational utility payment assistant for BelPower.

## Endpoints
- **POST /chat** — Send a message and receive a response. Pass `session_id` 
  to continue an existing conversation; omit it to start a new one.
- **POST /chat/session** — Explicitly initialise a session before sending messages.
- **GET /chat/history/{session_id}** — Retrieve full conversation history.
- **GET /health** — Service liveness check.

## Authentication
Pass `X-User-ID` header to associate sessions with a known user (optional until
backend integration is complete).

## Testing with Swagger
1. Click **POST /chat/session** → Execute to get a `session_id`
2. Copy the `session_id`
3. Click **POST /chat** → paste the `session_id` → type a message → Execute
4. Continue the conversation by reusing the same `session_id`
    """,
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],    # tighten this in production
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response models ─────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message:    str            = Field(..., min_length=1, max_length=2000,
                                       description="The user's message",
                                       example="I want to buy airtime")
    session_id: Optional[str]  = Field(None,
                                       description="Existing session ID. Omit to start a new session.",
                                       example="550e8400-e29b-41d4-a716-446655440000")
    
    selected_option_id:   Optional[str] = Field(None,
                                                description="ID of an option the user clicked in a ui_component selection. When set, bypasses LLM slot extraction.",
                                                example="bundle_monthly_4500_10gb")
    selected_option_type: Optional[str] = Field(None,
                                                description="Type of the selected option. One of: provider, bouquet, bundle_category, bundle, disco, network.",
                                                example="bundle")

    class Config:
        json_schema_extra = {
            "example": {
                "message":    "I want to buy data",
                "session_id": None,
                "selected_option_id":   None,
                "selected_option_type": None,
            }
        }


class ChatResponse(BaseModel):
    session_id:         str
    transaction_id:     Optional[str]
    response:           str
    intent:             str
    transaction_status: str
    requires_payment:   bool                    = False
    error:              bool                    = False
    ui_component:       Optional[UIComponent]   = None

    class Config:
        json_schema_extra = {
            "example": {
                "session_id":         "550e8400-e29b-41d4-a716-446655440000",
                "transaction_id":     "7c9e6679-7425-40de-944b-e07fc1f90ae7",
                "response":           "Here are the available data bundle durations:",
                "intent":             "buy_data",
                "transaction_status": "active",
                "requires_payment":   False,
                "error":              False,
                "ui_component": {
                    "type":        "category_select",
                    "title":       "Choose a bundle duration",
                    "slot_target": "bundle_category",
                    "options": [
                        {"id": "cat_daily",   "label": "Daily"},
                        {"id": "cat_monthly", "label": "Monthly"},
                    ],
                },
            }
        }

class SessionInitRequest(BaseModel):
    user_id: Optional[str] = Field(None,
                                   description="Known user ID from the main platform.",
                                   example="user_abc123")


class SessionInitResponse(BaseModel):
    session_id:  str
    user_id:     Optional[str]
    created_at:  str
    message:     str = "Session initialised. Send your first message to /chat."


class SessionInfoResponse(BaseModel):
    session_id:   str
    user_id:      Optional[str]
    status:       str
    created_at:   str
    last_active:  str


class TurnRecord(BaseModel):
    turn_id:           str
    user_message:      str
    bot_response:      str
    intent:            Optional[str]
    intent_confidence: Optional[str]
    created_at:        str


class HistoryResponse(BaseModel):
    session_id:   str
    total_turns:  int
    turns:        list[TurnRecord]


class HealthResponse(BaseModel):
    status: str
    version: str = "0.1.0"


# ── Routes ────────────────────────────────────────────────────────────────────

@app.post(
    "/chat",
    response_model=ChatResponse,
    summary="Send a message",
    tags=["Chat"],
)
async def chat(
    body:       ChatRequest,
    x_user_id:  Optional[str] = Header(None, description="Optional user ID from main platform"),
):
    """
    Main conversation endpoint. Send a user message and receive a chatbot response.

    - Omit `session_id` on the first message — a new session will be created
      and the `session_id` returned in the response.
    - Pass `session_id` on all subsequent messages to continue the conversation.
    - Pass `X-User-ID` header if the user is authenticated on your platform."""
    # If the user clicked a UI option card, use the fast selection path
    if body.selected_option_id and body.selected_option_type:
        result = await orchestrator.handle_selection(
            option_id=body.selected_option_id,
            option_type=body.selected_option_type,
            session_id=body.session_id or "",
            user_id=x_user_id,
        )
    else:
        result = await orchestrator.handle_turn(
            user_message=body.message,
            session_id=body.session_id,
            user_id=x_user_id,
        )

    return ChatResponse(
        session_id=result.session_id,
        transaction_id=result.transaction_id,
        response=result.response_text,
        intent=result.intent,
        transaction_status=result.transaction_status,
        requires_payment=result.requires_payment,
        error=result.error,
        ui_component=result.ui_component,
    )


@app.post(
    "/chat/session",
    response_model=SessionInitResponse,
    summary="Initialise a new session",
    tags=["Session"],
    status_code=201,
)
async def init_session(
    body:      SessionInitRequest,
    x_user_id: Optional[str] = Header(None),
):
    """
    Explicitly create a session before sending the first message.
    Useful if your frontend needs a `session_id` before the user types anything
    (e.g. to display a welcome message or attach event listeners).

    You can also skip this — the `/chat` endpoint creates a session automatically
    if no `session_id` is provided.
    """
    session_store = SessionStore()
    session_id    = str(uuid.uuid4())
    user_id       = x_user_id or body.user_id

    session = await session_store.create(session_id=session_id, user_id=user_id)

    return SessionInitResponse(
        session_id=session["session_id"],
        user_id=session.get("user_id"),
        created_at=str(session["created_at"]),
    )


@app.get(
    "/chat/session/{session_id}",
    response_model=SessionInfoResponse,
    summary="Get session info",
    tags=["Session"],
)
async def get_session(session_id: str):
    """Fetch metadata for an existing session."""
    session_store = SessionStore()
    session       = await session_store.get(session_id)

    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    return SessionInfoResponse(
        session_id=session["session_id"],
        user_id=session.get("user_id"),
        status=session["status"],
        created_at=str(session["created_at"]),
        last_active=str(session["last_active"]),
    )


@app.delete(
    "/chat/session/{session_id}",
    summary="Close a session",
    tags=["Session"],
    status_code=204,
)
async def close_session(session_id: str):
    """
    Mark a session as closed. Call this when the user explicitly ends the chat.
    Any in-progress transaction will remain in the DB but won't be resumed.
    """
    session_store = SessionStore()
    session       = await session_store.get(session_id)

    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    await session_store.close(session_id)
    return


@app.get(
    "/chat/history/{session_id}",
    response_model=HistoryResponse,
    summary="Get conversation history",
    tags=["Chat"],
)
async def get_history(session_id: str, limit: int = 50):
    """
    Retrieve the conversation history for a session.
    Returns turns in chronological order, oldest first.
    `limit` controls max turns returned (default 50, max 200).
    """
    limit = min(limit, 200)

    session_store = SessionStore()
    session       = await session_store.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    turn_writer = TurnWriter()
    raw_turns   = await turn_writer.get_turns_for_session(session_id, limit=limit)

    turns = [
        TurnRecord(
            turn_id=t["turn_id"],
            user_message=t["user_message"],
            bot_response=t["bot_response"],
            intent=t.get("intent"),
            intent_confidence=t.get("intent_confidence"),
            created_at=str(t["created_at"]),
        )
        for t in raw_turns
    ]

    return HistoryResponse(
        session_id=session_id,
        total_turns=len(turns),
        turns=turns,
    )


# ── Health ────────────────────────────────────────────────────────────────────

@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Liveness check",
    tags=["Health"],
)
async def health():
    """Basic liveness check. Returns 200 if the service is running."""
    return HealthResponse(status="ok")


@app.get(
    "/health/db",
    summary="DB connectivity check",
    tags=["Health"],
)
async def health_db():
    """Check that the Postgres connection pool is alive."""
    try:
        pool = await get_pool()
        async with pool.acquire() as conn:
            await conn.fetchval("SELECT 1")
        return {"status": "ok", "db": "connected"}
    except Exception as e:
        logger.error(f"DB health check failed: {e}")
        raise HTTPException(status_code=503, detail=f"DB unavailable: {e}")


# ── Global error handler ──────────────────────────────────────────────────────

@app.exception_handler(Exception)
async def global_error_handler(request: Request, exc: Exception):
    logger.exception(f"Unhandled exception on {request.url}: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected error occurred. Please try again."},
    )