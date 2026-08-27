"""
routes.py
---------
FastAPI application and all HTTP endpoints.
"""

import logging
import os
import uuid
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Header, Request, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from core.orchestrator import Orchestrator
from db.postgres import create_tables, close_pool, get_pool
from db.session_store import SessionStore
from db.turn_writer import TurnWriter
from dotenv import load_dotenv  
load_dotenv()
logger = logging.getLogger(__name__)

EXPECTED_AI_TOKEN = os.getenv("AI_TOKEN")

# ── Auth dependency ───────────────────────────────────────────────────────────

async def verify_ai_token(
    x_ai_token: str = Header(..., alias="X-AI-Token"),
) -> str:
    if x_ai_token != EXPECTED_AI_TOKEN:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-AI-Token.",
        )
    return x_ai_token


# ── Lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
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

## Authentication
Every request requires `X-AI-Token` header.

## Testing with Swagger
1. Click the **Authorize** button (top right) and enter your AI token.
2. `POST /chat/session` → copy the `session_id`.
3. `POST /chat` → paste `session_id` in the body → send message.
4. Reuse the same `session_id` for all subsequent turns.
    """,
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Singleton — one orchestrator for the lifetime of the process
orchestrator = Orchestrator()

# ── Static files + UI ─────────────────────────────────────────────────────────
_static_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

@app.get("/", include_in_schema=False)
async def serve_landing():
    return FileResponse(os.path.join(_static_dir, "landing.html"))

@app.get("/chat", include_in_schema=False)
async def serve_chat():
    return FileResponse(os.path.join(_static_dir, "index.html"))

app.mount("/static", StaticFiles(directory=_static_dir), name="static")


# ── Request / Response models ─────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message:              str           = Field(
        ..., min_length=1, max_length=2000,
        description="The user's message",
        example="I want to buy airtime",
    )
    session_id:           Optional[str] = Field(
        None,
        description="Existing session ID. Omit to auto-create a new session.",
    )
    user_id:              Optional[str] = Field(
        None,
        description="Authenticated user ID from the main platform.",
        example="user-uuid-here",
    )
    selected_option_id:   Optional[str] = Field(
        None,
        description="ID of a ui_component option the user clicked. Bypasses LLM when set.",
        example="DSTV-COMPACT",
    )
    selected_option_type: Optional[str] = Field(
        None,
        description="Type of the selected option: provider | bouquet | bundle | bundle_category | disco | network",
        example="bouquet",
    )

    class Config:
        json_schema_extra = {
            "example": {
                "message":              "I want to buy data",
                "session_id":           None,
                "user_id":              "user-uuid-here",
                "selected_option_id":   None,
                "selected_option_type": None,
            }
        }


class ChatResponse(BaseModel):
    session_id:         str
    transaction_id:     Optional[str]   = None
    response:           str
    intent:             str
    transaction_status: str
    requires_payment:   bool            = False
    error:              bool            = False


class SessionInitRequest(BaseModel):
    user_id: Optional[str] = Field(
        None,
        description="Known user ID from the main platform.",
        example="user-uuid-here",
    )


class SessionInitResponse(BaseModel):
    session_id: str
    user_id:    Optional[str]
    created_at: str
    message:    str = "Session initialised. Send your first message to /chat."


class SessionInfoResponse(BaseModel):
    session_id:  str
    user_id:     Optional[str]
    status:      str
    created_at:  str
    last_active: str


class TurnRecord(BaseModel):
    turn_id:           str
    user_message:      str
    bot_response:      str
    intent:            Optional[str]
    intent_confidence: Optional[str]
    created_at:        str


class HistoryResponse(BaseModel):
    session_id:  str
    total_turns: int
    turns:       list[TurnRecord]


class HealthResponse(BaseModel):
    status:  str
    version: str = "0.1.0"


# ── Routes ────────────────────────────────────────────────────────────────────

@app.post(
    "/chat",
    response_model=ChatResponse,
    summary="Send a message",
    tags=["Chat"],
    dependencies=[Depends(verify_ai_token)],
)
async def chat(
    body:            ChatRequest,
    x_ai_session_id: Optional[str] = Header(None, alias="X-AI-Session-Id"),
):
    """
    Main conversation endpoint.

    Session resolution order:
      1. `session_id` in the request body  (preferred — frontend persists this)
      2. `X-AI-Session-Id` header          (fallback for header-based clients)
      3. Auto-generated UUID               (first message with no session)

    Always pass `user_id` in the body so purchases can be attributed correctly.
    """
    # Resolve session ID — body takes priority over header
    resolved_session_id = body.session_id or x_ai_session_id or None

    if body.selected_option_id and body.selected_option_type:
        result = await orchestrator.handle_selection(
            option_id=   body.selected_option_id,
            option_type= body.selected_option_type,
            session_id=  resolved_session_id or "",
            user_id=     body.user_id,
        )
    else:
        result = await orchestrator.handle_turn(
            user_message= body.message,
            session_id=   resolved_session_id,
            user_id=      body.user_id,
        )

    return ChatResponse(
        session_id=         result.session_id,
        transaction_id=     result.transaction_id,
        response=           result.response_text,
        intent=             result.intent,
        transaction_status= result.transaction_status,
        requires_payment=   result.requires_payment,
        error=              result.error,
    )


@app.post(
    "/chat/session",
    response_model=SessionInitResponse,
    summary="Initialise a new session",
    tags=["Session"],
    status_code=201,
    dependencies=[Depends(verify_ai_token)],
)
async def init_session(
    body:            SessionInitRequest,
    x_ai_session_id: Optional[str] = Header(None, alias="X-AI-Session-Id"),
):
    """
    Explicitly create a session before sending the first message.
    If `X-AI-Session-Id` is provided it will be used as the session ID,
    otherwise a new UUID is generated.
    """
    session_store = SessionStore()
    session_id    = x_ai_session_id or str(uuid.uuid4())
    session       = await session_store.create(
        session_id= session_id,
        user_id=    body.user_id,
    )

    return SessionInitResponse(
        session_id= session["session_id"],
        user_id=    session.get("user_id"),
        created_at= str(session["created_at"]),
    )


@app.get(
    "/chat/session/{session_id}",
    response_model=SessionInfoResponse,
    summary="Get session info",
    tags=["Session"],
    dependencies=[Depends(verify_ai_token)],
)
async def get_session(session_id: str):
    """Fetch metadata for an existing session."""
    session_store = SessionStore()
    session       = await session_store.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    return SessionInfoResponse(
        session_id=  session["session_id"],
        user_id=     session.get("user_id"),
        status=      session["status"],
        created_at=  str(session["created_at"]),
        last_active= str(session["last_active"]),
    )


@app.delete(
    "/chat/session/{session_id}",
    summary="Close a session",
    tags=["Session"],
    status_code=204,
    dependencies=[Depends(verify_ai_token)],
)
async def close_session(session_id: str):
    """Mark a session as closed."""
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
    dependencies=[Depends(verify_ai_token)],
)
async def get_history(session_id: str, limit: int = 50):
    """Retrieve conversation history for a session, oldest first."""
    limit = min(limit, 200)

    session_store = SessionStore()
    session       = await session_store.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    turn_writer = TurnWriter()
    raw_turns   = await turn_writer.get_turns_for_session(session_id, limit=limit)

    turns = [
        TurnRecord(
            turn_id=           t["turn_id"],
            user_message=      t["user_message"],
            bot_response=      t["bot_response"],
            intent=            t.get("intent"),
            intent_confidence= t.get("intent_confidence"),
            created_at=        str(t["created_at"]),
        )
        for t in raw_turns
    ]

    return HistoryResponse(
        session_id=  session_id,
        total_turns= len(turns),
        turns=       turns,
    )


# ── Health ────────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health():
    return HealthResponse(status="ok")


@app.get("/health/db", tags=["Health"])
async def health_db():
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


# ── Debug endpoint (remove in production) ────────────────────────────────────

@app.get(
    "/debug/session/{session_id}",
    summary="Debug session state",
    tags=["Health"],
    dependencies=[Depends(verify_ai_token)],
)
async def debug_session(session_id: str):
    """
    Returns full internal state for a session — active transaction,
    slot state, and last N turns. Use this to diagnose memory issues.
    """
    from db.transaction_store import TransactionStore
    from db.turn_writer import TurnWriter
    import json

    session_store     = SessionStore()
    transaction_store = TransactionStore()
    turn_writer       = TurnWriter()

    session    = await session_store.get(session_id)
    active_tx  = await transaction_store.get_active(session_id)
    raw_turns  = await turn_writer.get_turns_for_session(session_id, limit=10)

    tx_turns = []
    if active_tx:
        tx_turns = await turn_writer.get_turns_for_transaction(
            active_tx["transaction_id"]
        )

    return {
        "session": {
            "session_id":  session["session_id"]  if session else None,
            "user_id":     session["user_id"]      if session else None,
            "status":      session["status"]       if session else None,
            "last_active": str(session["last_active"]) if session else None,
        } if session else None,

        "active_transaction": {
            "transaction_id": active_tx["transaction_id"],
            "intent":         active_tx["intent"],
            "status":         active_tx["status"],
            "slots":          active_tx.get("slots", {}),
            "created_at":     str(active_tx["created_at"]),
        } if active_tx else None,

        "session_turns_count": len(raw_turns),
        "transaction_turns_count": len(tx_turns),

        "last_3_session_turns": [
            {
                "role":         t.get("role"),
                "user_message": t.get("user_message", "")[:120],
                "bot_response": t.get("bot_response", "")[:120],
                "intent":       t.get("intent"),
            }
            for t in raw_turns[-3:]
        ],

        "transaction_turns": [
            {
                "role":    t.get("role"),
                "message": (t.get("user_message") or t.get("bot_response", ""))[:120],
            }
            for t in tx_turns
        ],
    }


# ── Raw backend probe (remove in production) ──────────────────────────────────

@app.get(
    "/debug/backend/{path:path}",
    summary="Probe raw backend response",
    tags=["Health"],
    dependencies=[Depends(verify_ai_token)],
)
async def debug_backend(path: str):
    """
    Calls the backend API at the given path and returns the raw response.
    Use this to inspect the actual response shape without any parsing.

    Examples:
      GET /debug/backend/bills/providers/cable
      GET /debug/backend/bills/providers/network
      GET /debug/backend/bills/providers/electricity
      GET /debug/backend/bills/data/plans?network=MTN
      GET /debug/backend/bills/cable/plans?provider=DSTV
      GET /debug/backend/users/profile/me
    """
    import httpx
    from src.integrations.backend_api import API_V1, _headers

    try:
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.get(
                f"{API_V1}/{path}",
                headers=_headers(),
            )
            return {
                "status_code": resp.status_code,
                "raw":         resp.json(),
            }
    except Exception as e:
        return {"error": str(e)}