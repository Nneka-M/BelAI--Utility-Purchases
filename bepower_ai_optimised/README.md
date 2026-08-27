# Bela — BelPower AI Assistant

Bela is a conversational AI assistant built for [BelPower](https://www.belpower.ng), a Nigerian utility payments platform. Instead of navigating forms and menus, users simply chat with Bela in plain language to buy airtime, purchase data bundles, pay electricity bills, and subscribe to cable TV — all in a single conversation.

Bela handles the full transaction lifecycle: understanding intent, collecting the required details (phone number, meter number, provider, amount, etc.), confirming with the user, and executing the purchase — responding naturally at every step.

## What Bela can do

- **Airtime top-up** — any Nigerian network (MTN, Glo, Airtel, 9mobile)
- **Data bundles** — browse and buy plans across all networks
- **Electricity tokens** — verify meter numbers and buy prepaid tokens for any DISCO
- **Cable TV subscriptions** — DStv, GOtv, StarTimes
- **Wallet balance checks** and transaction history
- **RAG-powered knowledge** — answers questions about BelPower services using a Pinecone-backed knowledge base

---

## Technical Stack

| Layer | Technology |
|---|---|
| **API server** | FastAPI (Python 3.12), Uvicorn |
| **LLM** | Google Gemini (`gemini-2.0-flash`) via `google-genai` SDK |
| **Embeddings** | Google `text-embedding-004` model |
| **Vector store** | Pinecone (for RAG knowledge retrieval) |
| **Database** | PostgreSQL (sessions, transactions, conversation turns) via `asyncpg` |
| **Frontend** | Vanilla HTML/JS + Tailwind CSS (served as static files) |
| **Auth** | Static `X-AI-Token` header on all API endpoints |
| **Package manager** | `uv` |

### Project layout

```
src/
├── core/          # Orchestrator, slot manager, transaction FSM, prompt builder
├── llm/           # Gemini client wrapper
├── rag/           # Retriever, embedder, Pinecone client
├── integrations/  # Backend API client + mock (demo mode)
├── db/            # PostgreSQL session/transaction/turn stores
├── api/           # UI component builders (receipts, option selects)
├── knowledge/     # System prompt + knowledge base documents
├── validation/    # Input validators
├── static/        # Landing page, chat UI, Bela avatar
└── routes.py      # All FastAPI endpoints
```

---

## Running locally

```powershell
# From the project root
$env:PYTHONPATH="src"; python -m uvicorn main:app --reload
```

- Landing page: `http://localhost:8000/`
- Chat UI: `http://localhost:8000/chat`
- API docs: `http://localhost:8000/docs`
