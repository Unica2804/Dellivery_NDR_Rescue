# Dellivery NDR Rescue — Architecture

## 1. System overview

Dellivery's 40-person NDR desk used to call customers from a spreadsheet, reaching ~35% of failed COD deliveries, often after the shipment was already marked for return (RTO costs ₹150–200 to the brand). This system polls the TMS NDR feed, opens a WhatsApp-style chat in the customer's language, resolves the failure into a structured outcome, writes it back to the TMS **once**, and shows every conversation in a live ops console with human takeover.

```mermaid
flowchart LR
  subgraph External
    TMS["TMS Sandbox<br/>(flaky · 30 req/min · paginated)"]
    NIM["NVIDIA NIM<br/>nemotron-3.5-lightning-30b-a3b"]
    OR["OpenRouter<br/>(LLM fallback)"]
  end

  subgraph Vercel["Vercel Python runtime (FastAPI, maxDuration 60)"]
    CRON["Reminder cron<br/>GET /api/cron/reminders"]
    ING["Ingest<br/>scripts/ingest_ndrs.py"]
    EVAL["Eval hooks<br/>POST /api/eval/..."]
    WEB["Web routes<br/>/ops, /chat/{id}"]
    ORCH["Conversation agent<br/>run_turn() + context.py"]
    CLIENT["TMS client<br/>src/tms/client.py"]
    WRITER["Idempotent writer<br/>src/tms/writes.py"]
  end

  subgraph DB["Neon Postgres (PgBouncer pooled)"]
    SHIP[("shipments")]
    CONV[("conversations")]
    MSG[("messages")]
    TL[("timeline_events")]
    LEDGER[("tms_writes")]
    LIMIT[("tms_rate_limit_hits")]
  end

  TMS -->|"GET /v1/ndr (poll)"| ING --> SHIP
  TMS -->|"GET /v1/ndr?awb"| EVAL
  TMS -->|"GET /v1/pincodes/{pin}"| ORCH
  CLIENT -->|"28/min limiter + retries"| TMS
  WRITER -->|"Idempotency-Key + read-before-retry"| CLIENT

  EVAL --> ORCH
  WEB --> ORCH
  CRON --> CONV
  ORCH --> NIM
  NIM -.->|"on failure"| OR
  ORCH --> SHIP & CONV & MSG & TL
  WRITER --> LEDGER & TL & SHIP
  LIMIT -.->|"shared 28/min window"| CLIENT
  WEB --> SHIP & CONV & MSG & TL
```

## 2. Request lifecycle

```mermaid
sequenceDiagram
    participant C as Customer / Eval grader
    participant A as FastAPI (eval.py / web/routes.py)
    participant O as Agent (orchestrator.run_turn)
    participant L as LLM (NIM + context.py)
    participant W as IdempotentWriter
    participant T as TMS Sandbox
    participant D as Neon Postgres

    C->>A: POST /api/eval/conversations {awb, tms_api_key}
    A->>T: GET /v1/ndr?awb=... (cached 120s)
    T-->>A: NDR event
    A->>D: upsert shipment + open conversation + opening message
    A-->>C: {conversation_id, messages:[opening]}

    C->>A: POST .../messages {text}
    A->>O: run_turn(conv, shipment, text)
    O->>D: save customer message + MSG_RECEIVED (masked metadata)
    O->>L: PII-masked prompt (system + history + current text)
    L-->>O: structured JSON (reply_text + outcome)
    O->>O: post-LLM validation (promises, slot, pincode serviceability)
    O->>D: store pending proposal in conversations.state
    O-->>C: proposal + "Please confirm" (no TMS write yet)

    C->>A: POST .../messages {"Haan sahi hai"}
    A->>O: run_turn(...)
    O->>O: stateful confirmation resolves pending payload
    O->>W: schedule_reattempt / update_address / switch_prepaid / confirm_rto
    W->>D: check tms_writes for deterministic key
    W->>T: POST with Idempotency-Key: awb:action:sha256(payload)
    alt response lost / 5xx / 429
        W->>T: GET /v1/shipments/{awb} (read-before-retry)
        T-->>W: shipment already updated?
        W->>D: SUCCEEDED + TMS_WRITE_VERIFIED_AFTER_DROP
    else 2xx
        W->>D: SUCCEEDED + TMS_WRITE_OK
    end
    O->>D: final agent message + MSG_SENT + status
    O-->>C: confirmation reply
```

## 3. Data model

```mermaid
erDiagram
    SHIPMENTS ||--o{ CONVERSATIONS : has
    SHIPMENTS ||--o{ TIMELINE_EVENTS : audited_by
    SHIPMENTS ||--o{ TMS_WRITES : ledger
    CONVERSATIONS ||--o{ MESSAGES : contains

    SHIPMENTS {
        varchar awb PK
        varchar brand_id
        varchar failure_reason
        varchar status
        varchar customer_name
        varchar customer_phone
        text address
        varchar city
        varchar landmark
        varchar pincode
        boolean human_takeover
        boolean reminder_sent
        timestamptz created_at
        timestamptz updated_at
    }
    CONVERSATIONS {
        uuid id PK
        varchar awb FK
        varchar language
        varchar channel
        text tms_api_key "nullable, eval only"
        jsonb state "pending proposal"
        boolean is_active
        timestamptz created_at
    }
    MESSAGES {
        int id PK
        uuid conversation_id FK
        varchar sender "customer|agent|human_ops"
        text text
        timestamptz created_at
    }
    TIMELINE_EVENTS {
        int id PK
        varchar awb FK
        varchar event_type
        varchar actor
        jsonb metadata "PII-masked"
        timestamptz created_at
    }
    TMS_WRITES {
        varchar idempotency_key PK
        varchar awb FK
        varchar action
        jsonb payload
        varchar status "PENDING|SUCCEEDED|FAILED"
        jsonb result
        timestamptz updated_at
    }
    TMS_RATE_LIMIT_HITS {
        int id PK
        timestamptz created_at
    }
```

`conversations.state` stores the pending structured proposal (`pending_action`, `pending_payload`) so a confirmation turn resolves deterministically even if the LLM loses context.

## 4. Design decisions

| Concern | Choice | Why |
|---|---|---|
| Database | Neon Postgres via pooled (PgBouncer) URL, `asyncpg` + `statement_cache_size=0`, `DB_POOL=null` on Vercel | Serverless-safe connections; avoids libpq-only URL params and prepared-statement errors on transaction pooling |
| TMS rate limit | 28 req/min sliding window in `tms_rate_limit_hits` (`TMS_SHARED_LIMITER=true`) + `429 + Retry-After` | Buffer below the 30/min cap, shared across all serverless instances |
| TMS retries | Backoff `base * 2^attempt * U(0.5,1.5)` on 429/5xx/`httpx.TransportError`; **never** on 4xx | Absorbs random 500s without retrying client bugs; 3s connect / 10s read timeouts |
| Idempotency | Deterministic SHA-256 key `awb:action:sha256(payload)`; ledger check-first; `Idempotency-Key` header; GET-before-retry on lost response | Tests run a TMS that loses responses to successful writes; couriers are penalised for double-booking |
| Agent | Hybrid: stateful deterministic parser (`src/agent/context.py`) + NIM structured LLM | Free-tier LLMs lose cross-turn context; deterministic state guarantees the confirmation gate and multilingual extraction while the LLM handles wording and ambiguity |
| Language | Script detection (Tamil / Devanagari / Roman Hinglish / English) with `preferred_language` fallback (missing in 31% of NDRs) | Replies in the customer's own script, including Hindi and Tamil |
| Safety (M6) | `PiiMasker` placeholders before every LLM prompt; `mask_metadata` before timeline/logs; `has_forbidden_promise` post-check; STOP → TMS opt-out + permanent silence | Legal constraint: no PII in third-party AI logs, no refund/discount promises, 100% opt-out compliance |
| Channel/UI | Python-served Jinja2 + HTMX + Tailwind CDN, short polling (chat 2s, ops messages 3s, queue 20s, metrics 30s), `hx-sync` | Vercel-friendly with zero JS build step and no WebSocket support |
| Ops metrics | Single Postgres CTE query + 10s/120s TTL cache; composite indexes on filter columns | Avoids ~8 sequential Neon round-trips per dashboard load (19.5s → ~1–3s) |

## 5. Failure reasons and outcomes

| `reason_code` | Opening | Structured outcome | TMS write |
|---|---|---|---|
| `CUSTOMER_NOT_REACHABLE` / `FUTURE_DELIVERY_REQUESTED` | Ask for day + slot | `RESCHEDULE` (today..+3 IST, no Sunday, morning/afternoon/evening) | `POST /v1/shipments/{awb}/reattempt` |
| `ADDRESS_ISSUE` | Ask house/flat + landmark + 6-digit pincode | `UPDATE_ADDRESS` after format + `GET /v1/pincodes/{pin}` serviceability check | `POST .../address` |
| `COD_NOT_READY` | Offer online payment | `SWITCH_PREPAID` | `POST .../payment-mode` (returns payment link) |
| `CUSTOMER_REFUSED` | Offer slot / prepaid / cancel | `CONFIRM_RTO` only on insistence ("not ordered" may be a family member's order) | `POST .../rto` |
| STOP / abuse / off-topic / discount demand | Deterministic safe reply | No write-back (except STOP → `POST .../opt-out`) | — |

## 6. Deployment

```mermaid
flowchart LR
  GH["Public GitHub repo<br/>Unica2804/Dellivery_NDR_Rescue"] -->|"push"| VER["Vercel<br/>entrypoint=src.api.app:app<br/>maxDuration=60<br/>ENABLE_EVAL_HOOKS=true"]
  VER --> NEON[("Neon Postgres")]
  VER --> NIM["NVIDIA NIM"]
  VER --> TMS["TMS Sandbox"]
  VER -->|"GET /api/cron/reminders<br/>daily on Hobby"| VER
```

Live surfaces: `/ops`, `/chat/{conversation_id}`, `/api/eval/conversations`, `/health`.
Evaluation: `uv run python scripts/eval_conversations.py` → **300/300 (100.0%)** on the 300 gold conversations; `uv run pytest -q` → **24 passed**. See `README.md` for the results table and live smoke test.
