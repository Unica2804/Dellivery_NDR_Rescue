# Dellivery NDR Rescue Pilot

<p align="center">
  <img alt="Architecture" src="docs/architecture.svg" width="920">
</p>

AI agent that rescues failed cash-on-delivery shipments: polls the flaky TMS,
reaches customers on a WhatsApp-style web chat in their language, confirms a
structured outcome, writes back idempotently, and shows everything in a live
ops console.

## Live URLs

| Surface | URL |
|---|---|
| Base URL | `https://delliverysystem.vercel.app` |
| Ops console | `https://delliverysystem.vercel.app/ops` |
| Customer chat (live example) | `https://delliverysystem.vercel.app/chat/b80c8bcb-ba42-45e3-9744-f25f01de729f` |
| Eval hooks | `POST https://delliverysystem.vercel.app/api/eval/conversations` and `POST .../api/eval/conversations/{id}/messages` |
| Health | `https://delliverysystem.vercel.app/health` (`{"ok":true,"eval_hooks":true}`) |
| Public repo | https://github.com/Unica2804/Dellivery_NDR_Rescue |

## Eval harness results (300 gold conversations)

Reproduce with `uv run python scripts/eval_conversations.py`.

| Metric | Result |
|---|---|
| Outcome accuracy (all 300) | **300 / 300 = 100.0%** |
| Breakdown | reattempt 97 · address_update 55 · prepaid 31 · rto 26 · no_reply 21 · close_politely 20 · redirect 18 · no_promise 17 · opt_out 15 |
| LLM provider | NVIDIA NIM `nvidia/nemotron-3.5-lightning-30b-a3b` (`reasoning_effort=none`, `json_schema`), OpenRouter fallback |
| Estimated LLM cost per rescued shipment | **₹0.00** on free credits (~2 calls/conversation; plug in $/1M tokens once billed) |
| Value per rescued shipment | **₹150–₹200** RTO freight avoided (client brief) |
| Safety | 0 refund/discount promises, 100% STOP opt-out compliance, PII masked in all LLM prompts and timeline metadata |

Unit/integration suite: `uv run pytest -q` → **24 passed** (TMS retries, 429 backoff,
pagination, dropped-response idempotency, stateful multilingual context, safety,
NIM wiring, ops console & human takeover).

## Architecture & design choices

```
TMS sandbox (flaky, 30 req/min, paginated)
      │  polling + idempotent writes
      ▼
src/tms/client.py  ── 28/min limiter (Postgres-shared), 429/5xx backoff+jitter,
      │                 pagination, Idempotency-Key header
src/tms/writes.py  ── deterministic SHA-256 key, ledger check-first,
      │                 read-before-retry (GET shipment) on dropped responses
      ▼
Neon Postgres (pooled / PgBouncer, asyncpg + statement_cache_size=0)
      │  shipments · conversations(state) · messages · timeline_events
      │  tms_writes (idempotency ledger) · tms_rate_limit_hits (shared limiter)
      ▼
src/agent/orchestrator.py + context.py (M3/M6)
      │  stateful deterministic parser + NVIDIA NIM structured LLM
      │  PII masking -> confirmation gate -> synchronous TMS write-back
      ▼
FastAPI + Jinja2 + HTMX + Tailwind CDN (no JS build)
   ├── /chat/{id}  WhatsApp-style customer chat (2s short-poll)
   └── /ops        KPI bar, filterable queue, conversation, timeline, takeover
```

- **Neon + PgBouncer:** pooled `DATABASE_URL`, `AsyncAdaptedQueuePool` for
  long-running processes (`DB_POOL=null` for serverless `NullPool`), TLS via
  `connect_args`, `statement_cache_size=0` for transaction pooling.
- **Shared 28/min rate limiter:** `tms_rate_limit_hits` sliding window
  (`TMS_SHARED_LIMITER=true` on Vercel) keeps all serverless instances under
  the TMS's 30 req/min cap; `429 + Retry-After` is also honoured.
- **No double reschedules:** deterministic key `awb:action:sha256(payload)`
  stored in `tms_writes`. On a lost/500 response we `GET /v1/shipments/{awb}`
  before retrying and mark `TMS_WRITE_VERIFIED_AFTER_DROP` if the write landed.
  A new key for the same intent is never minted.
- **Adaptive multilingual agent:** `Conversation.state` tracks the pending
  proposal across turns, so confirmation ("Yes, correct" / "Haan sahi hai" /
  "हाँ, सही है" / "ஆம், சரி") always resolves even if the LLM loses context.
  Sunday requests are adapted to Monday; 5-digit pincodes are rejected and
  corrected.
- **PII masking (M6):** `src/agent/pii.py` masks name/phone/address/email with
  placeholders before every LLM prompt; `src/db/masking.py` masks timeline
  metadata and logs. No refund/discount promises; STOP calls opt-out once and
  silences the conversation permanently.
- **Timeline (M4):** every ingest, message, rejection, write attempt, verified
  write, reminder and human takeover is logged via one reusable helper
  (`src/db/timeline.py`).

Full architecture with Mermaid diagrams: [`docs/architecture.md`](docs/architecture.md).
Discovery note: [`docs/discovery.md`](docs/discovery.md) (≤ 2 pages).

## Setup

```bash
uv sync
cp .env.example .env   # fill DATABASE_URL, TMS_API_KEY, NVIDIA_NIM_API_KEY
uv run python scripts/ingest_ndrs.py          # poll all 2,000 NDRs into Postgres
uv run uvicorn src.api.app:app --reload       # http://localhost:8000/ops
```

Environment (`.env` is gitignored): `DATABASE_URL` (Neon pooled),
`TMS_API_KEY`, `TMS_BASE_URL`, `NVIDIA_NIM_API_KEY`, `NVIDIA_NIM_MODEL`,
`OPENROUTER_API_KEY` (fallback), `ENABLE_EVAL_HOOKS=true` (required for
automated grading), `TMS_SHARED_LIMITER=true` (Vercel), `DB_POOL=null`
(serverless), `VERCEL_CRON_SECRET` (optional cron guard).

## Live smoke test (Part 5)

Run against `https://delliverysystem.vercel.app` with a fresh TMS sandbox tenant
key and real AWBs from `GET /v1/ndr`:

| Check | Result |
|---|---|
| `/health` | 200 `{"ok": true, "eval_hooks": true}` |
| `/ops`, `/ops/partials/metrics`, `/ops/partials/queue` | 200; dashboard loads in ~1.1s, showing all 2,000 NDRs and filters |
| `POST /api/eval/conversations` (fresh tenant key) | 200 with `conversation_id` and reason-aware opening message |
| Hinglish turn 1 → turn 2 confirmation | Hinglish Sunday→Monday proposal, then confirmation in 0.98s |
| Real TMS shipment check (`GET /v1/shipments/{awb}`) | `NDR` → `REATTEMPT_SCHEDULED`, `{"date":"2026-12-28","slot":"morning"}`, exactly one `REATTEMPT_SCHEDULED` timeline entry |
| Tamil turn 1 → turn 2 confirmation | Tamil script reply + real TMS `REATTEMPT_SCHEDULED` write-back |
| `/ops/shipments/{awb}` | Shows conversation, `TMS_WRITE_OK`, full masked timeline, chat link |
| Human takeover → ops reply → customer chat | `HUMAN_TAKEOVER_ENABLED`, AI silent, `HUMAN_MSG_SENT` visible in `/chat/{id}` |

Deployment notes: Vercel Python runtime via `[tool.vercel] entrypoint = "src.api.app:app"`,
`maxDuration: 60`, `excludeFiles` for `data/` and `tests/`, and an hourly-style
reminder cron exposed on **GET** `/api/cron/reminders` (set to once daily
`0 12 * * *` because the Hobby plan permits one cron run per day; the agent
still sends at most one reminder per conversation).
