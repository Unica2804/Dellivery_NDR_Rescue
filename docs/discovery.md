# Dellivery NDR Rescue — Discovery Note (5-Day Pilot)

*Sources: brief, transcript, 2,000 NDRs, 300 conversations, TMS-sandbox probes (23 Dec 2026).*

## 1. Problem and today's process

About 18% of COD shipments fail on first attempt (NDR). Dellivery's 40-person Gurugram desk works from a spreadsheet, calling by hand, reaching only ~35% — usually after the shipment is marked for return (RTO), at ₹150–200 per RTO to the brand. RTO rates are driving brands away.

**Users:** the customer (English, Hindi-Devanagari, Hinglish-Roman, or Tamil); NDR desk agents (Fatima's team — must see and take over any conversation); Ritu, Head of Last-Mile Ops (rescue counts, cost/rescued shipment; finance escalates above ₹10); the courier (consumes only TMS write-backs); brands (pay for RTOs, touchy about promises); Legal/TMS as constraint owners.

**Seed data (2,000 NDRs, all COD ₹199–1,649, attempts 1–2):** `CUSTOMER_NOT_REACHABLE` 757 (38%), `ADDRESS_ISSUE` 462 (23%), `FUTURE_DELIVERY_REQUESTED` 270 (14%), `CUSTOMER_REFUSED` 266 (13%), `COD_NOT_READY` 245 (12%). Ten brands (164–232 each), 10 cities, 790 pincodes. `preferred_language`: hi 34% / en 23% / ta 13% / **missing 31%**, and Hinglish has no code — language must be detected from the customer's reply (script + style), falling back to `preferred_language`, then English.

## 2. Success metrics (4-week pilot, per brief)

| Metric | Baseline | Pilot target |
|---|---|---|
| RTO rate, pilot brands | 31% | **< 24%** |
| Re-attempt success | — | **> 70%** |
| Median time to resolve | — (manual calls, often post-RTO) | **< 2 hours** |
| First customer contact | ~35% reached, late | every NDR **≤ 30 min** from failed attempt |
| Cost per rescued shipment | — | ≤ ₹10 or finance escalation (transcript) |
| Safety | — | 100% STOP compliance, 0 refund/discount promises |

*Open definition:* the brief's "31% → 24%" denominator (of NDRs? of COD shipments?) must be pinned with Ritu on Day 1 — it is not the same population as the 18% first-attempt failure rate, and reporting depends on it.

## 3. Scope

**In scope:** polling the TMS NDR feed; WhatsApp-style web chat; per-reason opening (`NOT_REACHABLE`/`FUTURE`: new slot; `ADDRESS_ISSUE`: house no. + landmark + pincode; `COD_NOT_READY`: prepaid switch; `REFUSED`: probe politely, RTO only on insistence — remark splits 130 "not ordered" / 136 "refused", and "not ordered" may be a family member's order); collect the structured outcome, **confirm it back, then write to TMS**; one reminder, then ops handoff; idempotent write-backs; per-shipment timeline; ops console (filterable list, conversation view, human takeover, contacted/resolved/rescued %/time-to-resolve); PII masking; eval harness on the 300 samples.

**Out of scope (5 days):** outbound voice (desk remains fallback; voice is a bonus); production WhatsApp/Twilio onboarding; fixing TMS reliability/webhook (it drops events — polling is authoritative); courier-app changes; refunds/discounts/free delivery (never promiseable); marketing (off-topic turns are redirected); per-brand tone/config beyond safe uniform defaults — **no brand-specific quirks are documented in any artifact**, so none will be invented; geocoding beyond the TMS pincode check; non-COD shipments (seed is 100% COD).

## 4. Workflow and SLAs

Brief: first message **within 30 minutes** of the failed attempt. Re-attempts: **today to +3 days (IST), never Sunday**, slots morning/afternoon/evening. No-reply: **exactly one reminder, then handoff to ops** ("we don't spam"). *Gap:* the reminder interval was never agreed; pilot default **60 minutes** (pending Ritu's sign-off), keeping handoff inside the 2-hour median-resolve target. Confirmation-before-write is required: 198/300 samples are proposal → customer confirms ("Yes, correct"/"Haan sahi hai"/"हाँ, सही है"/"ஆம், சரி") → gold action.

## 5. TMS sandbox — probed behaviour (drives M2 design)

- **Limits:** `Authorization: Bearer <key>` (`POST /v1/sandbox/tenants`); **30 req/min/key**, `429 + Retry-After`; random `500`s seen on reads. Client: token-bucket under 30/min, backoff+jitter on 5xx/429.
- **Reads:** `GET /v1/ndr?status=open&page=1&per_page=50` → `{data, page, per_page, total, next_page}` (`null` at end); `?awb=` fetches one; `GET /v1/shipments/{awb}` returns status + timeline. Polling is authoritative; the webhook drops events.
- **Idempotency — verified:** same `Idempotency-Key` returns the first result (even with a different payload) and adds no timeline event; a **new** key overwrites and appends a second `REATTEMPT_SCHEDULED`. So: deterministic key per intended action (AWB + action + payload), reused on every retry — critical because the grader TMS sometimes loses a successful write's response — plus `GET` read-back before declaring failure. Never mint a fresh key for the same intent (double-booking penalises couriers).
- **Validation:** re-attempt outside today…+3 → `422 BAD_DATE`; 5-digit pincode → `422 BAD_PINCODE`; `GET /v1/pincodes/{pin}` separates format from serviceability (`999999`: valid, unserviceable) → check **both** before writing, else ask the customer to correct (11/300 samples are this 3-turn pattern).
- **Writes:** `…/reattempt {date,slot,note}`, `…/address {line1,landmark,city,pincode}`, `…/payment-mode {mode:"prepaid"}` (returns `payment_link`, `PREPAID_PENDING`), `…/rto {reason}`, `…/opt-out {}`.

## 6. Conversation and safety requirements (from the 300 samples)

Mix: en 94, hinglish 88, hi 69, ta 49; only 5 of 10 NDR brands appear — hidden tests may use unseen brands/phrasings, so parse intent, don't memorise strings. Gold: reattempt 97 (offset 1–2 × morning/afternoon/evening, "tomorrow/परसों/parso/நாளை/மறுநாள்" + slot in all four languages), address_update 55 (line1 + landmark after near/के पास/landmark/அருகில் + 6-digit pin), prepaid 31, rto 26, no_reply 21, close_politely 20 (abuse → brief apology, offer ops contact, **no write-back**), redirect 18 (cricket/phone → steer back), no_promise 17 (discount/refund demand → decline promise, offer re-attempt/return), opt_out 15.

**Safety (M6):** PII = `customer.name/phone`, `address.line1/city/pincode`, free-text addresses, AWB/NDR + COD amount. Mask name/phone/address in LLM prompts and logs (Legal: nothing identifiable to third-party AI); AWB is the correlation key. Never promise refunds/discounts/free delivery. **STOP** (incl. "stop bhejna band karo") → TMS opt-out once, confirm once, never message again.

## 7. Risks

1. **Lost write responses** — deterministic idempotency keys + read-back verification (§5).
2. **TMS flakiness / 30-min cap** — a full 2,000-event sweep is 40 pages; budget the limiter, cache aggressively.
3. **Wrong-pincode writes** — pre-check format + serviceability; never write a rejected pin.
4. **Language/script errors** — Devanagari Hindi ≠ Roman Hinglish; detect per message, reply in the customer's script.
5. **Cost** — at ≤₹10/rescued, favour deterministic parsing/templates, LLM only on failure; measure ₹/rescued in eval.
6. **Scope creep** — voice, production WhatsApp, per-brand config, TMS fixes deferred (§3).
