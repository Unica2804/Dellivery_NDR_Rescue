"""Idempotent TMS write-backs (M2, the dropped-response guarantee).

Protocol per logical action:
1. Deterministic key = f"{awb}:{action}:{sha256(canonical_json(payload))}".
   (sha256, not builtin hash() — process-salted hash() would change on
   restart and mint a fresh key for the same intent: a double-book.)
2. Ledger (`tms_writes`): SUCCEEDED -> return cached result, send nothing.
   Otherwise insert/reuse PENDING.
3. Send once with `Idempotency-Key`. On 2xx -> SUCCEEDED + TMS_WRITE_OK.
4. On transient failure (transport drop / 5xx / 429) -> READ BEFORE RETRY:
   GET /v1/shipments/{awb}; if the TMS already shows the intended state,
   the write landed — mark SUCCEEDED, log TMS_WRITE_VERIFIED_AFTER_DROP,
   and stop. Only if the old state remains do we re-send (same key).
5. Definite 4xx (422 BAD_PINCODE etc.) -> FAILED + timeline, raise.
   Exhausted attempts -> FAILED, raise TMSUnavailableError.

One AsyncSession is reused for the whole write (Neon round-trips are ~0.7s
each, so opening a new session per timeline event would add seconds).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Callable
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.db.models import Shipment, TmsWrite
from src.db.timeline import log_timeline_event
from src.tms.client import RETRYABLE_EXCEPTIONS, TMSClient, TMSClientError, TMSUnavailableError

ACTIONS = ("reattempt", "address_update", "prepaid", "rto", "opt_out")

_LOCAL_STATUS = {
    "reattempt": "RESCHEDULED",
    "address_update": "ADDRESS_UPDATED",
    "prepaid": None,  # TMS: PREPAID_PENDING; local enum has no prepaid state
    "rto": "RTO_CONFIRMED",
    "opt_out": "OPTED_OUT",
}


def make_idempotency_key(awb: str, action: str, payload: dict) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    digest = hashlib.sha256(canonical.encode()).hexdigest()
    return f"{awb}:{action}:{digest}"


def shipment_matches(action: str, payload: dict, shipment: dict) -> bool:
    """Does the TMS shipment already reflect the intended write?"""
    if action == "reattempt":
        nxt = shipment.get("next_attempt") or {}
        return nxt.get("date") == payload.get("date") and nxt.get("slot") == payload.get("slot")
    if action == "address_update":
        addr = shipment.get("address") or {}
        return (
            addr.get("line1") == payload.get("line1")
            and str(addr.get("pincode")) == str(payload.get("pincode"))
        )
    if action == "prepaid":
        mode = str(shipment.get("payment_mode") or "").upper()
        return mode.startswith("PREPAID") or bool(shipment.get("payment_link"))
    if action == "rto":
        return "RTO" in str(shipment.get("status") or "").upper()
    if action == "opt_out":
        return shipment.get("opted_out") is True
    return False


class IdempotentWriter:
    def __init__(
        self,
        client: TMSClient,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
        *,
        db: AsyncSession | None = None,
        max_attempts: int = 3,
        base_delay: float = 0.2,
        shipment_exists: bool = False,
        sleep_fn: Callable[[float], Any] = asyncio.sleep,
    ) -> None:
        self.client = client
        self._factory = session_factory
        self._db = db
        self._shipment_exists = shipment_exists
        self.max_attempts = max_attempts
        self.base_delay = base_delay
        self._sleep = sleep_fn

    # -- public actions ----------------------------------------------------

    async def schedule_reattempt(self, awb: str, date: str, slot: str, note: str = "") -> dict:
        return await self.execute(awb, "reattempt", {"date": date, "slot": slot, "note": note})

    async def update_address(self, awb: str, *, line1, landmark, city, pincode) -> dict:
        return await self.execute(
            awb, "address_update",
            {"line1": line1, "landmark": landmark, "city": city, "pincode": pincode},
        )

    async def switch_prepaid(self, awb: str) -> dict:
        return await self.execute(awb, "prepaid", {"mode": "prepaid"})

    async def confirm_rto(self, awb: str, reason: str) -> dict:
        return await self.execute(awb, "rto", {"reason": reason})

    async def opt_out(self, awb: str) -> dict:
        return await self.execute(awb, "opt_out", {})

    # -- core --------------------------------------------------------------

    async def execute(self, awb: str, action: str, payload: dict) -> dict:
        if action not in ACTIONS:
            raise ValueError(f"unknown action {action!r}")
        key = make_idempotency_key(awb, action, payload)

        async def _run(db: AsyncSession, commit: bool) -> dict:
            cached = await self._ledger_begin(db, awb, action, payload, key, commit, self._shipment_exists)
            if cached is not None:
                return cached

            last_error: Exception | None = None
            for attempt in range(1, self.max_attempts + 1):
                await log_timeline_event(
                    db, awb, "TMS_WRITE_ATTEMPT", "system",
                    {"action": action, "attempt": attempt}, commit=False,
                )
                status: int | None = None
                body: dict = {}
                try:
                    status, body = await self._send(awb, action, payload, key)
                except RETRYABLE_EXCEPTIONS as exc:  # dropped response / timeout
                    last_error = exc
                if status is not None and 200 <= status < 300:
                    await self._mark(db, awb, action, key, "SUCCEEDED", body, "TMS_WRITE_OK", commit)
                    return body
                if status is not None and status < 500 and status != 429:
                    await self._mark(db, awb, action, key, "FAILED", body, "TMS_WRITE_FAILED", commit)
                    raise TMSClientError(
                        f"TMS {action} for {awb} -> {status}", status_code=status, body=body
                    )
                # Transient (drop / 5xx / 429): read before retrying.
                verified = await self._verify(awb, action, payload)
                if verified is not None:
                    await self._mark(
                        db, awb, action, key, "SUCCEEDED", verified,
                        "TMS_WRITE_VERIFIED_AFTER_DROP", commit,
                    )
                    return verified
                if attempt < self.max_attempts:
                    await self._sleep(self.base_delay * (2 ** (attempt - 1)))
            await self._mark(db, awb, action, key, "FAILED", {}, "TMS_WRITE_FAILED", commit)
            raise TMSUnavailableError(
                f"TMS {action} for {awb} failed after {self.max_attempts} attempts: {last_error}"
            )

        if self._db is not None:
            # Caller owns the transaction and commits once at the end of the turn.
            return await _run(self._db, commit=False)
        if self._factory is None:
            raise ValueError("IdempotentWriter needs session_factory or db")
        async with self._factory() as db:
            return await _run(db, commit=True)

    async def _send(self, awb, action, payload, key) -> tuple[int, dict]:
        c = self.client
        if action == "reattempt":
            return await c.schedule_reattempt(awb, payload["date"], payload["slot"], payload.get("note", ""), idempotency_key=key)
        if action == "address_update":
            return await c.update_address(awb, line1=payload["line1"], landmark=payload.get("landmark"), city=payload.get("city"), pincode=payload["pincode"], idempotency_key=key)
        if action == "prepaid":
            return await c.switch_prepaid(awb, idempotency_key=key)
        if action == "rto":
            return await c.confirm_rto(awb, payload.get("reason", ""), idempotency_key=key)
        return await c.opt_out(awb, idempotency_key=key)

    async def _verify(self, awb, action, payload) -> dict | None:
        try:
            shipment = await self.client.get_shipment(awb)
        except Exception:
            return None
        return shipment if shipment_matches(action, payload, shipment) else None

    async def _ledger_begin(self, db, awb, action, payload, key, commit: bool,
                            shipment_exists: bool) -> dict | None:
        row = await db.get(TmsWrite, key)
        if row is not None and row.status == "SUCCEEDED":
            return row.result or {"status": "SUCCEEDED", "idempotency_key": key}
        # Ensure the parent shipment exists BEFORE adding the ledger row;
        # otherwise an autoflush on the query would violate the FK on Postgres.
        if not shipment_exists and await db.get(Shipment, awb) is None:
            db.add(Shipment(awb=awb, status="OPEN"))
            await db.flush()
        if row is None:
            db.add(TmsWrite(idempotency_key=key, awb=awb, action=action, payload=payload, status="PENDING"))
        else:
            row.status = "PENDING"
        if commit:
            await db.commit()
        else:
            await db.flush()
        return None

    async def _mark(self, db, awb, action, key, status, result, event_type, commit: bool) -> None:
        row = await db.get(TmsWrite, key)
        if row is not None:
            row.status = status
            row.result = result or None
        local = _LOCAL_STATUS.get(action)
        if status == "SUCCEEDED" and local:
            shipment = await db.get(Shipment, awb)
            if shipment is not None:
                shipment.status = local
        await log_timeline_event(
            db, awb, event_type, "system",
            {"action": action, "idempotency_key": key, "result_status": status},
            commit=False,
        )
        if commit:
            await db.commit()
