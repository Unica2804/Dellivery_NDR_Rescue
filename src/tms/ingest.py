"""Poll the TMS NDR feed into Postgres (bulk upsert by AWB, per page).

Usage: python -m src.tms.ingest [--max-pages N]
A full sweep is 40 pages at 28 req/min (~90s by design of the limiter);
--max-pages exists for smoke tests. Per-page bulk upserts keep the sweep
fast despite the pooled connection's per-round-trip latency; re-runs are
idempotent (existing rows are updated, never duplicated, and their
status/timeline are left alone).
"""

from __future__ import annotations

import argparse
import asyncio
import os

from dotenv import load_dotenv
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from src.db.models import Shipment, TimelineEvent
from src.db.session import get_session_factory, init_db
from src.tms.client import TMSClient


def _row(ndr: dict) -> dict:
    customer = ndr.get("customer") or {}
    address = ndr.get("address") or {}
    return {
        "awb": ndr["awb"],
        "brand_id": ndr.get("brand"),
        "failure_reason": ndr.get("reason_code"),
        "status": "OPEN",
        "customer_name": customer.get("name"),
        "customer_phone": customer.get("phone"),
        "address": address.get("line1"),
        "city": address.get("city"),
        "pincode": address.get("pincode"),
    }


async def ingest_ndrs(
    client: TMSClient,
    session_factory: async_sessionmaker[AsyncSession],
    *,
    status: str = "open",
    max_pages: int | None = None,
) -> dict:
    counts = {"fetched": 0, "inserted": 0, "updated": 0}
    updatable = ["brand_id", "failure_reason", "customer_name", "customer_phone",
                 "address", "city", "pincode"]
    async with session_factory() as db:
        async for items in client.aiter_ndrs(status=status, max_pages=max_pages):
            if not items:
                continue
            counts["fetched"] += len(items)
            awbs = [n["awb"] for n in items]
            existing = set(
                (await db.execute(select(Shipment.awb).where(Shipment.awb.in_(awbs)))).scalars()
            )
            stmt = pg_insert(Shipment).values([_row(n) for n in items])
            stmt = stmt.on_conflict_do_update(
                index_elements=["awb"],
                set_={k: getattr(stmt.excluded, k) for k in updatable},
            )
            await db.execute(stmt)
            new_items = [n for n in items if n["awb"] not in existing]
            counts["inserted"] += len(new_items)
            counts["updated"] += len(items) - len(new_items)
            if new_items:
                db.add_all([
                    TimelineEvent(
                        awb=n["awb"], event_type="NDR_INGESTED", actor="system",
                        event_metadata={"reason_code": n.get("reason_code"),
                                        "brand": n.get("brand"), "ndr_id": n.get("ndr_id")},
                    )
                    for n in new_items
                ])
            await db.commit()
    return counts


async def _main() -> None:
    parser = argparse.ArgumentParser(description="Ingest TMS NDRs into Postgres")
    parser.add_argument("--max-pages", type=int, default=None)
    args = parser.parse_args()
    load_dotenv()
    await init_db()
    factory = get_session_factory()
    async with TMSClient(os.environ["TMS_BASE_URL"], os.environ["TMS_API_KEY"]) as client:
        counts = await ingest_ndrs(client, factory, max_pages=args.max_pages)
    print(counts)  # counts only — no PII


if __name__ == "__main__":
    asyncio.run(_main())
