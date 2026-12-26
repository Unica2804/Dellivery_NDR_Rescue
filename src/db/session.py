"""Async engine / session factory for Neon Postgres (pooled URL).

Serverless-friendly: NullPool for Postgres so each invocation opens and
closes its own connection instead of pooling connections that outlive
the function and exhaust Neon's limits.
"""

from __future__ import annotations

import os
from functools import lru_cache

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import AsyncAdaptedQueuePool, NullPool

from src.db.models import Base


def normalize_database_url(url: str) -> tuple[str, dict]:
    """Return (asyncpg URL, connect_args) for a Neon/Supabase pooled URL.

    Neon URLs carry libpq params asyncpg rejects (`channel_binding`,
    `sslmode`); drop/convert them and pass TLS via connect_args instead.
    """
    from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

    connect_args: dict = {}
    url = url.strip()
    for prefix in ("postgresql://", "postgres://"):
        if url.startswith(prefix):
            url = "postgresql+asyncpg://" + url[len(prefix) :]
            break
    parts = urlparse(url)
    query = dict(parse_qsl(parts.query))
    query.pop("channel_binding", None)
    if "sslmode" in query:  # asyncpg takes `ssl=`, not `sslmode=`
        query["ssl"] = query.pop("sslmode")
    if "neon.tech" in url or "pooler.supabase.com" in url:
        connect_args.setdefault("ssl", "require")
        # Transaction-pooled PgBouncer cannot reuse server-side prepared
        # statements across clients; without this asyncpg stalls per query.
        connect_args.setdefault("statement_cache_size", 0)
        query.pop("ssl", None)
    url = urlunparse(parts._replace(query=urlencode(query)))
    return url, connect_args


@lru_cache(maxsize=1)
def get_engine(url: str | None = None):
    url = url or os.environ["DATABASE_URL"]
    if url.startswith(("sqlite",)):
        return create_async_engine(url)
    async_url, connect_args = normalize_database_url(url)
    # Long-running web/cron processes reuse pooled connections; set DB_POOL=null
    # for serverless invocations where connections must not outlive the run.
    if os.environ.get("DB_POOL", "").strip().lower() == "null":
        return create_async_engine(async_url, connect_args=connect_args, poolclass=NullPool)
    return create_async_engine(
        async_url,
        connect_args=connect_args,
        poolclass=AsyncAdaptedQueuePool,
        pool_size=8,
        max_overflow=8,
        pool_recycle=180,
        # pre_ping costs an extra ~0.7s DB round-trip on every checkout
        # with Neon; recycled connections are invalidated lazily instead.
        pool_pre_ping=False,
    )


def get_session_factory(url: str | None = None) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(get_engine(url), expire_on_commit=False)


async def init_db(url: str | None = None) -> None:
    """Create all tables/indexes if missing (idempotent; no Alembic in the pilot)."""
    engine = get_engine(url)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        # Lightweight in-place migration for databases created before
        # conversations.state existed (create_all never alters existing tables).
        if engine.dialect.name == "postgresql":
            await conn.execute(
                __import__("sqlalchemy").text(
                    "ALTER TABLE conversations ADD COLUMN IF NOT EXISTS state JSONB"
                )
            )


async def get_db():
    """FastAPI-style session dependency for later parts."""
    factory = get_session_factory()
    async with factory() as session:
        yield session
