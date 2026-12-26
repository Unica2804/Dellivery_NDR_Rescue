"""FastAPI app factory.

Run locally:  uvicorn src.api.app:app --reload
Eval hooks are exposed only when ENABLE_EVAL_HOOKS=true.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI

from src.agent.llm import OpenRouterLLM
from src.api.cron import router as cron_router
from src.api.eval import router as eval_router
from src.db.session import get_session_factory
from src.web.routes import router as web_router


def _eval_enabled(enable_eval: bool | None) -> bool:
    if enable_eval is not None:
        return enable_eval
    return os.environ.get("ENABLE_EVAL_HOOKS", "").strip().lower() in {"1", "true", "yes"}


def create_app(
    *,
    session_factory=None,
    llm=None,
    tms_transport=None,
    enable_eval: bool | None = None,
) -> FastAPI:
    should_init_db = session_factory is None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if should_init_db:
            load_dotenv()
            from src.db.session import init_db

            await init_db()
            if app.state.session_factory is None:
                app.state.session_factory = get_session_factory()
        # Build the env-backed LLM after load_dotenv() so OPENROUTER_API_KEY is loaded.
        if app.state.llm is None:
            app.state.llm = OpenRouterLLM.from_env()
        yield

    app = FastAPI(title="Dellivery NDR Rescue", lifespan=lifespan)
    app.state.session_factory = session_factory
    app.state.llm = llm
    app.state.tms_transport = tms_transport
    app.state.ndr_cache = {}

    app.include_router(cron_router)
    app.include_router(web_router)
    if _eval_enabled(enable_eval):
        app.include_router(eval_router)

    @app.get("/health")
    async def health():
        return {"ok": True, "eval_hooks": _eval_enabled(enable_eval)}

    return app


app = create_app()
