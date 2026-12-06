"""FastAPI application entrypoint for VoiceGuard REST API."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from voiceguard.api import router
from voiceguard.config import Settings, get_settings
from voiceguard.pipeline import VoiceGuardPipeline
from voiceguard.rag import load_policy_corpus
from voiceguard.samples import ensure_sample_files
from voiceguard.storage import AuditRepository


def create_app(settings: Settings | None = None) -> FastAPI:
    cfg = settings or get_settings()
    corpus = load_policy_corpus(cfg.policies_path)
    repo = AuditRepository(cfg.db_path)
    pipeline = VoiceGuardPipeline(settings=cfg, corpus=corpus, repository=repo)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        ensure_sample_files(Path("sample_data"))
        await repo.initialize()
        yield

    app = FastAPI(
        title="VoiceGuard API",
        version="0.1.0",
        description="AI Voice-Agent Safety & Invariant Verification Platform",
        lifespan=lifespan,
    )
    app.state.pipeline = pipeline
    app.state.latest_benchmark = None

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(router)

    @app.get("/")
    async def root() -> dict[str, str]:
        return {
            "service": "VoiceGuard API",
            "docs": "/docs",
            "health": "/api/v1/health",
        }

    return app


app = create_app()
