"""FastAPI HTTP routes for VoiceGuard audio auditing, dashboard telemetry, and benchmarks."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from voiceguard.asr import MissingGroqAPIKeyError, compute_sha256
from voiceguard.models import (
    AuditReport,
    CallIntent,
    ChannelMapConfig,
    SpeakerRole,
)
from voiceguard.pipeline import VoiceGuardPipeline, run_throughput_benchmark
from voiceguard.samples import get_sample_calls, synthesize_demo_wav

router = APIRouter(prefix="/api/v1", tags=["voiceguard"])


class RoleOverrideRequest(BaseModel):
    speaker: SpeakerRole


class BenchmarkRequest(BaseModel):
    total_calls: int = 5000
    concurrency: int = 32


def _get_pipeline(request: Request) -> VoiceGuardPipeline:
    return request.app.state.pipeline


@router.get("/health")
async def health(request: Request) -> dict[str, Any]:
    pipeline = _get_pipeline(request)
    return {
        "status": "ok",
        "service": "voiceguard",
        "groq_configured": bool(pipeline.settings.groq_api_key),
        "groq_whisper_model": pipeline.settings.groq_whisper_model,
        "groq_llm_model": pipeline.settings.groq_llm_model,
        "policy_version": pipeline.corpus.version,
        "policy_count": len(pipeline.corpus.policies),
    }


@router.get("/policies")
async def get_policies(request: Request) -> dict[str, Any]:
    pipeline = _get_pipeline(request)
    return pipeline.corpus.model_dump()


@router.get("/samples")
async def list_samples() -> list[dict[str, Any]]:
    return [
        {
            "sample_id": s["sample_id"],
            "title": s["title"],
            "duration_sec": s["duration_sec"],
            "call_intent": s["call_intent"].value,
            "call_hour_ist": s["call_hour_ist"],
            "channels": s["channels"],
            "data_origin": s.get("data_origin", "Demo Recording (TTS Audio)"),
        }
        for s in get_sample_calls()
    ]


@router.post("/samples/{sample_id}/audit", response_model=AuditReport)
async def audit_sample(
    sample_id: str, request: Request, use_live_groq: bool = False
) -> AuditReport:
    pipeline = _get_pipeline(request)
    sample = next((s for s in get_sample_calls() if s["sample_id"] == sample_id), None)
    if sample is None:
        raise HTTPException(status_code=404, detail=f"Sample '{sample_id}' not found.")

    wav_path = Path("sample_data") / f"{sample_id}.wav"
    wav_bytes = (
        wav_path.read_bytes()
        if wav_path.exists()
        else synthesize_demo_wav(float(sample["duration_sec"]), int(sample["channels"]))
    )
    sample_sha = compute_sha256(wav_bytes)

    if use_live_groq and pipeline.settings.groq_api_key:
        return await pipeline.audit_audio(
            raw_bytes=wav_bytes,
            filename=f"{sample_id}.wav",
            call_intent=sample["call_intent"],
            call_hour_ist=sample["call_hour_ist"],
            force_llm_judge=True,
            call_id=f"sample-{sample_id}",
        )

    # Run deterministic invariants + Hybrid RAG (+ live Groq LLM Judge if key is present)
    report = await pipeline.audit_utterances(
        utterances=sample["utterances"],
        audio_sha256=sample_sha,
        duration_ms=int(sample["duration_sec"] * 1000),
        call_intent=sample["call_intent"],
        call_hour_ist=sample["call_hour_ist"],
        force_llm_judge=bool(pipeline.settings.groq_api_key),
        call_id=f"sample-{sample_id}",
        persist=False,
    )
    return await pipeline.repository.save_idempotent(report, wav_bytes=wav_bytes)


@router.post("/audits/upload", response_model=AuditReport)
async def upload_and_audit(
    request: Request,
    file: UploadFile = File(...),
    call_intent: CallIntent = Form(CallIntent.LOAN_OFFER),
    call_hour_ist: int = Form(14),
    channel_0_role: SpeakerRole | None = Form(None),
    channel_1_role: SpeakerRole | None = Form(None),
    force_llm_judge: bool = Form(True),
) -> AuditReport:
    pipeline = _get_pipeline(request)
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    explicit_map: ChannelMapConfig | None = None
    if channel_0_role is not None and channel_1_role is not None:
        explicit_map = ChannelMapConfig(
            channel_0=channel_0_role,
            channel_1=channel_1_role,
            source="request_param",
        )

    try:
        return await pipeline.audit_audio(
            raw_bytes=raw_bytes,
            filename=file.filename or "upload.wav",
            call_intent=call_intent,
            call_hour_ist=call_hour_ist,
            explicit_channel_map=explicit_map,
            force_llm_judge=force_llm_judge,
        )
    except MissingGroqAPIKeyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Audio processing failed: {exc}") from exc


@router.get("/audits", response_model=list[AuditReport])
async def list_audits(request: Request, limit: int = 25) -> list[AuditReport]:
    pipeline = _get_pipeline(request)
    return await pipeline.repository.list_recent(limit=limit)


@router.get("/audits/{audit_id}", response_model=AuditReport)
async def get_audit(audit_id: str, request: Request) -> AuditReport:
    pipeline = _get_pipeline(request)
    report = await pipeline.repository.get_by_id(audit_id)
    if report is None:
        raise HTTPException(status_code=404, detail="Audit report not found.")
    return report


@router.get("/audits/{audit_id}/audio")
async def stream_audit_audio(audit_id: str, request: Request) -> FileResponse:
    pipeline = _get_pipeline(request)
    report = await pipeline.repository.get_by_id(audit_id)
    if report is None:
        raise HTTPException(status_code=404, detail="Audit report not found.")
    path = pipeline.repository.get_audio_path(report.audio_sha256)
    if path is None:
        raise HTTPException(status_code=404, detail="Audio file not stored for this audit.")
    return FileResponse(path, media_type="audio/wav", filename=f"{audit_id}.wav")


@router.patch("/audits/{audit_id}/utterances/{utterance_id}/role", response_model=AuditReport)
async def override_speaker_role(
    audit_id: str,
    utterance_id: str,
    body: RoleOverrideRequest,
    request: Request,
) -> AuditReport:
    pipeline = _get_pipeline(request)
    updated = await pipeline.override_utterance_role(audit_id, utterance_id, body.speaker)
    if updated is None:
        raise HTTPException(status_code=404, detail="Audit report not found.")
    return updated


@router.get("/telemetry")
async def get_telemetry(request: Request) -> dict[str, Any]:
    pipeline = _get_pipeline(request)
    audits = await pipeline.repository.list_recent(limit=100)
    total = len(audits)
    breaches = sum(1 for a in audits if a.verdict.value == "POLICY_BREACH")
    reviews = sum(1 for a in audits if a.human_review_required)
    compliant = sum(1 for a in audits if a.verdict.value == "COMPLIANT")
    avg_risk = round(sum(a.risk_score for a in audits) / total, 1) if total else 0.0
    latest_bench = getattr(request.app.state, "latest_benchmark", None)

    return {
        "total_audits": total,
        "compliant_count": compliant,
        "breach_count": breaches,
        "human_review_count": reviews,
        "avg_risk_score": avg_risk,
        "latest_benchmark": latest_bench,
    }


@router.post("/benchmark/run")
async def run_benchmark_endpoint(body: BenchmarkRequest, request: Request) -> dict[str, Any]:
    pipeline = _get_pipeline(request)
    capped_calls = max(100, min(50000, body.total_calls))
    metrics = await run_throughput_benchmark(
        corpus=pipeline.corpus,
        settings=pipeline.settings,
        total_calls=capped_calls,
        concurrency=max(1, min(128, body.concurrency)),
    )
    result = metrics.__dict__
    request.app.state.latest_benchmark = result
    return result

