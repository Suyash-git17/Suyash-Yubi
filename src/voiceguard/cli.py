"""CLI entrypoint for VoiceGuard demo, 100k-scale benchmark, Streamlit UI, and FastAPI API."""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
from pathlib import Path

import uvicorn

from voiceguard.asr import compute_sha256
from voiceguard.config import get_settings
from voiceguard.pipeline import VoiceGuardPipeline, run_throughput_benchmark
from voiceguard.rag import load_policy_corpus
from voiceguard.samples import ensure_sample_files, get_sample_calls, synthesize_demo_wav
from voiceguard.storage import AuditRepository


async def _run_demo() -> None:
    settings = get_settings()
    ensure_sample_files(Path("sample_data"))
    corpus = load_policy_corpus(settings.policies_path)
    repo = AuditRepository(settings.db_path)
    await repo.initialize()
    pipeline = VoiceGuardPipeline(settings=settings, corpus=corpus, repository=repo)

    print("=== VoiceGuard End-to-End Sample Audit Demo ===")
    print(f"Groq API configured: {bool(settings.groq_api_key)}")
    for item in get_sample_calls():
        wav_path = Path("sample_data") / f"{item['sample_id']}.wav"
        wav_bytes = (
            wav_path.read_bytes()
            if wav_path.exists()
            else synthesize_demo_wav(float(item["duration_sec"]), int(item["channels"]))
        )
        report = await pipeline.audit_utterances(
            utterances=item["utterances"],
            audio_sha256=compute_sha256(wav_bytes),
            duration_ms=int(item["duration_sec"] * 1000),
            call_intent=item["call_intent"],
            call_hour_ist=item["call_hour_ist"],
            force_llm_judge=bool(settings.groq_api_key),
            skip_llm_judge=not bool(settings.groq_api_key),
            call_id=item["sample_id"],
            persist=False,
        )
        await repo.save_idempotent(report, wav_bytes=wav_bytes)
        print(
            f"- {item['sample_id']}: verdict={report.verdict.value} "
            f"risk={report.risk_score} violations={len(report.violations)} "
            f"human_review={report.human_review_required} tier={report.tier_reached}"
        )


async def _run_bench(calls: int, concurrency: int) -> None:
    settings = get_settings()
    corpus = load_policy_corpus(settings.policies_path)
    metrics = await run_throughput_benchmark(
        corpus=corpus, settings=settings, total_calls=calls, concurrency=concurrency
    )
    print("=== VoiceGuard 100k-Scale Throughput Benchmark ===")
    print(json.dumps(metrics.__dict__, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(prog="voiceguard")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="Run sample audit demo")

    bench_p = sub.add_parser("bench", help="Run throughput & latency benchmark")
    bench_p.add_argument("--calls", type=int, default=10000)
    bench_p.add_argument("--concurrency", type=int, default=32)

    serve_p = sub.add_parser("serve", help="Start Streamlit Dashboard UI")
    serve_p.add_argument("--host", default="0.0.0.0")
    serve_p.add_argument("--port", type=int, default=8501)

    api_p = sub.add_parser("api", help="Start FastAPI REST API server")
    api_p.add_argument("--host", default="0.0.0.0")
    api_p.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()
    if args.command == "demo":
        asyncio.run(_run_demo())
    elif args.command == "bench":
        asyncio.run(_run_bench(args.calls, args.concurrency))
    elif args.command == "serve":
        subprocess.run(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                "streamlit_app.py",
                "--server.address",
                args.host,
                "--server.port",
                str(args.port),
            ],
            check=True,
        )
    elif args.command == "api":
        settings = get_settings()
        uvicorn.run(
            "voiceguard.main:app",
            host=args.host,
            port=args.port or settings.port,
            reload=False,
        )


if __name__ == "__main__":
    main()
