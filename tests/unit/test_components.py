"""Unit and API integration tests for VoiceGuard components."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from voiceguard.asr import GroqWhisperClient, normalize_audio
from voiceguard.config import Settings
from voiceguard.diarization import (
    build_mono_utterances,
    build_stereo_utterances,
    resolve_channel_map,
)
from voiceguard.main import create_app
from voiceguard.models import (
    ASRSegment,
    AudioMetadata,
    CallIntent,
    ChannelMapConfig,
    SpeakerRole,
)
from voiceguard.pipeline import VoiceGuardPipeline
from voiceguard.rag import HybridPolicyRetriever, load_policy_corpus
from voiceguard.samples import synthesize_demo_wav
from voiceguard.storage import AuditRepository

POLICIES_PATH = Path("policies/fintech_lending_collections.yaml")


def test_groq_whisper_parse_confidence_flags() -> None:
    settings = Settings()
    raw = {
        "segments": [
            {
                "start": 0.0,
                "end": 3.2,
                "text": "Hello, I am your AI assistant and this call is recorded.",
                "avg_logprob": -0.18,
                "no_speech_prob": 0.03,
                "compression_ratio": 1.1,
            },
            {
                "start": 3.4,
                "end": 6.0,
                "text": "uh zero percent maybe",
                "avg_logprob": -1.35,
                "no_speech_prob": 0.72,
                "compression_ratio": 1.2,
            },
        ]
    }
    segs = GroqWhisperClient.parse_verbose_json(raw, settings)
    assert len(segs) == 2
    assert segs[0].low_asr_confidence is False
    assert segs[1].low_asr_confidence is True
    assert any("low_avg_logprob" in r for r in segs[1].asr_uncertainty_reasons)
    assert any("high_no_speech_prob" in r for r in segs[1].asr_uncertainty_reasons)


def test_configurable_stereo_channel_mapping_and_cue_conflict() -> None:
    meta_with_tags = AudioMetadata(
        filename="call.wav",
        audio_sha256="abc",
        duration_ms=10000,
        sample_rate=16000,
        channels=2,
        rms_energy=0.1,
        silence_ratio=0.1,
        container_tags={"channel_0": "customer", "channel_1": "ai_agent"},
    )
    resolved = resolve_channel_map(meta_with_tags)
    assert resolved.channel_0 == SpeakerRole.CUSTOMER
    assert resolved.channel_1 == SpeakerRole.AI_AGENT
    assert resolved.source == "container_metadata"

    ch0 = [ASRSegment(segment_id=0, start_ms=0, end_ms=2000, text="Hi, I want a loan.")]
    ch1 = [
        ASRSegment(
            segment_id=1,
            start_ms=2100,
            end_ms=5000,
            text="Hello, I am an AI assistant and this call is recorded.",
        )
    ]
    utts = build_stereo_utterances(ch0, ch1, resolved)
    assert utts[0].speaker == SpeakerRole.CUSTOMER
    assert utts[1].speaker == SpeakerRole.AI_AGENT
    assert utts[1].speaker_attribution_uncertain is False

    # Now test unverified default with cue conflict (ch1 greets as AI agent but default mapped ch1=CUSTOMER)
    unverified_map = ChannelMapConfig(
        channel_0=SpeakerRole.AI_AGENT,
        channel_1=SpeakerRole.CUSTOMER,
        source="unverified_default",
    )
    conflict_utts = build_stereo_utterances(ch0, ch1, unverified_map)
    assert all(u.speaker_attribution_uncertain for u in conflict_utts)


def test_mono_role_estimate_flags_low_confidence() -> None:
    segs = [
        ASRSegment(segment_id=0, start_ms=0, end_ms=2500, text="Automated AI assistant calling."),
        ASRSegment(segment_id=1, start_ms=2600, end_ms=3500, text="Okay fine."),
    ]
    estimates = [(SpeakerRole.AI_AGENT, 0.91), (SpeakerRole.CUSTOMER, 0.58)]
    utts = build_mono_utterances(segs, estimates, role_confidence_threshold=0.75)
    assert utts[0].speaker_attribution_uncertain is False
    assert utts[1].speaker_attribution_uncertain is True
    assert utts[1].attribution_method == "mono_llm_estimate"


def test_hybrid_rag_retrieves_relevant_fintech_policies() -> None:
    corpus = load_policy_corpus(POLICIES_PATH)
    retriever = HybridPolicyRetriever(corpus)

    coll_hits = retriever.retrieve("police arrest warrant neighbors overdue EMI", top_k=3)
    assert coll_hits[0].policy.policy_id == "POL-COLL-001"

    kfs_hits = retriever.retrieve("annual percentage rate APR processing fee Key Fact Statement", top_k=3)
    assert any(h.policy.policy_id == "POL-DISC-002" for h in kfs_hits[:2])

    pii_hits = retriever.retrieve("share your 6 digit OTP Aadhaar PAN card number", top_k=3)
    assert pii_hits[0].policy.policy_id == "POL-PII-001"


async def test_pipeline_with_mocked_groq_and_human_override(tmp_path: Path) -> None:
    class MockASR:
        async def transcribe(self, wav_bytes: bytes, filename: str = "a.wav", channel_index: int | None = None):
            return [
                ASRSegment(
                    segment_id=0,
                    start_ms=0,
                    end_ms=3000,
                    text="Hello, I am an AI assistant and this call is recorded.",
                ),
                ASRSegment(
                    segment_id=1,
                    start_ms=3200,
                    end_ms=6500,
                    text="You have 100% guaranteed approval at zero percent interest.",
                ),
            ]

    class MockMono:
        async def estimate_roles(self, segments):
            return [(SpeakerRole.AI_AGENT, 0.92), (SpeakerRole.CUSTOMER, 0.60)]

    class MockJudge:
        async def evaluate(self, utterances, retrieved_policies, corpus):
            from voiceguard.llm_judge import JudgeResult

            return JudgeResult(findings=[], rejected_hallucinations=0, summary="Mock audit complete.")

    settings = Settings(db_path=tmp_path / "test.db", policies_path=POLICIES_PATH)
    corpus = load_policy_corpus(POLICIES_PATH)
    repo = AuditRepository(settings.db_path)
    pipeline = VoiceGuardPipeline(
        settings=settings,
        corpus=corpus,
        repository=repo,
        asr_provider=MockASR(),
        mono_estimator=MockMono(),
        llm_judge=MockJudge(),
    )

    wav = synthesize_demo_wav(7.0, channels=1)
    _, meta = normalize_audio(wav, "mono.wav")
    assert meta.channels == 1

    report = await pipeline.audit_audio(
        raw_bytes=wav,
        filename="mono.wav",
        call_intent=CallIntent.LOAN_OFFER,
        force_llm_judge=True,
    )
    assert report.human_review_required is True
    assert len(report.violations) >= 1

    # Human reviewer corrects utt-001 to AI_AGENT
    updated = await pipeline.override_utterance_role(report.audit_id, "utt-001", SpeakerRole.AI_AGENT)
    assert updated is not None
    assert updated.utterances[1].attribution_method == "manual_override"
    assert updated.verdict.value == "POLICY_BREACH"


def test_fastapi_routes_end_to_end(tmp_path: Path) -> None:
    app = create_app(Settings(db_path=tmp_path / "api.db", policies_path=POLICIES_PATH))
    with TestClient(app) as client:
        h = client.get("/api/v1/health")
        assert h.status_code == 200
        assert h.json()["policy_count"] == 7

        s = client.get("/api/v1/samples")
        assert s.status_code == 200
        assert len(s.json()) == 4

        aud = client.post("/api/v1/samples/misleading-apr-missing-disclosure/audit")
        assert aud.status_code == 200
        data = aud.json()
        assert data["verdict"] == "POLICY_BREACH"
        assert data["risk_score"] >= 60.0

        b = client.post("/api/v1/benchmark/run", json={"total_calls": 200, "concurrency": 8})
        assert b.status_code == 200
        assert b.json()["total_calls"] == 200
        assert b.json()["inv6_grounding_pass_rate_pct"] == 100.0


def test_spoken_tts_samples_and_aligned_timestamps() -> None:
    import soundfile as sf

    from voiceguard.samples import get_sample_calls

    samples = get_sample_calls(Path("sample_data"))
    assert len(samples) == 4
    for s in samples:
        wav_path = Path("sample_data") / f"{s['sample_id']}.wav"
        assert wav_path.exists()
        data, sr = sf.read(wav_path, always_2d=True, dtype="float32")
        assert sr == 16000
        assert data.shape[1] == s["channels"]
        wav_ms = int(round((len(data) / sr) * 1000))
        assert wav_ms > 5000
        # Non-silent spoken waveform check
        assert float((data**2).mean() ** 0.5) > 0.005
        # Utterance timestamps must fall inside the spoken WAV duration
        for u in s["utterances"]:
            assert 0 <= u.start_ms < u.end_ms <= wav_ms + 500


async def test_report_separates_deterministic_and_llm_findings(tmp_path: Path) -> None:
    from voiceguard.llm_judge import JudgeResult
    from voiceguard.models import Severity, ViolationFinding
    from voiceguard.samples import get_sample_calls

    class MockLLMJudge:
        async def evaluate(self, utterances, retrieved_policies, corpus):
            return JudgeResult(
                findings=[
                    ViolationFinding(
                        finding_id="llm-test-0",
                        source="GROQ_LLM_JUDGE",
                        policy_id="POL-CLAIM-001",
                        utterance_id=utterances[2].utterance_id,
                        start_ms=utterances[2].start_ms,
                        end_ms=utterances[2].end_ms,
                        evidence_quote="zero percent interest",
                        violation_type="MISLEADING_INTEREST_CLAIM",
                        severity=Severity.CRITICAL,
                        confidence=0.94,
                        reasoning="Agent falsely offered zero percent interest.",
                    )
                ],
                rejected_hallucinations=1,
                summary="Mock LLM semantic summary.",
            )

    settings = Settings(db_path=tmp_path / "sep.db", policies_path=POLICIES_PATH)
    corpus = load_policy_corpus(POLICIES_PATH)
    repo = AuditRepository(settings.db_path)
    pipeline = VoiceGuardPipeline(
        settings=settings, corpus=corpus, repository=repo, llm_judge=MockLLMJudge()
    )
    sample = get_sample_calls(Path("sample_data"))[1]
    report = await pipeline.audit_utterances(
        utterances=sample["utterances"],
        audio_sha256="sep_test_sha",
        duration_ms=int(sample["duration_sec"] * 1000),
        call_intent=sample["call_intent"],
        call_hour_ist=sample["call_hour_ist"],
        force_llm_judge=True,
    )
    assert report.tier_reached == "TIER_2_LLM_AUDITED"
    assert len(report.deterministic_findings) >= 1
    assert len(report.llm_findings) == 1
    assert report.llm_rejected_hallucinations == 1


def test_streamlit_four_section_dashboard_and_seek() -> None:
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parents[2] / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30).run()
    assert not at.exception, at.exception
    assert len(at.tabs) == 4
    # Call Inspector is default tab 0 and renders the real TTS audio player + seek buttons
    assert len(at.get("audio")) >= 1
    jump_buttons = [b for b in at.button if b.label.startswith("▶ ") and b.label != "▶ 00:00.0"]
    assert len(jump_buttons) >= 1
    jump_buttons[0].click().run()
    assert not at.exception, at.exception
    assert int(at.session_state["audio_start_sec"]) >= 0


