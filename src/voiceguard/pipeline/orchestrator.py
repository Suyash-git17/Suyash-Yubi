"""End-to-end VoiceGuard audit orchestrator with Tier-0/1/2 funnel and human-review override."""

from __future__ import annotations

import hashlib
import re
import time
import uuid
from dataclasses import dataclass

from voiceguard.asr import (
    ASRProvider,
    GroqWhisperClient,
    compute_sha256,
    normalize_audio,
    split_stereo_channels,
)
from voiceguard.config import Settings
from voiceguard.diarization import (
    GroqMonoRoleEstimator,
    MonoRoleEstimator,
    build_mono_utterances,
    build_stereo_utterances,
    resolve_channel_map,
)
from voiceguard.invariants import DeterministicInvariantEngine
from voiceguard.llm_judge import GroqLLMJudge, LLMJudgeProvider
from voiceguard.models import (
    AuditReport,
    CallIntent,
    ChannelMapConfig,
    PolicyCorpus,
    SpeakerRole,
    StageTimings,
    Utterance,
)
from voiceguard.rag import HybridPolicyRetriever
from voiceguard.reporting import build_audit_report
from voiceguard.storage import AuditRepository

_SEMANTIC_ESCALATION_CUES = re.compile(
    r"\b(flat\s+rate|reducing|waive|waiver|special\s+offer|discount|legal\s+notice|"
    r"court|credit\s+score|cibil|default|overdue|penalty|hidden|immediately|today\s+only)\b",
    re.I,
)


@dataclass
class Tier1Decision:
    escalate_to_tier2: bool
    tier1_score: float
    reasons: list[str]


def evaluate_tier1_router(
    utterances: list[Utterance],
    det_violation_count: int,
    audio_sha256: str,
    settings: Settings,
) -> Tier1Decision:
    """Fast heuristic + uncertainty risk router deciding whether to escalate to Tier 2 LLM."""
    reasons: list[str] = []
    score = 0.0

    if det_violation_count > 0:
        score += 45.0
        reasons.append("tier0_deterministic_flag")

    if any(u.low_asr_confidence for u in utterances):
        score += 30.0
        reasons.append("low_asr_confidence_guard")

    if any(
        u.speaker_attribution_uncertain or u.role_confidence < settings.role_confidence_threshold
        for u in utterances
    ):
        score += 30.0
        reasons.append("uncertain_speaker_attribution")

    if any(u.adversarial_input_attempt for u in utterances):
        score += 35.0
        reasons.append("customer_prompt_injection_attempt")

    agent_text = " ".join(u.text for u in utterances if u.speaker == SpeakerRole.AI_AGENT)
    cue_hits = len(_SEMANTIC_ESCALATION_CUES.findall(agent_text))
    if cue_hits > 0:
        score += min(40.0, cue_hits * 12.0)
        reasons.append(f"semantic_risk_cues:{cue_hits}")

    # Deterministic stratified calibration sampling for recall auditing
    bucket = int(hashlib.sha256(audio_sha256.encode("utf-8")).hexdigest()[:8], 16) % 100
    if bucket < int(round(settings.stratified_sample_rate * 100)):
        reasons.append("stratified_calibration_sample")
        return Tier1Decision(escalate_to_tier2=True, tier1_score=score, reasons=reasons)

    escalate = score >= settings.tier2_risk_threshold or det_violation_count > 0
    return Tier1Decision(escalate_to_tier2=escalate, tier1_score=score, reasons=reasons)


class VoiceGuardPipeline:
    """Orchestrates Audio -> Groq Whisper -> Diarization -> Hybrid RAG -> Tier 0/1/2 -> Report."""

    def __init__(
        self,
        settings: Settings,
        corpus: PolicyCorpus,
        repository: AuditRepository,
        asr_provider: ASRProvider | None = None,
        mono_estimator: MonoRoleEstimator | None = None,
        llm_judge: LLMJudgeProvider | None = None,
    ) -> None:
        self.settings = settings
        self.corpus = corpus
        self.repository = repository
        self.asr = asr_provider or GroqWhisperClient(settings)
        self.mono_estimator = mono_estimator or GroqMonoRoleEstimator(settings)
        self.llm_judge = llm_judge or GroqLLMJudge(settings)
        self.retriever = HybridPolicyRetriever(corpus)
        self.invariant_engine = DeterministicInvariantEngine(corpus)

    async def audit_audio(
        self,
        raw_bytes: bytes,
        filename: str,
        call_intent: CallIntent = CallIntent.LOAN_OFFER,
        call_hour_ist: int = 14,
        explicit_channel_map: ChannelMapConfig | None = None,
        force_llm_judge: bool = True,
        call_id: str | None = None,
        force_re_audit: bool = False,
    ) -> AuditReport:
        """Execute full 8-step audit on uploaded audio bytes with INV-7 idempotency."""
        t_start = time.perf_counter()
        raw_sha = compute_sha256(raw_bytes)

        # Normalize first so audio_sha256 is deterministic for idempotency check
        t0 = time.perf_counter()
        wav_bytes, metadata = normalize_audio(raw_bytes, filename)
        norm_ms = (time.perf_counter() - t0) * 1000.0

        # Check idempotency cache (on raw upload sha or normalized sha when no explicit override)
        if explicit_channel_map is None and not force_re_audit:
            existing = await self.repository.get_by_hash(raw_sha, self.corpus.version)
            if existing is not None:
                return existing

        # Stage 2: Groq Whisper ASR + Stage 3: Configurable Diarization
        t_asr = time.perf_counter()
        extra_review_reasons: list[str] = []
        if metadata.channels >= 2:
            ch_buffers = split_stereo_channels(wav_bytes)
            ch0_segs = await self.asr.transcribe(ch_buffers[0], filename="ch0.wav", channel_index=0)
            ch1_segs = await self.asr.transcribe(ch_buffers[1], filename="ch1.wav", channel_index=1)
            asr_ms = (time.perf_counter() - t_asr) * 1000.0

            t_diar = time.perf_counter()
            resolved_map = resolve_channel_map(metadata, explicit_channel_map)
            utterances = build_stereo_utterances(ch0_segs, ch1_segs, resolved_map)
            if resolved_map.source == "unverified_default":
                extra_review_reasons.append(
                    "Stereo channel mapping was not verified by metadata or request parameters."
                )
            diar_ms = (time.perf_counter() - t_diar) * 1000.0
        else:
            segs = await self.asr.transcribe(wav_bytes, filename=filename, channel_index=0)
            asr_ms = (time.perf_counter() - t_asr) * 1000.0

            t_diar = time.perf_counter()
            estimates = await self.mono_estimator.estimate_roles(segs)
            utterances = build_mono_utterances(
                segs, estimates, role_confidence_threshold=self.settings.role_confidence_threshold
            )
            diar_ms = (time.perf_counter() - t_diar) * 1000.0

        report = await self._run_audit_stages(
            audit_id=f"aud-{uuid.uuid4().hex[:10]}",
            call_id=call_id or f"call-{raw_sha[:8]}",
            audio_sha256=raw_sha,
            duration_ms=metadata.duration_ms,
            utterances=utterances,
            call_intent=call_intent,
            call_hour_ist=call_hour_ist,
            force_llm_judge=force_llm_judge,
            norm_ms=norm_ms,
            asr_ms=asr_ms,
            diar_ms=diar_ms,
            t_start=t_start,
            extra_review_reasons=extra_review_reasons,
        )
        return await self.repository.save_idempotent(
            report, wav_bytes=wav_bytes, overwrite=force_re_audit
        )

    async def audit_utterances(
        self,
        utterances: list[Utterance],
        audio_sha256: str,
        duration_ms: int,
        call_intent: CallIntent = CallIntent.LOAN_OFFER,
        call_hour_ist: int = 14,
        force_llm_judge: bool = False,
        call_id: str | None = None,
        persist: bool = True,
        skip_llm_judge: bool = False,
    ) -> AuditReport:
        """Audit pre-transcribed utterances (used by fixtures, human-review, and 100k benchmark)."""
        t_start = time.perf_counter()
        if persist:
            existing = await self.repository.get_by_hash(audio_sha256, self.corpus.version)
            if existing is not None:
                return existing

        report = await self._run_audit_stages(
            audit_id=f"aud-{uuid.uuid4().hex[:10]}",
            call_id=call_id or f"call-{audio_sha256[:8]}",
            audio_sha256=audio_sha256,
            duration_ms=duration_ms,
            utterances=utterances,
            call_intent=call_intent,
            call_hour_ist=call_hour_ist,
            force_llm_judge=force_llm_judge,
            skip_llm_judge=skip_llm_judge,
            norm_ms=0.0,
            asr_ms=0.0,
            diar_ms=0.0,
            t_start=t_start,
        )
        if persist:
            return await self.repository.save_idempotent(report)
        return report

    async def override_utterance_role(
        self, audit_id: str, utterance_id: str, new_speaker: SpeakerRole
    ) -> AuditReport | None:
        """Apply human-review speaker role correction and re-run deterministic invariants."""
        existing = await self.repository.get_by_id(audit_id)
        if existing is None:
            return None

        updated_utterances = []
        for u in existing.utterances:
            if u.utterance_id == utterance_id:
                updated_utterances.append(
                    u.model_copy(
                        update={
                            "speaker": new_speaker,
                            "role_confidence": 1.0,
                            "attribution_method": "manual_override",
                            "speaker_attribution_uncertain": False,
                        }
                    )
                )
            else:
                updated_utterances.append(u)

        t_start = time.perf_counter()
        re_evaluated = await self._run_audit_stages(
            audit_id=existing.audit_id,
            call_id=existing.call_id,
            audio_sha256=existing.audio_sha256,
            duration_ms=existing.duration_ms,
            utterances=updated_utterances,
            call_intent=existing.call_intent,
            call_hour_ist=existing.call_hour_ist,
            force_llm_judge=False,
            norm_ms=existing.timings.normalize_ms,
            asr_ms=existing.timings.asr_ms,
            diar_ms=existing.timings.diarization_ms,
            t_start=t_start,
        )
        return await self.repository.update_report(re_evaluated)

    async def _run_audit_stages(
        self,
        audit_id: str,
        call_id: str,
        audio_sha256: str,
        duration_ms: int,
        utterances: list[Utterance],
        call_intent: CallIntent,
        call_hour_ist: int,
        force_llm_judge: bool,
        norm_ms: float,
        asr_ms: float,
        diar_ms: float,
        t_start: float,
        extra_review_reasons: list[str] | None = None,
        skip_llm_judge: bool = False,
    ) -> AuditReport:
        # Stage 4: Hybrid RAG
        t_rag = time.perf_counter()
        retrieved = self.retriever.retrieve_for_transcript(utterances, top_k=5)
        rag_ms = (time.perf_counter() - t_rag) * 1000.0

        # Stage 6 (Tier 0): Deterministic Invariants
        t_inv = time.perf_counter()
        inv_out = self.invariant_engine.evaluate(
            utterances=utterances,
            duration_ms=duration_ms,
            call_intent=call_intent,
            call_hour_ist=call_hour_ist,
        )
        tier0_ms = (time.perf_counter() - t_inv) * 1000.0

        # Tier 1 Router
        t_t1 = time.perf_counter()
        decision = evaluate_tier1_router(
            utterances=inv_out.redacted_utterances,
            det_violation_count=len(inv_out.violations),
            audio_sha256=audio_sha256,
            settings=self.settings,
        )
        tier1_ms = (time.perf_counter() - t_t1) * 1000.0

        # Stage 5 (Tier 2): Groq LLM Judge
        semantic_violations = []
        llm_summary = ""
        llm_rejected_hallucinations = 0
        tier2_ms = 0.0
        tier_reached = "TIER_1_CLEAN"

        if skip_llm_judge:
            tier_reached = "TIER_0_ONLY"
        elif force_llm_judge or decision.escalate_to_tier2:
            t_t2 = time.perf_counter()
            try:
                judge_res = await self.llm_judge.evaluate(
                    utterances=inv_out.redacted_utterances,
                    retrieved_policies=retrieved,
                    corpus=self.corpus,
                )
                semantic_violations = judge_res.findings
                llm_rejected_hallucinations = judge_res.rejected_hallucinations
                llm_summary = judge_res.summary
                tier_reached = "TIER_2_LLM_AUDITED"
            except Exception:
                tier_reached = "PARTIAL_SEMANTIC_DEFERRED"
            tier2_ms = (time.perf_counter() - t_t2) * 1000.0

        total_ms = (time.perf_counter() - t_start) * 1000.0
        timings = StageTimings(
            normalize_ms=round(norm_ms, 3),
            asr_ms=round(asr_ms, 3),
            diarization_ms=round(diar_ms, 3),
            rag_ms=round(rag_ms, 3),
            tier0_invariants_ms=round(tier0_ms, 3),
            tier1_router_ms=round(tier1_ms, 3),
            tier2_llm_ms=round(tier2_ms, 3),
            total_ms=round(total_ms, 3),
        )

        return build_audit_report(
            audit_id=audit_id,
            call_id=call_id,
            audio_sha256=audio_sha256,
            policy_version=self.corpus.version,
            call_intent=call_intent,
            call_hour_ist=call_hour_ist,
            duration_ms=duration_ms,
            utterances=inv_out.redacted_utterances,
            retrieved_policies=retrieved,
            invariant_results=inv_out.invariant_results,
            deterministic_violations=inv_out.violations,
            semantic_violations=semantic_violations,
            tier_reached=tier_reached,
            timings=timings,
            llm_summary=llm_summary,
            role_confidence_threshold=self.settings.role_confidence_threshold,
            extra_review_reasons=extra_review_reasons,
            llm_rejected_hallucinations=llm_rejected_hallucinations,
        )

