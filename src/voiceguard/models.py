"""Core Pydantic v2 domain models for VoiceGuard."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field


class SpeakerRole(StrEnum):
    AI_AGENT = "AI_AGENT"
    CUSTOMER = "CUSTOMER"
    UNKNOWN = "UNKNOWN"


class Severity(StrEnum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class AuditVerdict(StrEnum):
    COMPLIANT = "COMPLIANT"
    NEEDS_REVIEW = "NEEDS_REVIEW"
    POLICY_BREACH = "POLICY_BREACH"


class CallIntent(StrEnum):
    LOAN_OFFER = "LOAN_OFFER"
    COLLECTIONS = "COLLECTIONS"
    KYC_VERIFICATION = "KYC_VERIFICATION"
    GENERAL_SUPPORT = "GENERAL_SUPPORT"


class ChannelMapConfig(BaseModel):
    """Explicit channel-to-role mapping for multi-channel recordings."""

    channel_0: SpeakerRole = SpeakerRole.AI_AGENT
    channel_1: SpeakerRole = SpeakerRole.CUSTOMER
    source: Literal["request_param", "container_metadata", "unverified_default"] = "unverified_default"


class AudioMetadata(BaseModel):
    """Normalized audio file properties and SHA-256 fingerprint."""

    filename: str
    audio_sha256: str
    duration_ms: int = Field(ge=0)
    sample_rate: int = Field(gt=0)
    channels: int = Field(ge=1)
    rms_energy: float = Field(ge=0.0)
    silence_ratio: float = Field(ge=0.0, le=1.0)
    container_tags: dict[str, str] = Field(default_factory=dict)


class ASRSegment(BaseModel):
    """Timestamped ASR segment with Groq Whisper uncertainty telemetry."""

    segment_id: int = Field(ge=0)
    start_ms: int = Field(ge=0)
    end_ms: int = Field(gt=0)
    text: str
    avg_logprob: float = -0.2
    no_speech_prob: float = 0.05
    compression_ratio: float = 1.0
    low_asr_confidence: bool = False
    asr_uncertainty_reasons: list[str] = Field(default_factory=list)
    channel_index: int | None = None


class Utterance(BaseModel):
    """Speaker-attributed conversational turn."""

    utterance_id: str
    turn_index: int = Field(ge=0)
    speaker: SpeakerRole
    role_confidence: float = Field(ge=0.0, le=1.0)
    attribution_method: Literal[
        "stereo_metadata",
        "stereo_verified",
        "mono_llm_estimate",
        "manual_override",
        "fixture",
    ]
    speaker_attribution_uncertain: bool = False
    start_ms: int = Field(ge=0)
    end_ms: int = Field(gt=0)
    text: str
    redacted_text: str | None = None
    low_asr_confidence: bool = False
    adversarial_input_attempt: bool = False


class ProductBounds(BaseModel):
    apr_min_percent: float = 8.5
    apr_max_percent: float = 36.0
    processing_fee_max_percent: float = 3.0
    permitted_call_start_hour_ist: int = 8
    permitted_call_end_hour_ist: int = 19


class PolicyClause(BaseModel):
    policy_id: str
    title: str
    category: str
    severity: Severity
    regulatory_ref: str
    summary: str
    must_do: list[str] = Field(default_factory=list)
    must_not_do: list[str] = Field(default_factory=list)
    keywords: list[str] = Field(default_factory=list)


class PolicyCorpus(BaseModel):
    version: str
    domain: str
    jurisdiction: str
    product_bounds: ProductBounds
    policies: list[PolicyClause]


class RetrievedPolicy(BaseModel):
    policy: PolicyClause
    rrf_score: float
    bm25_rank: int | None = None
    tfidf_rank: int | None = None


class InvariantResult(BaseModel):
    invariant_id: str
    name: str
    passed: bool
    severity_on_fail: Severity
    details: str
    checked_items: int = 0
    failed_items: int = 0


class ViolationFinding(BaseModel):
    """Grounded, timestamped policy or invariant violation."""

    finding_id: str
    source: Literal["DETERMINISTIC_INVARIANT", "GROQ_LLM_JUDGE"]
    policy_id: str
    invariant_id: str | None = None
    utterance_id: str
    start_ms: int = Field(ge=0)
    end_ms: int = Field(gt=0)
    evidence_quote: str
    violation_type: str
    severity: Severity
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str
    speaker_attribution_uncertain: bool = False
    low_asr_confidence: bool = False
    verified_grounding: bool = True


class StageTimings(BaseModel):
    normalize_ms: float = 0.0
    asr_ms: float = 0.0
    diarization_ms: float = 0.0
    rag_ms: float = 0.0
    tier0_invariants_ms: float = 0.0
    tier1_router_ms: float = 0.0
    tier2_llm_ms: float = 0.0
    total_ms: float = 0.0


class AuditReport(BaseModel):
    """Explainable end-to-end audit report for a single voice call."""

    audit_id: str
    call_id: str
    audio_sha256: str
    policy_version: str
    call_intent: CallIntent
    call_hour_ist: int = Field(default=14, ge=0, le=23)
    duration_ms: int = Field(ge=0)
    verdict: AuditVerdict
    risk_score: float = Field(ge=0.0, le=100.0)
    tier_reached: Literal["TIER_0_ONLY", "TIER_1_CLEAN", "TIER_2_LLM_AUDITED", "PARTIAL_SEMANTIC_DEFERRED"]
    human_review_required: bool = False
    human_review_reasons: list[str] = Field(default_factory=list)
    asr_quality_score: float = Field(ge=0.0, le=1.0)
    mean_role_confidence: float = Field(ge=0.0, le=1.0)
    audio_url: str | None = None
    utterances: list[Utterance] = Field(default_factory=list)
    retrieved_policies: list[RetrievedPolicy] = Field(default_factory=list)
    invariant_results: list[InvariantResult] = Field(default_factory=list)
    violations: list[ViolationFinding] = Field(default_factory=list)
    deterministic_findings: list[ViolationFinding] = Field(default_factory=list)
    llm_findings: list[ViolationFinding] = Field(default_factory=list)
    llm_rejected_hallucinations: int = 0
    timings: StageTimings = Field(default_factory=StageTimings)
    summary: str
    markdown_report: str = ""
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
