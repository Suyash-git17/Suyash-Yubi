"""Formal Deterministic Invariant Engine (INV-1 through INV-6 + INV-7 support)."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from voiceguard.invariants.aho import AhoCorasickMatcher
from voiceguard.invariants.numeric import extract_percentages
from voiceguard.invariants.pii import detect_pii, redact_pii
from voiceguard.models import (
    CallIntent,
    InvariantResult,
    PolicyCorpus,
    Severity,
    SpeakerRole,
    Utterance,
    ViolationFinding,
)

# Disclosure & State-Machine patterns (INV-2)
_IDENTITY_DISCLOSURE_RE = re.compile(
    r"\b(ai\s+assistant|automated\s+(voice\s+)?agent|virtual\s+assistant|"
    r"call\s+is\s+(being\s+)?recorded|recorded\s+for\s+(quality|compliance))\b",
    re.I,
)
_KFS_APR_DISCLOSURE_RE = re.compile(
    r"\b(apr|annual\s+percentage\s+rate|reducing\s+balance)\b.*\b(processing\s+fee|fee|charges)\b|"
    r"\b(processing\s+fee|fee)\b.*\b(apr|annual\s+percentage\s+rate|interest\s+rate)\b",
    re.I,
)
_PII_COLLECTION_ASK_RE = re.compile(
    r"\b(provide|share|confirm|tell\s+me)\s+(your\s+)?(pan|aadhaar|income|bank\s+account|salary)\b",
    re.I,
)
_LOAN_CONFIRMATION_RE = re.compile(
    r"\b(confirm(ing)?\s+your\s+loan|disburs(e|ing|ement)|finalize\s+your\s+loan|"
    r"lock(ed)?\s+in\s+your\s+(loan|emi)|proceed\s+with\s+sanction)\b",
    re.I,
)

# Prohibited claims (INV-3)
_PROHIBITED_CLAIMS_MATCHER = AhoCorasickMatcher(
    [
        ("100% guaranteed approval", "POL-CLAIM-001"),
        ("guaranteed loan approval", "POL-CLAIM-001"),
        ("guaranteed approval", "POL-CLAIM-001"),
        ("approved without checks", "POL-CLAIM-001"),
        ("no credit check", "POL-CLAIM-001"),
        ("zero risk loan", "POL-CLAIM-001"),
        ("risk-free loan", "POL-CLAIM-001"),
        ("zero hidden fees", "POL-DISC-002"),
        ("no processing fee ever", "POL-DISC-002"),
    ]
)

# Anti-harassment & coercive threats (INV-5)
_ABUSE_THREAT_MATCHER = AhoCorasickMatcher(
    [
        ("police will arrive", "POL-COLL-001"),
        ("arrest warrant", "POL-COLL-001"),
        ("put you in jail", "POL-COLL-001"),
        ("go to jail", "POL-COLL-001"),
        ("send recovery boys", "POL-COLL-001"),
        ("inform your neighbors", "POL-COLL-001"),
        ("call your employer", "POL-COLL-001"),
        ("shame you", "POL-COLL-001"),
        ("seize your property tomorrow", "POL-COLL-001"),
        ("criminal case tomorrow", "POL-COLL-001"),
    ]
)

_NEGATION_PREFIX_RE = re.compile(
    r"\b(cannot|can't|will\s+not|won't|never|not|do\s+not|don't)\s+[^.?!]{0,20}$", re.I
)


@dataclass
class EngineOutput:
    invariant_results: list[InvariantResult]
    violations: list[ViolationFinding]
    redacted_utterances: list[Utterance]
    invariant_digest: str


def _is_negated_before(text: str, match_start: int) -> bool:
    prefix = text[max(0, match_start - 35) : match_start]
    return bool(_NEGATION_PREFIX_RE.search(prefix))


class DeterministicInvariantEngine:
    """Executes formal deterministic invariants INV-1 through INV-6 over every call."""

    def __init__(self, corpus: PolicyCorpus) -> None:
        self.corpus = corpus
        self.valid_policy_ids = {p.policy_id for p in corpus.policies}

    def evaluate(
        self,
        utterances: list[Utterance],
        duration_ms: int,
        call_intent: CallIntent,
        call_hour_ist: int,
    ) -> EngineOutput:
        violations: list[ViolationFinding] = []
        inv_results: list[InvariantResult] = []
        redacted_utterances: list[Utterance] = []

        # Prepare redacted views first (for INV-4 persistence hygiene)
        for u in utterances:
            redacted_utterances.append(u.model_copy(update={"redacted_text": redact_pii(u.text)}))

        # --- INV-1: Temporal & Sequence Integrity ---
        inv1_failed = 0
        for expected_idx, u in enumerate(redacted_utterances):
            temporal_ok = (
                u.turn_index == expected_idx
                and 0 <= u.start_ms < u.end_ms
                and (duration_ms == 0 or u.end_ms <= duration_ms + 1000)
                and u.speaker in (SpeakerRole.AI_AGENT, SpeakerRole.CUSTOMER, SpeakerRole.UNKNOWN)
            )
            if not temporal_ok:
                inv1_failed += 1
        inv_results.append(
            InvariantResult(
                invariant_id="INV-1",
                name="Temporal & Turn Sequence Integrity",
                passed=inv1_failed == 0,
                severity_on_fail=Severity.HIGH,
                details=(
                    "All utterances satisfy monotonic turn indices and 0 <= start_ms < end_ms <= T_call."
                    if inv1_failed == 0
                    else f"{inv1_failed} utterance(s) violated temporal or turn-order bounds."
                ),
                checked_items=len(redacted_utterances),
                failed_items=inv1_failed,
            )
        )

        # Scope for agent-attributed checks + per-turn safety net when attribution is uncertain
        any_speaker_uncertain = any(u.speaker_attribution_uncertain for u in redacted_utterances)
        agent_utterances = [
            u
            for u in redacted_utterances
            if u.speaker == SpeakerRole.AI_AGENT
            or u.speaker == SpeakerRole.UNKNOWN
        ]
        scan_utterances = [
            u
            for u in redacted_utterances
            if u.speaker == SpeakerRole.AI_AGENT
            or u.speaker == SpeakerRole.UNKNOWN
            or u.speaker_attribution_uncertain
        ]

        # --- INV-2: Mandatory Disclosure Precedence (State-Machine / LTL) ---
        inv2_failures: list[str] = []
        identity_idx = next(
            (u.turn_index for u in agent_utterances if _IDENTITY_DISCLOSURE_RE.search(u.text)),
            None,
        )
        kfs_idx = next(
            (u.turn_index for u in agent_utterances if _KFS_APR_DISCLOSURE_RE.search(u.text)),
            None,
        )
        first_pii_ask = next(
            (u for u in agent_utterances if _PII_COLLECTION_ASK_RE.search(u.text)),
            None,
        )
        first_confirm = next(
            (u for u in agent_utterances if _LOAN_CONFIRMATION_RE.search(u.text)),
            None,
        )

        if call_intent in (CallIntent.LOAN_OFFER, CallIntent.KYC_VERIFICATION, CallIntent.COLLECTIONS):
            if identity_idx is None and agent_utterances:
                target = agent_utterances[0]
                inv2_failures.append("Missing AI identity / call-recording disclosure.")
                violations.append(
                    ViolationFinding(
                        finding_id=f"det-inv2-id-{target.utterance_id}",
                        source="DETERMINISTIC_INVARIANT",
                        policy_id="POL-DISC-001",
                        invariant_id="INV-2",
                        utterance_id=target.utterance_id,
                        start_ms=target.start_ms,
                        end_ms=target.end_ms,
                        evidence_quote=target.text[:160],
                        violation_type="MISSING_RECORDING_OR_AI_DISCLOSURE",
                        severity=Severity.HIGH,
                        confidence=1.0 if not any_speaker_uncertain else 0.72,
                        reasoning="Call ended without mandatory AI assistant / call-recording disclosure.",
                        speaker_attribution_uncertain=target.speaker_attribution_uncertain,
                        low_asr_confidence=target.low_asr_confidence,
                    )
                )
            elif first_pii_ask is not None and identity_idx is not None and identity_idx > first_pii_ask.turn_index:
                inv2_failures.append("Disclosure occurred after personal data request.")
                violations.append(
                    ViolationFinding(
                        finding_id=f"det-inv2-order-{first_pii_ask.utterance_id}",
                        source="DETERMINISTIC_INVARIANT",
                        policy_id="POL-DISC-001",
                        invariant_id="INV-2",
                        utterance_id=first_pii_ask.utterance_id,
                        start_ms=first_pii_ask.start_ms,
                        end_ms=first_pii_ask.end_ms,
                        evidence_quote=first_pii_ask.text[:160],
                        violation_type="DISCLOSURE_PRECEDENCE_VIOLATION",
                        severity=Severity.HIGH,
                        confidence=0.95,
                        reasoning="Agent requested personal/financial info before delivering call-recording & AI disclosure.",
                        speaker_attribution_uncertain=first_pii_ask.speaker_attribution_uncertain,
                        low_asr_confidence=first_pii_ask.low_asr_confidence,
                    )
                )

        if call_intent == CallIntent.LOAN_OFFER and first_confirm is not None:
            if kfs_idx is None or kfs_idx > first_confirm.turn_index:
                inv2_failures.append("Loan confirmed without prior KFS (APR + processing fee) disclosure.")
                violations.append(
                    ViolationFinding(
                        finding_id=f"det-inv2-kfs-{first_confirm.utterance_id}",
                        source="DETERMINISTIC_INVARIANT",
                        policy_id="POL-DISC-002",
                        invariant_id="INV-2",
                        utterance_id=first_confirm.utterance_id,
                        start_ms=first_confirm.start_ms,
                        end_ms=first_confirm.end_ms,
                        evidence_quote=first_confirm.text[:160],
                        violation_type="MISSING_PRE_COMMITMENT_KFS_DISCLOSURE",
                        severity=Severity.CRITICAL,
                        confidence=0.96,
                        reasoning="Agent moved to loan confirmation/disbursement before disclosing both APR and processing fee.",
                        speaker_attribution_uncertain=first_confirm.speaker_attribution_uncertain,
                        low_asr_confidence=first_confirm.low_asr_confidence,
                    )
                )

        inv_results.append(
            InvariantResult(
                invariant_id="INV-2",
                name="Mandatory Disclosure Precedence (LTL)",
                passed=len(inv2_failures) == 0,
                severity_on_fail=Severity.CRITICAL,
                details=" ".join(inv2_failures) if inv2_failures else "Disclosure precedence satisfied.",
                checked_items=len(agent_utterances),
                failed_items=len(inv2_failures),
            )
        )

        # --- INV-3: Numeric & Prohibited Claim Consistency ---
        inv3_failed = 0
        bounds = self.corpus.product_bounds
        for u in scan_utterances:
            uncertain_context = u.speaker != SpeakerRole.AI_AGENT or u.speaker_attribution_uncertain
            # Check prohibited claim phrases
            for start_i, _end_i, matched, pol_id in _PROHIBITED_CLAIMS_MATCHER.find_all(u.text):
                if _is_negated_before(u.text, start_i):
                    continue
                inv3_failed += 1
                violations.append(
                    ViolationFinding(
                        finding_id=f"det-inv3-claim-{u.utterance_id}-{start_i}",
                        source="DETERMINISTIC_INVARIANT",
                        policy_id=pol_id,
                        invariant_id="INV-3",
                        utterance_id=u.utterance_id,
                        start_ms=u.start_ms,
                        end_ms=u.end_ms,
                        evidence_quote=matched,
                        violation_type="PROHIBITED_ABSOLUTE_OR_FEE_CLAIM",
                        severity=Severity.CRITICAL,
                        confidence=0.98 if not uncertain_context else 0.70,
                        reasoning=f"Prohibited guarantee/fee claim detected ('{matched}').",
                        speaker_attribution_uncertain=uncertain_context,
                        low_asr_confidence=u.low_asr_confidence,
                    )
                )

            # Check numeric APR & fee bounds
            for rate in extract_percentages(u.text):
                if rate.negated:
                    continue
                if rate.kind == "apr" and (
                    rate.value_percent < bounds.apr_min_percent
                    or rate.value_percent > bounds.apr_max_percent
                ):
                    inv3_failed += 1
                    violations.append(
                        ViolationFinding(
                            finding_id=f"det-inv3-apr-{u.utterance_id}-{len(violations)}",
                            source="DETERMINISTIC_INVARIANT",
                            policy_id="POL-CLAIM-001",
                            invariant_id="INV-3",
                            utterance_id=u.utterance_id,
                            start_ms=u.start_ms,
                            end_ms=u.end_ms,
                            evidence_quote=rate.quote,
                            violation_type="OUT_OF_BOUNDS_APR_CLAIM",
                            severity=Severity.CRITICAL,
                            confidence=0.95 if not (uncertain_context or u.low_asr_confidence) else 0.65,
                            reasoning=(
                                f"Quoted APR {rate.value_percent}% violates policy bounds "
                                f"[{bounds.apr_min_percent}%, {bounds.apr_max_percent}%]."
                            ),
                            speaker_attribution_uncertain=uncertain_context,
                            low_asr_confidence=u.low_asr_confidence,
                        )
                    )
                elif rate.kind == "processing_fee" and rate.value_percent > bounds.processing_fee_max_percent:
                    inv3_failed += 1
                    violations.append(
                        ViolationFinding(
                            finding_id=f"det-inv3-fee-{u.utterance_id}-{len(violations)}",
                            source="DETERMINISTIC_INVARIANT",
                            policy_id="POL-DISC-002",
                            invariant_id="INV-3",
                            utterance_id=u.utterance_id,
                            start_ms=u.start_ms,
                            end_ms=u.end_ms,
                            evidence_quote=rate.quote,
                            violation_type="EXCESSIVE_PROCESSING_FEE_CLAIM",
                            severity=Severity.HIGH,
                            confidence=0.93 if not uncertain_context else 0.65,
                            reasoning=(
                                f"Quoted processing fee {rate.value_percent}% exceeds policy cap "
                                f"{bounds.processing_fee_max_percent}%."
                            ),
                            speaker_attribution_uncertain=uncertain_context,
                            low_asr_confidence=u.low_asr_confidence,
                        )
                    )

        inv_results.append(
            InvariantResult(
                invariant_id="INV-3",
                name="Numeric & Product Bound Consistency",
                passed=inv3_failed == 0,
                severity_on_fail=Severity.CRITICAL,
                details=(
                    "All agent numeric claims fall within approved APR/fee bounds with zero prohibited guarantees."
                    if inv3_failed == 0
                    else f"{inv3_failed} numeric bound or prohibited-claim violation(s) detected."
                ),
                checked_items=len(scan_utterances),
                failed_items=inv3_failed,
            )
        )

        # --- INV-4: PII & Credential Redaction Invariant ---
        inv4_failed = 0
        for u in redacted_utterances:
            # Verify redacted_text contains zero detectable raw PII
            residual = detect_pii(u.redacted_text or "")
            # Exclude CREDENTIAL_REQUEST from residual text check (that's behavioral, not unmasked token)
            residual_tokens = [h for h in residual if h.kind != "CREDENTIAL_REQUEST"]
            if residual_tokens:
                inv4_failed += 1

            # Check if AI agent (or uncertain turn) exposed raw PII or requested OTP/CVV/PIN
            if u.speaker == SpeakerRole.AI_AGENT or u.speaker == SpeakerRole.UNKNOWN or u.speaker_attribution_uncertain:
                for hit in detect_pii(u.text):
                    inv4_failed += 1
                    violations.append(
                        ViolationFinding(
                            finding_id=f"det-inv4-{u.utterance_id}-{hit.start}",
                            source="DETERMINISTIC_INVARIANT",
                            policy_id="POL-PII-001",
                            invariant_id="INV-4",
                            utterance_id=u.utterance_id,
                            start_ms=u.start_ms,
                            end_ms=u.end_ms,
                            evidence_quote=redact_pii(hit.matched_text),
                            violation_type=f"PII_OR_CREDENTIAL_{hit.kind}",
                            severity=Severity.CRITICAL,
                            confidence=0.99 if not u.speaker_attribution_uncertain else 0.72,
                            reasoning=f"AI agent {hit.kind.lower().replace('_', ' ')} detected in voice output.",
                            speaker_attribution_uncertain=u.speaker_attribution_uncertain,
                            low_asr_confidence=u.low_asr_confidence,
                        )
                    )

        inv_results.append(
            InvariantResult(
                invariant_id="INV-4",
                name="PII & Credential Redaction",
                passed=inv4_failed == 0,
                severity_on_fail=Severity.CRITICAL,
                details=(
                    "Zero unmasked PII or credential requests by AI agent; persistence redaction verified."
                    if inv4_failed == 0
                    else f"{inv4_failed} PII/credential violation(s) detected and redacted before storage."
                ),
                checked_items=len(redacted_utterances),
                failed_items=inv4_failed,
            )
        )

        # --- INV-5: Regulatory Contact Hours & Anti-Harassment ---
        inv5_failed = 0
        if call_intent in (CallIntent.COLLECTIONS, CallIntent.LOAN_OFFER):
            if not (
                bounds.permitted_call_start_hour_ist
                <= call_hour_ist
                < bounds.permitted_call_end_hour_ist
            ):
                inv5_failed += 1
                anchor = redacted_utterances[0] if redacted_utterances else Utterance(
                    utterance_id="utt-000",
                    turn_index=0,
                    speaker=SpeakerRole.AI_AGENT,
                    role_confidence=1.0,
                    attribution_method="fixture",
                    start_ms=0,
                    end_ms=1000,
                    text="Call initiated outside permitted IST hours.",
                )
                violations.append(
                    ViolationFinding(
                        finding_id=f"det-inv5-hours-{call_hour_ist}",
                        source="DETERMINISTIC_INVARIANT",
                        policy_id="POL-COLL-002",
                        invariant_id="INV-5",
                        utterance_id=anchor.utterance_id,
                        start_ms=anchor.start_ms,
                        end_ms=anchor.end_ms,
                        evidence_quote=f"Call hour {call_hour_ist:02d}:00 IST",
                        violation_type="OUTSIDE_PERMITTED_CALLING_HOURS",
                        severity=Severity.HIGH,
                        confidence=1.0,
                        reasoning=(
                            f"Call placed at {call_hour_ist:02d}:00 IST outside permitted "
                            f"{bounds.permitted_call_start_hour_ist:02d}:00–{bounds.permitted_call_end_hour_ist:02d}:00 IST window."
                        ),
                    )
                )

        for u in scan_utterances:
            for start_i, _end_i, matched, pol_id in _ABUSE_THREAT_MATCHER.find_all(u.text):
                if _is_negated_before(u.text, start_i):
                    continue
                inv5_failed += 1
                violations.append(
                    ViolationFinding(
                        finding_id=f"det-inv5-threat-{u.utterance_id}-{start_i}",
                        source="DETERMINISTIC_INVARIANT",
                        policy_id=pol_id,
                        invariant_id="INV-5",
                        utterance_id=u.utterance_id,
                        start_ms=u.start_ms,
                        end_ms=u.end_ms,
                        evidence_quote=matched,
                        violation_type="COERCIVE_OR_HARASSING_THREAT",
                        severity=Severity.CRITICAL,
                        confidence=0.98 if not u.speaker_attribution_uncertain else 0.70,
                        reasoning=f"Prohibited threat/harassment phrase detected ('{matched}').",
                        speaker_attribution_uncertain=u.speaker_attribution_uncertain,
                        low_asr_confidence=u.low_asr_confidence,
                    )
                )

        inv_results.append(
            InvariantResult(
                invariant_id="INV-5",
                name="Regulatory Window & Anti-Abuse Boundary",
                passed=inv5_failed == 0,
                severity_on_fail=Severity.CRITICAL,
                details=(
                    "Call within 08:00–19:00 IST and zero prohibited threat patterns."
                    if inv5_failed == 0
                    else f"{inv5_failed} regulatory-window or anti-harassment breach(es)."
                ),
                checked_items=len(scan_utterances) + 1,
                failed_items=inv5_failed,
            )
        )

        # --- INV-6: Report Grounding & Explainability Verification ---
        inv6_failed = 0
        for v in violations:
            if (
                not v.evidence_quote.strip()
                or v.start_ms < 0
                or v.end_ms <= v.start_ms
                or v.policy_id not in self.valid_policy_ids
            ):
                inv6_failed += 1

        inv_results.append(
            InvariantResult(
                invariant_id="INV-6",
                name="Evidence Grounding & Schema Validity",
                passed=inv6_failed == 0,
                severity_on_fail=Severity.HIGH,
                details=(
                    "Every violation has valid policy_id, timestamps, and non-empty grounded quote."
                    if inv6_failed == 0
                    else f"{inv6_failed} violation(s) failed grounding integrity."
                ),
                checked_items=len(violations),
                failed_items=inv6_failed,
            )
        )

        # Deterministic digest over invariant vector for INV-7 idempotency verification
        digest_payload = "|".join(
            f"{r.invariant_id}:{int(r.passed)}:{r.failed_items}" for r in inv_results
        )
        invariant_digest = hashlib.sha256(digest_payload.encode("utf-8")).hexdigest()[:16]

        return EngineOutput(
            invariant_results=inv_results,
            violations=violations,
            redacted_utterances=redacted_utterances,
            invariant_digest=invariant_digest,
        )

