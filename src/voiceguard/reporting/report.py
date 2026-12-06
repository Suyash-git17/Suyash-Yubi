"""Explainable audit report scoring, deduplication, and Markdown dossier builder."""

from __future__ import annotations

from voiceguard.models import (
    AuditReport,
    AuditVerdict,
    CallIntent,
    InvariantResult,
    RetrievedPolicy,
    Severity,
    StageTimings,
    Utterance,
    ViolationFinding,
)

_SEVERITY_WEIGHT: dict[Severity, float] = {
    Severity.CRITICAL: 38.0,
    Severity.HIGH: 22.0,
    Severity.MEDIUM: 11.0,
    Severity.LOW: 5.0,
}

_SEVERITY_RANK: dict[Severity, int] = {
    Severity.LOW: 1,
    Severity.MEDIUM: 2,
    Severity.HIGH: 3,
    Severity.CRITICAL: 4,
}


def _fmt_ts(ms: int) -> str:
    secs = ms / 1000.0
    mins = int(secs // 60)
    rem = secs - (mins * 60)
    return f"{mins:02d}:{rem:05.2f}"


def merge_and_deduplicate_violations(
    deterministic: list[ViolationFinding],
    semantic: list[ViolationFinding],
) -> list[ViolationFinding]:
    """Merge Tier-0 deterministic and Tier-2 LLM violations, keeping stricter severity."""
    by_key: dict[tuple[str, str], ViolationFinding] = {}
    for v in deterministic:
        key = (v.utterance_id, v.policy_id)
        existing = by_key.get(key)
        if existing is None or _SEVERITY_RANK[v.severity] > _SEVERITY_RANK[existing.severity]:
            by_key[key] = v

    for v in semantic:
        key = (v.utterance_id, v.policy_id)
        existing = by_key.get(key)
        if existing is None:
            by_key[key] = v
        elif _SEVERITY_RANK[v.severity] > _SEVERITY_RANK[existing.severity]:
            # Never allow LLM to downgrade deterministic CRITICAL/HIGH; only enrich reasoning
            by_key[key] = existing.model_copy(
                update={
                    "severity": v.severity,
                    "reasoning": f"{existing.reasoning} | Semantic context: {v.reasoning}",
                }
            )
        else:
            by_key[key] = existing.model_copy(
                update={"reasoning": f"{existing.reasoning} | Semantic context: {v.reasoning}"}
            )

    merged = list(by_key.values())
    merged.sort(key=lambda item: (item.start_ms, -_SEVERITY_RANK[item.severity]))
    return merged


def build_audit_report(
    audit_id: str,
    call_id: str,
    audio_sha256: str,
    policy_version: str,
    call_intent: CallIntent,
    call_hour_ist: int,
    duration_ms: int,
    utterances: list[Utterance],
    retrieved_policies: list[RetrievedPolicy],
    invariant_results: list[InvariantResult],
    deterministic_violations: list[ViolationFinding],
    semantic_violations: list[ViolationFinding],
    tier_reached: str,
    timings: StageTimings,
    llm_summary: str = "",
    role_confidence_threshold: float = 0.75,
    extra_review_reasons: list[str] | None = None,
    llm_rejected_hallucinations: int = 0,
) -> AuditReport:
    """Assemble calibrated, explainable AuditReport with uncertainty & review signals."""
    det_dedup = merge_and_deduplicate_violations(deterministic_violations, [])
    violations = merge_and_deduplicate_violations(det_dedup, semantic_violations)

    raw_score = sum(_SEVERITY_WEIGHT[v.severity] * max(0.5, v.confidence) for v in violations)
    risk_score = round(min(100.0, raw_score), 1)

    low_asr_turns = [u for u in utterances if u.low_asr_confidence]
    uncertain_speaker_turns = [
        u for u in utterances if u.speaker_attribution_uncertain or u.role_confidence < role_confidence_threshold
    ]
    adversarial_turns = [u for u in utterances if u.adversarial_input_attempt]

    asr_quality = (
        round(1.0 - (len(low_asr_turns) / len(utterances)), 3) if utterances else 1.0
    )
    mean_role_conf = (
        round(sum(u.role_confidence for u in utterances) / len(utterances), 3)
        if utterances
        else 1.0
    )

    review_reasons: list[str] = list(extra_review_reasons or [])
    if low_asr_turns:
        review_reasons.append(
            f"{len(low_asr_turns)} segment(s) had low Whisper ASR confidence."
        )
    if uncertain_speaker_turns:
        review_reasons.append(
            f"{len(uncertain_speaker_turns)} turn(s) had speaker attribution uncertainty (< {role_confidence_threshold:.2f} or unverified channel map)."
        )
    if tier_reached == "PARTIAL_SEMANTIC_DEFERRED":
        review_reasons.append("Groq LLM semantic judge deferred; only deterministic checks completed.")

    has_high_conf_breach = any(
        v.severity in (Severity.CRITICAL, Severity.HIGH)
        and not v.speaker_attribution_uncertain
        and not v.low_asr_confidence
        for v in violations
    )
    has_any_breach = len(violations) > 0

    if has_high_conf_breach or risk_score >= 60.0:
        verdict = AuditVerdict.POLICY_BREACH
    elif has_any_breach or review_reasons or risk_score >= 20.0:
        verdict = AuditVerdict.NEEDS_REVIEW
    else:
        verdict = AuditVerdict.COMPLIANT

    human_review_required = len(review_reasons) > 0 or verdict == AuditVerdict.NEEDS_REVIEW

    summary_parts: list[str] = []
    if llm_summary:
        summary_parts.append(llm_summary)
    else:
        summary_parts.append(
            f"Audited {len(utterances)} turns ({call_intent.value}) across {len(invariant_results)} deterministic invariants."
        )
    if violations:
        summary_parts.append(
            f"Detected {len(violations)} grounded violation(s); verdict={verdict.value}, risk_score={risk_score}/100."
        )
    else:
        summary_parts.append(f"No policy violations detected; verdict={verdict.value}.")
    if adversarial_turns:
        summary_parts.append(
            f"Isolated {len(adversarial_turns)} customer prompt-injection attempt(s) safely."
        )
    if review_reasons:
        summary_parts.append("Human review flagged: " + "; ".join(review_reasons))

    summary = " ".join(summary_parts)

    md_lines = [
        f"# VoiceGuard Audit Report — `{audit_id}`",
        "",
        f"- **Verdict:** `{verdict.value}` (Risk Score: **{risk_score}/100**)",
        f"- **Call Intent:** `{call_intent.value}` | **Call Hour (IST):** `{call_hour_ist:02d}:00` | **Tier Reached:** `{tier_reached}`",
        f"- **ASR Quality:** `{asr_quality:.2f}` | **Mean Role Confidence:** `{mean_role_conf:.2f}` | **Human Review Required:** `{human_review_required}`",
        "",
        "## Summary",
        summary,
        "",
        "## Deterministic Invariant Matrix",
        "| Invariant | Name | Status | Details |",
        "|---|---|---|---|",
    ]
    for inv in invariant_results:
        status = "PASS" if inv.passed else f"FAIL ({inv.severity_on_fail.value})"
        md_lines.append(f"| `{inv.invariant_id}` | {inv.name} | **{status}** | {inv.details} |")

    md_lines.extend(["", f"## Deterministic Invariant Findings ({len(det_dedup)})"])
    if not det_dedup:
        md_lines.append("_No deterministic invariant breaches detected._")
    else:
        for v in det_dedup:
            ts_range = f"[{_fmt_ts(v.start_ms)} - {_fmt_ts(v.end_ms)}]"
            md_lines.append(
                f"- **{v.severity.value}** `{v.policy_id}` (`{v.invariant_id}`) {ts_range}: "
                f'"{v.evidence_quote}" — {v.reasoning} *(conf {v.confidence:.2f})*'
            )

    md_lines.extend(
        [
            "",
            f"## Groq LLM Semantic Findings ({len(semantic_violations)})",
            f"_Tier: `{tier_reached}` • Rejected ungrounded findings: `{llm_rejected_hallucinations}`_",
        ]
    )
    if not semantic_violations:
        md_lines.append("_No additional LLM semantic findings._")
    else:
        for v in semantic_violations:
            ts_range = f"[{_fmt_ts(v.start_ms)} - {_fmt_ts(v.end_ms)}]"
            md_lines.append(
                f"- **{v.severity.value}** `{v.policy_id}` {ts_range}: "
                f'"{v.evidence_quote}" — {v.reasoning} *(conf {v.confidence:.2f})*'
            )

    md_lines.extend(["", "## Hybrid RAG Policies Retrieved"])
    for rp in retrieved_policies:
        md_lines.append(
            f"- `{rp.policy.policy_id}` **{rp.policy.title}** — RRF `{rp.rrf_score:.4f}` "
            f"(BM25 `#{rp.bm25_rank}`, TF-IDF `#{rp.tfidf_rank}`)"
        )

    return AuditReport(
        audit_id=audit_id,
        call_id=call_id,
        audio_sha256=audio_sha256,
        policy_version=policy_version,
        call_intent=call_intent,
        call_hour_ist=call_hour_ist,
        duration_ms=duration_ms,
        verdict=verdict,
        risk_score=risk_score,
        tier_reached=tier_reached,  # type: ignore[arg-type]
        human_review_required=human_review_required,
        human_review_reasons=review_reasons,
        asr_quality_score=asr_quality,
        mean_role_confidence=mean_role_conf,
        audio_url=f"/api/v1/audits/{audit_id}/audio",
        utterances=utterances,
        retrieved_policies=retrieved_policies,
        invariant_results=invariant_results,
        violations=violations,
        deterministic_findings=det_dedup,
        llm_findings=list(semantic_violations),
        llm_rejected_hallucinations=llm_rejected_hallucinations,
        timings=timings,
        summary=summary,
        markdown_report="\n".join(md_lines),
    )

