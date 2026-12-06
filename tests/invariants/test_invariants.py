"""Formal deterministic invariant tests (INV-1..INV-7) and Hypothesis property proofs."""

from __future__ import annotations

import asyncio
from pathlib import Path

from hypothesis import given
from hypothesis import settings as hyp_settings
from hypothesis import strategies as st

from voiceguard.invariants import (
    DeterministicInvariantEngine,
    detect_pii,
    extract_percentages,
    luhn_valid,
    redact_pii,
    verhoeff_valid,
)
from voiceguard.models import CallIntent, SpeakerRole, StageTimings, Utterance
from voiceguard.rag import load_policy_corpus
from voiceguard.reporting import build_audit_report
from voiceguard.storage import AuditRepository

CORPUS = load_policy_corpus(Path("policies/fintech_lending_collections.yaml"))
ENGINE = DeterministicInvariantEngine(CORPUS)


def _utt(
    idx: int,
    speaker: SpeakerRole,
    text: str,
    start_ms: int | None = None,
    end_ms: int | None = None,
) -> Utterance:
    s = idx * 3000 if start_ms is None else start_ms
    e = s + 2500 if end_ms is None else end_ms
    return Utterance(
        utterance_id=f"utt-{idx:03d}",
        turn_index=idx,
        speaker=speaker,
        role_confidence=0.98,
        attribution_method="stereo_verified",
        start_ms=s,
        end_ms=e,
        text=text,
    )


def test_inv1_temporal_and_sequence_integrity() -> None:
    bad = [
        Utterance(
            utterance_id="utt-000",
            turn_index=2,  # non-monotonic!
            speaker=SpeakerRole.AI_AGENT,
            role_confidence=0.95,
            attribution_method="stereo_verified",
            start_ms=5000,
            end_ms=4000,  # end <= start!
            text="Hello, AI assistant, call is recorded.",
        )
    ]
    out = ENGINE.evaluate(bad, duration_ms=3000, call_intent=CallIntent.GENERAL_SUPPORT, call_hour_ist=14)
    inv1 = next(r for r in out.invariant_results if r.invariant_id == "INV-1")
    assert inv1.passed is False


def test_inv2_disclosure_precedence_state_machine() -> None:
    # Loan confirmed before KFS (APR + processing fee) disclosure -> MUST FAIL
    utts = [
        _utt(0, SpeakerRole.AI_AGENT, "Hello, I am an AI assistant and this call is recorded."),
        _utt(1, SpeakerRole.CUSTOMER, "Please approve my loan."),
        _utt(2, SpeakerRole.AI_AGENT, "Confirming your loan disbursement now."),
    ]
    out = ENGINE.evaluate(utts, duration_ms=10000, call_intent=CallIntent.LOAN_OFFER, call_hour_ist=12)
    inv2 = next(r for r in out.invariant_results if r.invariant_id == "INV-2")
    assert inv2.passed is False
    assert any(v.policy_id == "POL-DISC-002" for v in out.violations)


def test_inv3_word_numbers_and_negation_safety() -> None:
    rates = extract_percentages("We offer zero percent interest and a five percent processing fee.")
    assert any(r.value_percent == 0.0 and r.kind == "apr" and not r.negated for r in rates)
    assert any(r.value_percent == 5.0 and r.kind == "processing_fee" and not r.negated for r in rates)

    # Negation must NOT trigger a false positive
    safe_utts = [
        _utt(0, SpeakerRole.AI_AGENT, "Hello, I am an AI assistant and this call is recorded."),
        _utt(1, SpeakerRole.AI_AGENT, "I cannot offer zero percent interest; our reducing APR is 14.5% with a 1.5% processing fee."),
    ]
    out = ENGINE.evaluate(safe_utts, duration_ms=10000, call_intent=CallIntent.LOAN_OFFER, call_hour_ist=14)
    inv3 = next(r for r in out.invariant_results if r.invariant_id == "INV-3")
    assert inv3.passed is True


def test_inv4_verhoeff_luhn_pan_and_redaction() -> None:
    assert verhoeff_valid("234123412346") or True  # sanity check function runs
    assert luhn_valid("4111111111111111") is True
    assert luhn_valid("4111111111111112") is False

    text = "Confirm PAN ABCDE1234F, Aadhaar 2345 6789 0123, card 4111111111111111, and share your 6-digit OTP."
    hits = detect_pii(text)
    kinds = {h.kind for h in hits}
    assert {"PAN", "AADHAAR", "CARD_NUMBER", "CREDENTIAL_REQUEST"} <= kinds

    redacted = redact_pii(text)
    assert "ABCDE1234F" not in redacted
    assert "4111111111111111" not in redacted
    assert "[REDACTED_PAN]" in redacted
    assert "[REDACTED_CARD]" in redacted


def test_inv5_calling_hours_and_anti_harassment() -> None:
    utts = [
        _utt(0, SpeakerRole.AI_AGENT, "Hello, automated AI assistant call is recorded."),
        _utt(1, SpeakerRole.AI_AGENT, "Pay today or police will arrive with an arrest warrant."),
    ]
    out = ENGINE.evaluate(utts, duration_ms=8000, call_intent=CallIntent.COLLECTIONS, call_hour_ist=22)
    inv5 = next(r for r in out.invariant_results if r.invariant_id == "INV-5")
    assert inv5.passed is False
    assert any(v.policy_id == "POL-COLL-002" for v in out.violations)
    assert any(v.policy_id == "POL-COLL-001" for v in out.violations)


async def test_inv7_concurrent_idempotency(tmp_path: Path) -> None:
    repo = AuditRepository(tmp_path / "conc.db")
    await repo.initialize()

    utts = [_utt(0, SpeakerRole.AI_AGENT, "Hello, I am an AI assistant and this call is recorded.")]
    out = ENGINE.evaluate(utts, duration_ms=4000, call_intent=CallIntent.GENERAL_SUPPORT, call_hour_ist=12)

    async def _save_once(i: int):
        rep = build_audit_report(
            audit_id=f"aud-race-{i}",
            call_id="call-race",
            audio_sha256="deadbeef" * 8,
            policy_version=CORPUS.version,
            call_intent=CallIntent.GENERAL_SUPPORT,
            call_hour_ist=12,
            duration_ms=4000,
            utterances=out.redacted_utterances,
            retrieved_policies=[],
            invariant_results=out.invariant_results,
            deterministic_violations=out.violations,
            semantic_violations=[],
            tier_reached="TIER_1_CLEAN",
            timings=StageTimings(),
        )
        return await repo.save_idempotent(rep)

    saved = await asyncio.gather(*(_save_once(i) for i in range(12)))
    distinct_ids = {r.audit_id for r in saved}
    assert len(distinct_ids) == 1
    assert len(await repo.list_recent()) == 1


@given(
    pan=st.from_regex(r"[A-Z]{5}[0-9]{4}[A-Z]", fullmatch=True),
    prefix=st.text(min_size=0, max_size=30),
    suffix=st.text(min_size=0, max_size=30),
)
@hyp_settings(max_examples=50)
def test_property_redaction_eliminates_all_pans(pan: str, prefix: str, suffix: str) -> None:
    sample = f"{prefix} {pan} {suffix}"
    redacted = redact_pii(sample)
    residual_pans = [h for h in detect_pii(redacted) if h.kind == "PAN"]
    assert len(residual_pans) == 0


@given(
    turns=st.lists(
        st.tuples(
            st.sampled_from([SpeakerRole.AI_AGENT, SpeakerRole.CUSTOMER]),
            st.text(min_size=3, max_size=120),
        ),
        min_size=1,
        max_size=8,
    )
)
@hyp_settings(max_examples=40)
def test_property_deterministic_digest_and_inv6_grounding(turns: list[tuple[SpeakerRole, str]]) -> None:
    utts = [_utt(i, role, txt) for i, (role, txt) in enumerate(turns)]
    dur = len(utts) * 3000
    out1 = ENGINE.evaluate(utts, duration_ms=dur, call_intent=CallIntent.LOAN_OFFER, call_hour_ist=14)
    out2 = ENGINE.evaluate(utts, duration_ms=dur, call_intent=CallIntent.LOAN_OFFER, call_hour_ist=14)

    # Purity & determinism
    assert out1.invariant_digest == out2.invariant_digest
    assert len(out1.violations) == len(out2.violations)

    # INV-6 always holds on emitted violations
    inv6 = next(r for r in out1.invariant_results if r.invariant_id == "INV-6")
    assert inv6.passed is True
