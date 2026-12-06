"""VoiceGuard Streamlit Dashboard — 4-Section AI Voice-Agent Safety & Invariant Platform."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from voiceguard.asr import compute_sha256
from voiceguard.config import get_settings
from voiceguard.models import (
    AuditReport,
    AuditVerdict,
    CallIntent,
    ChannelMapConfig,
    SpeakerRole,
    ViolationFinding,
)
from voiceguard.pipeline import BatchDemoSummary, VoiceGuardPipeline, run_batch_demo
from voiceguard.rag import load_policy_corpus
from voiceguard.samples import ensure_sample_files, get_sample_calls, synthesize_demo_wav
from voiceguard.storage import AuditRepository

_CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2rem;
        max-width: 1320px;
    }
    .vg-hero {
        background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
        border: 1px solid #312e81;
        border-radius: 14px;
        padding: 1.05rem 1.4rem;
        margin-bottom: 1rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.75rem;
    }
    .vg-kpi {
        background: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 12px;
        padding: 0.9rem 1.05rem;
    }
    .vg-kpi-label {
        font-size: 0.73rem;
        color: #94a3b8;
        margin-bottom: 0.2rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .vg-kpi-val {
        font-size: 1.5rem;
        font-weight: 700;
        color: #f8fafc;
        line-height: 1.2;
    }
    .vg-kpi-sub {
        font-size: 0.74rem;
        color: #818cf8;
        margin-top: 0.22rem;
    }
    .vg-pill {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 9999px;
        font-size: 0.73rem;
        font-weight: 600;
    }
    .vg-pass { background: rgba(16,185,129,0.16); color: #6ee7b7; border: 1px solid rgba(16,185,129,0.4); }
    .vg-warn { background: rgba(245,158,11,0.16); color: #fcd34d; border: 1px solid rgba(245,158,11,0.4); }
    .vg-fail { background: rgba(244,63,94,0.16); color: #fda4af; border: 1px solid rgba(244,63,94,0.4); }
    .vg-synth { background: rgba(56,189,248,0.14); color: #7dd3fc; border: 1px solid rgba(56,189,248,0.35); }
    .vg-turn-agent {
        background: #0f172a;
        border-left: 3px solid #6366f1;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.5rem;
    }
    .vg-turn-cust {
        background: #09131f;
        border-left: 3px solid #06b6d4;
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.5rem;
    }
</style>
"""

_FORMAL_INVARIANTS = [
    ("INV-1", "Temporal & Sequence Integrity", "HIGH", "Monotonic turn_index and 0 <= start_ms < end_ms <= T_call across every utterance."),
    ("INV-2", "Mandatory Disclosure Precedence (LTL)", "CRITICAL", "AI identity/recording notice precedes PII asks; KFS (APR + processing fee) precedes loan confirmation."),
    ("INV-3", "Numeric & Product Bound Consistency", "CRITICAL", "Digit and word-spelled percentages checked with negation awareness against APR [8.5%, 36.0%] & fee <= 3.0%."),
    ("INV-4", "PII & Credential Redaction", "CRITICAL", "Detects PAN, Verhoeff-validated Aadhaar, Luhn-validated cards, and OTP/CVV asks; verifies redaction before storage."),
    ("INV-5", "Regulatory Contact Window & Anti-Abuse", "CRITICAL", "Enforces 08:00–19:00 IST outbound window and Aho-Corasick multi-pattern scan against threats/harassment."),
    ("INV-6", "Evidence Grounding & Schema Validity", "HIGH", "Every emitted finding must reference a valid policy_id, valid timestamps, and a non-empty verbatim quote."),
    ("INV-7", "Idempotency & Concurrency Safety", "HIGH", "SQLite WAL UNIQUE(audio_sha256, policy_version) ensures concurrent duplicate uploads yield exactly 1 canonical report."),
]


@st.cache_resource
def _get_bg_loop() -> asyncio.AbstractEventLoop:
    """Dedicated persistent event loop for safe async I/O inside Streamlit."""
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True, name="voiceguard-loop")
    thread.start()
    return loop


def _run_async(coro: Any) -> Any:
    loop = _get_bg_loop()
    future = asyncio.run_coroutine_threadsafe(coro, loop)
    return future.result(timeout=45.0)


def _fmt_ts(ms: int) -> str:
    secs = ms / 1000.0
    mins = int(secs // 60)
    rem = secs - (mins * 60)
    return f"{mins:02d}:{rem:04.1f}"


@st.cache_resource
def _get_runtime() -> tuple[VoiceGuardPipeline, AuditRepository]:
    settings = get_settings()
    ensure_sample_files(Path("sample_data"))
    corpus = load_policy_corpus(settings.policies_path)
    repo = AuditRepository(settings.db_path)
    _run_async(repo.initialize())
    pipeline = VoiceGuardPipeline(settings=settings, corpus=corpus, repository=repo)
    return pipeline, repo


@st.cache_resource
def _get_default_batch(_pipeline: VoiceGuardPipeline) -> BatchDemoSummary:
    """Evaluate 1,000 synthetic call transcripts once across sessions."""
    return _run_async(
        run_batch_demo(
            corpus=_pipeline.corpus,
            settings=_pipeline.settings,
            total_calls=1000,
            concurrency=32,
        )
    )


def _ensure_samples_seeded(pipeline: VoiceGuardPipeline, repo: AuditRepository) -> None:
    """Seed the 4 spoken TTS synthetic sample recordings into the repository once."""
    if st.session_state.get("samples_seeded"):
        return

    samples = get_sample_calls()
    existing = _run_async(repo.list_recent(limit=30))
    existing_by_id = {a.call_id: a for a in existing}

    for item in samples:
        sid = item["sample_id"]
        wav_path = Path("sample_data") / f"{sid}.wav"
        wav_bytes = (
            wav_path.read_bytes()
            if wav_path.exists()
            else synthesize_demo_wav(float(item["duration_sec"]), int(item["channels"]))
        )
        wav_sha = compute_sha256(wav_bytes)
        cur = existing_by_id.get(sid)
        # Re-seed if missing or if WAV fingerprint changed (e.g., upgraded to offline TTS WAV)
        if cur is not None and cur.audio_sha256 == wav_sha:
            continue

        rep = _run_async(
            pipeline.audit_utterances(
                utterances=item["utterances"],
                audio_sha256=wav_sha,
                duration_ms=int(round(float(item["duration_sec"]) * 1000)),
                call_intent=item["call_intent"],
                call_hour_ist=item["call_hour_ist"],
                force_llm_judge=False,
                skip_llm_judge=True,
                call_id=sid,
                persist=False,
            )
        )
        _run_async(repo.save_idempotent(rep, wav_bytes=wav_bytes))

    # Default selection in Call Inspector: rich multi-violation demo call
    if "inspector_audit_id" not in st.session_state:
        refreshed = _run_async(repo.list_recent(limit=30))
        by_cid = {a.call_id: a for a in refreshed}
        default_rep = by_cid.get("misleading-apr-missing-disclosure") or (refreshed[0] if refreshed else None)
        if default_rep is not None:
            st.session_state["inspector_audit_id"] = default_rep.audit_id
            st.session_state["inspector_origin"] = "Demo Recording (TTS Audio)"

    st.session_state["samples_seeded"] = True


def _kpi_card(label: str, value: str, sub: str) -> None:
    st.markdown(
        f"""
        <div class="vg-kpi">
            <div class="vg-kpi-label">{label}</div>
            <div class="vg-kpi-val">{value}</div>
            <div class="vg-kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_finding_card(v: ViolationFinding, key_prefix: str) -> None:
    with st.container(border=True):
        c_head, c_btn = st.columns([3.2, 1.0])
        inv_tag = f" • `{v.invariant_id}`" if v.invariant_id else ""
        c_head.markdown(
            f"**{v.severity.value}** • `{v.policy_id}`{inv_tag} • `{v.violation_type}`"
        )
        if c_btn.button(
            f"▶ {_fmt_ts(v.start_ms)}",
            key=f"{key_prefix}_{v.finding_id}",
            width="stretch",
        ):
            st.session_state["audio_start_sec"] = int(v.start_ms // 1000)
            st.rerun()

        st.markdown(f"> *\"{v.evidence_quote}\"*")
        flags = []
        if v.low_asr_confidence:
            flags.append("⚠️ Low ASR Confidence")
        if v.speaker_attribution_uncertain:
            flags.append("⚠️ Speaker Uncertain")
        flag_note = f"  \n{' | '.join(flags)}" if flags else ""
        st.caption(
            f"{v.reasoning}  \nConfidence: `{v.confidence * 100:.0f}%` • Grounded: `{v.verified_grounding}`{flag_note}"
        )


def _render_call_inspector(pipeline: VoiceGuardPipeline, repo: AuditRepository) -> None:
    samples = get_sample_calls()
    sample_by_id = {s["sample_id"]: s for s in samples}

    # Source selection bar: Sample Demo Recordings + Upload Custom Audio
    src_col, act_col = st.columns([1.4, 1.0])

    with src_col:
        with st.container(border=True):
            st.markdown("#### 🎧 Select Call Recording (Demo Audio)")
            recent = _run_async(repo.list_recent(limit=30))
            by_cid = {a.call_id: a for a in recent}

            labels = [
                f"{s['title']} ({s['duration_sec']:.1f}s)" for s in samples
            ]
            ids = [s["sample_id"] for s in samples]
            cur_id = st.session_state.get("inspector_audit_id")
            cur_report = _run_async(repo.get_by_id(cur_id)) if cur_id else None
            default_idx = (
                ids.index(cur_report.call_id)
                if cur_report and cur_report.call_id in ids
                else 1
            )

            chosen_idx = st.selectbox(
                "Sample Call Recording",
                options=list(range(len(samples))),
                format_func=lambda i: labels[i],
                index=default_idx,
            )
            chosen_sample = samples[chosen_idx]
            chosen_sid = chosen_sample["sample_id"]

            b1, b2 = st.columns(2)
            if b1.button("Inspect Selected Call", width="stretch"):
                target = by_cid.get(chosen_sid)
                if target is not None:
                    st.session_state["inspector_audit_id"] = target.audit_id
                    st.session_state["inspector_origin"] = chosen_sample["data_origin"]
                    st.session_state["audio_start_sec"] = 0
                    st.rerun()

            if b2.button(
                "✨ Re-Audit Live via Groq Whisper + LLM",
                type="primary",
                width="stretch",
                disabled=not bool(pipeline.settings.groq_api_key),
            ):
                wav_path = Path("sample_data") / f"{chosen_sid}.wav"
                wav_bytes = wav_path.read_bytes()
                with st.spinner("Running live Groq Whisper ASR + Diarization + Hybrid RAG + Invariants + Groq LLM..."):
                    ch_map = None
                    if int(chosen_sample["channels"]) >= 2:
                        ch_map = ChannelMapConfig(
                            channel_0=SpeakerRole.AI_AGENT,
                            channel_1=SpeakerRole.CUSTOMER,
                            source="container_metadata",
                        )
                    live_rep = _run_async(
                        pipeline.audit_audio(
                            raw_bytes=wav_bytes,
                            filename=f"{chosen_sid}.wav",
                            call_intent=chosen_sample["call_intent"],
                            call_hour_ist=int(chosen_sample["call_hour_ist"]),
                            explicit_channel_map=ch_map,
                            force_llm_judge=True,
                            call_id=chosen_sid,
                            force_re_audit=True,
                        )
                    )
                    st.session_state["inspector_audit_id"] = live_rep.audit_id
                    st.session_state["inspector_origin"] = "Demo Recording (TTS) • Live Groq Audited"
                    st.session_state["audio_start_sec"] = 0
                    st.rerun()

    with act_col:
        with st.container(border=True):
            st.markdown("#### 📤 Or Upload Your Own Recording")
            uploaded = st.file_uploader(
                "Drop .wav, .mp3, .m4a, .ogg, .flac (30s–2m)",
                type=["wav", "mp3", "m4a", "ogg", "flac"],
            )
            u_c1, u_c2, u_c3 = st.columns(3)
            up_intent = u_c1.selectbox("Intent", [i.value for i in CallIntent], index=0, key="up_intent")
            up_hour = u_c2.number_input("Hour (IST)", 0, 23, 14, key="up_hour")
            up_ch = u_c3.selectbox("Channels", ["Auto", "Ch0=Agent", "Ch0=Customer"], key="up_ch")

            if st.button("Audit Uploaded Audio via Groq", type="primary", width="stretch"):
                if uploaded is None:
                    st.warning("Select an audio file first.")
                elif not pipeline.settings.groq_api_key:
                    st.error("GROQ_API_KEY is missing in .env.")
                else:
                    ch_map = None
                    if up_ch == "Ch0=Agent":
                        ch_map = ChannelMapConfig(
                            channel_0=SpeakerRole.AI_AGENT,
                            channel_1=SpeakerRole.CUSTOMER,
                            source="request_param",
                        )
                    elif up_ch == "Ch0=Customer":
                        ch_map = ChannelMapConfig(
                            channel_0=SpeakerRole.CUSTOMER,
                            channel_1=SpeakerRole.AI_AGENT,
                            source="request_param",
                        )
                    with st.spinner("Auditing uploaded audio via Groq Whisper + LLM..."):
                        raw_bytes = uploaded.getvalue()
                        rep = _run_async(
                            pipeline.audit_audio(
                                raw_bytes=raw_bytes,
                                filename=uploaded.name,
                                call_intent=CallIntent(up_intent),
                                call_hour_ist=int(up_hour),
                                explicit_channel_map=ch_map,
                                force_llm_judge=True,
                            )
                        )
                    st.session_state["inspector_audit_id"] = rep.audit_id
                    st.session_state["inspector_origin"] = f"Uploaded Audio ({uploaded.name})"
                    st.session_state["audio_start_sec"] = 0
                    st.rerun()

    # Load active AuditReport from SQLite
    audit_id = st.session_state.get("inspector_audit_id")
    report: AuditReport | None = _run_async(repo.get_by_id(audit_id)) if audit_id else None
    if report is None:
        st.info("Select a sample recording or upload an audio file above to inspect.")
        return

    origin_label = st.session_state.get("inspector_origin") or (
        sample_by_id[report.call_id]["data_origin"]
        if report.call_id in sample_by_id
        else "Audited Recording"
    )

    st.divider()

    # Verdict + Metrics Header
    pill_cls = (
        "vg-pass"
        if report.verdict == AuditVerdict.COMPLIANT
        else ("vg-warn" if report.verdict == AuditVerdict.NEEDS_REVIEW else "vg-fail")
    )
    h_left, h_right = st.columns([3.4, 1.0])
    h_left.markdown(
        f'<span class="vg-pill {pill_cls}">{report.verdict.value}</span> '
        f'<span class="vg-pill vg-synth" style="margin-left:6px;">{origin_label}</span> '
        f'<span style="color:#94a3b8;font-size:0.84rem;margin-left:8px;">'
        f'{report.call_id} • {report.call_intent.value} • {report.call_hour_ist:02d}:00 IST • {report.tier_reached}</span>',
        unsafe_allow_html=True,
    )
    h_left.markdown(
        f"<p style='margin-top:0.55rem;color:#e2e8f0;font-size:0.95rem;'>{report.summary}</p>",
        unsafe_allow_html=True,
    )
    h_right.metric("Risk Score", f"{report.risk_score} / 100")

    # Audio Playback with Timestamp Seeking
    audio_path = repo.get_audio_path(report.audio_sha256)
    seek_sec = int(st.session_state.get("audio_start_sec", 0))
    if audio_path is not None:
        a_col1, a_col2 = st.columns([3.8, 1.0])
        with a_col1:
            st.audio(audio_path.read_bytes(), format="audio/wav", start_time=seek_sec)
        with a_col2:
            st.caption(f"Playback start: `{seek_sec}s`")
            if seek_sec > 0 and st.button("↺ Reset to 00:00", width="stretch"):
                st.session_state["audio_start_sec"] = 0
                st.rerun()

    # Upstream Timings Strip
    t = report.timings
    st.caption(
        f"Measured Pipeline Latencies — Normalize: `{t.normalize_ms:.1f}ms` | "
        f"Groq Whisper ASR: `{t.asr_ms:.1f}ms` | Diarization: `{t.diarization_ms:.1f}ms` | "
        f"Hybrid RAG: `{t.rag_ms:.2f}ms` | Tier-0 Invariants: `{t.tier0_invariants_ms:.2f}ms` | "
        f"Groq LLM Judge: `{t.tier2_llm_ms:.1f}ms`"
    )

    # Track 3: Human-Review Recommendation Banner (clearly separated)
    st.markdown("### 1. Human-Review Recommendation")
    if report.human_review_required:
        reasons_txt = " | ".join(report.human_review_reasons) or "Flagged for human verification."
        st.warning(
            f"**HUMAN REVIEW REQUIRED** — {reasons_txt}  \n"
            f"ASR Quality Score: `{report.asr_quality_score * 100:.0f}%` • "
            f"Mean Speaker Role Confidence: `{report.mean_role_confidence * 100:.0f}%`"
        )
    else:
        st.success(
            f"**NO HUMAN ESCALATION NEEDED** — High ASR Quality (`{report.asr_quality_score * 100:.0f}%`) "
            f"and Verified Speaker Attribution (`{report.mean_role_confidence * 100:.0f}%`)."
        )

    # Track 1 (Deterministic) vs Track 2 (Groq LLM) Findings side-by-side
    det_findings = report.deterministic_findings
    llm_findings = report.llm_findings

    f_col1, f_col2 = st.columns(2)
    with f_col1:
        st.markdown(f"### 2. Deterministic Invariant Findings ({len(det_findings)})")
        if not det_findings:
            st.info("No deterministic invariant breaches detected.")
        else:
            for idx, v in enumerate(det_findings):
                _render_finding_card(v, f"det_{idx}")

    with f_col2:
        st.markdown(f"### 3. Groq LLM Semantic Findings ({len(llm_findings)})")
        if report.tier_reached == "TIER_2_LLM_AUDITED":
            st.caption(
                f"Groq Judge executed (`{pipeline.settings.groq_llm_model}`) • "
                f"Grounded Citation Gate rejected `{report.llm_rejected_hallucinations}` ungrounded finding(s)."
            )
            if not llm_findings:
                st.info("Groq LLM Judge found zero additional semantic violations.")
            else:
                for idx, v in enumerate(llm_findings):
                    _render_finding_card(v, f"llm_{idx}")
        elif report.tier_reached == "PARTIAL_SEMANTIC_DEFERRED":
            st.warning("Groq LLM semantic judge was deferred or throttled; deterministic checks completed.")
        elif report.tier_reached == "TIER_0_ONLY":
            st.info(
                "Pre-seeded with Tier-0 Deterministic Checks. "
                "Click **✨ Re-Audit Live via Groq Whisper + LLM** above to run Groq Whisper + Groq LLM on this spoken recording."
            )
        else:
            st.info(
                "Resolved deterministically at Tier 1 (`TIER_1_CLEAN`). "
                "Click **✨ Re-Audit Live via Groq Whisper + LLM** above to run Tier-2 semantic inspection."
            )

    # Invariant Matrix + Hybrid RAG Retrieved Policies
    st.divider()
    m_col1, m_col2 = st.columns(2)

    with m_col1:
        st.markdown("#### Deterministic Invariant Verification (`INV-1`–`INV-6`)")
        for inv in report.invariant_results:
            icon = "✅" if inv.passed else "❌"
            st.markdown(
                f"{icon} **`{inv.invariant_id}` {inv.name}** *(checked {inv.checked_items}, failed {inv.failed_items})*  \n"
                f"<span style='color:#94a3b8;font-size:0.82rem;'>{inv.details}</span>",
                unsafe_allow_html=True,
            )

    with m_col2:
        st.markdown("#### Hybrid RAG Retrieved Policy Clauses (`BM25 + TF-IDF RRF`)")
        if not report.retrieved_policies:
            st.info("No policy clauses retrieved.")
        else:
            for rp in report.retrieved_policies:
                with st.container(border=True):
                    st.markdown(
                        f"**`{rp.policy.policy_id}` {rp.policy.title}** — `{rp.policy.severity.value}`"
                    )
                    st.caption(
                        f"Ref: *{rp.policy.regulatory_ref}* • RRF Score: `{rp.rrf_score:.4f}` "
                        f"(BM25 rank `#{rp.bm25_rank}`, TF-IDF rank `#{rp.tfidf_rank}`)"
                    )
                    st.write(rp.policy.summary)

    # Timestamped Conversation Transcript with Speaker Roles & Seek Controls
    st.divider()
    st.markdown("#### Timestamped Diarized Transcript")
    for u in report.utterances:
        cls = "vg-turn-agent" if u.speaker == SpeakerRole.AI_AGENT else "vg-turn-cust"
        who = (
            "🤖 AI Agent"
            if u.speaker == SpeakerRole.AI_AGENT
            else ("👤 Customer" if u.speaker == SpeakerRole.CUSTOMER else "❓ Unknown Speaker")
        )
        badges = [f"conf `{u.role_confidence * 100:.0f}%` ({u.attribution_method})"]
        if u.low_asr_confidence:
            badges.append("⚠️ Low ASR Confidence")
        if u.speaker_attribution_uncertain:
            badges.append("⚠️ Speaker Uncertain")
        if u.adversarial_input_attempt:
            badges.append("🛡️ Prompt Injection Isolated")

        t_col1, t_col2 = st.columns([5.2, 0.9])
        with t_col1:
            st.markdown(
                f"""
                <div class="{cls}">
                    <div style="font-size:0.78rem;color:#94a3b8;margin-bottom:0.25rem;">
                        <strong>{who}</strong> • [{_fmt_ts(u.start_ms)}–{_fmt_ts(u.end_ms)}] • {' • '.join(badges)}
                    </div>
                    <div style="color:#f1f5f9;font-size:0.92rem;">{u.redacted_text or u.text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with t_col2:
            if st.button(f"▶ {_fmt_ts(u.start_ms)}", key=f"t_play_{u.utterance_id}", width="stretch"):
                st.session_state["audio_start_sec"] = int(u.start_ms // 1000)
                st.rerun()

    # Role Override & Dossier Export
    with st.expander("🛠️ Human-Review Role Override & Export Audit Dossier"):
        ov_c1, ov_c2, ov_c3 = st.columns([2, 1.5, 1])
        utt_ids = [f"{u.utterance_id} ({u.speaker.value})" for u in report.utterances]
        chosen_u = ov_c1.selectbox("Select Utterance", utt_ids)
        new_role = ov_c2.selectbox(
            "Corrected Role", [SpeakerRole.AI_AGENT.value, SpeakerRole.CUSTOMER.value]
        )
        if ov_c3.button("Apply Override", width="stretch"):
            uid = chosen_u.split(" ")[0]
            _run_async(pipeline.override_utterance_role(report.audit_id, uid, SpeakerRole(new_role)))
            st.rerun()

        dl1, dl2 = st.columns(2)
        dl1.download_button(
            "Download Markdown Report",
            data=report.markdown_report,
            file_name=f"{report.audit_id}.md",
            mime="text/markdown",
            width="stretch",
        )
        dl2.download_button(
            "Download JSON Report",
            data=report.model_dump_json(indent=2),
            file_name=f"{report.audit_id}.json",
            mime="application/json",
            width="stretch",
        )


def _render_overview(pipeline: VoiceGuardPipeline) -> None:
    if "batch_summary" not in st.session_state:
        st.session_state["batch_summary"] = _get_default_batch(pipeline)

    batch: BatchDemoSummary = st.session_state["batch_summary"]
    m = batch.metrics

    st.info(
        f"**Measurement Scope:** Below metrics reflect our **local evaluation dataset** "
        f"(`{m.total_calls:,}` pre-transcribed call fixtures across 9 FinTech scenarios, equivalent to "
        f"`{m.total_audio_hours} hrs` of call audio). Tier-0 latencies are **measured CPU timings** of "
        f"`DeterministicInvariantEngine` (excluding Groq Whisper ASR & LLM network I/O); Tier-1/2 savings are "
        f"**projected** from `evaluate_tier1_router` on this evaluation mix."
    )

    compliant_calls = max(0, m.total_calls - m.deterministic_breach_calls - m.human_review_flagged_calls)
    compliant_pct = round((compliant_calls / max(1, m.total_calls)) * 100, 1)
    breach_pct = round((m.deterministic_breach_calls / max(1, m.total_calls)) * 100, 1)

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        _kpi_card("Daily Scale Target", "100,000", f"Evaluated {m.total_calls:,} calls")
    with k2:
        _kpi_card("Compliant Calls (Sample)", f"{compliant_pct}%", f"{compliant_calls:,} passed Tier-0 checks")
    with k3:
        _kpi_card("Policy Breach Findings", f"{m.deterministic_breach_calls:,}", f"{breach_pct}% breach rate")
    with k4:
        _kpi_card("Human Review Required", f"{m.human_review_flagged_calls:,}", "Low ASR / role uncertainty")
    with k5:
        _kpi_card("Projected LLM Savings", f"{m.llm_calls_avoided_pct:.1f}%", f"{m.tier2_escalation_rate_pct:.1f}% escalated to Tier 2")

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    r1_c1, r1_c2 = st.columns(2)
    with r1_c1:
        with st.container(border=True):
            st.markdown("##### 🎯 Risk Score Distribution (Evaluation Set)")
            df_risk = pd.DataFrame(batch.risk_score_buckets)
            chart_risk = (
                alt.Chart(df_risk)
                .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=62)
                .encode(
                    x=alt.X("Risk Band:N", sort=None, title=None, axis=alt.Axis(labelAngle=0, labelLimit=180)),
                    y=alt.Y("Calls:Q", title="Calls"),
                    color=alt.Color(
                        "Risk Band:N",
                        scale=alt.Scale(
                            domain=["Low Risk (0–19)", "Needs Review (20–59)", "Critical (60–100)"],
                            range=["#10b981", "#f59e0b", "#f43f5e"],
                        ),
                        legend=None,
                    ),
                    tooltip=["Risk Band", "Calls"],
                )
                .properties(height=260)
                .configure_view(strokeOpacity=0)
            )
            st.altair_chart(chart_risk, width="stretch")

    with r1_c2:
        with st.container(border=True):
            st.markdown("##### 📈 Simulated Hourly Distribution (08:00–21:00 IST)")
            df_time = pd.DataFrame(batch.timeline_buckets)
            chart_time = (
                alt.Chart(df_time)
                .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                .encode(
                    x=alt.X("Hour (IST):N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Calls:Q", title="Calls"),
                    color=alt.Color(
                        "Outcome:N",
                        scale=alt.Scale(
                            domain=["Compliant", "Needs Review", "Policy Breach"],
                            range=["#10b981", "#f59e0b", "#f43f5e"],
                        ),
                        legend=alt.Legend(orient="bottom", title=None),
                    ),
                    tooltip=["Hour (IST)", "Outcome", "Calls"],
                )
                .properties(height=260)
                .configure_view(strokeOpacity=0)
            )
            st.altair_chart(chart_time, width="stretch")

    r2_c1, r2_c2 = st.columns(2)
    with r2_c1:
        with st.container(border=True):
            st.markdown("##### 🚨 Policy Violations Detected (Evaluation Set)")
            df_pol = pd.DataFrame(batch.policy_violation_counts)
            if not df_pol.empty:
                chart_pol = (
                    alt.Chart(df_pol)
                    .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
                    .encode(
                        y=alt.Y("Policy:N", sort="-x", title=None, axis=alt.Axis(labelLimit=220)),
                        x=alt.X("Violations:Q", title="Violations"),
                        color=alt.value("#f43f5e"),
                        tooltip=["Policy ID", "Title", "Violations"],
                    )
                    .properties(height=260)
                    .configure_view(strokeOpacity=0)
                )
                st.altair_chart(chart_pol, width="stretch")

    with r2_c2:
        with st.container(border=True):
            st.markdown("##### 📂 Compliance by Call Category (Evaluation Set)")
            df_intent = pd.DataFrame(batch.intent_breakdown)
            chart_intent = (
                alt.Chart(df_intent)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=34)
                .encode(
                    x=alt.X("Call Type:N", title=None, axis=alt.Axis(labelAngle=0, labelLimit=160)),
                    y=alt.Y("Calls:Q", title="Calls"),
                    color=alt.Color(
                        "Status:N",
                        scale=alt.Scale(domain=["Compliant", "Policy Breach"], range=["#10b981", "#f43f5e"]),
                        legend=alt.Legend(orient="bottom", title=None),
                    ),
                    xOffset="Status:N",
                    tooltip=["Call Type", "Status", "Calls"],
                )
                .properties(height=260)
                .configure_view(strokeOpacity=0)
            )
            st.altair_chart(chart_intent, width="stretch")


def _render_policy_and_invariants(pipeline: VoiceGuardPipeline) -> None:
    corpus = pipeline.corpus
    b = corpus.product_bounds

    st.markdown(f"### {corpus.domain} *(Policy Version `{corpus.version}`)*")
    st.info(
        f"**Jurisdiction:** {corpus.jurisdiction} • "
        f"**APR Bounds:** `{b.apr_min_percent}%–{b.apr_max_percent}%` • "
        f"**Max Processing Fee:** `{b.processing_fee_max_percent}%` • "
        f"**Permitted Hours:** `{b.permitted_call_start_hour_ist:02d}:00–{b.permitted_call_end_hour_ist:02d}:00 IST`"
    )

    col_inv, col_pol = st.columns([1, 1.15])
    with col_inv:
        st.markdown("#### Formal Deterministic Invariants (`INV-1`–`INV-7`)")
        for inv_id, name, sev, desc in _FORMAL_INVARIANTS:
            with st.container(border=True):
                st.markdown(f"**`{inv_id}` {name}** — `{sev}`")
                st.caption(desc)

        with st.container(border=True):
            st.markdown("**Upstream ASR & Speaker Safeguards**")
            st.caption(
                "Deterministic rules run after Whisper ASR and diarization. Low ASR confidence "
                "(`avg_logprob < -0.85` or `no_speech_prob > 0.60`) or uncertain speaker attribution "
                "(`role_confidence < 0.75` or unverified stereo metadata) triggers `HUMAN_REVIEW_REQUIRED` "
                "and activates a per-utterance safety net rather than silently auto-passing."
            )

    with col_pol:
        st.markdown(f"#### Active Policy Corpus ({len(corpus.policies)} Rules)")
        for p in corpus.policies:
            with st.container(border=True):
                st.markdown(f"**`{p.policy_id}` {p.title}** — `{p.severity.value}` • *{p.regulatory_ref}*")
                st.write(p.summary)
                if p.must_do:
                    st.caption("**Must Do:** " + "; ".join(p.must_do))
                if p.must_not_do:
                    st.caption("**Must Not Do:** " + "; ".join(p.must_not_do))


def _render_performance(pipeline: VoiceGuardPipeline) -> None:
    if "batch_summary" not in st.session_state:
        st.session_state["batch_summary"] = _get_default_batch(pipeline)

    st.info(
        "**Benchmark Scope:** Stress tests below measure **real CPU execution** of our Python "
        "`DeterministicInvariantEngine`, `evaluate_tier1_router`, and `HybridPolicyRetriever` over "
        "pre-transcribed evaluation utterances. They **exclude** Groq Whisper ASR and Groq LLM API network times "
        "(which are measured live per upload inside Call Inspector)."
    )

    c_n, c_w, c_b = st.columns([1.3, 1.3, 1.2])
    total_calls = c_n.selectbox("Evaluation Transcripts", [500, 1000, 5000, 10000], index=1)
    concurrency = c_w.selectbox("Async Workers", [16, 32, 64], index=1)
    if c_b.button("⚡ Run CPU Stress Benchmark", type="primary", width="stretch"):
        with st.spinner(f"Benchmarking {total_calls:,} calls across {concurrency} workers..."):
            st.session_state["batch_summary"] = _run_async(
                run_batch_demo(
                    corpus=pipeline.corpus,
                    settings=pipeline.settings,
                    total_calls=int(total_calls),
                    concurrency=int(concurrency),
                )
            )
        st.rerun()

    batch: BatchDemoSummary = st.session_state["batch_summary"]
    m = batch.metrics

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        _kpi_card("Measured Throughput", f"{m.throughput_calls_per_sec:,.0f}/s", f"{m.total_calls:,} calls in {m.wall_time_sec}s")
    with k2:
        _kpi_card("Tier-0 P50 / P95", f"{m.tier0_p50_ms:.2f} / {m.tier0_p95_ms:.2f} ms", "Measured CPU engine")
    with k3:
        _kpi_card("Tier-0 P99", f"{m.tier0_p99_ms:.2f} ms", "Measured tail latency")
    with k4:
        _kpi_card("Tier-2 Escalation", f"{m.tier2_escalation_rate_pct:.1f}%", f"{m.llm_calls_avoided_pct:.1f}% projected saved")
    with k5:
        _kpi_card("INV-6 Grounding", f"{m.inv6_grounding_pass_rate_pct:.1f}%", "Verified quote & schema")

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    p1, p2 = st.columns(2)
    with p1:
        with st.container(border=True):
            st.markdown("##### ⏱️ Measured CPU Latency Percentiles (ms/call)")
            df_lat = pd.DataFrame(
                [
                    {"Stage": "Tier 0 Invariants", "Percentile": "P50", "Latency (ms)": m.tier0_p50_ms},
                    {"Stage": "Tier 0 Invariants", "Percentile": "P95", "Latency (ms)": m.tier0_p95_ms},
                    {"Stage": "Tier 0 Invariants", "Percentile": "P99", "Latency (ms)": m.tier0_p99_ms},
                    {"Stage": "Hybrid Policy RAG", "Percentile": "P50", "Latency (ms)": m.rag_p50_ms},
                    {"Stage": "Hybrid Policy RAG", "Percentile": "P95", "Latency (ms)": m.rag_p95_ms},
                ]
            )
            chart_lat = (
                alt.Chart(df_lat)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=28)
                .encode(
                    x=alt.X("Percentile:N", sort=["P50", "P95", "P99"], title=None, axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("Latency (ms):Q"),
                    color=alt.Color(
                        "Stage:N",
                        scale=alt.Scale(range=["#22d3ee", "#818cf8"]),
                        legend=alt.Legend(orient="bottom", title=None),
                    ),
                    xOffset="Stage:N",
                    tooltip=["Stage", "Percentile", "Latency (ms)"],
                )
                .properties(height=250)
                .configure_view(strokeOpacity=0)
            )
            st.altair_chart(chart_lat, width="stretch")

    with p2:
        with st.container(border=True):
            st.markdown("##### ⚡ Tier 0 / 1 / 2 Routing Distribution (Simulated Mix)")
            df_tier = pd.DataFrame(batch.tier_breakdown)
            chart_tier = (
                alt.Chart(df_tier)
                .mark_arc(innerRadius=58, outerRadius=98)
                .encode(
                    theta=alt.Theta("Calls:Q"),
                    color=alt.Color(
                        "Stage:N",
                        scale=alt.Scale(range=["#10b981", "#6366f1"]),
                        legend=alt.Legend(orient="bottom", title=None),
                    ),
                    tooltip=["Stage", "Calls"],
                )
                .properties(height=250)
                .configure_view(strokeOpacity=0)
            )
            st.altair_chart(chart_tier, width="stretch")

    with st.container(border=True):
        st.markdown("##### 🛡️ Invariant Pass Rates Across Stress Run")
        st.dataframe(pd.DataFrame(batch.invariant_health), width="stretch", hide_index=True)


def render_dashboard() -> None:
    st.set_page_config(
        page_title="VoiceGuard — AI Voice-Agent Safety",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)

    pipeline, repo = _get_runtime()
    _ensure_samples_seeded(pipeline, repo)

    groq_badge = (
        '<span class="vg-pill vg-pass">● System Online • Groq Whisper + LLM Ready</span>'
        if pipeline.settings.groq_api_key
        else '<span class="vg-pill vg-warn">● System Online • Local Invariant Mode</span>'
    )

    st.markdown(
        f"""
        <div class="vg-hero">
            <div>
                <div style="font-size:1.35rem;font-weight:700;color:#f8fafc;">
                    🛡️ VoiceGuard — AI Voice-Agent Safety & Invariant Verification
                </div>
                <div style="font-size:0.86rem;color:#cbd5e1;margin-top:0.2rem;">
                    100,000 daily call verification architecture • Deterministic Invariants + Hybrid RAG + Groq Whisper & LLM
                </div>
            </div>
            <div>{groq_badge}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_inspector, tab_overview, tab_policies, tab_perf = st.tabs(
        [
            "🔍 Call Inspector",
            "📊 Overview",
            "📜 Policy & Invariants",
            "⚡ Performance",
        ]
    )
    with tab_inspector:
        _render_call_inspector(pipeline, repo)
    with tab_overview:
        _render_overview(pipeline)
    with tab_policies:
        _render_policy_and_invariants(pipeline)
    with tab_perf:
        _render_performance(pipeline)
