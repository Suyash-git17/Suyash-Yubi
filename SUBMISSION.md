**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification
**Candidate Name:** Suyash Mishra
**Institution & Roll Identifier:** Vellore Institute of Technology | 23BAI10725
**GitHub Repository Link:** https://github.com/Suyash-git17/Suyash-Yubi.git
**Target Commit Hash:** f45726c83d988e5a7ece18b41f8e7365e2b9afc1

## 1. Problem Definition
Autonomous voice agents handling 100,000 daily FinTech lending and collections calls create severe regulatory exposure: undisclosed fees, misleading APR claims, out-of-hours contact, harassment, and PII/OTP leaks. Auditing 100k calls/day purely via synchronous LLMs is cost-prohibitive and non-deterministic, whereas pure regex misses semantic deception and fails when ASR or speaker attribution errs. VoiceGuard separates deterministic safety enforcement from probabilistic semantic auditing, ensuring that LLM availability never becomes a prerequisite for executing core compliance invariants.

## 2. Solution Approach with Use Case
Workflow:
1. Upload a 30s–2m call (`CallIntent`, IST hour, optional `channel_map`) or choose a bundled TTS demo call.
2. VoiceGuard normalizes audio (`ffmpeg`/`soundfile`), computes `audio_sha256`, and transcribes via Groq Whisper (`whisper-large-v3-turbo`) with segment confidence.
3. Stereo splits via metadata-verified mapping; mono uses Groq (`qwen/qwen3.8-27b`) for confidence-scored role estimation.
4. Hybrid RAG retrieves matching policies; Tier 0 invariants and Tier 2 Groq LLM produce a timestamped report.

**Trade-off:** Offloading Whisper and LLM inference to Groq avoids local PyTorch/weight bloat, trading local GPU independence for API availability—mitigated via `PARTIAL_SEMANTIC_DEFERRED` fallback.

## 3. User Interface Design
A 4-section **Streamlit** dashboard (`streamlit_app.py` / `src/voiceguard/dashboard.py`), deployable to Streamlit Cloud or Docker:
- **Call Inspector (Default):** Audio player (`st.audio`) with violation timestamp seek (`▶ MM:SS`), separated **Human-Review**, **Deterministic Invariants**, and **Groq LLM Findings**, RAG ranks, transcript, and role override.
- **Overview:** Explicitly labeled evaluation-set charts (risk bands, hourly IST volume, policy violations, intent breakdown).
- **Policy & Invariants:** Active rules, regulatory bounds, and `INV-1`–`INV-7` specifications.
- **Performance:** Live CPU stress-test runner separating measured CPU timings from live Groq latencies.

## 4. System Architecture & Technical Approach
VoiceGuard uses a **Two-Plane, Tiered Funnel**:
- **Upstream Signal Guard:** Segments with `avg_logprob < -0.85` or `no_speech_prob > 0.60`, or turns with `role_confidence < 0.75` / unverified stereo metadata, flag `HUMAN_REVIEW_REQUIRED` and trigger a per-turn safety net without framing confident `CUSTOMER` turns.
- **Weightless Hybrid RAG:** `BM25Okapi` fused with a pure-NumPy unigram+bigram TF-IDF cosine index via Reciprocal Rank Fusion ($k=60$).
- **Tier 0 & Tier 1:** A pure-Python **Aho-Corasick automaton** ($O(N+M+Z)$), clause-local numeric/word-number parser, Verhoeff/Luhn PII detectors, and LTL disclosure state machine check every call on CPU, escalating risky, uncertain, or 5% stratified-sample calls to Tier 2.
- **Grounded Citation Gate:** Rejects Groq LLM findings absent from the cited `AI_AGENT` utterance.

## 5. Invariants, Concurrency & Edge Conditions
- **INV-1 (Temporal):** Monotonic `turn_index` and $0 \le t_{\text{start}} < t_{\text{end}} \le T_{\text{call}}$.
- **INV-2 (Disclosure Precedence):** AI/recording notice precedes PII asks; KFS (APR + fee) precedes loan confirmation.
- **INV-3 (Numeric Bounds):** Parses digits and word numbers (*"zero percent"*) with negation handling against `[8.5%, 36.0%]` APR and `3.0%` fee caps.
- **INV-4 (PII Redaction):** Detects PAN, Verhoeff Aadhaar, Luhn cards, and OTP/CVV asks; verifies zero raw PII remains in `redacted_text`.
- **INV-5 (Hours & Anti-Abuse):** Enforces 08:00–19:00 IST hours and zero threat phrases.
- **INV-6 (Grounding):** Every violation carries valid `policy_id`, timestamps, and non-empty quote.
- **INV-7 (Idempotency):** SQLite WAL `UNIQUE(audio_sha256, policy_version)` prevents concurrent duplicates.
- **Adversarial Suite:** Tests prompt injection, hallucinated quotes, noisy ASR + Groq outage, reversed stereo channels, and Hypothesis fuzzing.

## 6. Empirical Benchmarks & Performance Metrics
Measured on Windows 11 (Python 3.11.9, 32 async workers) over **10,000 evaluation transcripts** (`208.9 hrs` audio equivalent across 9 FinTech scenarios; CPU engine only, excluding Groq network I/O):
- **Throughput:** `6.124 s` $\rightarrow$ **1,632.9 calls/sec** (~141.1M calls/day Tier 0+1 CPU capacity).
- **Tier 0 Latency:** P50 = **0.2285 ms**, P95 = **0.3214 ms**, P99 = **0.4216 ms**.
- **Hybrid RAG Latency:** P50 = **0.7590 ms**, P95 = **1.5837 ms**.
- **Funnel Efficiency:** **37.62%** Tier-2 escalation (**62.38%** projected LLM calls avoided); **100.0%** `INV-6` grounding pass rate; **20/20** pytest cases passing (`7.56 s`).

## 7. Trade-Off Analysis & Scalability Limits
- **Space vs. Latency:** In-process BM25/TF-IDF and SQLite WAL favor zero-ops deployment over distributed state.
- **10× Scale Bottleneck:** At 1M+ daily calls, SQLite write locks and single-node Groq rate limits bottleneck. **Remediation:** Partition ingestion via Kafka by `tenant_id`, migrate to PostgreSQL, and pool multi-key Groq/vLLM workers with DLQs.

## 8. AI Assistance Audit Log
- **Tools:** Antigravity (Gemini) for scaffolding, tests, and refactoring.
- **Defect Fixed:** AI-generated regex in `src/voiceguard/invariants/numeric.py` captured a greedy 45-character post-match `ctx` window. On `"zero percent interest and a five percent processing fee"`, it consumed `"processing fee"`, misclassifying `"zero percent interest"` as a processing fee and skipping `"five percent"`. **Fix:** Replaced greedy capture with clause-boundary splitting (`_clause_bounds`) and nearest-keyword distance scoring, verified by `test_inv3_word_numbers_and_negation_safety`.
