# VoiceGuard — AI Voice-Agent Safety & Invariant Verification

> **Yubi Engineering Campus Challenge — Problem 4:** Continuous safety auditing & formal invariant verification for autonomous voice agents operating at **100,000 daily calls**.

**VoiceGuard separates deterministic safety enforcement from probabilistic semantic auditing, ensuring that LLM availability never becomes a prerequisite for executing core compliance invariants.**

---

## Architecture Overview

```mermaid
flowchart LR
    A["Audio Upload / Call Stream<br/>(SHA-256 + Metadata)"] --> B["Groq Whisper ASR<br/>(whisper-large-v3-turbo + Confidence)"]
    B --> C["Configurable Diarization<br/>(Metadata Stereo / Groq Mono Estimate)"]
    C --> D["Tier 0: Deterministic Engine<br/>(INV-1..INV-6 | 0.32 ms P95 CPU)"]
    D --> E["Tier 1: Risk & Uncertainty Router<br/>(ASR / Role Gate + 5% Sample)"]
    E -->|"Clean Pass (Projected 62.4%)"| G["Explainable Audit Dossier<br/>(SQLite WAL Idempotent Store)"]
    E -->|"Flagged / Uncertain (37.6%)"| F["Hybrid RAG (BM25 + TF-IDF RRF)<br/>+ Groq LLM Judge (qwen/qwen3.8-27b)"]
    F -->|"Grounded Citation Gate"| G
```

### Core Engineering Pillars
1. **Audio Normalization & Fingerprinting (`src/voiceguard/asr/preprocess.py`):** Converts `.wav/.mp3/.m4a/.ogg/.flac` to 16 kHz PCM WAV, inspects container metadata tags, and hashes bytes (`SHA-256`) for idempotency.
2. **Uncertainty-Aware Groq Whisper ASR (`src/voiceguard/asr/groq_whisper.py`):** Uses `whisper-large-v3-turbo` (`verbose_json` segment timestamps) and tags `low_asr_confidence` via `avg_logprob`, `no_speech_prob`, and `compression_ratio`.
3. **Configurable Diarization & Role Guard (`src/voiceguard/diarization/diarizer.py`):**
   - Stereo recordings resolve `channel_map` from request params or container metadata, cross-checked against conversational greeting cues.
   - Mono recordings treat Groq role attribution (`qwen/qwen3.8-27b`) as a confidence-scored **estimate** (`role_confidence < 0.75` flags `HUMAN_REVIEW_REQUIRED`).
   - Customer prompt-injection attempts are isolated on `CUSTOMER` turns without falsely framing the `AI_AGENT`.
4. **Weightless Hybrid Policy RAG (`src/voiceguard/rag/retriever.py`):** Fuses `BM25Okapi` and pure-NumPy unigram+bigram TF-IDF cosine similarity via Reciprocal Rank Fusion ($k=60$) over [fintech_lending_collections.yaml](policies/fintech_lending_collections.yaml).
5. **Deterministic Invariant Engine (`INV-1`–`INV-7`):**
   - `INV-1`: Temporal & monotonic turn-sequence integrity ($0 \le t_{\text{start}} < t_{\text{end}} \le T_{\text{call}}$).
   - `INV-2`: LTL mandatory disclosure precedence (AI/recording notice before PII asks; KFS APR + fee before loan confirmation).
   - `INV-3`: Clause-local numeric & word-number consistency (*"zero percent"*) with negation awareness against `[8.5%, 36.0%]` APR and `3.0%` fee caps.
   - `INV-4`: PAN, Verhoeff-validated Aadhaar, Luhn-validated cards, and OTP/CVV detection + mandatory persistence redaction.
   - `INV-5`: RBI 08:00–19:00 IST contact window and Aho-Corasick ($O(N+M+Z)$) anti-harassment threat matching.
   - `INV-6`: 100% evidence grounding (every finding maps to valid `policy_id`, timestamps, and non-empty quote).
   - `INV-7`: SQLite WAL `UNIQUE(audio_sha256, policy_version)` concurrency idempotency.
6. **Groq LLM Judge + Grounded Citation Gate (`src/voiceguard/llm_judge/judge.py`):** Rejects any LLM finding whose `evidence_quote` is absent from the cited `AI_AGENT` utterance.
7. **4-Section Streamlit Dashboard (`streamlit_app.py`, `src/voiceguard/dashboard.py`):**
   - **Call Inspector** (default landing view with spoken TTS demo WAVs, timestamp seek `▶ MM:SS`, separated Human-Review / Deterministic / LLM panels, RAG ranks, and inline role override), **Overview**, **Policy & Invariants**, and **Performance**.

---

## Empirical Benchmarks (Measured Locally)

Measured on Windows 11 (Python 3.11.9, 32 async workers) over **10,000 evaluation transcripts** (`208.9 hrs` audio equivalent across 9 FinTech scenarios; CPU engine timings excluding Groq network I/O):

| Metric | Measured Result |
|---|---|
| **Throughput** | **1,632.9 calls/sec** (`6.124 s` wall time) |
| **Tier-0 Invariant Latency** | **P50: 0.2285 ms** \| **P95: 0.3214 ms** \| **P99: 0.4216 ms** |
| **Hybrid RAG Latency** | **P50: 0.7590 ms** \| **P95: 1.5837 ms** |
| **Tier-2 Escalation / Projected Savings** | **37.62%** escalated (**62.38%** LLM calls avoided) |
| **Test Suite (`pytest`)** | **20/20 passed** (`8.29 s`, including Hypothesis & adversarial tests) |

---

## One-Command Execution (< 3 Minutes)

Run the automated test suite (unit, Hypothesis property-based invariants, adversarial edge cases), sample call audit demo, and 10,000-call throughput benchmark:

```bash
make run
```

Or via Docker (reproducible container build with pinned `uv.lock`):

```bash
docker build -t voiceguard:latest .
docker run --rm voiceguard:latest sh -c "uv run pytest -q && uv run voiceguard demo && uv run voiceguard bench --calls 10000 --concurrency 32"
```

Or using `uv` directly:

```bash
uv sync --frozen
uv run pytest -q && uv run voiceguard demo && uv run voiceguard bench --calls 10000 --concurrency 32
```

### Launch the Interactive Dashboard

```bash
# Copy .env.example to .env and set GROQ_API_KEY for live Whisper + LLM auditing
uv run streamlit run streamlit_app.py

# Or via Docker (port 8501)
docker run --rm -p 8501:8501 -e GROQ_API_KEY="your_key" voiceguard:latest
```

Open `http://localhost:8501` to inspect the 4 bundled TTS sample calls, upload 30s–2m `.wav/.mp3` recordings for live Groq Whisper + LLM auditing, override uncertain speaker roles, or run live CPU benchmarks.

---

## Repository Structure

```text
yubi-suyash/
├── README.md                     # Architecture, benchmarks, and 1-command execution guide
├── SUBMISSION.md                 # <= 800-word technical engineering report
├── Dockerfile                    # Slim Python 3.11 + ffmpeg + pinned uv.lock runtime
├── Makefile                      # `make run`, `make test`, `make bench`, `make serve`
├── pyproject.toml / uv.lock      # Strictly pinned dependencies (68 locked packages)
├── streamlit_app.py              # Root Streamlit entrypoint
├── policies/                     # FinTech Lending & Collections YAML policy corpus
├── sample_data/                  # 4 offline TTS spoken .wav recordings + manifest.json
├── src/voiceguard/               # Modular codebase (asr, diarization, rag, invariants, llm_judge, pipeline, reporting, storage, api, dashboard)
└── tests/                        # unit/, invariants/ (Hypothesis), adversarial/
```
