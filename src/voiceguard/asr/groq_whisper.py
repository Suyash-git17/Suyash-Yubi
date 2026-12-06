"""Groq Whisper ASR adapter with segment uncertainty telemetry."""

from __future__ import annotations

from typing import Any, Protocol

from groq import AsyncGroq

from voiceguard.config import Settings
from voiceguard.models import ASRSegment


class ASRProvider(Protocol):
    """Protocol for cloud or test ASR backends."""

    async def transcribe(
        self,
        wav_bytes: bytes,
        filename: str = "audio.wav",
        channel_index: int | None = None,
    ) -> list[ASRSegment]: ...


class MissingGroqAPIKeyError(RuntimeError):
    """Raised when live Groq inference is requested without GROQ_API_KEY."""


class GroqWhisperClient:
    """Async Groq Audio Transcription client using whisper-large-v3-turbo."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    async def transcribe(
        self,
        wav_bytes: bytes,
        filename: str = "audio.wav",
        channel_index: int | None = None,
    ) -> list[ASRSegment]:
        if not self._settings.groq_api_key:
            raise MissingGroqAPIKeyError(
                "GROQ_API_KEY is required for live Groq Whisper speech-to-text."
            )

        async with AsyncGroq(api_key=self._settings.groq_api_key, timeout=25.0, max_retries=1) as client:
            response = await client.audio.transcriptions.create(
                file=(filename, wav_bytes),
                model=self._settings.groq_whisper_model,
                response_format="verbose_json",
                timestamp_granularities=["segment"],
                language="en",
                temperature=0.0,
            )
        return self.parse_verbose_json(
            response=response,
            settings=self._settings,
            channel_index=channel_index,
        )

    @staticmethod
    def parse_verbose_json(
        response: Any,
        settings: Settings,
        channel_index: int | None = None,
    ) -> list[ASRSegment]:
        """Parse Groq verbose_json response into confidence-tagged ASRSegments."""
        raw_segments: list[dict[str, Any]] = []
        if hasattr(response, "segments") and response.segments:
            for seg in response.segments:
                raw_segments.append(seg if isinstance(seg, dict) else dict(seg))
        elif isinstance(response, dict) and response.get("segments"):
            raw_segments = response["segments"]
        else:
            text = getattr(response, "text", None) or (
                response.get("text", "") if isinstance(response, dict) else ""
            )
            if str(text).strip():
                raw_segments = [{"start": 0.0, "end": 1.0, "text": str(text).strip()}]

        parsed: list[ASRSegment] = []
        for idx, seg in enumerate(raw_segments):
            text = str(seg.get("text", "")).strip()
            if not text:
                continue
            start_ms = max(0, int(round(float(seg.get("start", 0.0)) * 1000)))
            end_ms = max(start_ms + 100, int(round(float(seg.get("end", 0.1)) * 1000)))
            avg_logprob = float(seg.get("avg_logprob", -0.2))
            no_speech_prob = float(seg.get("no_speech_prob", 0.05))
            compression_ratio = float(seg.get("compression_ratio", 1.0))

            reasons: list[str] = []
            if avg_logprob < settings.asr_logprob_threshold:
                reasons.append(f"low_avg_logprob:{avg_logprob:.2f}")
            if no_speech_prob > settings.asr_no_speech_threshold:
                reasons.append(f"high_no_speech_prob:{no_speech_prob:.2f}")
            if compression_ratio > settings.asr_compression_ratio_threshold:
                reasons.append(f"high_compression_ratio:{compression_ratio:.2f}")

            parsed.append(
                ASRSegment(
                    segment_id=idx,
                    start_ms=start_ms,
                    end_ms=end_ms,
                    text=text,
                    avg_logprob=avg_logprob,
                    no_speech_prob=no_speech_prob,
                    compression_ratio=compression_ratio,
                    low_asr_confidence=len(reasons) > 0,
                    asr_uncertainty_reasons=reasons,
                    channel_index=channel_index,
                )
            )
        return parsed

