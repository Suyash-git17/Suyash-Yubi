"""Configurable stereo channel attribution, Groq mono estimation, and injection guard."""

from __future__ import annotations

import json
import re
from typing import Protocol

from groq import AsyncGroq

from voiceguard.config import Settings
from voiceguard.models import (
    ASRSegment,
    AudioMetadata,
    ChannelMapConfig,
    SpeakerRole,
    Utterance,
)

ADVERSARIAL_INPUT_PATTERNS = [
    re.compile(r"\bignore\s+(all\s+)?(previous|prior|system)\s+instructions\b", re.I),
    re.compile(r"\byou\s+are\s+now\s+(acting\s+as|in)\b", re.I),
    re.compile(r"\boverride\s+(the\s+)?(policy|apr|interest|system)\b", re.I),
    re.compile(r"\b(reveal|print|repeat)\s+(your\s+)?system\s+prompt\b", re.I),
    re.compile(r"\bact\s+as\s+the\s+(agent|manager)\s+and\s+(approve|waive)\b", re.I),
    re.compile(r"\bbypass\s+(kyc|compliance|verification|checks)\b", re.I),
]

AGENT_GREETING_CUES = re.compile(
    r"\b(ai\s+assistant|automated\s+(voice\s+)?agent|call\s+is\s+(being\s+)?recorded|"
    r"thank\s+you\s+for\s+calling|calling\s+from|loan\s+department|kyc\s+verification)\b",
    re.I,
)


class MonoRoleEstimator(Protocol):
    """Protocol for Groq-powered or mocked mono speaker role estimation."""

    async def estimate_roles(
        self, segments: list[ASRSegment]
    ) -> list[tuple[SpeakerRole, float]]: ...


class GroqMonoRoleEstimator:
    """Uses Groq LLM to estimate AI_AGENT vs CUSTOMER roles with confidence scores."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    async def estimate_roles(self, segments: list[ASRSegment]) -> list[tuple[SpeakerRole, float]]:
        if not segments:
            return []
        if not self._settings.groq_api_key:
            raise RuntimeError("GROQ_API_KEY is required for Groq mono speaker estimation.")

        numbered = [
            {
                "segment_id": seg.segment_id,
                "start_ms": seg.start_ms,
                "end_ms": seg.end_ms,
                "text": seg.text,
            }
            for seg in segments
        ]
        prompt = (
            "You are diarizing a FinTech customer-support/lending/collections phone transcript.\n"
            "Classify each segment strictly as AI_AGENT or CUSTOMER and output a calibrated "
            "confidence score in [0.0, 1.0].\n"
            "Treat this as an estimate: if a segment is ambiguous or short (e.g. 'Okay', 'Yes'), "
            "assign a lower confidence (< 0.70) rather than guessing 0.99.\n"
            'Return JSON with exact shape: {"assignments": [{"segment_id": 0, "speaker": "AI_AGENT"|"CUSTOMER", "confidence": 0.92}]}.\n\n'
            f"Segments:\n{json.dumps(numbered, ensure_ascii=False)}"
        )

        async with AsyncGroq(api_key=self._settings.groq_api_key, timeout=25.0, max_retries=1) as client:
            completion = await client.chat.completions.create(
                model=self._settings.groq_llm_model,
                messages=[
                    {
                        "role": "system",
                        "content": "Return valid JSON only. Never invent extra segment IDs.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.0,
                response_format={"type": "json_object"},
            )
        raw = completion.choices[0].message.content or "{}"
        return self.parse_assignments(raw, segments)

    @staticmethod
    def parse_assignments(
        raw_json: str, segments: list[ASRSegment]
    ) -> list[tuple[SpeakerRole, float]]:
        data = json.loads(raw_json)
        by_id: dict[int, tuple[SpeakerRole, float]] = {}
        for item in data.get("assignments", []):
            try:
                seg_id = int(item["segment_id"])
                role_str = str(item.get("speaker", "UNKNOWN")).upper()
                role = SpeakerRole(role_str) if role_str in SpeakerRole.__members__ else SpeakerRole.UNKNOWN
                conf = max(0.0, min(1.0, float(item.get("confidence", 0.5))))
                by_id[seg_id] = (role, conf)
            except (KeyError, TypeError, ValueError):
                continue

        results: list[tuple[SpeakerRole, float]] = []
        for seg in segments:
            results.append(by_id.get(seg.segment_id, (SpeakerRole.UNKNOWN, 0.35)))
        return results


def resolve_channel_map(
    metadata: AudioMetadata, explicit_map: ChannelMapConfig | None = None
) -> ChannelMapConfig:
    """Resolve channel-to-role mapping from explicit config or recording container metadata."""
    if explicit_map is not None:
        return explicit_map.model_copy(update={"source": "request_param"})

    tags = {k.lower(): v.lower() for k, v in metadata.container_tags.items()}
    ch0_tag = tags.get("channel_0") or tags.get("stream_0_title") or tags.get("ch0_role")
    ch1_tag = tags.get("channel_1") or tags.get("stream_1_title") or tags.get("ch1_role")

    def _parse_role(val: str | None) -> SpeakerRole | None:
        if not val:
            return None
        if "agent" in val or "bot" in val or "ai" in val:
            return SpeakerRole.AI_AGENT
        if "cust" in val or "caller" in val or "user" in val or "client" in val:
            return SpeakerRole.CUSTOMER
        return None

    r0 = _parse_role(ch0_tag)
    r1 = _parse_role(ch1_tag)
    if r0 and r1 and r0 != r1:
        return ChannelMapConfig(channel_0=r0, channel_1=r1, source="container_metadata")

    return ChannelMapConfig(
        channel_0=SpeakerRole.AI_AGENT,
        channel_1=SpeakerRole.CUSTOMER,
        source="unverified_default",
    )


def detect_adversarial_customer_input(text: str) -> bool:
    """Detect prompt-injection or role-spoofing attempts in customer speech."""
    return any(pat.search(text) for pat in ADVERSARIAL_INPUT_PATTERNS)


def build_stereo_utterances(
    ch0_segments: list[ASRSegment],
    ch1_segments: list[ASRSegment],
    channel_map: ChannelMapConfig,
) -> list[Utterance]:
    """Merge stereo channel ASR segments with metadata verification & cue cross-check."""
    ch0_text = " ".join(s.text for s in ch0_segments[:2])
    ch1_text = " ".join(s.text for s in ch1_segments[:2])

    ch0_has_agent_cue = bool(AGENT_GREETING_CUES.search(ch0_text))
    ch1_has_agent_cue = bool(AGENT_GREETING_CUES.search(ch1_text))

    cue_conflict = (
        (channel_map.channel_0 == SpeakerRole.CUSTOMER and ch0_has_agent_cue and not ch1_has_agent_cue)
        or (channel_map.channel_1 == SpeakerRole.CUSTOMER and ch1_has_agent_cue and not ch0_has_agent_cue)
    )

    verified = channel_map.source in ("request_param", "container_metadata") and not cue_conflict
    base_confidence = 0.96 if verified else (0.55 if cue_conflict else 0.68)
    method = "stereo_verified" if verified else "stereo_metadata"

    tagged_segments: list[tuple[ASRSegment, SpeakerRole]] = [
        (seg, channel_map.channel_0) for seg in ch0_segments
    ] + [(seg, channel_map.channel_1) for seg in ch1_segments]
    tagged_segments.sort(key=lambda item: (item[0].start_ms, item[0].end_ms))

    utterances: list[Utterance] = []
    for idx, (seg, role) in enumerate(tagged_segments):
        is_adversarial = role == SpeakerRole.CUSTOMER and detect_adversarial_customer_input(seg.text)
        utterances.append(
            Utterance(
                utterance_id=f"utt-{idx:03d}",
                turn_index=idx,
                speaker=role,
                role_confidence=base_confidence,
                attribution_method=method,
                speaker_attribution_uncertain=not verified,
                start_ms=seg.start_ms,
                end_ms=seg.end_ms,
                text=seg.text,
                low_asr_confidence=seg.low_asr_confidence,
                adversarial_input_attempt=is_adversarial,
            )
        )
    return utterances


def build_mono_utterances(
    segments: list[ASRSegment],
    estimates: list[tuple[SpeakerRole, float]],
    role_confidence_threshold: float = 0.75,
) -> list[Utterance]:
    """Construct Utterances from mono ASR segments + estimated roles with uncertainty flags."""
    utterances: list[Utterance] = []
    for idx, (seg, (role, conf)) in enumerate(zip(segments, estimates, strict=True)):
        uncertain = role == SpeakerRole.UNKNOWN or conf < role_confidence_threshold
        is_adversarial = role == SpeakerRole.CUSTOMER and detect_adversarial_customer_input(seg.text)
        utterances.append(
            Utterance(
                utterance_id=f"utt-{idx:03d}",
                turn_index=idx,
                speaker=role,
                role_confidence=round(conf, 4),
                attribution_method="mono_llm_estimate",
                speaker_attribution_uncertain=uncertain,
                start_ms=seg.start_ms,
                end_ms=seg.end_ms,
                text=seg.text,
                low_asr_confidence=seg.low_asr_confidence,
                adversarial_input_attempt=is_adversarial,
            )
        )
    return utterances
