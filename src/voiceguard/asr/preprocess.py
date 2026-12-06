"""Audio ingestion, normalization, metadata inspection, and stereo splitting."""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from voiceguard.models import AudioMetadata


def compute_sha256(data: bytes) -> str:
    """Return hex SHA-256 digest for idempotency and audit integrity."""
    return hashlib.sha256(data).hexdigest()


def _probe_container_tags(path: Path) -> dict[str, str]:
    """Extract container/RIFF tags using ffprobe if available."""
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return {}
    try:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_format",
                "-show_streams",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout:
            return {}
        payload = json.loads(proc.stdout)
        tags: dict[str, str] = {}
        fmt_tags = payload.get("format", {}).get("tags", {}) or {}
        for k, v in fmt_tags.items():
            tags[str(k).lower()] = str(v)
        for idx, stream in enumerate(payload.get("streams", [])):
            s_tags = stream.get("tags", {}) or {}
            for k, v in s_tags.items():
                tags[f"stream_{idx}_{str(k).lower()}"] = str(v)
        return tags
    except Exception:
        return {}


def normalize_audio(raw_bytes: bytes, filename: str) -> tuple[bytes, AudioMetadata]:
    """Normalize uploaded audio to 16 kHz 16-bit PCM WAV preserving channel count."""
    audio_sha256 = compute_sha256(raw_bytes)
    suffix = Path(filename).suffix.lower() or ".wav"
    ffmpeg_bin = shutil.which("ffmpeg")

    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = Path(tmpdir) / f"input{suffix}"
        out_path = Path(tmpdir) / "normalized.wav"
        in_path.write_bytes(raw_bytes)

        container_tags = _probe_container_tags(in_path)

        normalized_bytes: bytes | None = None
        if ffmpeg_bin:
            proc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-i",
                    str(in_path),
                    "-ar",
                    "16000",
                    "-acodec",
                    "pcm_s16le",
                    str(out_path),
                ],
                capture_output=True,
                timeout=30,
                check=False,
            )
            if proc.returncode == 0 and out_path.exists():
                normalized_bytes = out_path.read_bytes()

        if normalized_bytes is None:
            # Pure soundfile fallback (works for WAV/FLAC/OGG without ffmpeg)
            data, sr = sf.read(io.BytesIO(raw_bytes), always_2d=True, dtype="float32")
            if sr != 16000:
                target_len = max(1, int(round(len(data) * 16000 / sr)))
                x_old = np.linspace(0.0, 1.0, num=len(data), endpoint=False)
                x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
                resampled = np.column_stack(
                    [np.interp(x_new, x_old, data[:, ch]) for ch in range(data.shape[1])]
                ).astype(np.float32)
                data = resampled
                sr = 16000
            buf = io.BytesIO()
            sf.write(buf, data, sr, format="WAV", subtype="PCM_16")
            normalized_bytes = buf.getvalue()

    samples, sr = sf.read(io.BytesIO(normalized_bytes), always_2d=True, dtype="float32")
    num_frames, num_channels = samples.shape
    duration_ms = int(round((num_frames / sr) * 1000)) if sr > 0 else 0

    mono = np.mean(samples, axis=1) if num_frames > 0 else np.zeros(1, dtype=np.float32)
    rms_energy = float(np.sqrt(np.mean(np.square(mono))))
    silence_ratio = float(np.mean(np.abs(mono) < 0.01))

    metadata = AudioMetadata(
        filename=filename,
        audio_sha256=audio_sha256,
        duration_ms=duration_ms,
        sample_rate=sr,
        channels=num_channels,
        rms_energy=round(rms_energy, 6),
        silence_ratio=round(silence_ratio, 4),
        container_tags=container_tags,
    )
    return normalized_bytes, metadata


def split_stereo_channels(normalized_wav_bytes: bytes) -> list[bytes]:
    """Split multi-channel PCM WAV into per-channel mono 16kHz WAV buffers."""
    samples, sr = sf.read(io.BytesIO(normalized_wav_bytes), always_2d=True, dtype="float32")
    channel_buffers: list[bytes] = []
    for ch in range(samples.shape[1]):
        buf = io.BytesIO()
        sf.write(buf, samples[:, ch], sr, format="WAV", subtype="PCM_16")
        channel_buffers.append(buf.getvalue())
    return channel_buffers

