"""Typed runtime configuration for VoiceGuard."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    groq_api_key: str = ""
    groq_whisper_model: str = "whisper-large-v3-turbo"
    groq_llm_model: str = "qwen/qwen3.8-27b"

    db_path: Path = Path("data/voiceguard.db")
    policies_path: Path = Path("policies/fintech_lending_collections.yaml")

    asr_logprob_threshold: float = -0.85
    asr_no_speech_threshold: float = 0.60
    asr_compression_ratio_threshold: float = 2.4
    role_confidence_threshold: float = 0.75

    tier2_risk_threshold: float = 25.0
    stratified_sample_rate: float = 0.05

    port: int = 8000


def get_settings() -> Settings:
    """Return a fresh Settings instance."""
    return Settings()
