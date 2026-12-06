"""Async SQLite WAL persistence with INV-7 idempotent upsert and audio blob storage."""

from __future__ import annotations

import threading
from pathlib import Path

import aiosqlite

from voiceguard.models import AuditReport


class AuditRepository:
    """SQLite WAL-backed audit store guaranteeing INV-7 idempotency under concurrency."""

    def __init__(self, db_path: Path, audio_dir: Path | None = None) -> None:
        self.db_path = db_path
        self.audio_dir = audio_dir or (db_path.parent / "audio")
        self._init_lock = threading.Lock()
        self._initialized = False

    async def initialize(self) -> None:
        if self._initialized:
            return
        with self._init_lock:
            if self._initialized:
                return
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self.audio_dir.mkdir(parents=True, exist_ok=True)
            async with aiosqlite.connect(self.db_path, timeout=10.0) as db:
                await db.execute("PRAGMA journal_mode=WAL;")
                await db.execute("PRAGMA synchronous=NORMAL;")
                await db.execute(
                    """
                    CREATE TABLE IF NOT EXISTS audits (
                        audit_id TEXT PRIMARY KEY,
                        audio_sha256 TEXT NOT NULL,
                        policy_version TEXT NOT NULL,
                        verdict TEXT NOT NULL,
                        risk_score REAL NOT NULL,
                        human_review_required INTEGER NOT NULL,
                        created_at TEXT NOT NULL,
                        report_json TEXT NOT NULL,
                        UNIQUE(audio_sha256, policy_version)
                    );
                    """
                )
                await db.execute(
                    "CREATE INDEX IF NOT EXISTS idx_audits_created ON audits(created_at DESC);"
                )
                await db.commit()
            self._initialized = True

    async def get_by_hash(self, audio_sha256: str, policy_version: str) -> AuditReport | None:
        await self.initialize()
        async with aiosqlite.connect(self.db_path, timeout=10.0) as db:
            async with db.execute(
                "SELECT report_json FROM audits WHERE audio_sha256 = ? AND policy_version = ?",
                (audio_sha256, policy_version),
            ) as cursor:
                row = await cursor.fetchone()
                if row is None:
                    return None
                return AuditReport.model_validate_json(row[0])

    async def save_idempotent(
        self, report: AuditReport, wav_bytes: bytes | None = None, overwrite: bool = False
    ) -> AuditReport:
        """Persist AuditReport atomically; concurrent duplicates return canonical record (INV-7)."""
        await self.initialize()
        if wav_bytes is not None:
            audio_path = self.audio_dir / f"{report.audio_sha256}.wav"
            if not audio_path.exists():
                audio_path.write_bytes(wav_bytes)

        payload = report.model_dump_json()
        conflict_clause = (
            """
            ON CONFLICT(audio_sha256, policy_version) DO UPDATE SET
                audit_id = excluded.audit_id,
                verdict = excluded.verdict,
                risk_score = excluded.risk_score,
                human_review_required = excluded.human_review_required,
                created_at = excluded.created_at,
                report_json = excluded.report_json
            """
            if overwrite
            else "ON CONFLICT(audio_sha256, policy_version) DO NOTHING"
        )
        async with aiosqlite.connect(self.db_path, timeout=10.0) as db:
            await db.execute(
                f"""
                INSERT INTO audits (
                    audit_id, audio_sha256, policy_version, verdict,
                    risk_score, human_review_required, created_at, report_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                {conflict_clause};
                """,
                (
                    report.audit_id,
                    report.audio_sha256,
                    report.policy_version,
                    report.verdict.value,
                    report.risk_score,
                    int(report.human_review_required),
                    report.created_at.isoformat(),
                    payload,
                ),
            )
            await db.commit()

        canonical = await self.get_by_hash(report.audio_sha256, report.policy_version)
        assert canonical is not None
        return canonical

    async def update_report(self, report: AuditReport) -> AuditReport:
        """Update an existing AuditReport after human-review speaker role correction."""
        await self.initialize()
        payload = report.model_dump_json()
        async with aiosqlite.connect(self.db_path, timeout=10.0) as db:
            await db.execute(
                """
                UPDATE audits
                SET verdict = ?, risk_score = ?, human_review_required = ?, report_json = ?
                WHERE audit_id = ?;
                """,
                (
                    report.verdict.value,
                    report.risk_score,
                    int(report.human_review_required),
                    payload,
                    report.audit_id,
                ),
            )
            await db.commit()
        return report

    async def get_by_id(self, audit_id: str) -> AuditReport | None:
        await self.initialize()
        async with aiosqlite.connect(self.db_path, timeout=10.0) as db:
            async with db.execute(
                "SELECT report_json FROM audits WHERE audit_id = ?", (audit_id,)
            ) as cursor:
                row = await cursor.fetchone()
                return AuditReport.model_validate_json(row[0]) if row else None

    async def list_recent(self, limit: int = 50) -> list[AuditReport]:
        await self.initialize()
        async with aiosqlite.connect(self.db_path, timeout=10.0) as db:
            async with db.execute(
                "SELECT report_json FROM audits ORDER BY created_at DESC LIMIT ?", (limit,)
            ) as cursor:
                rows = await cursor.fetchall()
                return [AuditReport.model_validate_json(r[0]) for r in rows]

    def get_audio_path(self, audio_sha256: str) -> Path | None:
        path = self.audio_dir / f"{audio_sha256}.wav"
        return path if path.exists() else None

