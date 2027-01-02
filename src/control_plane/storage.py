"""Bounded Persistent State Store for NeuroGate Control Plane.

Provides a pluggable ``StateStore`` protocol with a zero-dependency production
``SQLiteStateStore`` (WAL mode + incremental auto-vacuum) storing:
  1. ``audit_records``        — detailed recent request telemetry (auto-pruned by age & row cap)
  2. ``daily_usage_summary``  — compact 1-row/day permanent rollup (tokens in/out, spent, saved)
  3. ``custom_models``        — user-registered OpenAI-compatible models (NEVER persists API keys)
  4. ``runtime_config``       — persisted Control Plane knobs (routing bias, output policy, PII)

Because detailed rows are automatically rolled up into ``daily_usage_summary`` and pruned
after ``retention_days`` (default 30) or ``max_audit_rows`` (default 50,000), disk footprint
stays strictly bounded (~5–15 MB) indefinitely while preserving multi-year daily cost history.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Protocol

from src.control_plane.schemas import AuditRecord


def _utc_day(timestamp: str | None = None) -> str:
    """Extract YYYY-MM-DD (UTC) from an ISO timestamp or current UTC time."""
    if timestamp:
        s = str(timestamp).strip()
        if len(s) >= 10 and s[4] == "-" and s[7] == "-":
            return s[:10]
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


class StateStore(Protocol):
    """Pluggable storage interface (SQLite default; swap for Postgres/ClickHouse at scale)."""

    def append_audit(self, record: AuditRecord) -> None: ...
    def update_shadow_drift(self, request_id: str, drift_score: float, *, regression_detected: bool = False) -> None: ...
    def load_recent_audits(self, limit: int = 500) -> list[AuditRecord]: ...
    def load_cumulative_totals(self) -> dict[str, Any]: ...
    def get_today_spend_usd(self, day_key: str | None = None) -> float: ...
    def get_daily_summaries(self, days: int = 30) -> list[dict[str, Any]]: ...
    def save_custom_model(self, provider_id: str, model_name: str, tier: str, base_url: str) -> None: ...
    def delete_custom_model(self, provider_id: str) -> bool: ...
    def list_custom_models(self) -> list[dict[str, Any]]: ...
    def save_runtime_config(self, config: dict[str, Any]) -> None: ...
    def load_runtime_config(self) -> dict[str, Any]: ...
    def prune_old_audits(self, retention_days: int | None = None, max_rows: int | None = None) -> int: ...
    def get_storage_stats(self) -> dict[str, Any]: ...
    def close(self) -> None: ...


class SQLiteStateStore:
    """Thread-safe SQLite WAL state store with atomic daily rollup & bounded auto-retention."""

    _PRUNE_INTERVAL = 200

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        retention_days: int = 30,
        max_audit_rows: int = 50_000,
    ) -> None:
        raw = str(db_path or ":memory:").strip()
        self._is_memory = raw in {"", ":memory:"}
        self.db_path: str = ":memory:" if self._is_memory else str(Path(raw))
        self.retention_days = max(1, int(retention_days))
        self.max_audit_rows = max(100, int(max_audit_rows))
        self._lock = threading.RLock()
        self._writes_since_prune = 0

        if not self._is_memory:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=10.0)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self.prune_old_audits()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            if not self._is_memory:
                cur.execute("PRAGMA journal_mode=WAL;")
                cur.execute("PRAGMA synchronous=NORMAL;")
                cur.execute("PRAGMA auto_vacuum=INCREMENTAL;")
            cur.execute("PRAGMA temp_store=MEMORY;")

            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS audit_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT UNIQUE NOT NULL,
                    timestamp TEXT NOT NULL,
                    day_key TEXT NOT NULL,
                    endpoint TEXT NOT NULL,
                    client_name TEXT NOT NULL DEFAULT '',
                    model_requested TEXT NOT NULL,
                    model_routed TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    tier TEXT NOT NULL,
                    guardrail_action TEXT NOT NULL,
                    tokens_in_raw INTEGER NOT NULL DEFAULT 0,
                    tokens_in_opt INTEGER NOT NULL DEFAULT 0,
                    tokens_saved INTEGER NOT NULL DEFAULT 0,
                    tokens_out INTEGER NOT NULL DEFAULT 0,
                    cache_hit INTEGER NOT NULL DEFAULT 0,
                    prefix_aligned INTEGER NOT NULL DEFAULT 0,
                    control_ms REAL NOT NULL DEFAULT 0.0,
                    upstream_ms REAL NOT NULL DEFAULT 0.0,
                    ttft_ms REAL NOT NULL DEFAULT 0.0,
                    cost_usd REAL NOT NULL DEFAULT 0.0,
                    baseline_cost_usd REAL NOT NULL DEFAULT 0.0,
                    cost_saved_usd REAL NOT NULL DEFAULT 0.0,
                    shadow_drift REAL
                );

                CREATE INDEX IF NOT EXISTS idx_audit_timestamp ON audit_records(id DESC);
                CREATE INDEX IF NOT EXISTS idx_audit_day_key ON audit_records(day_key);

                CREATE TABLE IF NOT EXISTS daily_usage_summary (
                    day_key TEXT PRIMARY KEY,
                    total_requests INTEGER NOT NULL DEFAULT 0,
                    non_blocked_requests INTEGER NOT NULL DEFAULT 0,
                    blocked_count INTEGER NOT NULL DEFAULT 0,
                    cache_hits INTEGER NOT NULL DEFAULT 0,
                    prefix_aligned_count INTEGER NOT NULL DEFAULT 0,
                    local_or_fast_routes INTEGER NOT NULL DEFAULT 0,
                    shadow_drift_events INTEGER NOT NULL DEFAULT 0,
                    total_tokens_raw INTEGER NOT NULL DEFAULT 0,
                    total_tokens_opt INTEGER NOT NULL DEFAULT 0,
                    total_tokens_saved INTEGER NOT NULL DEFAULT 0,
                    total_tokens_out INTEGER NOT NULL DEFAULT 0,
                    total_cost_usd REAL NOT NULL DEFAULT 0.0,
                    total_baseline_cost_usd REAL NOT NULL DEFAULT 0.0,
                    total_cost_saved_usd REAL NOT NULL DEFAULT 0.0
                );

                CREATE TABLE IF NOT EXISTS custom_models (
                    provider_id TEXT PRIMARY KEY,
                    model_name TEXT NOT NULL,
                    tier TEXT NOT NULL,
                    base_url TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS runtime_config (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            # Safe forward schema migration for existing SQLite databases created before v2.0
            existing_cols = {
                row[1] for row in cur.execute("PRAGMA table_info(audit_records)").fetchall()
            }
            if "ttft_ms" not in existing_cols:
                cur.execute(
                    "ALTER TABLE audit_records ADD COLUMN ttft_ms REAL NOT NULL DEFAULT 0.0"
                )
            self._conn.commit()

    def append_audit(self, record: AuditRecord) -> None:
        """Persist audit record and atomically update the permanent daily rollup row."""
        day_key = _utc_day(record.timestamp)
        is_blocked = 1 if record.guardrail_action == "BLOCK" else 0
        non_blocked = 0 if is_blocked else 1
        cache_hit = 1 if (not is_blocked and record.cache_hit) else 0
        prefix_aligned = 1 if (not is_blocked and record.prefix_aligned) else 0
        local_or_fast = 1 if (not is_blocked and record.tier in {"local", "cheap_cloud", "cache"}) else 0
        drift_ev = 1 if (record.shadow_drift is not None and record.shadow_drift > 0.35) else 0

        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT OR REPLACE INTO audit_records (
                    request_id, timestamp, day_key, endpoint, client_name,
                    model_requested, model_routed, provider, tier, guardrail_action,
                    tokens_in_raw, tokens_in_opt, tokens_saved, tokens_out,
                    cache_hit, prefix_aligned, control_ms, upstream_ms, ttft_ms,
                    cost_usd, baseline_cost_usd, cost_saved_usd, shadow_drift
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.request_id,
                    record.timestamp,
                    day_key,
                    record.endpoint,
                    record.client_name,
                    record.model_requested,
                    record.model_routed,
                    record.provider,
                    record.tier,
                    record.guardrail_action,
                    int(record.tokens_in_raw),
                    int(record.tokens_in_opt),
                    int(record.tokens_saved),
                    int(record.tokens_out),
                    int(bool(record.cache_hit)),
                    int(bool(record.prefix_aligned)),
                    float(record.control_ms),
                    float(record.upstream_ms),
                    float(record.ttft_ms),
                    float(record.cost_usd),
                    float(record.baseline_cost_usd),
                    float(record.cost_saved_usd),
                    record.shadow_drift,
                ),
            )
            cur.execute(
                """
                INSERT INTO daily_usage_summary (
                    day_key, total_requests, non_blocked_requests, blocked_count,
                    cache_hits, prefix_aligned_count, local_or_fast_routes, shadow_drift_events,
                    total_tokens_raw, total_tokens_opt, total_tokens_saved, total_tokens_out,
                    total_cost_usd, total_baseline_cost_usd, total_cost_saved_usd
                ) VALUES (?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(day_key) DO UPDATE SET
                    total_requests = total_requests + 1,
                    non_blocked_requests = non_blocked_requests + excluded.non_blocked_requests,
                    blocked_count = blocked_count + excluded.blocked_count,
                    cache_hits = cache_hits + excluded.cache_hits,
                    prefix_aligned_count = prefix_aligned_count + excluded.prefix_aligned_count,
                    local_or_fast_routes = local_or_fast_routes + excluded.local_or_fast_routes,
                    shadow_drift_events = shadow_drift_events + excluded.shadow_drift_events,
                    total_tokens_raw = total_tokens_raw + excluded.total_tokens_raw,
                    total_tokens_opt = total_tokens_opt + excluded.total_tokens_opt,
                    total_tokens_saved = total_tokens_saved + excluded.total_tokens_saved,
                    total_tokens_out = total_tokens_out + excluded.total_tokens_out,
                    total_cost_usd = total_cost_usd + excluded.total_cost_usd,
                    total_baseline_cost_usd = total_baseline_cost_usd + excluded.total_baseline_cost_usd,
                    total_cost_saved_usd = total_cost_saved_usd + excluded.total_cost_saved_usd
                """,
                (
                    day_key,
                    non_blocked,
                    is_blocked,
                    cache_hit,
                    prefix_aligned,
                    local_or_fast,
                    drift_ev,
                    max(0, int(record.tokens_in_raw)),
                    max(0, int(record.tokens_in_opt)),
                    max(0, int(record.tokens_saved)),
                    max(0, int(record.tokens_out)),
                    max(0.0, float(record.cost_usd)),
                    max(0.0, float(record.baseline_cost_usd)),
                    max(0.0, float(record.cost_saved_usd)),
                ),
            )
            self._conn.commit()

            self._writes_since_prune += 1
            if self._writes_since_prune >= self._PRUNE_INTERVAL:
                self._writes_since_prune = 0
                self.prune_old_audits()

    def update_shadow_drift(
        self,
        request_id: str,
        drift_score: float,
        *,
        regression_detected: bool = False,
    ) -> None:
        """Persist async shadow evaluation drift back into SQLite audit_records & daily rollup."""
        rounded = round(float(drift_score), 4)
        with self._lock:
            cur = self._conn.cursor()
            row = cur.execute(
                "SELECT day_key, shadow_drift FROM audit_records WHERE request_id = ?",
                (request_id,),
            ).fetchone()
            if row is None:
                return
            prev_drift = row["shadow_drift"]
            was_flagged = prev_drift is not None and float(prev_drift) > 0.35
            now_flagged = bool(regression_detected or rounded > 0.35)
            cur.execute(
                "UPDATE audit_records SET shadow_drift = ? WHERE request_id = ?",
                (rounded, request_id),
            )
            if now_flagged and not was_flagged:
                cur.execute(
                    "UPDATE daily_usage_summary SET shadow_drift_events = shadow_drift_events + 1 WHERE day_key = ?",
                    (row["day_key"],),
                )
            self._conn.commit()

    def load_recent_audits(self, limit: int = 500) -> list[AuditRecord]:
        """Return up to ``limit`` most recent audit records in chronological order (oldest first)."""
        n = max(1, int(limit))
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM audit_records ORDER BY id DESC LIMIT ?",
                (n,),
            ).fetchall()
        records: list[AuditRecord] = []
        for r in reversed(rows):
            records.append(
                AuditRecord(
                    request_id=r["request_id"],
                    timestamp=r["timestamp"],
                    endpoint=r["endpoint"],
                    client_name=r["client_name"],
                    model_requested=r["model_requested"],
                    model_routed=r["model_routed"],
                    provider=r["provider"],
                    tier=r["tier"],
                    guardrail_action=r["guardrail_action"],
                    tokens_in_raw=int(r["tokens_in_raw"]),
                    tokens_in_opt=int(r["tokens_in_opt"]),
                    tokens_saved=int(r["tokens_saved"]),
                    tokens_out=int(r["tokens_out"]),
                    cache_hit=bool(r["cache_hit"]),
                    prefix_aligned=bool(r["prefix_aligned"]),
                    control_ms=float(r["control_ms"]),
                    upstream_ms=float(r["upstream_ms"]),
                    ttft_ms=float(r["ttft_ms"]) if "ttft_ms" in r.keys() and r["ttft_ms"] is not None else 0.0,
                    cost_usd=float(r["cost_usd"]),
                    baseline_cost_usd=float(r["baseline_cost_usd"]),
                    cost_saved_usd=float(r["cost_saved_usd"]),
                    shadow_drift=r["shadow_drift"],
                )
            )
        return records

    def load_cumulative_totals(self) -> dict[str, Any]:
        """Return all-time totals aggregated from ``daily_usage_summary``."""
        with self._lock:
            row = self._conn.execute(
                """
                SELECT
                    COALESCE(SUM(total_requests), 0) AS total_requests,
                    COALESCE(SUM(non_blocked_requests), 0) AS non_blocked_requests,
                    COALESCE(SUM(blocked_count), 0) AS blocked_count,
                    COALESCE(SUM(cache_hits), 0) AS cache_hits,
                    COALESCE(SUM(prefix_aligned_count), 0) AS prefix_aligned_count,
                    COALESCE(SUM(local_or_fast_routes), 0) AS local_or_fast_routes,
                    COALESCE(SUM(shadow_drift_events), 0) AS shadow_drift_events,
                    COALESCE(SUM(total_tokens_raw), 0) AS total_tokens_raw,
                    COALESCE(SUM(total_tokens_opt), 0) AS total_tokens_opt,
                    COALESCE(SUM(total_tokens_saved), 0) AS total_tokens_saved,
                    COALESCE(SUM(total_tokens_out), 0) AS total_tokens_out,
                    COALESCE(SUM(total_cost_usd), 0.0) AS total_cost_usd,
                    COALESCE(SUM(total_baseline_cost_usd), 0.0) AS total_baseline_cost_usd,
                    COALESCE(SUM(total_cost_saved_usd), 0.0) AS total_cost_saved_usd
                FROM daily_usage_summary
                """
            ).fetchone()
        return dict(row) if row is not None else {}

    def get_today_spend_usd(self, day_key: str | None = None) -> float:
        """Return exact USD spent on ``day_key`` (defaults to current UTC date)."""
        target = day_key or _utc_day()
        with self._lock:
            row = self._conn.execute(
                "SELECT total_cost_usd FROM daily_usage_summary WHERE day_key = ?",
                (target,),
            ).fetchone()
        return round(float(row["total_cost_usd"]), 6) if row is not None else 0.0

    def get_daily_summaries(self, days: int = 30) -> list[dict[str, Any]]:
        """Return recent daily rollup rows (newest first) for multi-day spend tracking."""
        n = max(1, min(int(days), 365))
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM daily_usage_summary ORDER BY day_key DESC LIMIT ?",
                (n,),
            ).fetchall()
        return [dict(r) for r in rows]

    def save_custom_model(self, provider_id: str, model_name: str, tier: str, base_url: str) -> None:
        """Persist non-secret custom model metadata (API keys stay strictly in RAM / .env)."""
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO custom_models (provider_id, model_name, tier, base_url, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(provider_id) DO UPDATE SET
                    model_name = excluded.model_name,
                    tier = excluded.tier,
                    base_url = excluded.base_url
                """,
                (provider_id, model_name, tier, base_url, now),
            )
            self._conn.commit()

    def delete_custom_model(self, provider_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM custom_models WHERE provider_id = ?",
                (provider_id,),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def list_custom_models(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT provider_id, model_name, tier, base_url, created_at FROM custom_models ORDER BY created_at ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    def save_runtime_config(self, config: dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        allowed = {"cost_quality_bias", "output_policy", "pii_redaction_enabled", "shadow_sample_rate"}
        with self._lock:
            for k, v in config.items():
                if k not in allowed:
                    continue
                self._conn.execute(
                    """
                    INSERT INTO runtime_config (key, value_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(key) DO UPDATE SET
                        value_json = excluded.value_json,
                        updated_at = excluded.updated_at
                    """,
                    (k, json.dumps(v), now),
                )
            self._conn.commit()

    def load_runtime_config(self) -> dict[str, Any]:
        with self._lock:
            rows = self._conn.execute("SELECT key, value_json FROM runtime_config").fetchall()
        out: dict[str, Any] = {}
        for r in rows:
            try:
                out[str(r["key"])] = json.loads(r["value_json"])
            except Exception:
                continue
        return out

    def prune_old_audits(
        self,
        retention_days: int | None = None,
        max_rows: int | None = None,
    ) -> int:
        """Delete detailed audit rows older than retention_days or above max_rows.

        Daily rollups in ``daily_usage_summary`` are untouched so long-term cost totals
        remain accurate forever while disk usage stays bounded.
        """
        days = max(1, int(self.retention_days if retention_days is None else retention_days))
        cap = max(100, int(self.max_audit_rows if max_rows is None else max_rows))
        cutoff_day = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")

        deleted = 0
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("DELETE FROM audit_records WHERE day_key < ?", (cutoff_day,))
            deleted += cur.rowcount

            count_row = cur.execute("SELECT COUNT(*) AS cnt FROM audit_records").fetchone()
            total = int(count_row["cnt"]) if count_row is not None else 0
            if total > cap:
                excess = total - cap
                cur.execute(
                    "DELETE FROM audit_records WHERE id IN (SELECT id FROM audit_records ORDER BY id ASC LIMIT ?)",
                    (excess,),
                )
                deleted += cur.rowcount

            if deleted > 0:
                if not self._is_memory:
                    cur.execute("PRAGMA incremental_vacuum(64);")
                self._conn.commit()
        return deleted

    def get_storage_stats(self) -> dict[str, Any]:
        with self._lock:
            audit_rows = int(self._conn.execute("SELECT COUNT(*) FROM audit_records").fetchone()[0])
            daily_rows = int(self._conn.execute("SELECT COUNT(*) FROM daily_usage_summary").fetchone()[0])
            custom_rows = int(self._conn.execute("SELECT COUNT(*) FROM custom_models").fetchone()[0])
        size_kb = 0.0
        if not self._is_memory:
            p = Path(self.db_path)
            if p.exists():
                size_kb = round(p.stat().st_size / 1024.0, 2)
        return {
            "backend": "sqlite_wal" if not self._is_memory else "sqlite_memory",
            "db_path": self.db_path,
            "size_kb": size_kb,
            "audit_rows": audit_rows,
            "daily_summary_rows": daily_rows,
            "custom_models_saved": custom_rows,
            "retention_days": self.retention_days,
            "max_audit_rows": self.max_audit_rows,
        }

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass
