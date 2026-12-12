"""
biometrics_store.py — SQLite (WAL) Longitudinal Vocal Biometrics Store (CSVA Step 5)

Persists per-turn objective acoustic snapshots extracted by `vocal_dsp.py` into
a dedicated SQLite database (default: V:\\biometrics\\biometrics.db) and computes
robust personal baselines (Median + MAD robust z-scores) and daily trends for
both Voice Mode and Desk Mode queries.

Zero external dependencies (Python stdlib only).
"""

from __future__ import annotations

import os
import sqlite3
import statistics
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any


SCHEMA_VERSION = "1"
DEFAULT_DB_PATH = r"V:\biometrics\biometrics.db"

CORE_METRICS: tuple[str, ...] = (
    "pause_ratio",
    "articulation_rate_sps",
    "f0_median_hz",
    "f0_iqr_st",
    "rms_dbfs",
    "dynamic_range_db",
    "cpps_db",
    "spectral_tilt_db",
)

# Minimum robust scale floor per metric so tiny normal fluctuations never trigger fake z-spikes
_METRIC_MIN_SCALE: dict[str, float] = {
    "pause_ratio": 0.03,
    "articulation_rate_sps": 0.30,
    "f0_median_hz": 3.0,
    "f0_iqr_st": 0.35,
    "rms_dbfs": 1.5,
    "dynamic_range_db": 1.0,
    "cpps_db": 0.75,
    "spectral_tilt_db": 1.2,
}

_METRIC_UNITS: dict[str, str] = {
    "pause_ratio": "ratio",
    "articulation_rate_sps": "syll/s",
    "f0_median_hz": "Hz",
    "f0_iqr_st": "semitones",
    "rms_dbfs": "dBFS",
    "dynamic_range_db": "dB",
    "cpps_db": "dB",
    "spectral_tilt_db": "dB",
}

_METRIC_DECIMALS: dict[str, int] = {
    "pause_ratio": 3,
    "articulation_rate_sps": 2,
    "f0_median_hz": 2,
    "f0_iqr_st": 2,
    "rms_dbfs": 2,
    "dynamic_range_db": 2,
    "cpps_db": 2,
    "spectral_tilt_db": 2,
}

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS schema_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS vocal_turns (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc                TEXT    NOT NULL,
    ts_epoch              REAL    NOT NULL,
    local_date            TEXT    NOT NULL,
    local_hour            INTEGER NOT NULL,
    session_id            TEXT    NOT NULL DEFAULT '',
    sample_rate           INTEGER NOT NULL DEFAULT 24000,
    word_count            INTEGER NOT NULL DEFAULT 0,

    -- Core 8 clinical vocal biomarkers
    pause_ratio           REAL,
    articulation_rate_sps REAL,
    f0_median_hz          REAL,
    f0_iqr_st             REAL,
    rms_dbfs              REAL,
    dynamic_range_db      REAL,
    cpps_db               REAL,
    spectral_tilt_db      REAL,

    -- Duration & signal quality gates
    duration_s            REAL    NOT NULL DEFAULT 0.0,
    speech_span_s         REAL    NOT NULL DEFAULT 0.0,
    voiced_s              REAL    NOT NULL DEFAULT 0.0,
    voiced_ratio          REAL    NOT NULL DEFAULT 0.0,
    snr_est_db            REAL,
    baseline_eligible     INTEGER NOT NULL DEFAULT 0,
    dsp_ms                REAL
);

CREATE INDEX IF NOT EXISTS idx_vocal_turns_epoch
    ON vocal_turns (ts_epoch);

CREATE INDEX IF NOT EXISTS idx_vocal_turns_date_elig
    ON vocal_turns (local_date, baseline_eligible);
"""


def _percentile(sorted_vals: list[float], p: float) -> float:
    """Linear-interpolated percentile on a pre-sorted non-empty list (stdlib only)."""
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    k = (n - 1) * (p / 100.0)
    lo = int(k)
    hi = min(lo + 1, n - 1)
    frac = k - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def _robust_center_and_scale(vals: list[float], metric: str) -> tuple[float, float]:
    """
    Return (median, robust_sigma) using 1.4826 * MAD, falling back to IQR / 1.349
    if MAD is zero, and clamping above a physiological minimum floor.
    """
    s = sorted(vals)
    med = float(statistics.median(s))
    abs_devs = [abs(v - med) for v in s]
    mad = float(statistics.median(abs_devs))
    sigma = 1.4826 * mad

    if sigma <= 1e-9 and len(s) >= 4:
        iqr = _percentile(s, 75.0) - _percentile(s, 25.0)
        sigma = iqr / 1.349

    floor = _METRIC_MIN_SCALE.get(metric, 0.5)
    return med, max(sigma, floor)


def _classify_z(z: float) -> str:
    if z >= 1.5:
        return "notably_higher"
    if z >= 0.75:
        return "slightly_higher"
    if z <= -1.5:
        return "notably_lower"
    if z <= -0.75:
        return "slightly_lower"
    return "within_norm"


class BiometricsStore:
    """Thread-safe SQLite WAL longitudinal store for CSVA vocal biometrics."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self._write_lock = threading.Lock()
        self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _ensure_schema(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._write_lock:
            conn = self._connect()
            try:
                conn.executescript(_SCHEMA_SQL)
                conn.execute(
                    "INSERT OR REPLACE INTO schema_meta (key, value) VALUES ('schema_version', ?)",
                    (SCHEMA_VERSION,),
                )
                conn.commit()
            finally:
                conn.close()

    def record_turn(
        self,
        metrics: dict[str, Any],
        *,
        session_id: str = "",
        sample_rate: int = 24000,
        word_count: int = 0,
        ts_epoch: float | None = None,
    ) -> int:
        """Persist one extracted voice turn snapshot. Returns the inserted SQLite row id."""
        epoch = float(time.time() if ts_epoch is None else ts_epoch)
        utc_dt = datetime.fromtimestamp(epoch, tz=timezone.utc)
        local_dt = datetime.fromtimestamp(epoch).astimezone()

        ts_utc = utc_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        local_date = local_dt.strftime("%Y-%m-%d")
        local_hour = int(local_dt.hour)

        row_params = (
            ts_utc,
            epoch,
            local_date,
            local_hour,
            str(session_id or ""),
            int(sample_rate),
            max(0, int(word_count)),
            metrics.get("pause_ratio"),
            metrics.get("articulation_rate_sps"),
            metrics.get("f0_median_hz"),
            metrics.get("f0_iqr_st"),
            metrics.get("rms_dbfs"),
            metrics.get("dynamic_range_db"),
            metrics.get("cpps_db"),
            metrics.get("spectral_tilt_db"),
            float(metrics.get("duration_s") or 0.0),
            float(metrics.get("speech_span_s") or 0.0),
            float(metrics.get("voiced_s") or 0.0),
            float(metrics.get("voiced_ratio") or 0.0),
            metrics.get("snr_est_db"),
            1 if metrics.get("baseline_eligible") else 0,
            metrics.get("dsp_ms"),
        )

        sql = """
            INSERT INTO vocal_turns (
                ts_utc, ts_epoch, local_date, local_hour,
                session_id, sample_rate, word_count,
                pause_ratio, articulation_rate_sps, f0_median_hz, f0_iqr_st,
                rms_dbfs, dynamic_range_db, cpps_db, spectral_tilt_db,
                duration_s, speech_span_s, voiced_s, voiced_ratio,
                snr_est_db, baseline_eligible, dsp_ms
            ) VALUES (
                ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?, ?
            )
        """

        with self._write_lock:
            conn = self._connect()
            try:
                cur = conn.execute(sql, row_params)
                conn.commit()
                return int(cur.lastrowid)
            finally:
                conn.close()

    def get_db_stats(self) -> dict[str, Any]:
        """Lightweight database status and row counts."""
        exists = self.db_path.exists()
        size_kb = round(self.db_path.stat().st_size / 1024.0, 1) if exists else 0.0
        if not exists:
            return {
                "db_path": str(self.db_path),
                "exists": False,
                "schema_version": SCHEMA_VERSION,
                "total_turns": 0,
                "eligible_turns": 0,
                "first_date": None,
                "last_date": None,
                "db_size_kb": 0.0,
            }

        conn = self._connect()
        try:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_turns,
                    COALESCE(SUM(baseline_eligible), 0) AS eligible_turns,
                    MIN(local_date) AS first_date,
                    MAX(local_date) AS last_date
                FROM vocal_turns
                """
            ).fetchone()
            return {
                "db_path": str(self.db_path),
                "exists": True,
                "schema_version": SCHEMA_VERSION,
                "total_turns": int(row["total_turns"]),
                "eligible_turns": int(row["eligible_turns"]),
                "first_date": row["first_date"],
                "last_date": row["last_date"],
                "db_size_kb": size_kb,
            }
        finally:
            conn.close()

    def get_snapshot_vs_baseline(
        self,
        *,
        recent_hours: float = 24.0,
        baseline_days: int = 30,
        min_baseline_samples: int = 5,
        now_epoch: float | None = None,
    ) -> dict[str, Any]:
        """
        Compare recent vocal biomarkers (last `recent_hours`) against the user's
        rolling personal baseline (last `baseline_days`) using robust Median + MAD z-scores.

        Uses strictly prior history (excluding the recent window) once enough prior
        baseline-eligible turns exist so today's voice never dilutes its own norm.
        """
        now = float(time.time() if now_epoch is None else now_epoch)
        recent_hours = max(0.5, float(recent_hours))
        baseline_days = max(1, int(baseline_days))
        min_samples = max(3, int(min_baseline_samples))

        recent_cutoff = now - (recent_hours * 3600.0)
        baseline_cutoff = now - (baseline_days * 86400.0)

        conn = self._connect()
        try:
            latest_row = conn.execute(
                """
                SELECT * FROM vocal_turns
                ORDER BY ts_epoch DESC, id DESC
                LIMIT 1
                """
            ).fetchone()

            recent_all_count = int(
                conn.execute(
                    "SELECT COUNT(*) FROM vocal_turns WHERE ts_epoch >= ?",
                    (recent_cutoff,),
                ).fetchone()[0]
            )

            recent_elig_rows = conn.execute(
                """
                SELECT * FROM vocal_turns
                WHERE ts_epoch >= ? AND baseline_eligible = 1
                ORDER BY ts_epoch ASC
                """,
                (recent_cutoff,),
            ).fetchall()

            prior_elig_rows = conn.execute(
                """
                SELECT * FROM vocal_turns
                WHERE ts_epoch >= ? AND ts_epoch < ? AND baseline_eligible = 1
                ORDER BY ts_epoch ASC
                """,
                (baseline_cutoff, recent_cutoff),
            ).fetchall()

            all_window_elig_rows = conn.execute(
                """
                SELECT * FROM vocal_turns
                WHERE ts_epoch >= ? AND baseline_eligible = 1
                ORDER BY ts_epoch ASC
                """,
                (baseline_cutoff,),
            ).fetchall()
        finally:
            conn.close()

        # Select baseline cohort (prefer non-overlapping prior history when sufficient)
        if len(prior_elig_rows) >= min_samples:
            baseline_rows = prior_elig_rows
            baseline_scope = "prior_history"
            baseline_ready = True
        elif len(all_window_elig_rows) >= min_samples:
            baseline_rows = all_window_elig_rows
            baseline_scope = "rolling_all_early"
            baseline_ready = True
        else:
            baseline_rows = all_window_elig_rows
            baseline_scope = "calibrating"
            baseline_ready = False

        # Format latest turn summary
        latest_turn: dict[str, Any] | None = None
        if latest_row is not None:
            dt_local = datetime.fromtimestamp(float(latest_row["ts_epoch"])).astimezone()
            age_min = round(max(0.0, (now - float(latest_row["ts_epoch"])) / 60.0), 1)
            latest_turn = {
                "id": int(latest_row["id"]),
                "local_time": dt_local.strftime("%Y-%m-%d %H:%M:%S %Z"),
                "age_minutes": age_min,
                "voiced_s": latest_row["voiced_s"],
                "snr_est_db": latest_row["snr_est_db"],
                "baseline_eligible": bool(latest_row["baseline_eligible"]),
                "metrics": {m: latest_row[m] for m in CORE_METRICS},
            }

        # Per-metric robust comparison
        comparison: dict[str, dict[str, Any]] = {}
        notable_shifts: list[dict[str, Any]] = []

        for metric in CORE_METRICS:
            dec = _METRIC_DECIMALS[metric]
            rec_vals = [float(r[metric]) for r in recent_elig_rows if r[metric] is not None]
            base_vals = [float(r[metric]) for r in baseline_rows if r[metric] is not None]

            rec_med = round(float(statistics.median(rec_vals)), dec) if rec_vals else None

            if baseline_ready and len(base_vals) >= min_samples:
                base_med_raw, base_sigma = _robust_center_and_scale(base_vals, metric)
                base_med = round(base_med_raw, dec)
                if rec_med is not None:
                    delta = round(rec_med - base_med_raw, dec)
                    z = round((rec_med - base_med_raw) / base_sigma, 2)
                    status = _classify_z(z)
                    if abs(z) >= 1.5:
                        notable_shifts.append(
                            {
                                "metric": metric,
                                "unit": _METRIC_UNITS[metric],
                                "recent_median": rec_med,
                                "baseline_median": base_med,
                                "delta": delta,
                                "robust_z": z,
                                "status": status,
                            }
                        )
                else:
                    delta = None
                    z = None
                    status = "no_recent_eligible_data"
            else:
                base_med = round(float(statistics.median(base_vals)), dec) if base_vals else None
                base_sigma = None
                delta = None
                z = None
                status = "calibrating"

            comparison[metric] = {
                "unit": _METRIC_UNITS[metric],
                "recent_median": rec_med,
                "baseline_median": base_med,
                "delta": delta,
                "robust_z": z,
                "status": status,
            }

        notable_shifts.sort(key=lambda item: abs(float(item["robust_z"])), reverse=True)

        return {
            "window": {
                "recent_hours": recent_hours,
                "baseline_days": baseline_days,
                "recent_total_turns": recent_all_count,
                "recent_eligible_turns": len(recent_elig_rows),
                "baseline_eligible_turns": len(baseline_rows),
                "min_baseline_samples": min_samples,
                "baseline_scope": baseline_scope,
                "baseline_ready": baseline_ready,
            },
            "latest_turn": latest_turn,
            "notable_shifts": notable_shifts,
            "metrics": comparison,
        }

    def get_daily_trends(
        self,
        *,
        days: int = 14,
        now_epoch: float | None = None,
    ) -> dict[str, Any]:
        """
        Return chronological per-day medians of the 8 core vocal metrics across
        the last `days` local calendar days (baseline-eligible turns only).
        """
        days = max(1, min(int(days), 365))
        now = float(time.time() if now_epoch is None else now_epoch)
        now_local = datetime.fromtimestamp(now).astimezone()
        start_date = (now_local - timedelta(days=days - 1)).strftime("%Y-%m-%d")

        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT * FROM vocal_turns
                WHERE local_date >= ? AND baseline_eligible = 1
                ORDER BY local_date ASC, ts_epoch ASC
                """,
                (start_date,),
            ).fetchall()
        finally:
            conn.close()

        by_date: dict[str, list[sqlite3.Row]] = {}
        for r in rows:
            by_date.setdefault(str(r["local_date"]), []).append(r)

        daily: list[dict[str, Any]] = []
        for date_str in sorted(by_date.keys()):
            group = by_date[date_str]
            entry: dict[str, Any] = {
                "date": date_str,
                "eligible_turns": len(group),
                "total_voiced_s": round(sum(float(r["voiced_s"] or 0.0) for r in group), 1),
            }
            for m in CORE_METRICS:
                vals = [float(r[m]) for r in group if r[m] is not None]
                entry[m] = round(float(statistics.median(vals)), _METRIC_DECIMALS[m]) if vals else None
            daily.append(entry)

        return {
            "days_requested": days,
            "days_with_data": len(daily),
            "start_date": start_date,
            "daily": daily,
            "db": self.get_db_stats(),
        }


if __name__ == "__main__":
    import json
    import tempfile

    print("=== biometrics_store.py Self-Test (SQLite WAL + Robust Baselines) ===\n")

    tmp_dir = Path(tempfile.mkdtemp(prefix="csva_bio_test_"))
    tmp_db = tmp_dir / "test_biometrics.db"

    try:
        store = BiometricsStore(tmp_db)
        now = time.time()

        # 1. Seed 10 historical "healthy baseline" turns across Days -10..-2
        for i in range(10):
            days_ago = 10 - i * 0.85  # ~10 days ago down to ~2.35 days ago
            jitter = ((i % 3) - 1) * 0.4
            store.record_turn(
                {
                    "pause_ratio": 0.14 + jitter * 0.02,
                    "articulation_rate_sps": 4.4 + jitter * 0.25,
                    "f0_median_hz": 128.0 + jitter * 3.0,
                    "f0_iqr_st": 2.4 + jitter * 0.2,
                    "rms_dbfs": -20.0 + jitter * 1.0,
                    "dynamic_range_db": 11.5 + jitter * 0.8,
                    "cpps_db": 15.8 + jitter * 0.5,
                    "spectral_tilt_db": -14.5 + jitter * 0.8,
                    "duration_s": 5.0,
                    "speech_span_s": 4.4,
                    "voiced_s": 3.4,
                    "voiced_ratio": 0.77,
                    "snr_est_db": 28.0,
                    "baseline_eligible": True,
                    "dsp_ms": 15.2,
                },
                session_id="hist_sess",
                word_count=18,
                ts_epoch=now - days_ago * 86400.0,
            )

        # 2. Seed 2 short phatic turns today (should NOT pollute recent medians)
        for k in range(2):
            store.record_turn(
                {
                    "pause_ratio": 0.0,
                    "articulation_rate_sps": 2.0,
                    "f0_median_hz": 190.0,
                    "f0_iqr_st": None,
                    "rms_dbfs": -32.0,
                    "dynamic_range_db": None,
                    "cpps_db": 6.0,
                    "spectral_tilt_db": -25.0,
                    "duration_s": 0.5,
                    "speech_span_s": 0.3,
                    "voiced_s": 0.2,
                    "voiced_ratio": 0.66,
                    "snr_est_db": 22.0,
                    "baseline_eligible": False,
                    "dsp_ms": 4.1,
                },
                session_id="today_sess",
                word_count=1,
                ts_epoch=now - (3600.0 + k * 600.0),
            )

        # 3. Seed 3 "fatigued today" turns (lower CPPS, more pauses, slower tempo, flatter pitch, quieter)
        for k in range(3):
            store.record_turn(
                {
                    "pause_ratio": 0.27 + k * 0.01,
                    "articulation_rate_sps": 3.4 + k * 0.05,
                    "f0_median_hz": 124.0 + k * 0.5,
                    "f0_iqr_st": 1.3 + k * 0.05,
                    "rms_dbfs": -25.0 + k * 0.2,
                    "dynamic_range_db": 8.0 + k * 0.2,
                    "cpps_db": 12.1 + k * 0.1,
                    "spectral_tilt_db": -19.2 + k * 0.2,
                    "duration_s": 6.2,
                    "speech_span_s": 5.5,
                    "voiced_s": 3.2,
                    "voiced_ratio": 0.58,
                    "snr_est_db": 25.0,
                    "baseline_eligible": True,
                    "dsp_ms": 16.0,
                },
                session_id="today_sess",
                word_count=14,
                ts_epoch=now - (1200.0 - k * 300.0),
            )

        stats = store.get_db_stats()
        print("1) DB Stats:", json.dumps(stats, indent=2))
        assert stats["total_turns"] == 15
        assert stats["eligible_turns"] == 13

        snap = store.get_snapshot_vs_baseline(recent_hours=24.0, baseline_days=30, now_epoch=now)
        print("\n2) Snapshot vs Baseline (Window & Notable Shifts):")
        print(json.dumps({"window": snap["window"], "notable_shifts": snap["notable_shifts"]}, indent=2))

        assert snap["window"]["baseline_ready"] is True
        assert snap["window"]["baseline_scope"] == "prior_history"
        assert snap["window"]["recent_total_turns"] == 5
        assert snap["window"]["recent_eligible_turns"] == 3
        assert snap["window"]["baseline_eligible_turns"] == 10
        assert snap["metrics"]["cpps_db"]["status"] == "notably_lower"
        assert snap["metrics"]["pause_ratio"]["status"] == "notably_higher"
        assert snap["metrics"]["articulation_rate_sps"]["status"] == "notably_lower"
        assert snap["metrics"]["f0_iqr_st"]["status"] == "notably_lower"
        assert snap["metrics"]["rms_dbfs"]["status"] == "notably_lower"

        trends = store.get_daily_trends(days=14, now_epoch=now)
        print(f"\n3) Daily Trends: {trends['days_with_data']} days with eligible data")
        assert trends["days_with_data"] >= 7

        # Verify V:\ mount availability (non-destructive read check)
        v_drive_ok = os.path.exists("V:\\")
        print(f"4) Target volume V:\\ mounted: {v_drive_ok} (DB will initialize at {DEFAULT_DB_PATH})")
        print("\nALL ASSERTIONS PASSED")
    finally:
        for fname in ("test_biometrics.db", "test_biometrics.db-wal", "test_biometrics.db-shm"):
            p = tmp_dir / fname
            if p.exists():
                p.unlink()
        if tmp_dir.exists():
            tmp_dir.rmdir()