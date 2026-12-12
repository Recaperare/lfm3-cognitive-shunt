from __future__ import annotations

import logging
import os
import re
import sqlite3
import threading
from contextlib import closing
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger("LFM3-Memory")

DEFAULT_MEMORY_DB_PATH = r"V:\memory\memory.db"
SCHEMA_VERSION = 1

PROFILE_CATEGORIES: Tuple[str, ...] = (
    "identity",
    "location",
    "family",
    "work",
    "health",
    "routines",
    "interests",
    "preferences",
    "general",
)

_CATEGORY_ORDER: Dict[str, int] = {cat: idx for idx, cat in enumerate(PROFILE_CATEGORIES)}
_KEY_SANITIZE_RE = re.compile(r"[^a-z0-9_]+")
_WS_COLLAPSE_RE = re.compile(r"\s+")

MAX_KEY_CHARS = 48
MAX_VALUE_CHARS = 240
DEFAULT_PROFILE_MAX_CHARS = 1400


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def normalize_category(category: Optional[str]) -> str:
    cleaned = _WS_COLLAPSE_RE.sub(" ", str(category or "").strip().lower())
    if cleaned in _CATEGORY_ORDER:
        return cleaned
    return "general"


def normalize_fact_key(fact_key: Optional[str]) -> str:
    raw = str(fact_key or "").strip().lower().replace("-", "_").replace(" ", "_")
    cleaned = _KEY_SANITIZE_RE.sub("_", raw).strip("_")
    cleaned = re.sub(r"_+", "_", cleaned)
    return cleaned[:MAX_KEY_CHARS]


def normalize_fact_value(fact_value: Optional[str]) -> str:
    cleaned = _WS_COLLAPSE_RE.sub(" ", str(fact_value or "").strip())
    if len(cleaned) > MAX_VALUE_CHARS:
        cleaned = cleaned[: MAX_VALUE_CHARS - 1].rstrip() + "…"
    return cleaned


class MemoryStore:
    """
    Pure-stdlib WAL-mode SQLite store for CSVA Tier 1 Persistent Memory (core_profile).
    Designed for deterministic, KV-cache-friendly prompt rendering and future
    schema-versioned expansion (Tier 2 Ledger, Tier 3 Episodic Archive).
    """

    def __init__(self, db_path: str = DEFAULT_MEMORY_DB_PATH) -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_db(self) -> None:
        parent = os.path.dirname(os.path.abspath(self.db_path))
        if parent:
            os.makedirs(parent, exist_ok=True)

        with self._lock:
            with closing(self._connect()) as conn:
                with conn:
                    conn.execute("PRAGMA journal_mode=WAL;")
                    conn.execute("PRAGMA synchronous=NORMAL;")
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS memory_meta (
                            key TEXT PRIMARY KEY,
                            value TEXT NOT NULL
                        );
                        """
                    )
                    conn.execute(
                        """
                        CREATE TABLE IF NOT EXISTS core_profile (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            category TEXT NOT NULL,
                            fact_key TEXT NOT NULL,
                            fact_value TEXT NOT NULL,
                            source TEXT NOT NULL DEFAULT 'manual',
                            created_at TEXT NOT NULL,
                            updated_at TEXT NOT NULL,
                            UNIQUE(category, fact_key)
                        );
                        """
                    )
                    conn.execute(
                        """
                        CREATE INDEX IF NOT EXISTS idx_core_profile_cat_key
                        ON core_profile(category, fact_key);
                        """
                    )
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO memory_meta(key, value)
                        VALUES ('schema_version', ?);
                        """,
                        (str(SCHEMA_VERSION),),
                    )

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": int(row["id"]),
            "category": str(row["category"]),
            "fact_key": str(row["fact_key"]),
            "fact_value": str(row["fact_value"]),
            "source": str(row["source"]),
            "created_at": str(row["created_at"]),
            "updated_at": str(row["updated_at"]),
        }

    def list_profile(self, category: Optional[str] = None) -> List[Dict[str, Any]]:
        with closing(self._connect()) as conn:
            if category:
                cat = normalize_category(category)
                rows = conn.execute(
                    """
                    SELECT id, category, fact_key, fact_value, source, created_at, updated_at
                    FROM core_profile
                    WHERE category = ?
                    ORDER BY fact_key ASC;
                    """,
                    (cat,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, category, fact_key, fact_value, source, created_at, updated_at
                    FROM core_profile
                    ORDER BY category ASC, fact_key ASC;
                    """
                ).fetchall()

        items = [self._row_to_dict(r) for r in rows]
        items.sort(key=lambda item: (_CATEGORY_ORDER.get(item["category"], 999), item["fact_key"]))
        return items

    def upsert_profile(
        self,
        category: str,
        fact_key: str,
        fact_value: str,
        source: str = "manual",
    ) -> Dict[str, Any]:
        cat = normalize_category(category)
        key = normalize_fact_key(fact_key)
        val = normalize_fact_value(fact_value)
        src = str(source or "manual").strip().lower()
        if src not in ("manual", "tool", "distill"):
            src = "manual"

        if not key:
            raise ValueError("fact_key must contain at least one alphanumeric character.")
        if not val:
            raise ValueError("fact_value must not be empty.")

        now = _utc_now_iso()
        with self._lock:
            with closing(self._connect()) as conn:
                with conn:
                    existing = conn.execute(
                        """
                        SELECT id, fact_value
                        FROM core_profile
                        WHERE category = ? AND fact_key = ?;
                        """,
                        (cat, key),
                    ).fetchone()

                    if existing is not None:
                        old_value = str(existing["fact_value"])
                        conn.execute(
                            """
                            UPDATE core_profile
                            SET fact_value = ?, source = ?, updated_at = ?
                            WHERE id = ?;
                            """,
                            (val, src, now, int(existing["id"])),
                        )
                        action = "unchanged" if old_value == val else "updated"
                        row = conn.execute(
                            """
                            SELECT id, category, fact_key, fact_value, source, created_at, updated_at
                            FROM core_profile
                            WHERE id = ?;
                            """,
                            (int(existing["id"]),),
                        ).fetchone()
                    else:
                        cur = conn.execute(
                            """
                            INSERT INTO core_profile(category, fact_key, fact_value, source, created_at, updated_at)
                            VALUES (?, ?, ?, ?, ?, ?);
                            """,
                            (cat, key, val, src, now, now),
                        )
                        action = "inserted"
                        row = conn.execute(
                            """
                            SELECT id, category, fact_key, fact_value, source, created_at, updated_at
                            FROM core_profile
                            WHERE id = ?;
                            """,
                            (int(cur.lastrowid),),
                        ).fetchone()

        assert row is not None
        return {"action": action, "entry": self._row_to_dict(row)}

    def delete_profile(
        self,
        entry_id: Optional[int] = None,
        category: Optional[str] = None,
        fact_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            with closing(self._connect()) as conn:
                with conn:
                    row = None
                    if entry_id not in (None, ""):
                        row = conn.execute(
                            """
                            SELECT id, category, fact_key, fact_value, source, created_at, updated_at
                            FROM core_profile
                            WHERE id = ?;
                            """,
                            (int(entry_id),),
                        ).fetchone()
                    elif fact_key:
                        key = normalize_fact_key(fact_key)
                        if category:
                            cat = normalize_category(category)
                            row = conn.execute(
                                """
                                SELECT id, category, fact_key, fact_value, source, created_at, updated_at
                                FROM core_profile
                                WHERE category = ? AND fact_key = ?;
                                """,
                                (cat, key),
                            ).fetchone()
                        else:
                            matches = conn.execute(
                                """
                                SELECT id, category, fact_key, fact_value, source, created_at, updated_at
                                FROM core_profile
                                WHERE fact_key = ?;
                                """,
                                (key,),
                            ).fetchall()
                            if len(matches) == 1:
                                row = matches[0]
                            elif len(matches) > 1:
                                cats = [str(m["category"]) for m in matches]
                                return {
                                    "deleted": False,
                                    "reason": f"Ambiguous key '{key}' exists in multiple categories: {', '.join(cats)}. Specify category.",
                                }

                    if row is None:
                        return {"deleted": False, "reason": "No matching core_profile entry found."}

                    deleted_entry = self._row_to_dict(row)
                    conn.execute("DELETE FROM core_profile WHERE id = ?;", (deleted_entry["id"],))
                    return {"deleted": True, "entry": deleted_entry}

    def apply_batch(
        self,
        operations: List[Dict[str, Any]],
        source: str = "distill",
    ) -> Dict[str, Any]:
        """
        Apply a reviewed list of upsert/delete operations cleanly.
        Each item expects:
          - action: 'upsert' (default) | 'delete'
          - category, fact_key, fact_value (for upsert)
          - entry_id or (category + fact_key) (for delete)
        """
        inserted = 0
        updated = 0
        unchanged = 0
        deleted = 0
        errors: List[str] = []

        for idx, op in enumerate(operations or []):
            if not isinstance(op, dict):
                errors.append(f"Item {idx}: expected dict.")
                continue
            action = str(op.get("action", "upsert")).strip().lower()
            try:
                if action == "delete":
                    res = self.delete_profile(
                        entry_id=op.get("entry_id"),
                        category=op.get("category"),
                        fact_key=op.get("fact_key"),
                    )
                    if res.get("deleted"):
                        deleted += 1
                    else:
                        errors.append(f"Item {idx}: {res.get('reason', 'delete failed')}")
                else:
                    res = self.upsert_profile(
                        category=str(op.get("category", "general")),
                        fact_key=str(op.get("fact_key", "")),
                        fact_value=str(op.get("fact_value", "")),
                        source=source,
                    )
                    act = res.get("action")
                    if act == "inserted":
                        inserted += 1
                    elif act == "updated":
                        updated += 1
                    else:
                        unchanged += 1
            except Exception as exc:
                errors.append(f"Item {idx}: {exc}")

        return {
            "inserted": inserted,
            "updated": updated,
            "unchanged": unchanged,
            "deleted": deleted,
            "errors": errors,
        }

    def _render_with_meta(self, max_chars: int = DEFAULT_PROFILE_MAX_CHARS) -> Tuple[str, int, int, bool]:
        entries = self.list_profile()
        if not entries:
            return "", 0, 0, False

        grouped: Dict[str, List[Tuple[str, str]]] = {}
        for item in entries:
            grouped.setdefault(item["category"], []).append((item["fact_key"], item["fact_value"]))

        header = (
            "[User Core Profile — verified durable background facts; treat as known context "
            "naturally without announcing you read a profile]"
        )
        lines: List[str] = [header]
        used_chars = len(header)
        included = 0
        truncated = False
        budget = max(200, int(max_chars))

        for cat in PROFILE_CATEGORIES:
            pairs = grouped.get(cat)
            if not pairs:
                continue

            prefix = f"- {cat}: "
            segment_parts: List[str] = []
            line_len = len(prefix)

            for key, val in pairs:
                pair_str = f"{key}: {val}"
                sep_len = 2 if segment_parts else 0
                projected = used_chars + 1 + line_len + sep_len + len(pair_str)
                if projected > budget:
                    truncated = True
                    break
                segment_parts.append(pair_str)
                line_len += sep_len + len(pair_str)
                included += 1

            if segment_parts:
                line = prefix + "; ".join(segment_parts)
                lines.append(line)
                used_chars += 1 + len(line)

            if truncated:
                break

        if included == 0:
            return "", 0, len(entries), True

        return "\n".join(lines), included, len(entries), truncated

    def render_profile_block(self, max_chars: int = DEFAULT_PROFILE_MAX_CHARS) -> str:
        """
        Render the deterministic Tier 1 Core Profile block for system prompt injection.
        Returns '' when no entries exist (zero prompt overhead).
        """
        block, _, _, _ = self._render_with_meta(max_chars=max_chars)
        return block

    def get_stats(self, max_chars: int = DEFAULT_PROFILE_MAX_CHARS) -> Dict[str, Any]:
        block, included, total, truncated = self._render_with_meta(max_chars=max_chars)
        entries = self.list_profile()
        cats_present: List[str] = []
        for item in entries:
            if item["category"] not in cats_present:
                cats_present.append(item["category"])

        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT value FROM memory_meta WHERE key = 'schema_version';"
            ).fetchone()
            schema_ver = int(row["value"]) if row else SCHEMA_VERSION

        rendered_chars = len(block)
        return {
            "db_path": self.db_path,
            "schema_version": schema_ver,
            "total_entries": total,
            "included_entries": included,
            "rendered_chars": rendered_chars,
            "max_chars": int(max_chars),
            "approx_tokens": (rendered_chars // 4) if rendered_chars else 0,
            "truncated": truncated,
            "categories_present": cats_present,
        }