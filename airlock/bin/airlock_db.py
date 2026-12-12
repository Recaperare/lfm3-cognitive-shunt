"""CSVA Airlock shared SQLite manifest, config loader, and triage file manager."""
from __future__ import annotations

import hashlib
import re
import shutil
import sqlite3
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

AIRLOCK_ROOT = Path(r"C:\Airlock")
CONFIG_PATH = AIRLOCK_ROOT / "sources.toml"
DB_PATH = AIRLOCK_ROOT / "airlock.db"

STATUS_DIRS = {
    "inbox": "01_inbox",
    "review": "02_review",
    "approved": "03_approved",
    "sent": "04_sent",
}

_BAD_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_SPACE_RE = re.compile(r"\s+")


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_config(path: Optional[Path] = None) -> Dict[str, Any]:
    cfg_path = Path(path) if path else CONFIG_PATH
    with cfg_path.open("rb") as f:
        return tomllib.load(f)


def safe_filename(text: str, max_len: int = 90) -> str:
    cleaned = _BAD_CHARS_RE.sub(" ", text or "untitled")
    cleaned = _SPACE_RE.sub(" ", cleaned).strip(" ._-")
    if not cleaned:
        cleaned = "untitled"
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip(" ._-")
    return cleaned


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def get_conn(db_path: Optional[Path] = None) -> sqlite3.Connection:
    p = Path(db_path) if db_path else DB_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p), timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            item_key TEXT UNIQUE NOT NULL,
            source_type TEXT NOT NULL,
            source_name TEXT NOT NULL,
            category TEXT NOT NULL DEFAULT '',
            title TEXT NOT NULL,
            url TEXT NOT NULL DEFAULT '',
            published TEXT NOT NULL DEFAULT '',
            duration_sec INTEGER NOT NULL DEFAULT 0,
            summary TEXT NOT NULL DEFAULT '',
            local_path TEXT NOT NULL DEFAULT '',
            sha256 TEXT NOT NULL DEFAULT '',
            size_bytes INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'inbox',
            vault_folder TEXT NOT NULL DEFAULT 'Project_Active/Airlock',
            vault_rel_path TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            sent_at TEXT NOT NULL DEFAULT '',
            notes TEXT NOT NULL DEFAULT ''
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_items_status ON items(status, created_at DESC)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_items_source ON items(source_type, source_name)")
    conn.commit()
    return conn


def has_item(conn: sqlite3.Connection, item_key: str) -> bool:
    row = conn.execute("SELECT 1 FROM items WHERE item_key = ?", (item_key,)).fetchone()
    return row is not None


def add_item(
    conn: sqlite3.Connection,
    *,
    item_key: str,
    source_type: str,
    source_name: str,
    title: str,
    url: str = "",
    published: str = "",
    category: str = "",
    duration_sec: int = 0,
    summary: str = "",
    local_file: Optional[Path] = None,
    vault_folder: str = "Project_Active/Airlock",
    status: str = "inbox",
    root: Path = AIRLOCK_ROOT,
) -> Optional[int]:
    if has_item(conn, item_key):
        return None
    rel_path = ""
    digest = ""
    size = 0
    if local_file and local_file.exists():
        digest = sha256_file(local_file)
        size = local_file.stat().st_size
        try:
            rel_path = str(local_file.resolve().relative_to(root.resolve()))
        except ValueError:
            rel_path = str(local_file.resolve())
    now = utc_now()
    cur = conn.execute(
        """
        INSERT INTO items (
            item_key, source_type, source_name, category, title, url, published,
            duration_sec, summary, local_path, sha256, size_bytes, status,
            vault_folder, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            item_key, source_type, source_name, category, title, url, published,
            int(duration_sec or 0), summary[:600], rel_path, digest, size, status,
            vault_folder, now, now,
        ),
    )
    conn.commit()
    return int(cur.lastrowid)


def _unique_dest(dest_dir: Path, filename: str) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    candidate = dest_dir / filename
    if not candidate.exists():
        return candidate
    stem, suffix = candidate.stem, candidate.suffix
    i = 2
    while True:
        cand = dest_dir / f"{stem}_{i}{suffix}"
        if not cand.exists():
            return cand
        i += 1


def set_status(
    conn: sqlite3.Connection,
    item_id: int,
    new_status: str,
    *,
    vault_folder: Optional[str] = None,
    vault_rel_path: Optional[str] = None,
    notes: Optional[str] = None,
    root: Path = AIRLOCK_ROOT,
) -> bool:
    if new_status not in ("inbox", "review", "approved", "sent", "rejected"):
        raise ValueError(f"Invalid status: {new_status}")
    row = conn.execute("SELECT * FROM items WHERE id = ?", (item_id,)).fetchone()
    if not row:
        return False

    new_rel = row["local_path"]
    old_abs = (root / row["local_path"]) if row["local_path"] else None

    if new_status == "rejected":
        if old_abs and old_abs.is_file():
            old_abs.unlink(missing_ok=True)
        new_rel = ""
    elif new_status in STATUS_DIRS and old_abs and old_abs.is_file():
        target_dir = root / STATUS_DIRS[new_status]
        if old_abs.parent.resolve() != target_dir.resolve():
            dest = _unique_dest(target_dir, old_abs.name)
            shutil.move(str(old_abs), str(dest))
            new_rel = str(dest.resolve().relative_to(root.resolve()))

    now = utc_now()
    v_folder = vault_folder if vault_folder is not None else row["vault_folder"]
    v_rel = vault_rel_path if vault_rel_path is not None else row["vault_rel_path"]
    sent_at = now if new_status == "sent" else row["sent_at"]
    new_notes = notes if notes is not None else row["notes"]

    conn.execute(
        """
        UPDATE items
        SET status = ?, local_path = ?, vault_folder = ?, vault_rel_path = ?,
            sent_at = ?, notes = ?, updated_at = ?
        WHERE id = ?
        """,
        (new_status, new_rel, v_folder, v_rel, sent_at, new_notes, now, item_id),
    )
    conn.commit()
    return True


def list_items(
    conn: sqlite3.Connection,
    *,
    status: Optional[str] = None,
    source_type: Optional[str] = None,
    limit: int = 200,
) -> List[Dict[str, Any]]:
    clauses: List[str] = []
    params: List[Any] = []
    if status:
        clauses.append("status = ?")
        params.append(status)
    if source_type:
        clauses.append("source_type = ?")
        params.append(source_type)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"SELECT * FROM items {where} ORDER BY published DESC, created_at DESC LIMIT ?"
    params.append(int(limit))
    return [dict(r) for r in conn.execute(sql, params).fetchall()]


def get_stats(conn: sqlite3.Connection) -> Dict[str, int]:
    counts = {k: 0 for k in ("inbox", "review", "approved", "sent", "rejected")}
    for r in conn.execute("SELECT status, COUNT(*) AS n FROM items GROUP BY status"):
        counts[r["status"]] = int(r["n"])
    return counts