"""CSVA Airlock authenticated LAN HTTPS uploader (Mini PC -> AI Server V:\\Vault_Docs)."""
from __future__ import annotations

import argparse
import json
import shutil
import ssl
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import airlock_db as db

DEFAULT_SERVER = "https://10.0.0.88:8082"


def _load_tls_and_token(root: Path) -> Tuple[ssl.SSLContext, str]:
    ca_path = root / "csva-local-ca.crt"
    if not ca_path.exists():
        raise FileNotFoundError(f"Missing CA certificate: {ca_path}")
    tok_path = root / "airlock.token"
    if not tok_path.exists():
        raise FileNotFoundError(f"Missing Airlock token: {tok_path}")
    token = tok_path.read_text(encoding="ascii").strip()
    if len(token) < 16:
        raise ValueError("Airlock token in airlock.token looks invalid/empty")
    ctx = ssl.create_default_context(cafile=str(ca_path))
    return ctx, token


def ping_vault(server_url: str = DEFAULT_SERVER, root: Path = db.AIRLOCK_ROOT) -> Dict[str, Any]:
    ctx, token = _load_tls_and_token(root)
    req = urllib.request.Request(
        f"{server_url.rstrip('/')}/api/airlock/ping",
        headers={"X-Airlock-Token": token},
        method="GET",
    )
    with urllib.request.urlopen(req, context=ctx, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def upload_file(
    file_path: Path,
    vault_folder: str,
    *,
    server_url: str = DEFAULT_SERVER,
    root: Path = db.AIRLOCK_ROOT,
) -> Dict[str, Any]:
    ctx, token = _load_tls_and_token(root)
    data = file_path.read_bytes()
    digest = db.sha256_file(file_path)
    req = urllib.request.Request(
        f"{server_url.rstrip('/')}/api/airlock/upload",
        data=data,
        headers={
            "X-Airlock-Token": token,
            "X-Airlock-Folder": urllib.parse.quote(vault_folder, safe="/"),
            "X-Airlock-Filename": urllib.parse.quote(file_path.name),
            "X-Airlock-Sha256": digest,
            "Content-Type": "application/octet-stream",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, context=ctx, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def push_approved(
    *,
    item_ids: Optional[List[int]] = None,
    server_url: str = DEFAULT_SERVER,
    root: Path = db.AIRLOCK_ROOT,
) -> Dict[str, Any]:
    try:
        ping = ping_vault(server_url=server_url, root=root)
    except Exception as exc:
        return {"ok": False, "error": f"Cannot reach AI Server {server_url}: {exc}", "sent": 0, "failed": 0, "results": []}

    if not ping.get("vault_mounted"):
        return {
            "ok": False,
            "error": "AI Server reachable, but encrypted V: Vault is currently dismounted. Approved files kept safely in 03_approved.",
            "sent": 0,
            "failed": 0,
            "results": [],
        }

    conn = db.get_conn(root / "airlock.db")
    if item_ids:
        placeholders = ",".join("?" for _ in item_ids)
        rows = conn.execute(
            f"SELECT * FROM items WHERE status = 'approved' AND id IN ({placeholders}) ORDER BY id",
            item_ids,
        ).fetchall()
    else:
        rows = conn.execute("SELECT * FROM items WHERE status = 'approved' ORDER BY id").fetchall()

    results: List[Dict[str, Any]] = []
    sent_count = 0
    failed_count = 0
    tracked_abs = set()

    for r in rows:
        local_abs = (root / r["local_path"]).resolve() if r["local_path"] else None
        if not local_abs or not local_abs.is_file():
            failed_count += 1
            results.append({"id": r["id"], "title": r["title"], "ok": False, "error": "local_file_missing"})
            continue
        tracked_abs.add(local_abs)
        try:
            res = upload_file(local_abs, r["vault_folder"], server_url=server_url, root=root)
            if res.get("ok"):
                db.set_status(conn, r["id"], "sent", vault_rel_path=res.get("rel_path", ""), root=root)
                sent_count += 1
                results.append({
                    "id": r["id"],
                    "title": r["title"],
                    "ok": True,
                    "duplicate": bool(res.get("duplicate")),
                    "rel_path": res.get("rel_path", ""),
                })
            else:
                failed_count += 1
                results.append({"id": r["id"], "title": r["title"], "ok": False, "error": str(res)})
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            failed_count += 1
            results.append({"id": r["id"], "title": r["title"], "ok": False, "error": f"HTTP {exc.code}: {body}"})
            if exc.code == 503:
                break
        except Exception as exc:
            failed_count += 1
            results.append({"id": r["id"], "title": r["title"], "ok": False, "error": str(exc)})

    if not item_ids:
        approved_dir = root / db.STATUS_DIRS["approved"]
        sent_dir = root / db.STATUS_DIRS["sent"]
        cfg = db.load_config()
        default_vf = str(cfg.get("settings", {}).get("default_vault_folder", "Project_Active/Airlock"))
        for f in sorted(approved_dir.iterdir()) if approved_dir.exists() else []:
            if not f.is_file() or f.resolve() in tracked_abs:
                continue
            try:
                res = upload_file(f, default_vf, server_url=server_url, root=root)
                if res.get("ok"):
                    dest = db._unique_dest(sent_dir, f.name)
                    shutil.move(str(f), str(dest))
                    sent_count += 1
                    results.append({
                        "id": None,
                        "title": f.name,
                        "ok": True,
                        "duplicate": bool(res.get("duplicate")),
                        "rel_path": res.get("rel_path", ""),
                    })
                else:
                    failed_count += 1
                    results.append({"id": None, "title": f.name, "ok": False, "error": str(res)})
            except Exception as exc:
                failed_count += 1
                results.append({"id": None, "title": f.name, "ok": False, "error": str(exc)})

    conn.close()
    return {"ok": failed_count == 0, "sent": sent_count, "failed": failed_count, "results": results}


def main() -> None:
    ap = argparse.ArgumentParser(description="Push approved Airlock files to AI Server V:\\Vault_Docs over LAN HTTPS.")
    ap.add_argument("--ping", action="store_true", help="Only test authenticated LAN HTTPS connectivity & V: mount status")
    ap.add_argument("--server", default=DEFAULT_SERVER, help=f"AI Server base URL (default: {DEFAULT_SERVER})")
    args = ap.parse_args()

    if args.ping:
        print(json.dumps(ping_vault(server_url=args.server), indent=2))
        return

    out = push_approved(server_url=args.server)
    for item in out["results"]:
        tag = "DUP" if item.get("duplicate") else ("OK " if item["ok"] else "ERR")
        detail = item.get("rel_path") or item.get("error") or ""
        print(f"[{tag}] {item['title'][:60]} -> {detail}")
    print(f"--- Push complete: {out['sent']} sent, {out['failed']} failed ---")
    if out.get("error"):
        print("ERROR:", out["error"])
        sys.exit(1)


if __name__ == "__main__":
    main()