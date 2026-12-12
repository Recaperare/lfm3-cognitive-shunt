"""Authenticated LAN HTTPS intake routes for Mini PC Airlock -> V:\\Vault_Docs."""
from __future__ import annotations

import hashlib
import hmac
import os
from pathlib import Path
from typing import Optional
from urllib.parse import unquote

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

_ALLOWED_IPS = {"10.0.0.124", "127.0.0.1", "::1"}
_ALLOWED_EXTS = {
    ".md", ".markdown", ".txt", ".pdf", ".epub", ".html", ".htm",
    ".csv", ".tsv", ".json", ".m4a", ".mp3", ".wav", ".opus", ".ogg",
}
_MAX_BYTES = 150 * 1024 * 1024  # 150 MB


def _check_auth(request: Request, logger) -> Optional[JSONResponse]:
    client_ip = request.client.host if request.client else ""
    if client_ip not in _ALLOWED_IPS:
        logger.warning("Airlock rejected non-allowlisted IP: %s", client_ip)
        return JSONResponse({"ok": False, "error": "forbidden_ip"}, status_code=403)
    tok_path = Path(__file__).resolve().parent / "certs" / "airlock.token"
    if not tok_path.exists():
        return JSONResponse({"ok": False, "error": "token_not_configured"}, status_code=403)
    expected = tok_path.read_text(encoding="ascii").strip()
    provided = (request.headers.get("X-Airlock-Token") or "").strip()
    if not expected or not hmac.compare_digest(provided, expected):
        logger.warning("Airlock rejected invalid token from %s", client_ip)
        return JSONResponse({"ok": False, "error": "invalid_token"}, status_code=403)
    return None


def register_airlock_routes(app: FastAPI, cfg, logger) -> None:
    @app.get("/api/airlock/ping")
    async def airlock_ping(request: Request):
        err = _check_auth(request, logger)
        if err:
            return err
        docs_root = Path(cfg.vault.docs_root)
        return {
            "ok": True,
            "vault_mounted": docs_root.exists() and docs_root.is_dir(),
            "docs_root": str(docs_root),
        }

    @app.post("/api/airlock/upload")
    async def airlock_upload(request: Request):
        err = _check_auth(request, logger)
        if err:
            return err

        docs_root = Path(cfg.vault.docs_root)
        if not docs_root.exists() or not docs_root.is_dir():
            return JSONResponse({"ok": False, "error": "vault_not_mounted"}, status_code=503)

        raw_folder = unquote((request.headers.get("X-Airlock-Folder") or "Project_Active/Airlock").strip())
        raw_name = unquote((request.headers.get("X-Airlock-Filename") or "").strip())
        expected_sha = (request.headers.get("X-Airlock-Sha256") or "").strip().lower()

        if not raw_name or "/" in raw_name or "\\" in raw_name or raw_name.startswith("."):
            return JSONResponse({"ok": False, "error": "invalid_filename"}, status_code=400)

        ext = Path(raw_name).suffix.lower()
        if ext not in _ALLOWED_EXTS:
            return JSONResponse({"ok": False, "error": f"disallowed_ext:{ext}"}, status_code=400)

        parts = [p.strip() for p in raw_folder.replace("\\", "/").split("/") if p.strip()]
        if not parts or any(p in (".", "..") or ":" in p or p.startswith(".") for p in parts):
            return JSONResponse({"ok": False, "error": "invalid_folder"}, status_code=400)

        body = await request.body()
        if not body:
            return JSONResponse({"ok": False, "error": "empty_body"}, status_code=400)
        if len(body) > _MAX_BYTES:
            return JSONResponse({"ok": False, "error": "file_too_large"}, status_code=413)

        actual_sha = hashlib.sha256(body).hexdigest()
        if expected_sha and actual_sha != expected_sha:
            return JSONResponse({"ok": False, "error": "sha256_mismatch"}, status_code=400)

        root_res = docs_root.resolve()
        target_dir = root_res.joinpath(*parts).resolve()
        try:
            target_dir.relative_to(root_res)
        except ValueError:
            return JSONResponse({"ok": False, "error": "path_escape_blocked"}, status_code=400)

        target_dir.mkdir(parents=True, exist_ok=True)
        dest = target_dir / raw_name

        if dest.exists() and dest.is_file():
            if hashlib.sha256(dest.read_bytes()).hexdigest() == actual_sha:
                rel = str(dest.relative_to(root_res)).replace("\\", "/")
                return {"ok": True, "duplicate": True, "rel_path": rel, "sha256": actual_sha, "size_bytes": len(body)}
            stem, suffix = dest.stem, dest.suffix
            i = 2
            while dest.exists():
                dest = target_dir / f"{stem}_{i}{suffix}"
                i += 1

        tmp_dest = dest.with_name(f".{dest.name}.airlock.tmp")
        tmp_dest.write_bytes(body)
        os.replace(tmp_dest, dest)

        rel = str(dest.relative_to(root_res)).replace("\\", "/")
        logger.info("Airlock received %s (%d bytes, sha256=%s...)", rel, len(body), actual_sha[:12])
        return {"ok": True, "duplicate": False, "rel_path": rel, "sha256": actual_sha, "size_bytes": len(body)}