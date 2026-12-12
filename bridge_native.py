# =====================================================================
# LFM3-Omni Cognitive Shunt Bridge (CSVA v2.0 — Hybrid Semantic + FTS5 RAG)
# Host Port: 8082 | FastAPI + Serialized LFM3 CUDA Actor + Port 8083 Shunt
# =====================================================================
from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import mimetypes
import os
import re
import sys
import threading
import time
import uuid
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from PIL import Image, ImageOps

from audio_dsp import (
    float32_to_pcm16_bytes,
    is_meaningless_transcript,
    pcm16_to_float32,
    resample_audio,
    save_debug_wav_sync,
)
from biometrics_store import BiometricsStore
from config import AppConfig, load_config
from lfm3_engine import LFM3Engine
from local_tools import execute_tool, get_tool_schemas
from memory_store import MemoryStore, PROFILE_CATEGORIES
from reasoner_client import ConversationHistory, ReasonerClient
from vault_embed import LocalCpuEmbedder, quantize_unit_vectors_int8
from vault_media import (
    VISION_ARCHIVAL_SYSTEM_PROMPT,
    VISION_CATALOG_PROMPT,
    available_ocr_languages,
    find_ffmpeg,
    find_tessdata,
    format_ts,
    is_permanent_audio_skip,
    load_audio_chunks_16k,
    load_image_for_lfm3,
    ocr_pdf_cpu,
    resolve_ocr_language,
)
from vault_store import VaultStore
from vocal_dsp import extract_vocal_biometrics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("LFM3-Bridge")

cfg: AppConfig = load_config()
engine = LFM3Engine(cfg)
reasoner = ReasonerClient(cfg.reasoner)
biometrics_store: Optional[BiometricsStore] = None
memory_store: Optional[MemoryStore] = None
vault_store: Optional[VaultStore] = None
vault_embedder: Optional[LocalCpuEmbedder] = None

_profile_cache_lock = threading.Lock()
_cached_profile_block: str = ""
_vault_reindex_lock = asyncio.Lock()

_active_live_turns: int = 0
_enrich_task: Optional[asyncio.Task] = None
_enrich_stop_event = threading.Event()
_enrich_state: Dict[str, Any] = {
    "running": False,
    "yielded_to_live": False,
    "kind": "all",
    "lane": "idle",
    "collection": None,
    "processed": 0,
    "remaining": 0,
    "total": 0,
    "succeeded": 0,
    "skipped": 0,
    "errors": 0,
    "current_file": "",
    "last_message": "Idle",
    "started_at": None,
    "finished_at": None,
}


def _memory_active() -> bool:
    return bool(cfg.memory.enabled and memory_store is not None)


def _memory_tool_writes_active() -> bool:
    return bool(_memory_active() and cfg.memory.allow_tool_writes)


def _vault_active() -> bool:
    return bool(cfg.vault.enabled and vault_store is not None)


def get_vault_stats_safe() -> Dict[str, Any]:
    if not _vault_active():
        return {
            "enabled": False,
            "docs_root": cfg.vault.docs_root,
            "total_documents": 0,
            "total_chunks": 0,
            "embedded_chunks": 0,
            "unembedded_chunks": 0,
            "collections_count": 0,
            "indexed": 0,
            "needs_ocr": 0,
            "needs_vision": 0,
            "needs_asr": 0,
            "metadata_only": 0,
            "errors": 0,
        }
    assert vault_store is not None
    try:
        model_id = cfg.vault.embed_model_id if cfg.vault.semantic_enabled else None
        return {
            "enabled": True,
            "docs_root": cfg.vault.docs_root,
            **vault_store.get_stats(embed_model_id=model_id),
        }
    except Exception as exc:
        return {"enabled": True, "docs_root": cfg.vault.docs_root, "error": str(exc)}


def refresh_profile_cache() -> str:
    """Re-render and cache the deterministic Tier 1 Core Profile prompt block."""
    global _cached_profile_block
    if not _memory_active():
        with _profile_cache_lock:
            _cached_profile_block = ""
            return ""
    assert memory_store is not None
    rendered = memory_store.render_profile_block(max_chars=cfg.memory.profile_max_chars)
    with _profile_cache_lock:
        _cached_profile_block = rendered
    return rendered


def get_cached_profile_block() -> str:
    with _profile_cache_lock:
        return _cached_profile_block


def get_memory_stats_safe() -> Dict[str, Any]:
    if not _memory_active():
        return {
            "enabled": False,
            "total_entries": 0,
            "rendered_chars": 0,
            "max_chars": cfg.memory.profile_max_chars,
            "approx_tokens": 0,
            "truncated": False,
        }
    assert memory_store is not None
    try:
        return {
            "enabled": True,
            **memory_store.get_stats(max_chars=cfg.memory.profile_max_chars),
        }
    except Exception as exc:
        return {"enabled": True, "error": str(exc)}


def _extract_bio_sync(pcm_bytes: bytes) -> Dict[str, Any]:
    return extract_vocal_biometrics(
        pcm_bytes,
        sample_rate=cfg.audio.client_sample_rate,
        min_voiced_s=cfg.biometrics.min_voiced_s,
        min_snr_db=cfg.biometrics.min_snr_db,
    )


def _record_bio_sync(
    store: BiometricsStore,
    metrics: Dict[str, Any],
    session_id: str,
    word_count: int,
) -> int:
    return store.record_turn(
        metrics,
        session_id=session_id,
        sample_rate=cfg.audio.client_sample_rate,
        word_count=word_count,
    )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global biometrics_store, memory_store, vault_store, vault_embedder, _enrich_task
    if cfg.biometrics.enabled:
        try:
            biometrics_store = BiometricsStore(cfg.biometrics.db_path)
            b_stats = biometrics_store.get_db_stats()
            logger.info(
                "Vocal biometrics store ready at %s (turns=%d, eligible=%d, size=%.1fKB)",
                b_stats["db_path"],
                b_stats["total_turns"],
                b_stats["eligible_turns"],
                b_stats["db_size_kb"],
            )
        except Exception as exc:
            biometrics_store = None
            logger.warning(
                "Vocal biometrics store unavailable at %s (%s); continuing without biometric logging.",
                cfg.biometrics.db_path,
                exc,
            )
    else:
        logger.info("Vocal biometrics logging disabled via config.toml.")

    if cfg.memory.enabled:
        try:
            memory_store = MemoryStore(cfg.memory.db_path)
            refresh_profile_cache()
            m_stats = memory_store.get_stats(max_chars=cfg.memory.profile_max_chars)
            logger.info(
                "Persistent memory store ready at %s (entries=%d, rendered=%d/%dch, ~%dtok)",
                m_stats["db_path"],
                m_stats["total_entries"],
                m_stats["rendered_chars"],
                m_stats["max_chars"],
                m_stats["approx_tokens"],
            )
        except Exception as exc:
            memory_store = None
            refresh_profile_cache()
            logger.warning(
                "Persistent memory store unavailable at %s (%s); continuing without persistent memory.",
                cfg.memory.db_path,
                exc,
            )
    else:
        logger.info("Persistent memory disabled via config.toml.")

    if cfg.vault.enabled:
        try:
            vault_store = VaultStore(cfg.vault.db_path)
            if cfg.vault.semantic_enabled:
                vault_embedder = LocalCpuEmbedder(
                    model_path=cfg.vault.embed_model_path,
                    model_id=cfg.vault.embed_model_id,
                    dtype=cfg.vault.embed_dtype,
                )
                vault_store.attach_embedder(
                    vault_embedder,
                    rrf_k=cfg.vault.hybrid_rrf_k,
                    candidate_k=cfg.vault.semantic_candidate_k,
                )
            v_stats = vault_store.get_stats(
                embed_model_id=cfg.vault.embed_model_id if cfg.vault.semantic_enabled else None
            )
            td = find_tessdata(cfg.vault.ocr_tessdata_dir)
            ocr_langs = available_ocr_languages(td)
            emb_tag = (
                f"cpu_embed={v_stats['embedded_chunks']}/{v_stats['total_chunks']}"
                if (vault_embedder is not None and vault_embedder.is_available_on_disk)
                else "cpu_embed=off"
            )
            logger.info(
                "Document vault ready at %s (root=%s, docs=%d, indexed=%d, chunks=%d, ocr=%d, vision=%d, asr=%d, cpu_ocr=%s, %s)",
                v_stats["db_path"],
                cfg.vault.docs_root,
                v_stats["total_documents"],
                v_stats["indexed"],
                v_stats["total_chunks"],
                v_stats["needs_ocr"],
                v_stats["needs_vision"],
                v_stats["needs_asr"],
                "+".join(ocr_langs) if ocr_langs else "no-tessdata",
                emb_tag,
            )
        except Exception as exc:
            vault_store = None
            vault_embedder = None
            logger.warning(
                "Document vault unavailable at %s (%s); continuing without local RAG.",
                cfg.vault.db_path,
                exc,
            )
    else:
        logger.info("Document vault disabled via config.toml.")

    engine.load()
    await reasoner.start()
    health = await reasoner.check_health()
    logger.info("Reasoner health at %s: %s", cfg.reasoner.base_url, health)

    if _vault_active() and cfg.vault.enrich_auto_start:
        _enrich_stop_event.clear()
        _enrich_task = asyncio.create_task(_run_vault_enrichment_worker(kind="all", collection=None, limit=0))
        logger.info("Vault background enrichment auto-started (config.vault.enrich_auto_start=true).")

    try:
        yield
    finally:
        _enrich_stop_event.set()
        if _enrich_task is not None and not _enrich_task.done():
            _enrich_task.cancel()
        if vault_embedder is not None:
            vault_embedder.unload()
        if vault_store is not None:
            vault_store.clear_vec_cache()
        await reasoner.close()
        engine.shutdown()


app = FastAPI(title="LFM3 Cognitive Shunt Bridge", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def serve_home():
    if cfg.index_file.exists():
        return FileResponse(cfg.index_file, media_type="text/html")
    return JSONResponse({"status": "error", "message": "index.html not found"}, status_code=404)


@app.get("/favicon.ico")
async def favicon():
    return Response(status_code=204)


@app.get("/health")
async def health_check():
    vram = engine.vram_stats()
    rsn = await reasoner.check_health()
    bio_info: Dict[str, Any] = {"enabled": False}
    if cfg.biometrics.enabled and biometrics_store is not None:
        try:
            bio_info = {"enabled": True, **biometrics_store.get_db_stats()}
        except Exception as exc:
            bio_info = {"enabled": True, "error": str(exc)}

    active_schemas = get_tool_schemas(
        include_memory_write=_memory_tool_writes_active(),
        include_vault=_vault_active(),
    )
    return JSONResponse({
        "status": "ok",
        "lfm3": {
            "device": vram.device,
            "vram_allocated_gb": vram.vram_allocated_gb,
            "vram_reserved_gb": vram.vram_reserved_gb,
            "cooperative_cancel": vram.supports_stopping_criteria,
        },
        "reasoner": rsn,
        "modes": list(cfg.reasoner.modes.keys()),
        "default_mode": cfg.reasoner.default_mode,
        "lenses": list(cfg.reasoner.lenses.keys()),
        "default_lens": cfg.reasoner.default_lens,
        "supports_thinking": cfg.reasoner.supports_thinking,
        "tools_enabled": cfg.reasoner.tools_enabled,
        "registered_tools": [t["function"]["name"] for t in active_schemas],
        "biometrics": bio_info,
        "memory": get_memory_stats_safe(),
        "vault": get_vault_stats_safe(),
    })


@app.get("/api/memory/profile")
async def api_list_memory_profile():
    if not _memory_active():
        return JSONResponse({
            "enabled": False,
            "allow_tool_writes": False,
            "categories": list(PROFILE_CATEGORIES),
            "entries": [],
            "stats": get_memory_stats_safe(),
        })
    assert memory_store is not None
    entries = await asyncio.to_thread(memory_store.list_profile)
    stats = await asyncio.to_thread(get_memory_stats_safe)
    return JSONResponse({
        "enabled": True,
        "allow_tool_writes": cfg.memory.allow_tool_writes,
        "categories": list(PROFILE_CATEGORIES),
        "entries": entries,
        "stats": stats,
    })


@app.post("/api/memory/profile")
async def api_upsert_memory_profile(payload: Dict[str, Any]):
    if not _memory_active():
        return JSONResponse({"ok": False, "error": "Persistent memory is disabled."}, status_code=503)
    assert memory_store is not None

    category = str(payload.get("category", "general")).strip()
    fact_key = str(payload.get("fact_key", "")).strip()
    fact_value = str(payload.get("fact_value", "")).strip()
    source = str(payload.get("source", "manual")).strip() or "manual"

    try:
        res = await asyncio.to_thread(
            memory_store.upsert_profile, category, fact_key, fact_value, source
        )
        await asyncio.to_thread(refresh_profile_cache)
        entries = await asyncio.to_thread(memory_store.list_profile)
        stats = await asyncio.to_thread(get_memory_stats_safe)
        return JSONResponse({"ok": True, "result": res, "entries": entries, "stats": stats})
    except ValueError as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)
    except Exception as exc:
        logger.error("Memory upsert error: %s", exc, exc_info=True)
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)


@app.delete("/api/memory/profile/{entry_id}")
async def api_delete_memory_profile(entry_id: int):
    if not _memory_active():
        return JSONResponse({"ok": False, "error": "Persistent memory is disabled."}, status_code=503)
    assert memory_store is not None

    try:
        res = await asyncio.to_thread(memory_store.delete_profile, entry_id=entry_id)
        await asyncio.to_thread(refresh_profile_cache)
        entries = await asyncio.to_thread(memory_store.list_profile)
        stats = await asyncio.to_thread(get_memory_stats_safe)
        return JSONResponse({"ok": bool(res.get("deleted")), "result": res, "entries": entries, "stats": stats})
    except Exception as exc:
        logger.error("Memory delete error: %s", exc, exc_info=True)
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)


@app.post("/api/memory/profile/batch")
async def api_batch_memory_profile(payload: Dict[str, Any]):
    if not _memory_active():
        return JSONResponse({"ok": False, "error": "Persistent memory is disabled."}, status_code=503)
    assert memory_store is not None

    ops = payload.get("operations")
    if not isinstance(ops, list):
        return JSONResponse({"ok": False, "error": "Field 'operations' must be a list."}, status_code=400)
    source = str(payload.get("source", "distill")).strip() or "distill"

    try:
        batch_res = await asyncio.to_thread(memory_store.apply_batch, ops, source)
        await asyncio.to_thread(refresh_profile_cache)
        entries = await asyncio.to_thread(memory_store.list_profile)
        stats = await asyncio.to_thread(get_memory_stats_safe)
        logger.info(
            "Memory batch applied (source=%s): inserted=%d updated=%d deleted=%d errors=%d",
            source,
            batch_res["inserted"],
            batch_res["updated"],
            batch_res["deleted"],
            len(batch_res["errors"]),
        )
        return JSONResponse({"ok": True, "batch": batch_res, "entries": entries, "stats": stats})
    except Exception as exc:
        logger.error("Memory batch error: %s", exc, exc_info=True)
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)


@app.get("/api/vault/overview")
async def api_vault_overview():
    if not _vault_active():
        return JSONResponse({
            "enabled": False,
            "docs_root": cfg.vault.docs_root,
            "reindexing": False,
            "stats": get_vault_stats_safe(),
            "collections": [],
        })
    assert vault_store is not None
    stats = await asyncio.to_thread(get_vault_stats_safe)
    collections = await asyncio.to_thread(vault_store.list_collections)
    return JSONResponse({
        "enabled": True,
        "docs_root": cfg.vault.docs_root,
        "reindexing": _vault_reindex_lock.locked(),
        "stats": stats,
        "collections": collections,
    })


@app.get("/api/vault/documents")
async def api_vault_documents(
    collection: Optional[str] = None,
    parse_status: Optional[str] = None,
    limit: int = 120,
    media_type: Optional[str] = None,
):
    if not _vault_active():
        return JSONResponse({"enabled": False, "documents": []})
    assert vault_store is not None
    docs = await asyncio.to_thread(
        vault_store.list_documents,
        collection,
        parse_status,
        limit,
        None,
        media_type,
    )
    return JSONResponse({"enabled": True, "documents": docs})


@app.get("/api/vault/search")
async def api_vault_search(
    q: str = "",
    collection: Optional[str] = None,
    limit: int = 12,
    media_type: Optional[str] = None,
):
    if not _vault_active():
        return JSONResponse({"enabled": False, "hits": [], "hit_count": 0})
    assert vault_store is not None
    res = await asyncio.to_thread(
        vault_store.search,
        q,
        collection,
        None,
        limit,
        True,
        media_type,
    )
    return JSONResponse({"enabled": True, **res})


_VAULT_THUMB_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif"}
_VAULT_MIME_MAP = {".mp4": "video/mp4", ".mov": "video/quicktime", ".webm": "video/webm", ".m4v": "video/mp4", ".pdf": "application/pdf", ".html": "text/html; charset=utf-8", ".htm": "text/html; charset=utf-8", ".webp": "image/webp", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".gif": "image/gif"}

def _vault_resolve_file(doc: Dict[str, Any]) -> Optional[Path]:
    try:
        root, fp = Path(cfg.vault.docs_root).resolve(), Path(str(doc.get("abs_path") or "")).resolve()
        return fp if (fp.is_file() and fp.is_relative_to(root)) else None
    except Exception:
        return None

def _render_vault_thumb_sync(fpath: Path, max_px: int = 420) -> bytes:
    with Image.open(fpath) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode not in ("RGB", "L"): im = im.convert("RGB")
        im.thumbnail((max_px, max_px))
        buf = io.BytesIO(); im.save(buf, format="JPEG", quality=82, optimize=True)
        return buf.getvalue()

@app.get("/api/vault/file/{doc_id}")
async def api_vault_file(doc_id: int, thumb: int = 0, download: int = 0):
    if not _vault_active(): return JSONResponse({"error": "Vault disabled"}, status_code=503)
    assert vault_store is not None
    doc = await asyncio.to_thread(vault_store.get_document_by_id, int(doc_id))
    fpath = _vault_resolve_file(doc) if doc else None
    if fpath is None: return JSONResponse({"error": "File unavailable"}, status_code=404)
    ext = fpath.suffix.lower()
    if thumb and ext in _VAULT_THUMB_EXTS:
        try:
            jpg = await asyncio.to_thread(_render_vault_thumb_sync, fpath)
            return Response(content=jpg, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})
        except Exception as exc:
            logger.warning("Thumb failed for doc_id=%d: %s", doc_id, exc)
    if download: return FileResponse(fpath, filename=fpath.name)
    mime = _VAULT_MIME_MAP.get(ext) or mimetypes.guess_type(str(fpath))[0] or "application/octet-stream"
    hdrs = {"Cache-Control": "private, max-age=600"}
    if ext in (".html", ".htm", ".xhtml"): hdrs["Content-Security-Policy"] = "sandbox"
    return FileResponse(fpath, media_type=mime, headers=hdrs)


_DOC_NOISE = ("Root Entry", "WordDocument", "SummaryInformation", "CompObj", "MSWordDoc", "Normal.dot", "Times New Roman", "Microsoft Word")

def _strip_rtf(s: str) -> str:
    out, i, n, skip_d, d = [], 0, len(s), None, 0
    hdr_re = re.compile(r"\{\\(?:[*]|(?:fonttbl|colortbl|stylesheet|info|pict|object|listtable|listoverridetable|revtbl|rsidtbl|generator|themedata|colorschememapping)\b)")
    tok_re = re.compile(r"\\(?:par|line)\b ?|\\[a-zA-Z]+-?\d* ?|\\'[0-9a-fA-F]{2}|\\.")
    while i < n:
        ch = s[i]
        if ch == "{":
            d += 1
            if skip_d is None and hdr_re.match(s, i): skip_d = d
            i += 1
        elif ch == "}":
            if skip_d is not None and d == skip_d: skip_d = None
            d = max(0, d - 1); i += 1
        elif skip_d is not None:
            i += 1
        elif ch == "\\":
            m = tok_re.match(s, i)
            tok = m.group(0) if m else "\\"
            if tok.startswith(("\\par", "\\line")): out.append("\n")
            elif tok.startswith("\\'") and len(tok) == 4:
                try: out.append(bytes([int(tok[2:], 16)]).decode("cp1252", errors="ignore"))
                except Exception: pass
            elif tok in ("\\\\", "\\{", "\\}"): out.append(tok[1])
            i += len(tok)
        else:
            out.append(ch); i += 1
    return re.sub(r"\n{3,}", "\n\n", "".join(out)).strip()

def _extract_legacy_doc_text(fpath: Path, max_chars: int = 24000) -> str:
    data = fpath.read_bytes()[:4_000_000]
    if data.lstrip().startswith(b"{\\rtf"):
        return _strip_rtf(data.decode("cp1252", errors="ignore"))[:max_chars]
    runs = [m.decode("utf-16le", errors="ignore") for m in re.findall(rb"(?:[\x20-\x7e\r\n\t]\x00){8,}", data)]
    if sum(len(r) for r in runs) < 120:
        runs = [m.decode("cp1252", errors="ignore") for m in re.findall(rb"[\x20-\x7e\r\n\t]{16,}", data)]
    clean = [r.strip() for r in runs if len(r.strip()) >= 8 and not any(k in r for k in _DOC_NOISE)]
    return "\n\n".join(clean)[:max_chars]

@app.get("/api/vault/preview/{doc_id}")
async def api_vault_preview(doc_id: int):
    if not _vault_active(): return JSONResponse({"ok": False, "error": "Vault disabled"}, status_code=503)
    assert vault_store is not None
    doc = await asyncio.to_thread(vault_store.get_document_by_id, int(doc_id))
    if not doc: return JSONResponse({"ok": False, "error": "Not found"}, status_code=404)
    def _load():
        with vault_store._connect() as con:
            rows = con.execute("SELECT content FROM chunks WHERE doc_id = ? ORDER BY chunk_index ASC LIMIT 40", (int(doc_id),)).fetchall()
        text = "\n\n".join(str(r["content"] or "") for r in rows).strip()
        src = "chunks" if text else "none"
        ext = str(doc.get("ext") or "").lower()
        if not text and ext == ".doc":
            fp = _vault_resolve_file(doc)
            if fp is not None:
                text = _extract_legacy_doc_text(fp)
                if text: src = "legacy_doc"
        return text[:32000], src, len(rows)
    text, src, n_chunks = await asyncio.to_thread(_load)
    return JSONResponse({"ok": True, "doc": {k: doc.get(k) for k in ("doc_id", "collection", "rel_path", "title", "ext", "page_count", "chunk_count", "parse_status", "source_type")}, "text": text, "text_source": src, "chunks_loaded": n_chunks})


@app.post("/api/vault/reindex")
async def api_vault_reindex(payload: Optional[Dict[str, Any]] = None):
    if not _vault_active():
        return JSONResponse({"ok": False, "error": "Document vault is disabled."}, status_code=503)
    if _vault_reindex_lock.locked():
        return JSONResponse({"ok": False, "error": "Vault re-index already in progress."}, status_code=409)

    assert vault_store is not None
    body = payload or {}
    col_filter = str(body.get("collection") or "").strip() or None
    force = bool(body.get("force", False))

    async with _vault_reindex_lock:
        try:
            summary = await asyncio.to_thread(
                vault_store.scan_directory,
                cfg.vault.docs_root,
                col_filter,
                cfg.vault.chunk_chars,
                cfg.vault.chunk_overlap,
                cfg.vault.ocr_min_chars_per_page,
                cfg.vault.ocr_min_readable_ratio,
                force,
            )
            stats = await asyncio.to_thread(get_vault_stats_safe)
            collections = await asyncio.to_thread(vault_store.list_collections)
            logger.info(
                "Vault re-index complete in %.0fms (scanned=%d moved=%d updated=%d indexed=%d ocr=%d vision=%d asr=%d removed=%d)",
                summary["elapsed_ms"],
                summary["scanned"],
                summary.get("moved", 0),
                summary["updated"],
                summary["indexed"],
                summary["needs_ocr"],
                summary["needs_vision"],
                summary["needs_asr"],
                summary["removed"],
            )
            return JSONResponse({
                "ok": True,
                "summary": summary,
                "stats": stats,
                "collections": collections,
            })
        except Exception as exc:
            logger.error("Vault re-index error: %s", exc, exc_info=True)
            return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)


async def _wait_for_live_idle(stop_ev: threading.Event) -> bool:
    """Pause background enrichment immediately whenever any live voice/desk turn is active."""
    while _active_live_turns > 0:
        if stop_ev.is_set():
            return False
        _enrich_state["yielded_to_live"] = True
        await asyncio.sleep(0.30)
    if _enrich_state.get("yielded_to_live"):
        for _ in range(3):
            if stop_ev.is_set() or _active_live_turns > 0:
                break
            await asyncio.sleep(0.30)
        if _active_live_turns > 0:
            return await _wait_for_live_idle(stop_ev)
        _enrich_state["yielded_to_live"] = False
    return not stop_ev.is_set()


def _wait_for_live_idle_sync(stop_ev: threading.Event) -> bool:
    """Thread-safe yield hook used between CPU OCR pages so live turns stay jitter-free."""
    while _active_live_turns > 0:
        if stop_ev.is_set():
            return False
        _enrich_state["yielded_to_live"] = True
        time.sleep(0.25)
    if _enrich_state.get("yielded_to_live"):
        for _ in range(2):
            if stop_ev.is_set() or _active_live_turns > 0:
                break
            time.sleep(0.25)
        if _active_live_turns > 0:
            return _wait_for_live_idle_sync(stop_ev)
        _enrich_state["yielded_to_live"] = False
    return not stop_ev.is_set()


def _pack_transcript_chunks(
    lines: list[Tuple[float, float, str]],
    rel_path: str,
    collection: str,
    chunk_chars: int = 1400,
) -> list[Dict[str, Any]]:
    chunks: list[Dict[str, Any]] = []
    buf: list[str] = []
    buf_len = 0
    seg_start = lines[0][0]
    seg_end = lines[0][1]

    def _flush() -> None:
        if not buf:
            return
        sec = f"{format_ts(seg_start)}-{format_ts(seg_end)}"
        header = f"[Audio Transcript | {collection}/{rel_path} | {sec}]\n"
        content = header + "\n".join(buf)
        chunks.append({
            "section": sec,
            "page_start": 0,
            "page_end": 0,
            "content": content,
        })

    for st_s, en_s, text in lines:
        entry = f"[{format_ts(st_s)}] {text}"
        if buf and (buf_len + len(entry) + 1) > chunk_chars:
            _flush()
            buf = []
            buf_len = 0
            seg_start = st_s
        if not buf:
            seg_start = st_s
        seg_end = en_s
        buf.append(entry)
        buf_len += len(entry) + 1

    _flush()
    return chunks


async def _run_cpu_embed_worker(
    collection: Optional[str] = None,
    limit: int = 0,
) -> None:
    """
    100% CPU-only continuous semantic embedding backfill (0 MB GPU VRAM).
    Embeds unembedded chunks in batches of cfg.vault.embed_batch_size, checkpoints
    each batch to SQLite, and yields immediately to live voice/desk turns.
    """
    assert vault_store is not None
    stop_ev = _enrich_stop_event
    stop_ev.clear()

    if vault_embedder is None or not vault_embedder.is_available_on_disk:
        _enrich_state.update({
            "running": False,
            "lane": "idle",
            "last_message": f"Offline embedding model not found at {cfg.vault.embed_model_path}.",
            "finished_at": time.strftime("%H:%M:%S"),
        })
        return

    model_id = vault_embedder.model_id
    batch_size = cfg.vault.embed_batch_size
    initial_remaining = await asyncio.to_thread(vault_store.count_unembedded_chunks, model_id, collection)
    target_total = min(initial_remaining, limit) if limit > 0 else initial_remaining

    _enrich_state.update({
        "running": True,
        "yielded_to_live": False,
        "kind": "embed",
        "lane": "cpu_embed",
        "collection": collection,
        "processed": 0,
        "remaining": initial_remaining,
        "total": target_total,
        "succeeded": 0,
        "skipped": 0,
        "errors": 0,
        "current_file": "Loading CPU embedding model...",
        "last_message": f"Starting CPU embedding backfill ({initial_remaining} chunks queued)...",
        "started_at": time.strftime("%H:%M:%S"),
        "finished_at": None,
    })

    if initial_remaining == 0:
        _enrich_state.update({
            "running": False,
            "lane": "idle",
            "current_file": "",
            "last_message": "All matching chunks are already embedded.",
            "finished_at": time.strftime("%H:%M:%S"),
        })
        return

    loaded = await asyncio.to_thread(vault_embedder.ensure_loaded)
    if not loaded:
        _enrich_state.update({
            "running": False,
            "lane": "idle",
            "current_file": "",
            "last_message": vault_embedder.load_error or "Could not load CPU embedding model.",
            "finished_at": time.strftime("%H:%M:%S"),
        })
        return

    logger.info(
        "Vault CPU embedding backfill started (model=%s, collection=%s, queued=%d chunks, batch=%d, 0 VRAM)",
        model_id, collection or "all", initial_remaining, batch_size,
    )
    t_run_start = time.perf_counter()

    try:
        while not stop_ev.is_set():
            if limit > 0 and _enrich_state["processed"] >= limit:
                break
            if not await _wait_for_live_idle(stop_ev):
                break

            fetch_n = batch_size if limit <= 0 else min(batch_size, limit - _enrich_state["processed"])
            batch = await asyncio.to_thread(vault_store.get_unembedded_chunks, model_id, collection, fetch_n)
            if not batch:
                break

            sample_path = str(batch[-1]["rel_path"])
            elapsed_run = max(0.01, time.perf_counter() - t_run_start)
            rate = _enrich_state["processed"] / elapsed_run if _enrich_state["processed"] > 0 else 0.0
            rate_str = f" ({rate:.1f} ch/s)" if rate > 0 else ""
            _enrich_state["current_file"] = f"{sample_path}{rate_str}"

            try:
                texts = [str(b["content"] or "") for b in batch]
                vecs = await asyncio.to_thread(vault_embedder.embed_passages, texts, batch_size)
                if vecs is None or vecs.shape[0] != len(batch):
                    _enrich_state["errors"] += len(batch)
                    _enrich_state["last_message"] = "Embedding batch returned empty output."
                    break

                q_i8, scales = quantize_unit_vectors_int8(vecs)
                dim = int(q_i8.shape[1])
                rows = [
                    (int(batch[i]["chunk_id"]), model_id, dim, float(scales[i]), q_i8[i].tobytes())
                    for i in range(len(batch))
                ]
                saved = await asyncio.to_thread(vault_store.save_chunk_embeddings, rows)
                _enrich_state["processed"] += saved
                _enrich_state["succeeded"] += saved
                _enrich_state["remaining"] = max(0, _enrich_state["remaining"] - saved)
                _enrich_state["last_message"] = f"Embedded {_enrich_state['succeeded']} chunks ({sample_path})"
            except Exception as batch_exc:
                _enrich_state["errors"] += 1
                _enrich_state["last_message"] = f"Embed batch error: {batch_exc}"
                logger.warning("Vault CPU embed batch error: %s", batch_exc)
                break

    except asyncio.CancelledError:
        _enrich_state["last_message"] = "CPU embedding backfill cancelled."
    finally:
        was_stopped = stop_ev.is_set()
        rem_final = await asyncio.to_thread(vault_store.count_unembedded_chunks, model_id, collection)
        elapsed_s = max(0.1, time.perf_counter() - t_run_start)
        avg_rate = _enrich_state["succeeded"] / elapsed_s
        _enrich_state["running"] = False
        _enrich_state["lane"] = "idle"
        _enrich_state["yielded_to_live"] = False
        _enrich_state["current_file"] = ""
        _enrich_state["remaining"] = rem_final
        _enrich_state["finished_at"] = time.strftime("%H:%M:%S")
        if was_stopped:
            _enrich_state["last_message"] = (
                f"Paused CPU Embed ({_enrich_state['succeeded']} chunks @ {avg_rate:.1f}/s, {rem_final} left)."
            )
        else:
            _enrich_state["last_message"] = (
                f"CPU Embed done: {_enrich_state['succeeded']} chunks @ {avg_rate:.1f}/s ({rem_final} left)."
            )
        logger.info("Vault CPU embedding worker finished: %s", _enrich_state["last_message"])


async def _run_vault_enrichment_worker(
    kind: str = "all",
    collection: Optional[str] = None,
    limit: int = 0,
) -> None:
    """
    Continuous, live-turn-yielding background enrichment worker:
      - kind == 'embed': 100% CPU semantic embedding backfill (0 VRAM)
      - kind in ('all', 'ocr', 'media', 'asr', 'vision'):
          CPU OCR (0 VRAM, smallest PDFs first) -> ASR -> Vision
      - limit == 0: drains the entire matching queue continuously until empty or stopped
    """
    if kind == "embed":
        await _run_cpu_embed_worker(collection=collection, limit=limit)
        return

    assert vault_store is not None
    stop_ev = _enrich_stop_event
    stop_ev.clear()

    initial_remaining = await asyncio.to_thread(vault_store.count_enrichment_queue, kind, collection)
    target_total = min(initial_remaining, limit) if limit > 0 else initial_remaining

    _enrich_state.update({
        "running": True,
        "yielded_to_live": False,
        "kind": kind,
        "lane": "starting",
        "collection": collection,
        "processed": 0,
        "remaining": initial_remaining,
        "total": target_total,
        "succeeded": 0,
        "skipped": 0,
        "errors": 0,
        "current_file": "",
        "last_message": f"Starting background worker ({initial_remaining} queued)...",
        "started_at": time.strftime("%H:%M:%S"),
        "finished_at": None,
    })

    if initial_remaining == 0:
        _enrich_state.update({
            "running": False,
            "lane": "idle",
            "last_message": "Queue is empty — nothing to enrich.",
            "finished_at": time.strftime("%H:%M:%S"),
        })
        return

    logger.info(
        "Vault background worker started (kind=%s, collection=%s, queued=%d, limit=%s)",
        kind, collection or "all", initial_remaining, "continuous" if limit <= 0 else limit,
    )

    deferred_ids: set[int] = set()
    tessdata_dir = find_tessdata(cfg.vault.ocr_tessdata_dir)
    if kind in ("all", "ocr") and not tessdata_dir:
        logger.warning(
            "CPU OCR tessdata not found in %s; OCR items will be deferred until eng.traineddata is placed there.",
            cfg.vault.ocr_tessdata_dir,
        )

    try:
        while not stop_ev.is_set():
            if limit > 0 and _enrich_state["processed"] >= limit:
                break
            if not await _wait_for_live_idle(stop_ev):
                break

            fetch_n = min(500, len(deferred_ids) + 12)
            batch = await asyncio.to_thread(vault_store.get_enrichment_queue, kind, collection, fetch_n)
            next_doc = next((d for d in batch if int(d["doc_id"]) not in deferred_ids), None)
            if next_doc is None:
                break

            doc_id = int(next_doc["doc_id"])
            rel_path = str(next_doc["rel_path"])
            col = str(next_doc["collection"])
            status = str(next_doc["parse_status"])
            fpath = Path(next_doc["abs_path"])
            _enrich_state["current_file"] = rel_path

            if not fpath.exists():
                await asyncio.to_thread(
                    vault_store.mark_document_metadata_only,
                    doc_id,
                    "File missing on disk during enrichment.",
                    "Missing File",
                )
                _enrich_state["skipped"] += 1
                _enrich_state["processed"] += 1
                _enrich_state["last_message"] = f"Archived missing file: {rel_path}"
                continue

            try:
                if status == "needs_ocr":
                    _enrich_state["lane"] = "cpu_ocr"
                    if not tessdata_dir:
                        deferred_ids.add(doc_id)
                        _enrich_state["last_message"] = (
                            f"Deferred OCR (no tessdata in {cfg.vault.ocr_tessdata_dir}): {rel_path}"
                        )
                        continue

                    lang = resolve_ocr_language(
                        collection=col,
                        rel_path=rel_path,
                        tessdata_dir=tessdata_dir,
                        default_lang=cfg.vault.ocr_default_lang,
                        multilang_lang=cfg.vault.ocr_multilang_lang,
                        multilang_collections=cfg.vault.ocr_multilang_collections,
                    )

                    def _on_ocr_page(done_p: int, tot_p: int, _rp: str = rel_path, _lg: str = lang) -> None:
                        _enrich_state["current_file"] = f"{_rp} (CPU OCR p.{done_p}/{tot_p}, {_lg})"

                    _enrich_state["current_file"] = f"{rel_path} (CPU OCR 0/{next_doc.get('page_count', 0)}, {lang})"
                    ocr_res = await asyncio.to_thread(
                        ocr_pdf_cpu,
                        fpath,
                        tessdata_dir,
                        lang,
                        cfg.vault.ocr_dpi,
                        stop_ev,
                        _on_ocr_page,
                        lambda: _wait_for_live_idle_sync(stop_ev),
                    )
                    if ocr_res.get("aborted") or stop_ev.is_set():
                        break
                    if not ocr_res.get("ok"):
                        deferred_ids.add(doc_id)
                        _enrich_state["errors"] += 1
                        _enrich_state["last_message"] = f"OCR error on {rel_path}: {ocr_res.get('error', 'unknown')}"
                        logger.warning("Vault CPU OCR error on %s: %s", rel_path, ocr_res.get("error"))
                    else:
                        note = (
                            f"CPU OCR ({ocr_res['language']}): {ocr_res['ocr_pages']} OCR'd, "
                            f"{ocr_res['native_pages']} native / {ocr_res['total_pages']} pages "
                            f"in {ocr_res['elapsed_s']}s."
                        )
                        saved_chunks = await asyncio.to_thread(
                            vault_store.save_ocr_segments,
                            doc_id,
                            ocr_res["segments"],
                            note,
                            cfg.vault.chunk_chars,
                            cfg.vault.chunk_overlap,
                        )
                        if saved_chunks > 0:
                            _enrich_state["succeeded"] += 1
                            _enrich_state["last_message"] = (
                                f"OCR indexed {rel_path} ({ocr_res['total_pages']}p, {saved_chunks} chunks, {ocr_res['elapsed_s']}s)"
                            )
                            logger.info(
                                "Vault CPU OCR enriched %s (%dp, %s, %d chunks in %.1fs)",
                                rel_path, ocr_res["total_pages"], ocr_res["language"], saved_chunks, ocr_res["elapsed_s"],
                            )
                        else:
                            _enrich_state["skipped"] += 1
                            _enrich_state["last_message"] = f"No legible OCR text (archived): {rel_path}"
                            logger.info("Vault CPU OCR found no legible text in %s; archived as metadata_only.", rel_path)

                elif status == "needs_asr":
                    _enrich_state["lane"] = "gpu_asr"
                    segs, err = await asyncio.to_thread(
                        load_audio_chunks_16k,
                        fpath,
                        cfg.audio.asr_sample_rate,
                    )
                    if err:
                        if is_permanent_audio_skip(err):
                            await asyncio.to_thread(
                                vault_store.mark_document_metadata_only,
                                doc_id,
                                f"ASR skipped (no speech/audio): {err}",
                                "Media (no audible speech)",
                            )
                            _enrich_state["skipped"] += 1
                            _enrich_state["last_message"] = f"Archived silent/no-audio media: {rel_path}"
                            logger.info("Vault ASR archived %s -> metadata_only (%s)", rel_path, err)
                        else:
                            deferred_ids.add(doc_id)
                            _enrich_state["skipped"] += 1
                            _enrich_state["last_message"] = f"Deferred {rel_path}: {err}"
                            logger.info("Vault ASR deferred %s: %s", rel_path, err)
                    else:
                        transcript_lines: list[Tuple[float, float, str]] = []
                        total_asr_ms = 0.0
                        aborted_mid = False
                        for seg_i, (st_s, en_s, wav_16k) in enumerate(segs, start=1):
                            if not await _wait_for_live_idle(stop_ev):
                                aborted_mid = True
                                break
                            _enrich_state["current_file"] = f"{rel_path} (ASR seg {seg_i}/{len(segs)})"
                            seg_text, asr_ms = await engine.transcribe(wav_16k, stop_ev)
                            total_asr_ms += asr_ms
                            if stop_ev.is_set():
                                aborted_mid = True
                                break
                            cleaned_seg = (seg_text or "").strip()
                            if cleaned_seg and not is_meaningless_transcript(cleaned_seg):
                                transcript_lines.append((st_s, en_s, cleaned_seg))
                        await engine.empty_cache()

                        if aborted_mid:
                            break
                        if not transcript_lines:
                            await asyncio.to_thread(
                                vault_store.mark_document_metadata_only,
                                doc_id,
                                f"LFM3 ASR scanned {len(segs)} segment(s); no intelligible speech found.",
                                "Media (no intelligible speech)",
                            )
                            _enrich_state["skipped"] += 1
                            _enrich_state["last_message"] = f"No speech transcribed (archived): {rel_path}"
                            logger.info("Vault ASR archived %s -> metadata_only (no intelligible speech).", rel_path)
                        else:
                            chunks = _pack_transcript_chunks(
                                transcript_lines,
                                rel_path=rel_path,
                                collection=col,
                                chunk_chars=cfg.vault.chunk_chars,
                            )
                            await asyncio.to_thread(
                                vault_store.save_enriched_chunks,
                                doc_id,
                                chunks,
                                "asr_transcript",
                                f"Transcribed via LFM3-Omni ASR ({len(transcript_lines)}/{len(segs)} segments, {total_asr_ms/1000.0:.1f}s).",
                                "indexed",
                            )
                            _enrich_state["succeeded"] += 1
                            _enrich_state["last_message"] = (
                                f"Transcribed {rel_path} ({len(transcript_lines)} segs, {total_asr_ms/1000.0:.1f}s)"
                            )
                            logger.info(
                                "Vault ASR enriched %s (%d segs in %.1fs)",
                                rel_path, len(transcript_lines), total_asr_ms / 1000.0,
                            )

                elif status == "needs_vision":
                    _enrich_state["lane"] = "gpu_vision"
                    pil_img, meta = await asyncio.to_thread(
                        load_image_for_lfm3, fpath, cfg.vault.vision_archival_max_dim
                    )
                    if not await _wait_for_live_idle(stop_ev):
                        break
                    obs, vis_ms = await engine.inspect_scene(
                        pil_img,
                        VISION_CATALOG_PROMPT,
                        stop_ev,
                        system_prompt=VISION_ARCHIVAL_SYSTEM_PROMPT,
                        max_new_tokens=cfg.vault.vision_archival_max_tokens,
                    )
                    await engine.empty_cache()
                    if stop_ev.is_set():
                        break

                    if not obs or not obs.strip():
                        await asyncio.to_thread(
                            vault_store.mark_document_metadata_only,
                            doc_id,
                            "LFM3 vision returned empty description.",
                            "Image (no caption)",
                        )
                        _enrich_state["skipped"] += 1
                        _enrich_state["last_message"] = f"Empty vision output (archived): {rel_path}"
                    else:
                        meta_bits = [f"File: {rel_path}", f"Collection: {col}"]
                        if meta.get("exif_date"):
                            meta_bits.append(f"Date: {meta['exif_date']}")
                        if meta.get("camera"):
                            meta_bits.append(f"Camera: {meta['camera']}")
                        if meta.get("width") and meta.get("height"):
                            meta_bits.append(f"Resolution: {meta['width']}x{meta['height']}")
                        content = (
                            f"[Image Archival Caption | {' | '.join(meta_bits)}]\n"
                            f"{obs.strip()}"
                        )
                        await asyncio.to_thread(
                            vault_store.save_enriched_chunks,
                            doc_id,
                            [{"section": "LFM3 Vision", "content": content}],
                            "vlm_caption",
                            f"Enriched via LFM3-Omni archival vision ({vis_ms:.0f}ms).",
                            "indexed",
                        )
                        _enrich_state["succeeded"] += 1
                        _enrich_state["last_message"] = f"Captioned {rel_path} ({vis_ms:.0f}ms)"
                        logger.info("Vault Vision enriched %s in %.0fms", rel_path, vis_ms)

            except Exception as item_exc:
                deferred_ids.add(doc_id)
                _enrich_state["errors"] += 1
                _enrich_state["last_message"] = f"Error on {rel_path}: {item_exc}"
                logger.warning("Vault enrichment error on %s: %s", rel_path, item_exc)

            _enrich_state["processed"] += 1
            rem_now = await asyncio.to_thread(vault_store.count_enrichment_queue, kind, collection)
            _enrich_state["remaining"] = rem_now
            if limit <= 0:
                _enrich_state["total"] = _enrich_state["processed"] + rem_now

    except asyncio.CancelledError:
        _enrich_state["last_message"] = "Background enrichment cancelled."
    finally:
        was_stopped = stop_ev.is_set()
        rem_final = await asyncio.to_thread(vault_store.count_enrichment_queue, kind, collection)
        _enrich_state["running"] = False
        _enrich_state["lane"] = "idle"
        _enrich_state["yielded_to_live"] = False
        _enrich_state["current_file"] = ""
        _enrich_state["remaining"] = rem_final
        _enrich_state["finished_at"] = time.strftime("%H:%M:%S")
        if was_stopped:
            _enrich_state["last_message"] = (
                f"Paused ({_enrich_state['succeeded']} enriched, {_enrich_state['skipped']} archived, {rem_final} remaining)."
            )
        else:
            _enrich_state["last_message"] = (
                f"Done: {_enrich_state['succeeded']} enriched, {_enrich_state['skipped']} archived, "
                f"{_enrich_state['errors']} errors ({rem_final} remaining)."
            )
        logger.info("Vault background worker finished: %s", _enrich_state["last_message"])


@app.get("/api/vault/enrich/status")
async def api_vault_enrich_status():
    td = find_tessdata(cfg.vault.ocr_tessdata_dir)
    return JSONResponse({
        "ok": True,
        "ffmpeg_available": bool(find_ffmpeg()),
        "tessdata_dir": td,
        "ocr_languages": available_ocr_languages(td),
        "embed_ready": bool(vault_embedder is not None and vault_embedder.is_available_on_disk),
        "embed_loaded": bool(vault_embedder is not None and vault_embedder.is_loaded),
        **_enrich_state,
    })


@app.post("/api/vault/enrich/start")
async def api_vault_enrich_start(payload: Optional[Dict[str, Any]] = None):
    global _enrich_task
    if not _vault_active():
        return JSONResponse({"ok": False, "error": "Document vault is disabled."}, status_code=503)
    if _enrich_task is not None and not _enrich_task.done():
        return JSONResponse({"ok": False, "error": "Enrichment worker already running.", **_enrich_state}, status_code=409)

    body = payload or {}
    kind = str(body.get("kind") or "all").strip().lower()
    if kind not in ("all", "ocr", "embed", "media", "vision", "asr"):
        kind = "all"
    col = str(body.get("collection") or "").strip() or None
    try:
        limit = max(0, min(500000, int(body.get("limit", 0))))
    except (TypeError, ValueError):
        limit = 0

    _enrich_stop_event.clear()
    _enrich_task = asyncio.create_task(_run_vault_enrichment_worker(kind=kind, collection=col, limit=limit))
    return JSONResponse({"ok": True, "started": True, "kind": kind, "collection": col, "limit": limit})


@app.post("/api/vault/enrich/stop")
async def api_vault_enrich_stop():
    _enrich_stop_event.set()
    return JSONResponse({"ok": True, "stopping": True})


@dataclass
class SessionState:
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    turn_id: int = 0
    reasoning_mode: str = field(default_factory=lambda: cfg.reasoner.default_mode)
    role_lens: str = field(default_factory=lambda: cfg.reasoner.default_lens)
    last_turn_lens: Optional[str] = None
    last_turn_custom_prompt: str = ""
    use_epistemic_base: bool = True
    use_core_profile: bool = True
    custom_lens_prompt: str = ""
    custom_lens_temperature: Optional[float] = None
    history: ConversationHistory = field(
        default_factory=lambda: ConversationHistory(max_tokens=cfg.reasoner.max_history_tokens)
    )
    accumulated_pcm: bytearray = field(default_factory=bytearray)
    active_task: Optional[asyncio.Task] = None
    active_abort: Optional[threading.Event] = None


@app.websocket("/ws/direct")
async def direct_stream_endpoint(client_ws: WebSocket):
    await client_ws.accept()
    session = SessionState()
    ws_send_lock = asyncio.Lock()
    loop = asyncio.get_running_loop()
    logger.info("Client connected to /ws/direct (session=%s)", session.session_id)

    async def send_json(payload: dict) -> None:
        async with ws_send_lock:
            await client_ws.send_text(json.dumps(payload))

    def build_session_info(cleared: bool = False) -> dict:
        payload = {
            "type": "session_info",
            "reasoning_mode": session.reasoning_mode,
            "available_modes": list(cfg.reasoner.modes.keys()),
            "role_lens": session.role_lens,
            "use_epistemic_base": session.use_epistemic_base,
            "use_core_profile": session.use_core_profile,
            "custom_lens_prompt": session.custom_lens_prompt,
            "custom_lens_temperature": session.custom_lens_temperature,
            "available_lenses": [
                {
                    "name": lens.name,
                    "label": lens.label,
                    "description": lens.description,
                }
                for lens in cfg.reasoner.lenses.values()
            ],
            "history_turns": session.history.turn_count,
            "max_history_tokens": cfg.reasoner.max_history_tokens,
            "tools_enabled": cfg.reasoner.tools_enabled,
            "supports_thinking": cfg.reasoner.supports_thinking,
            "biometrics_enabled": bool(cfg.biometrics.enabled and biometrics_store is not None),
            "memory_enabled": _memory_active(),
            "memory_stats": get_memory_stats_safe(),
            "vault_enabled": _vault_active(),
            "vault_stats": get_vault_stats_safe(),
        }
        if cleared:
            payload["cleared"] = True
        return payload

    def apply_session_overrides(data: dict, log_changes: bool = False) -> None:
        requested_mode = data.get("reasoning_mode")
        if requested_mode in cfg.reasoner.modes:
            if log_changes and requested_mode != session.reasoning_mode:
                logger.info("Reasoning mode switched to: %s", requested_mode)
            session.reasoning_mode = requested_mode
        requested_lens = data.get("role_lens")
        if requested_lens in cfg.reasoner.lenses:
            if log_changes and requested_lens != session.role_lens:
                logger.info("Role lens switched to: %s", requested_lens)
            session.role_lens = requested_lens
        if "use_epistemic_base" in data and isinstance(data["use_epistemic_base"], bool):
            if log_changes and data["use_epistemic_base"] != session.use_epistemic_base:
                logger.info("Epistemic base layer: %s", "ON" if data["use_epistemic_base"] else "OFF")
            session.use_epistemic_base = data["use_epistemic_base"]
        if "use_core_profile" in data and isinstance(data["use_core_profile"], bool):
            if log_changes and data["use_core_profile"] != session.use_core_profile:
                logger.info("Core profile layer: %s", "ON" if data["use_core_profile"] else "OFF (Guest/Sandbox)")
            session.use_core_profile = data["use_core_profile"]
        if "custom_lens_prompt" in data and isinstance(data["custom_lens_prompt"], str):
            session.custom_lens_prompt = data["custom_lens_prompt"].strip()[:2000]
        if "custom_lens_temperature" in data:
            raw_t = data["custom_lens_temperature"]
            if raw_t is None or raw_t == "":
                session.custom_lens_temperature = None
            else:
                try:
                    session.custom_lens_temperature = round(max(0.0, min(1.5, float(raw_t))), 2)
                except (TypeError, ValueError):
                    pass

    async def cancel_active_turn(reason: str) -> None:
        session.turn_id += 1
        if session.active_abort is not None:
            session.active_abort.set()
        task = session.active_task
        if task is not None and not task.done():
            logger.info("Cancelling active turn (%s)", reason)
            task.cancel()
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=0.05)
            except (asyncio.CancelledError, asyncio.TimeoutError, Exception):
                pass
        session.active_task = None
        session.active_abort = None

    async def run_turn(
        turn_id: int,
        raw_pcm: Optional[bytes],
        direct_text: Optional[str],
        image_b64: Optional[str],
        mode_name: str,
        lens_name: str,
        abort_event: threading.Event,
        speak_reply: bool = True,
    ) -> None:
        t_turn_start = time.perf_counter()
        is_voice_input = direct_text is None
        used_lfm3_cuda = False
        bio_metrics: Optional[Dict[str, Any]] = None
        memory_changed_in_turn = False

        resolved_mode, mode_cfg = reasoner.get_mode(mode_name)
        resolved_lens, lens_cfg = reasoner.get_lens(lens_name)
        use_epistemic_base = session.use_epistemic_base
        use_core_profile = session.use_core_profile
        custom_prompt = session.custom_lens_prompt
        custom_temp = session.custom_lens_temperature if resolved_lens == "custom" else None

        if is_voice_input:
            if not raw_pcm or len(raw_pcm) < cfg.audio.min_pcm_bytes:
                await send_json({"type": "status", "state": "listening", "turn_id": turn_id})
                return
        else:
            cleaned_direct = (direct_text or "").strip()
            if not cleaned_direct:
                await send_json({"type": "status", "state": "listening", "turn_id": turn_id})
                return

        await send_json({
            "type": "turn_start",
            "turn_id": turn_id,
            "reasoning_mode": resolved_mode,
            "role_lens": resolved_lens,
            "input_mode": "voice" if is_voice_input else "text",
            "speak_reply": speak_reply,
        })

        if is_voice_input and raw_pcm and cfg.server.save_debug_wavs:
            loop.run_in_executor(
                None,
                save_debug_wav_sync,
                cfg.debug_path,
                f"mic_turn_{turn_id}.wav",
                raw_pcm,
                cfg.audio.client_sample_rate,
            )

        global _active_live_turns
        _active_live_turns += 1
        try:
            asr_ms = 0.0
            bio_future: Optional[asyncio.Future] = None
            if is_voice_input:
                assert raw_pcm is not None
                if cfg.biometrics.enabled and biometrics_store is not None:
                    bio_future = loop.run_in_executor(None, _extract_bio_sync, raw_pcm)

                audio_f32 = pcm16_to_float32(raw_pcm, cfg.audio)
                audio_16k = resample_audio(
                    audio_f32,
                    orig_sr=cfg.audio.client_sample_rate,
                    target_sr=cfg.audio.asr_sample_rate,
                )
                used_lfm3_cuda = True
                user_text, asr_ms = await engine.transcribe(audio_16k, abort_event)
                if abort_event.is_set() or turn_id != session.turn_id:
                    return

                if is_meaningless_transcript(user_text):
                    logger.info("[Turn %d] Discarded filler/empty transcript: %r", turn_id, user_text)
                    await send_json({"type": "status", "state": "listening", "turn_id": turn_id})
                    return
            else:
                user_text = (direct_text or "").strip()

            await send_json({"type": "user_transcript", "turn_id": turn_id, "text": user_text})

            if bio_future is not None and biometrics_store is not None:
                try:
                    bio_metrics = await bio_future
                    if not abort_event.is_set() and turn_id == session.turn_id:
                        word_count = len(user_text.split())
                        await loop.run_in_executor(
                            None,
                            _record_bio_sync,
                            biometrics_store,
                            bio_metrics,
                            session.session_id,
                            word_count,
                        )
                except Exception as bio_err:
                    logger.warning("[Turn %d] Biometrics extract/store error: %s", turn_id, bio_err)

            vision_context = ""
            vision_ms = 0.0
            if image_b64:
                try:
                    img_bytes = base64.b64decode(image_b64)
                    pil_img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                    used_lfm3_cuda = True
                    vision_context, vision_ms = await engine.inspect_scene(pil_img, user_text, abort_event)
                    if vision_context and not abort_event.is_set():
                        await send_json({"type": "vision_context", "turn_id": turn_id, "text": vision_context})
                except Exception as img_err:
                    logger.warning("[Turn %d] Frame decode error: %s", turn_id, img_err)

            if abort_event.is_set() or turn_id != session.turn_id:
                return

            if vision_context:
                shunt_user_prompt = (
                    f"[Visual Context: {vision_context}]\n"
                    f"User said: {user_text}"
                )
            else:
                shunt_user_prompt = user_text

            has_vision = bool(image_b64 or vision_context)
            bypass_deliberation = reasoner.should_bypass_deliberation(
                mode_cfg=mode_cfg,
                user_text=user_text,
                has_vision=has_vision,
            )
            apply_length_nudge = (not bypass_deliberation) and reasoner.should_apply_length_nudge(
                mode_name=resolved_mode,
                history=session.history,
                user_text=user_text,
                has_vision=has_vision,
                speak_reply=speak_reply,
                lens_cfg=lens_cfg,
            )
            custom_prompt_changed = (
                resolved_lens == "custom"
                and session.last_turn_lens == "custom"
                and custom_prompt != session.last_turn_custom_prompt
            )
            lens_switched = (
                session.history.turn_count > 0
                and session.last_turn_lens is not None
                and (session.last_turn_lens != resolved_lens or custom_prompt_changed)
            )

            profile_block = (
                get_cached_profile_block()
                if (_memory_active() and use_core_profile)
                else ""
            )
            system_prompt = reasoner.compose_system_prompt(
                mode_name=resolved_mode,
                lens_name=resolved_lens,
                speak_reply=speak_reply,
                memory_profile_block=profile_block,
                use_epistemic_base=use_epistemic_base,
                custom_lens_prompt=custom_prompt,
            )
            messages = session.history.build_messages(system_prompt, shunt_user_prompt)
            if lens_switched:
                messages = reasoner.attach_lens_switch_cue(
                    messages,
                    lens_cfg,
                    custom_lens_prompt=custom_prompt,
                )
            if apply_length_nudge:
                messages = reasoner.attach_cadence_nudge(messages)

            def _on_memory_changed() -> None:
                nonlocal memory_changed_in_turn
                memory_changed_in_turn = True
                refresh_profile_cache()

            def _inspect_vault_image_sync(pil_img: Image.Image, question: str) -> Tuple[str, float]:
                nonlocal used_lfm3_cuda
                used_lfm3_cuda = True
                fut = asyncio.run_coroutine_threadsafe(
                    engine.inspect_scene(
                        pil_img,
                        question,
                        abort_event,
                        system_prompt=VISION_ARCHIVAL_SYSTEM_PROMPT,
                        max_new_tokens=cfg.vault.vision_archival_max_tokens,
                    ),
                    loop,
                )
                return fut.result(timeout=45.0)

            runtime_ctx = {
                "reasoning_mode": resolved_mode,
                "role_lens": resolved_lens,
                "reasoner_model": cfg.reasoner.model_name,
                "supports_thinking": cfg.reasoner.supports_thinking,
                "history_turns": session.history.turn_count,
                "biometrics_enabled": bool(cfg.biometrics.enabled and biometrics_store is not None),
                "biometrics_store": biometrics_store,
                "biometrics_cfg": cfg.biometrics,
                "memory_enabled": _memory_active(),
                "memory_store": memory_store,
                "memory_cfg": cfg.memory,
                "use_epistemic_base": use_epistemic_base,
                "use_core_profile": use_core_profile,
                "vault_enabled": _vault_active(),
                "vault_store": vault_store,
                "vault_cfg": cfg.vault,
                "inspect_image_fn": _inspect_vault_image_sync,
                "on_memory_changed": _on_memory_changed,
            }

            async def run_local_tool(tool_name: str, args_json: str) -> Tuple[str, float]:
                if abort_event.is_set() or turn_id != session.turn_id:
                    return '{"aborted": true}', 0.0
                return await loop.run_in_executor(None, execute_tool, tool_name, args_json, runtime_ctx)

            sentence_queue: asyncio.Queue[Optional[Tuple[int, str]]] = asyncio.Queue(maxsize=16)
            full_reply_parts: list[str] = []
            thought_chars = 0
            tools_used: list[str] = []
            tool_total_ms = 0.0
            rsn_t0 = time.perf_counter()
            rsn_ttft_ms: Optional[float] = None
            tts_total_ms = 0.0
            chunks_synthesized = 0
            finish_reason: Optional[str] = None
            stream_error: Optional[str] = None
            active_tool_schemas = (
                get_tool_schemas(
                    include_memory_write=(_memory_tool_writes_active() and use_core_profile),
                    include_vault=_vault_active(),
                )
                if cfg.reasoner.tools_enabled
                else None
            )

            async def reasoner_producer() -> None:
                nonlocal thought_chars, tool_total_ms, rsn_ttft_ms, finish_reason, stream_error
                chunk_idx = 0
                try:
                    async for ev in reasoner.stream_turn(
                        messages,
                        resolved_mode,
                        bypass_deliberation=bypass_deliberation,
                        tools=active_tool_schemas,
                        tool_executor=run_local_tool if cfg.reasoner.tools_enabled else None,
                        lens_name=resolved_lens,
                        temperature_override=custom_temp,
                    ):
                        if abort_event.is_set() or turn_id != session.turn_id:
                            break

                        if ev.kind == "error":
                            stream_error = ev.text
                            await send_json({"type": "error", "turn_id": turn_id, "message": ev.text})
                            break

                        if ev.kind == "meta":
                            finish_reason = ev.finish_reason
                            continue

                        if rsn_ttft_ms is None:
                            rsn_ttft_ms = (time.perf_counter() - rsn_t0) * 1000.0

                        if ev.kind == "thought":
                            thought_chars += len(ev.text)
                            await send_json({"type": "thought_chunk", "turn_id": turn_id, "text": ev.text})

                        elif ev.kind == "tool_call":
                            if ev.tool_name:
                                tools_used.append(ev.tool_name)
                            await send_json({
                                "type": "tool_call",
                                "turn_id": turn_id,
                                "call_id": ev.tool_call_id or "",
                                "name": ev.tool_name or "",
                                "args": ev.tool_args or "{}",
                            })

                        elif ev.kind == "tool_result":
                            elapsed = ev.tool_ms or 0.0
                            tool_total_ms += elapsed
                            logger.info(
                                "[Turn %d] Tool %s completed in %.1fms",
                                turn_id, ev.tool_name, elapsed,
                            )
                            await send_json({
                                "type": "tool_result",
                                "turn_id": turn_id,
                                "call_id": ev.tool_call_id or "",
                                "name": ev.tool_name or "",
                                "result": ev.tool_result or "{}",
                                "elapsed_ms": round(elapsed, 1),
                            })

                        elif ev.kind == "sentence":
                            full_reply_parts.append(ev.text)
                            await send_json({
                                "type": "text_chunk",
                                "turn_id": turn_id,
                                "index": chunk_idx,
                                "text": ev.text,
                            })
                            if speak_reply:
                                await sentence_queue.put((chunk_idx, ev.text))
                            chunk_idx += 1
                finally:
                    if speak_reply:
                        await sentence_queue.put(None)

            async def tts_consumer() -> None:
                nonlocal tts_total_ms, chunks_synthesized, used_lfm3_cuda
                while True:
                    item = await sentence_queue.get()
                    if item is None:
                        break
                    idx, sentence = item
                    if abort_event.is_set() or turn_id != session.turn_id:
                        continue

                    used_lfm3_cuda = True
                    wav_24k, synth_ms = await engine.synthesize(sentence, abort_event)
                    tts_total_ms += synth_ms

                    if abort_event.is_set() or turn_id != session.turn_id:
                        break

                    if wav_24k.size > 0:
                        pcm_out = float32_to_pcm16_bytes(wav_24k)
                        await send_json({
                            "type": "audio_chunk",
                            "turn_id": turn_id,
                            "index": idx,
                            "data": base64.b64encode(pcm_out).decode("ascii"),
                            "sample_rate": cfg.audio.client_sample_rate,
                        })
                        chunks_synthesized += 1

            if speak_reply:
                producer_task = asyncio.create_task(reasoner_producer())
                consumer_task = asyncio.create_task(tts_consumer())
                try:
                    await asyncio.gather(producer_task, consumer_task)
                except asyncio.CancelledError:
                    producer_task.cancel()
                    consumer_task.cancel()
                    raise
            else:
                await reasoner_producer()

            if abort_event.is_set() or turn_id != session.turn_id:
                return

            full_reply = " ".join(full_reply_parts).strip()
            if full_reply:
                session.history.add_turn(shunt_user_prompt, full_reply)
                session.last_turn_lens = resolved_lens
                session.last_turn_custom_prompt = custom_prompt if resolved_lens == "custom" else ""
            elif not stream_error:
                msg = (
                    "Reasoner hit max_tokens during deliberation with no spoken output. "
                    "Try Brief/Direct mode or raise max_tokens."
                    if finish_reason == "length"
                    else "Reasoner returned empty spoken output."
                )
                await send_json({"type": "error", "turn_id": turn_id, "message": msg})

            total_ms = (time.perf_counter() - t_turn_start) * 1000.0
            vram = engine.vram_stats()
            mode_label = f"{resolved_lens}/{resolved_mode}"
            if not is_voice_input:
                mode_label = f"desk:{mode_label}"
            if not use_epistemic_base:
                mode_label = f"{mode_label}!base"
            if not use_core_profile:
                mode_label = f"{mode_label}!prof"
            if lens_switched:
                mode_label = f"{mode_label}+lens"
            if bypass_deliberation:
                mode_label = f"{mode_label}->direct(phatic)"
            elif apply_length_nudge:
                mode_label = f"{mode_label}+pace"

            metrics: Dict[str, Any] = {
                "mode": resolved_mode,
                "lens": resolved_lens,
                "lens_switched": lens_switched,
                "use_epistemic_base": use_epistemic_base,
                "use_core_profile": use_core_profile,
                "input_mode": "voice" if is_voice_input else "text",
                "social_bypass": bypass_deliberation,
                "length_nudge": apply_length_nudge,
                "asr_ms": round(asr_ms, 1),
                "vision_ms": round(vision_ms, 1),
                "qwen_ttft_ms": round(rsn_ttft_ms or 0.0, 1),
                "thought_chars": thought_chars,
                "tools_used": tools_used,
                "tool_ms": round(tool_total_ms, 1),
                "tts_ms": round(tts_total_ms, 1),
                "chunks": chunks_synthesized,
                "total_ms": round(total_ms, 1),
                "vram_gb": vram.vram_allocated_gb,
            }
            bio_log = ""
            if bio_metrics is not None:
                metrics["biometrics"] = {
                    "eligible": bool(bio_metrics.get("baseline_eligible")),
                    "voiced_s": bio_metrics.get("voiced_s"),
                    "f0_hz": bio_metrics.get("f0_median_hz"),
                    "cpps_db": bio_metrics.get("cpps_db"),
                    "rms_dbfs": bio_metrics.get("rms_dbfs"),
                    "dsp_ms": bio_metrics.get("dsp_ms"),
                }
                elig_tag = "ok" if bio_metrics.get("baseline_eligible") else "skip"
                bio_log = f" Bio={bio_metrics.get('dsp_ms', 0):.0f}ms({elig_tag})"

            logger.info(
                "[Turn %d | %s] ASR=%.0fms%s Vis=%.0fms TTFT=%.0fms Thought=%dch Tools=%d(%.0fms) Reply=%dch TTS=%.0fms(%d) Total=%.0fms VRAM=%.2fGB Hist=%d",
                turn_id, mode_label, asr_ms, bio_log, vision_ms, rsn_ttft_ms or 0.0,
                thought_chars, len(tools_used), tool_total_ms, len(full_reply),
                tts_total_ms, chunks_synthesized, total_ms,
                vram.vram_allocated_gb, session.history.turn_count,
            )

            turn_done_payload: Dict[str, Any] = {
                "type": "turn_complete",
                "turn_id": turn_id,
                "total_chunks": chunks_synthesized,
                "history_turns": session.history.turn_count,
                "metrics": metrics,
            }
            if memory_changed_in_turn:
                turn_done_payload["memory_changed"] = True
                turn_done_payload["memory_stats"] = await asyncio.to_thread(get_memory_stats_safe)

            await send_json(turn_done_payload)

        except asyncio.CancelledError:
            logger.info("[Turn %d] Cancelled cleanly.", turn_id)
        except WebSocketDisconnect:
            logger.info("[Turn %d] Client disconnected mid-turn.", turn_id)
        except Exception as exc:
            logger.error("[Turn %d] Unhandled turn error: %s", turn_id, exc, exc_info=True)
            try:
                await send_json({"type": "error", "turn_id": turn_id, "message": f"Bridge error: {exc}"})
            except Exception:
                pass
        finally:
            _active_live_turns = max(0, _active_live_turns - 1)
            if used_lfm3_cuda:
                await engine.empty_cache()

    await send_json(build_session_info())

    try:
        while True:
            msg = await client_ws.receive()
            if msg.get("type") == "websocket.disconnect":
                break

            if msg.get("bytes"):
                session.accumulated_pcm.extend(msg["bytes"])
                continue

            text_frame = msg.get("text")
            if not text_frame:
                continue

            try:
                data = json.loads(text_frame)
            except json.JSONDecodeError:
                continue

            msg_type = data.get("type")

            if msg_type == "start_turn":
                session.accumulated_pcm.clear()

            elif msg_type == "abort_turn":
                session.accumulated_pcm.clear()

            elif msg_type == "commit_turn":
                raw_pcm = bytes(session.accumulated_pcm)
                session.accumulated_pcm.clear()
                if not raw_pcm:
                    continue

                apply_session_overrides(data)

                await cancel_active_turn("superseded_by_new_turn")
                abort_ev = threading.Event()
                session.active_abort = abort_ev
                turn_id = session.turn_id
                session.active_task = asyncio.create_task(
                    run_turn(
                        turn_id=turn_id,
                        raw_pcm=raw_pcm,
                        direct_text=None,
                        image_b64=data.get("image"),
                        mode_name=session.reasoning_mode,
                        lens_name=session.role_lens,
                        abort_event=abort_ev,
                        speak_reply=True,
                    )
                )

            elif msg_type == "text_turn":
                text_in = str(data.get("text") or "").strip()
                if not text_in:
                    continue
                session.accumulated_pcm.clear()

                apply_session_overrides(data)

                speak_reply = bool(data.get("speak", False))
                await cancel_active_turn("superseded_by_text_turn")
                abort_ev = threading.Event()
                session.active_abort = abort_ev
                turn_id = session.turn_id
                session.active_task = asyncio.create_task(
                    run_turn(
                        turn_id=turn_id,
                        raw_pcm=None,
                        direct_text=text_in,
                        image_b64=data.get("image"),
                        mode_name=session.reasoning_mode,
                        lens_name=session.role_lens,
                        abort_event=abort_ev,
                        speak_reply=speak_reply,
                    )
                )

            elif msg_type == "interrupt":
                req_id = data.get("req_id", 0)
                session.accumulated_pcm.clear()
                await cancel_active_turn("client_interrupt")
                await send_json({
                    "type": "interrupt_ack",
                    "req_id": req_id,
                    "turn_id": session.turn_id,
                })

            elif msg_type == "set_config":
                apply_session_overrides(data, log_changes=True)
                await send_json(build_session_info())

            elif msg_type == "clear_history":
                session.accumulated_pcm.clear()
                await cancel_active_turn("clear_history")
                session.history.clear()
                session.last_turn_lens = None
                session.last_turn_custom_prompt = ""
                logger.info("Conversation history cleared by client.")
                await send_json(build_session_info(cleared=True))

            elif msg_type == "distill_session":
                req_id = data.get("req_id", 0)
                if not _memory_active():
                    await send_json({
                        "type": "distill_result",
                        "req_id": req_id,
                        "ok": False,
                        "proposals": [],
                        "error": "Persistent memory is disabled.",
                    })
                    continue

                if session.active_task is not None and not session.active_task.done():
                    await send_json({
                        "type": "distill_result",
                        "req_id": req_id,
                        "ok": False,
                        "proposals": [],
                        "error": "Wait for the current turn to finish before distilling.",
                    })
                    continue

                turns = session.history.get_turns(max_turns=cfg.memory.distill_max_turns)
                assert memory_store is not None
                existing_entries = await asyncio.to_thread(memory_store.list_profile)
                t0 = time.perf_counter()
                res = await reasoner.distill_core_profile(
                    turns=turns,
                    existing_entries=existing_entries,
                    temperature=cfg.memory.distill_temperature,
                    max_tokens=cfg.memory.distill_max_tokens,
                )
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                logger.info(
                    "Session distillation finished in %.0fms (turns=%d, proposals=%d, ok=%s)",
                    elapsed_ms,
                    res.get("turns_analyzed", 0),
                    len(res.get("proposals", [])),
                    res.get("ok"),
                )
                await send_json({
                    "type": "distill_result",
                    "req_id": req_id,
                    "elapsed_ms": elapsed_ms,
                    **res,
                })

    except WebSocketDisconnect:
        logger.info("Client disconnected from /ws/direct.")
    finally:
        await cancel_active_turn("socket_closed")


@app.get("/ca.crt")
async def download_local_ca():
    ca_path = Path(__file__).resolve().parent / "certs" / "csva-local-ca.crt"
    if not ca_path.exists():
        return Response(status_code=404)
    return FileResponse(
        path=str(ca_path),
        media_type="application/x-x509-ca-cert",
        filename="csva-local-ca.crt",
    )


from airlock_intake import register_airlock_routes
register_airlock_routes(app, cfg, logger)

if __name__ == "__main__":
    _certs_dir = Path(__file__).resolve().parent / "certs"
    _cert_file = Path(os.environ.get("CSVA_SSL_CERT", str(_certs_dir / "server.crt")))
    _key_file = Path(os.environ.get("CSVA_SSL_KEY", str(_certs_dir / "server.key")))
    _ssl_kwargs: dict[str, str] = {}
    if os.environ.get("CSVA_DISABLE_HTTPS", "0") != "1" and _cert_file.exists() and _key_file.exists():
        _ssl_kwargs = {"ssl_certfile": str(_cert_file), "ssl_keyfile": str(_key_file)}
        logger.info("LAN HTTPS enabled via %s", _cert_file)
    uvicorn.run(app, host=cfg.server.host, port=cfg.server.port, **_ssl_kwargs)