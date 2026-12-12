from __future__ import annotations

import ctypes
import json
import logging
import os
import shutil
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

from biometrics_store import BiometricsStore, DEFAULT_DB_PATH
from memory_store import DEFAULT_MEMORY_DB_PATH, MemoryStore, PROFILE_CATEGORIES
from vault_media import load_image_for_lfm3
from vault_store import DEFAULT_VAULT_DB_PATH, IMAGE_EXTS, VaultStore

logger = logging.getLogger("LFM3-Tools")

TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_current_datetime",
            "description": (
                "Get the current local date, day of week, local 12/24-hour time, "
                "timezone, and UTC timestamp on this machine."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "tz": {
                        "type": "string",
                        "enum": ["local", "utc"],
                        "description": "Preferred primary clock view ('local' by default).",
                    }
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_system_telemetry",
            "description": (
                "Read live local hardware and CSVA runtime telemetry: true system-wide GPU VRAM "
                "usage/free/total, GPU temperature and utilization, system RAM usage/available, "
                "disk space on AI drives, and active bridge state."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_vocal_biometrics",
            "description": (
                "Read stored vocal biometric measurements (pitch F0, CPPS quality, spectral tilt, "
                "RMS loudness, dynamic range, pause ratio, articulation rate) and multi-day baseline trends. "
                "ONLY call this tool when the user explicitly asks about their voice, vocal biometrics, "
                "vocal fatigue, or baseline trends. Do NOT call it during ordinary conversation or repeat "
                "it on follow-up turns unless asked again."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "view": {
                        "type": "string",
                        "enum": ["summary", "trends"],
                        "description": (
                            "'summary' (default): latest turn + recent window vs rolling personal baseline; "
                            "'trends': chronological per-day medians."
                        ),
                    },
                    "recent_hours": {
                        "type": "number",
                        "description": "Hours in the recent window for 'summary' view (default 24, range 0.5-168).",
                    },
                    "baseline_days": {
                        "type": "integer",
                        "description": "Rolling personal baseline window in days for 'summary' view (default 30, range 1-365).",
                    },
                    "days": {
                        "type": "integer",
                        "description": "Calendar days to include for 'trends' view (default 14, range 1-90).",
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "update_core_profile",
            "description": (
                "Save, update, or remove a durable Tier 1 User Core Profile fact in local persistent memory "
                "(slow-changing personal background such as identity, location, family, work, health baseline, "
                "routines, interests, or preferences). "
                "ONLY call this tool when the user explicitly asks you to remember, save, update, or forget "
                "a personal fact (e.g., 'remember that...', 'save this to my profile', 'update my...', "
                "'forget that...'). Do NOT call it automatically during ordinary conversation, and do NOT "
                "save temporary or one-off details. Do NOT repeat this tool on follow-up turns "
                "unless the user asks again."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["upsert", "delete"],
                        "description": "'upsert' (default) to save/update a fact; 'delete' to remove an existing fact.",
                    },
                    "category": {
                        "type": "string",
                        "enum": list(PROFILE_CATEGORIES),
                        "description": "Profile category bucket for the fact.",
                    },
                    "fact_key": {
                        "type": "string",
                        "description": "Short snake_case key (e.g., 'first_name', 'sleep_target', 'exercise_routine').",
                    },
                    "fact_value": {
                        "type": "string",
                        "description": "Concise factual value (required for 'upsert', max ~240 chars).",
                    },
                },
                "required": ["category", "fact_key"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_vault_collections",
            "description": (
                "List all collections in the local Data Vault with exact total_docs, images, videos, "
                "documents counts, searchable chunk totals, and pending OCR/Vision/ASR queue counts. "
                "Call this when the user asks what is in their document vault or when you need to "
                "discover exact collection names before searching."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_vault_documents",
            "description": (
                "Browse filenames, doc_ids, page counts, and indexing statuses inside a specific "
                "collection (e.g., 'medical', 'social_security', 'active_project', 'advocacy') or "
                "queue status without having to guess search keywords."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "collection": {
                        "type": "string",
                        "description": "Optional collection name to browse.",
                    },
                    "parse_status": {
                        "type": "string",
                        "enum": ["indexed", "needs_ocr", "needs_vision", "needs_asr", "metadata_only", "error"],
                        "description": "Optional status filter.",
                    },
                    "filename_filter": {
                        "type": "string",
                        "description": "Optional substring filter on filename or relative path.",
                    },
                    "media_type": {"type": "string", "enum": ["image", "video", "audio", "document"], "description": "Optional media filter: image (photos), video, audio, or document."},
                    "limit": {
                        "type": "integer",
                        "description": "Maximum documents to return (default 30, range 1-100).",
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_vault_documents",
            "description": (
                "Search the user's local Document Vault (PDFs, scholarly papers, books, coursework, "
                "manuals, medical/Social Security/advocacy/legal/finance records, and cataloged media) "
                "using hybrid BM25 + semantic search (including captioned photos with EXIF dates/cameras). Use media_type='image' for photo queries. Returns ranked snippets with doc_id, chunk_index, "
                "source_type, and citations. Cite sources using the returned citation string and distinguish "
                "verified text/ocr_text from media_metadata or captions."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Keywords or quoted phrase to search for.",
                    },
                    "collection": {
                        "type": "string",
                        "description": "Optional collection name to restrict search (e.g., 'medical', 'social_security', 'active_project', 'advocacy', 'religion', 'school').",
                    },
                    "filename_filter": {
                        "type": "string",
                        "description": "Optional substring filter matching file name or relative path.",
                    },
                    "media_type": {"type": "string", "enum": ["image", "video", "audio", "document"], "description": "Optional media filter: image (photos), video (clips), audio, or document (PDF/Word/text)."},
                    "limit": {
                        "type": "integer",
                        "description": "Maximum ranked hits to return (default 6, range 1-15).",
                    },
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_vault_chunk",
            "description": (
                "Read the full text of a specific document chunk (plus optional neighboring chunks) "
                "returned by search_vault_documents or list_vault_documents. Use when a snippet looks "
                "relevant and you need full paragraphs, exact wording, or surrounding context."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "doc_id": {
                        "type": "integer",
                        "description": "Document ID returned by search_vault_documents or list_vault_documents.",
                    },
                    "chunk_index": {
                        "type": "integer",
                        "description": "Zero-based chunk index to read (default 0).",
                    },
                    "window": {
                        "type": "integer",
                        "description": "Neighboring chunks before and after chunk_index (default 1, range 0-2).",
                    },
                },
                "required": ["doc_id", "chunk_index"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_vault_image",
            "description": (
                "Ask the local LFM3-Omni vision engine to directly inspect an image file in the "
                "user's Document Vault (photo, receipt, diagram, appliance label, scanned TIF) to answer "
                "a specific visual question. Use after search_vault_documents or list_vault_documents "
                "identifies an image doc_id when you need exact details beyond stored captions or metadata."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "doc_id": {
                        "type": "integer",
                        "description": "Image document ID from search_vault_documents or list_vault_documents.",
                    },
                    "question": {
                        "type": "string",
                        "description": "Specific visual question (e.g., 'What is the brand, model number, and total on this receipt?').",
                    },
                },
                "required": ["doc_id", "question"],
                "additionalProperties": False,
            },
        },
    },
]


_VAULT_TOOL_NAMES = {
    "list_vault_collections",
    "list_vault_documents",
    "search_vault_documents",
    "read_vault_chunk",
    "inspect_vault_image",
}


def get_tool_schemas(
    include_memory_write: bool = True,
    include_vault: bool = True,
) -> List[Dict[str, Any]]:
    """Return active tool schemas filtered by memory-write and document-vault availability."""
    out: List[Dict[str, Any]] = []
    for t in TOOL_SCHEMAS:
        name = t.get("function", {}).get("name")
        if name == "update_core_profile" and not include_memory_write:
            continue
        if name in _VAULT_TOOL_NAMES and not include_vault:
            continue
        out.append(t)
    return out


class _NvmlMemoryV1(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NvmlMemoryV2(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint),
        ("total", ctypes.c_ulonglong),
        ("reserved", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NvmlUtilization(ctypes.Structure):
    _fields_ = [
        ("gpu", ctypes.c_uint),
        ("memory", ctypes.c_uint),
    ]


_nvml_lock = threading.Lock()
_nvml_lib: Any = None
_nvml_initialized: bool = False
_nvml_unavailable: bool = False


def _load_nvml() -> Any:
    """Lazily load and initialize native NVIDIA NVML library via ctypes (zero pip deps)."""
    global _nvml_lib, _nvml_initialized, _nvml_unavailable
    if _nvml_initialized:
        return _nvml_lib
    if _nvml_unavailable:
        return None

    candidates: List[str] = []
    if os.name == "nt":
        sys_root = os.environ.get("SystemRoot", r"C:\Windows")
        candidates = [
            "nvml.dll",
            os.path.join(sys_root, "System32", "nvml.dll"),
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll",
        ]
    else:
        candidates = ["libnvidia-ml.so.1", "libnvidia-ml.so"]

    lib = None
    for path in candidates:
        try:
            lib = ctypes.CDLL(path)
            break
        except OSError:
            continue

    if lib is None:
        _nvml_unavailable = True
        return None

    try:
        init_fn = getattr(lib, "nvmlInit_v2", None) or getattr(lib, "nvmlInit")
        init_fn.restype = ctypes.c_int
        if init_fn() != 0:
            _nvml_unavailable = True
            return None

        get_handle = getattr(lib, "nvmlDeviceGetHandleByIndex_v2", None) or getattr(lib, "nvmlDeviceGetHandleByIndex")
        get_handle.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
        get_handle.restype = ctypes.c_int

        if hasattr(lib, "nvmlDeviceGetName"):
            lib.nvmlDeviceGetName.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint]
            lib.nvmlDeviceGetName.restype = ctypes.c_int

        if hasattr(lib, "nvmlDeviceGetMemoryInfo_v2"):
            lib.nvmlDeviceGetMemoryInfo_v2.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlMemoryV2)]
            lib.nvmlDeviceGetMemoryInfo_v2.restype = ctypes.c_int

        if hasattr(lib, "nvmlDeviceGetMemoryInfo"):
            lib.nvmlDeviceGetMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlMemoryV1)]
            lib.nvmlDeviceGetMemoryInfo.restype = ctypes.c_int

        if hasattr(lib, "nvmlDeviceGetTemperature"):
            lib.nvmlDeviceGetTemperature.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_uint)]
            lib.nvmlDeviceGetTemperature.restype = ctypes.c_int

        if hasattr(lib, "nvmlDeviceGetUtilizationRates"):
            lib.nvmlDeviceGetUtilizationRates.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlUtilization)]
            lib.nvmlDeviceGetUtilizationRates.restype = ctypes.c_int

        _nvml_lib = lib
        _nvml_initialized = True
        return _nvml_lib
    except Exception as exc:
        logger.warning("NVML initialization failed; falling back to PyTorch CUDA stats: %s", exc)
        _nvml_unavailable = True
        return None


def _query_nvml_gpu(device_index: int = 0) -> Optional[Dict[str, Any]]:
    with _nvml_lock:
        lib = _load_nvml()
        if lib is None:
            return None

        try:
            handle = ctypes.c_void_p()
            get_handle = getattr(lib, "nvmlDeviceGetHandleByIndex_v2", None) or getattr(lib, "nvmlDeviceGetHandleByIndex")
            if get_handle(device_index, ctypes.byref(handle)) != 0:
                return None

            gpu_name = "NVIDIA GPU"
            if hasattr(lib, "nvmlDeviceGetName"):
                name_buf = ctypes.create_string_buffer(96)
                if lib.nvmlDeviceGetName(handle, name_buf, 96) == 0:
                    gpu_name = name_buf.value.decode("utf-8", errors="replace")

            total_b = used_b = free_b = 0
            reserved_b: Optional[int] = None
            got_mem = False

            if hasattr(lib, "nvmlDeviceGetMemoryInfo_v2"):
                mem_v2 = _NvmlMemoryV2()
                mem_v2.version = ctypes.sizeof(_NvmlMemoryV2) | (2 << 24)
                if lib.nvmlDeviceGetMemoryInfo_v2(handle, ctypes.byref(mem_v2)) == 0:
                    total_b = mem_v2.total
                    used_b = mem_v2.used
                    free_b = mem_v2.free
                    reserved_b = mem_v2.reserved
                    got_mem = True

            if not got_mem and hasattr(lib, "nvmlDeviceGetMemoryInfo"):
                mem_v1 = _NvmlMemoryV1()
                if lib.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(mem_v1)) == 0:
                    total_b = mem_v1.total
                    used_b = mem_v1.used
                    free_b = mem_v1.free
                    got_mem = True

            if not got_mem:
                return None

            info: Dict[str, Any] = {
                "name": gpu_name,
                "telemetry_source": "nvml_system_wide",
                "vram_total_gb": round(total_b / (1024**3), 2),
                "vram_used_total_gb": round(used_b / (1024**3), 2),
                "vram_free_gb": round(free_b / (1024**3), 2),
            }
            if reserved_b is not None:
                info["vram_reserved_driver_gb"] = round(reserved_b / (1024**3), 2)

            if hasattr(lib, "nvmlDeviceGetTemperature"):
                temp_c = ctypes.c_uint()
                if lib.nvmlDeviceGetTemperature(handle, 0, ctypes.byref(temp_c)) == 0:
                    info["temperature_c"] = int(temp_c.value)

            if hasattr(lib, "nvmlDeviceGetUtilizationRates"):
                util = _NvmlUtilization()
                if lib.nvmlDeviceGetUtilizationRates(handle, ctypes.byref(util)) == 0:
                    info["gpu_util_pct"] = int(util.gpu)

            return info
        except Exception as exc:
            logger.warning("NVML query error: %s", exc)
            return None


def _get_windows_ram_gb() -> Dict[str, Any]:
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX(dwLength=ctypes.sizeof(MEMORYSTATUSEX))
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            total = stat.ullTotalPhys / (1024**3)
            avail = stat.ullAvailPhys / (1024**3)
            used = total - avail
            return {
                "ram_total_gb": round(total, 2),
                "ram_used_gb": round(used, 2),
                "ram_avail_gb": round(avail, 2),
                "ram_load_pct": int(stat.dwMemoryLoad),
            }
    return {}


def _tool_get_current_datetime(args: Dict[str, Any], _ctx: Dict[str, Any]) -> Dict[str, Any]:
    pref = str(args.get("tz", "local")).lower()
    now_local = datetime.now().astimezone()
    now_utc = datetime.now(timezone.utc)
    return {
        "preferred": pref,
        "local_date": now_local.strftime("%Y-%m-%d"),
        "day_of_week": now_local.strftime("%A"),
        "local_time_12h": now_local.strftime("%I:%M %p").lstrip("0"),
        "local_time_24h": now_local.strftime("%H:%M:%S"),
        "timezone": now_local.tzname() or "Local",
        "utc_iso": now_utc.isoformat(timespec="seconds"),
    }


def _tool_get_system_telemetry(_args: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    data: Dict[str, Any] = {}

    nvml_gpu = _query_nvml_gpu(0)
    if nvml_gpu is not None:
        if torch.cuda.is_available():
            nvml_gpu["lfm3_torch_alloc_gb"] = round(torch.cuda.memory_allocated() / (1024**3), 2)
            nvml_gpu["lfm3_torch_reserved_gb"] = round(torch.cuda.memory_reserved() / (1024**3), 2)
        data["gpu"] = nvml_gpu
    elif torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info()
        used_b = total_b - free_b
        data["gpu"] = {
            "name": torch.cuda.get_device_name(0),
            "telemetry_source": "torch_cuda_process_scoped",
            "vram_total_gb": round(total_b / (1024**3), 2),
            "vram_used_total_gb": round(used_b / (1024**3), 2),
            "vram_free_gb": round(free_b / (1024**3), 2),
            "lfm3_torch_alloc_gb": round(torch.cuda.memory_allocated() / (1024**3), 2),
            "lfm3_torch_reserved_gb": round(torch.cuda.memory_reserved() / (1024**3), 2),
        }
    else:
        data["gpu"] = {"available": False}

    ram = _get_windows_ram_gb()
    if ram:
        data["memory"] = ram

    drives: Dict[str, Any] = {}
    for drive in ("C:\\", "D:\\", "V:\\"):
        if os.path.exists(drive):
            try:
                du = shutil.disk_usage(drive)
                drives[drive.rstrip("\\")] = {
                    "free_gb": round(du.free / (1024**3), 1),
                    "total_gb": round(du.total / (1024**3), 1),
                }
            except OSError:
                drives[drive.rstrip("\\")] = {"mounted": False}
    data["storage"] = drives

    if ctx:
        bridge_info: Dict[str, Any] = {
            "reasoning_mode": ctx.get("reasoning_mode"),
            "role_lens": ctx.get("role_lens"),
            "reasoner_model": ctx.get("reasoner_model"),
            "supports_thinking": ctx.get("supports_thinking"),
            "history_turns": ctx.get("history_turns"),
        }
        if "biometrics_enabled" in ctx:
            bridge_info["biometrics_enabled"] = bool(ctx.get("biometrics_enabled"))
        if "memory_enabled" in ctx:
            bridge_info["memory_enabled"] = bool(ctx.get("memory_enabled"))
        if "use_epistemic_base" in ctx:
            bridge_info["use_epistemic_base"] = bool(ctx.get("use_epistemic_base"))
        if "use_core_profile" in ctx:
            bridge_info["use_core_profile"] = bool(ctx.get("use_core_profile"))
        if "vault_enabled" in ctx:
            bridge_info["vault_enabled"] = bool(ctx.get("vault_enabled"))
        data["bridge"] = bridge_info
    return data


def _safe_float(val: Any, default: float, lo: float, hi: float) -> float:
    try:
        return max(lo, min(hi, float(val)))
    except (TypeError, ValueError):
        return default


def _safe_int(val: Any, default: int, lo: int, hi: int) -> int:
    try:
        return max(lo, min(hi, int(val)))
    except (TypeError, ValueError):
        return default


def _tool_get_vocal_biometrics(args: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    if ctx.get("biometrics_enabled") is False:
        return {
            "enabled": False,
            "note": "Vocal biometrics tracking is disabled in config.toml.",
        }

    store: Optional[BiometricsStore] = ctx.get("biometrics_store")
    bio_cfg = ctx.get("biometrics_cfg")

    default_recent_h = float(getattr(bio_cfg, "default_recent_hours", 24.0))
    default_base_d = int(getattr(bio_cfg, "default_baseline_days", 30))
    min_samples = int(getattr(bio_cfg, "min_baseline_samples", 5))

    if store is None:
        db_path = getattr(bio_cfg, "db_path", DEFAULT_DB_PATH)
        store = BiometricsStore(db_path)

    view = str(args.get("view", "summary")).strip().lower()
    if view == "trends":
        days = _safe_int(args.get("days"), 14, 1, 90)
        res = store.get_daily_trends(days=days)
        if res["days_with_data"] == 0:
            res["note"] = (
                "No baseline-eligible voice turns recorded in this date range yet. "
                "Speak naturally in Voice Mode to build longitudinal vocal trends."
            )
        else:
            res["note"] = (
                "Chronological per-day medians of baseline-eligible spoken turns. "
                "Lower CPPS / more negative spectral tilt can align with vocal fatigue or breathiness; "
                "higher pause_ratio or slower articulation_rate_sps with slowing/load; "
                "rms_dbfs can also vary with microphone distance."
            )
        return res

    recent_hours = _safe_float(args.get("recent_hours"), default_recent_h, 0.5, 168.0)
    baseline_days = _safe_int(args.get("baseline_days"), default_base_d, 1, 365)

    snap = store.get_snapshot_vs_baseline(
        recent_hours=recent_hours,
        baseline_days=baseline_days,
        min_baseline_samples=min_samples,
    )
    stats = store.get_db_stats()
    snap["db"] = {
        "total_turns": stats["total_turns"],
        "eligible_turns": stats["eligible_turns"],
        "first_date": stats["first_date"],
        "last_date": stats["last_date"],
    }

    if stats["total_turns"] == 0:
        snap["note"] = (
            "No voice turns have been recorded yet. Speak in Voice Mode to start logging "
            "objective vocal biometrics."
        )
    elif not snap["window"]["baseline_ready"]:
        snap["note"] = (
            f"Baseline is still calibrating ({snap['window']['baseline_eligible_turns']}/"
            f"{min_samples} eligible turns). Report measured values factually without claiming "
            "deviations from baseline."
        )
    else:
        snap["note"] = (
            "Objective acoustic comparison against personal baseline (Median + MAD robust z-scores). "
            "Lower CPPS or more negative spectral_tilt_db can align with vocal fatigue/breathiness; "
            "higher pause_ratio or slower articulation_rate_sps with slowing/cognitive load; "
            "higher f0 or flatter/brighter spectral_tilt_db with tension/arousal. "
            "Note that rms_dbfs can shift if microphone distance changes."
        )
    return snap


def _tool_update_core_profile(args: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    if ctx.get("memory_enabled") is False:
        return {
            "enabled": False,
            "note": "Persistent memory is disabled in config.toml.",
        }

    if ctx.get("use_core_profile") is False:
        return {
            "allowed": False,
            "note": "Core Profile is toggled off for this session (guest/sandbox mode).",
        }

    mem_cfg = ctx.get("memory_cfg")
    if mem_cfg is not None and not getattr(mem_cfg, "allow_tool_writes", True):
        return {
            "allowed": False,
            "note": "Tool-initiated writes to core profile are disabled in config.toml.",
        }

    store: Optional[MemoryStore] = ctx.get("memory_store")
    if store is None:
        db_path = getattr(mem_cfg, "db_path", DEFAULT_MEMORY_DB_PATH)
        store = MemoryStore(db_path)

    action = str(args.get("action", "upsert")).strip().lower()
    category = str(args.get("category", "general")).strip()
    fact_key = str(args.get("fact_key", "")).strip()
    fact_value = str(args.get("fact_value", "")).strip()

    if not fact_key:
        return {"ok": False, "error": "fact_key is required."}

    max_chars = int(getattr(mem_cfg, "profile_max_chars", 1400))
    if action == "delete":
        res = store.delete_profile(category=category, fact_key=fact_key)
        changed = bool(res.get("deleted"))
    else:
        if not fact_value:
            return {"ok": False, "error": "fact_value is required for action='upsert'."}
        res = store.upsert_profile(
            category=category,
            fact_key=fact_key,
            fact_value=fact_value,
            source="tool",
        )
        changed = res.get("action") in ("inserted", "updated")

    on_changed = ctx.get("on_memory_changed")
    if changed and callable(on_changed):
        try:
            on_changed()
        except Exception as exc:
            logger.warning("on_memory_changed callback failed: %s", exc)

    stats = store.get_stats(max_chars=max_chars)
    return {
        "ok": True,
        "action": action,
        "result": res,
        "profile_stats": {
            "total_entries": stats["total_entries"],
            "rendered_chars": stats["rendered_chars"],
            "max_chars": stats["max_chars"],
            "truncated": stats["truncated"],
        },
    }


def _get_vault_store(ctx: Dict[str, Any]) -> Tuple[Optional[VaultStore], Any]:
    vault_cfg = ctx.get("vault_cfg")
    store: Optional[VaultStore] = ctx.get("vault_store")
    if store is None:
        db_path = getattr(vault_cfg, "db_path", DEFAULT_VAULT_DB_PATH)
        store = VaultStore(db_path)
    return store, vault_cfg


def _tool_list_vault_collections(_args: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    if ctx.get("vault_enabled") is False:
        return {"enabled": False, "note": "Local Document Vault is disabled in config.toml."}
    store, _ = _get_vault_store(ctx)
    assert store is not None
    stats = store.get_stats()
    cols = store.list_collections()
    res: Dict[str, Any] = {
        "total_documents": stats["total_documents"],
        "indexed": stats["indexed"],
        "total_chunks": stats["total_chunks"],
        "needs_ocr": stats["needs_ocr"],
        "needs_vision": stats["needs_vision"],
        "needs_asr": stats["needs_asr"],
        "collections": cols,
    }
    if stats["total_documents"] == 0:
        res["note"] = r"The local Data Vault is currently empty. Drop files into V:\Vault_Docs\<collection>\ and re-index."
    elif stats["needs_ocr"] > 0:
        res["note"] = (
            f"{stats['needs_ocr']} scanned PDF(s) are queued in needs_ocr (findable by filename; full text available once CPU OCR runs)."
        )
    return res


def _tool_list_vault_documents(args: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    if ctx.get("vault_enabled") is False:
        return {"enabled": False, "note": "Local Document Vault is disabled in config.toml."}
    store, _ = _get_vault_store(ctx)
    assert store is not None
    collection = str(args.get("collection") or "").strip() or None
    parse_status = str(args.get("parse_status") or "").strip() or None
    filename_filter = str(args.get("filename_filter") or "").strip() or None
    limit = _safe_int(args.get("limit"), 30, 1, 100)
    cols = store.list_collections()
    col_key = collection.lower() if collection else None
    total_in_col = next((c["total_docs"] for c in cols if c["collection"].lower() == col_key), None) if col_key else sum(c["total_docs"] for c in cols)
    media_type = str(args.get("media_type") or "").strip() or None
    docs = store.list_documents(collection=collection, parse_status=parse_status, limit=limit, filename_filter=filename_filter, media_type=media_type)
    compact: list[str] = []
    used_chars, truncated = 0, False
    for d in docs:
        title = " ".join(str(d.get("title") or d.get("filename") or d.get("rel_path") or "").split())
        if len(title) > 105:
            title = title[:102] + "..."
        meta = [str(d.get("ext") or ""), f"{d.get('chunk_count', 0)}ch"]
        if d.get("page_count", 0) and (d.get("page_count", 0) > 1 or str(d.get("ext", "")).lower() == ".pdf"):
            meta.insert(1, f"{d['page_count']}p")
        if d.get("parse_status") and d["parse_status"] != "indexed":
            meta.append(str(d["parse_status"]))
        prefix = "" if col_key else f"[{d['collection']}] "
        line = f"#{d['doc_id']} | {prefix}{title} ({', '.join(m for m in meta if m)})"
        if compact and used_chars + len(line) > 6500:
            truncated = True
            break
        compact.append(line)
        used_chars += len(line) + 4
    if not parse_status and not filename_filter and not media_type and total_in_col is not None and len(compact) < total_in_col:
        truncated = True
    res: Dict[str, Any] = {"collection": collection, "total_in_collection": total_in_col, "returned": len(compact), "truncated": truncated, "format": "#doc_id | title (ext, chunks[, status])", "documents": compact}
    if parse_status: res["parse_status"] = parse_status
    if filename_filter: res["filename_filter"] = filename_filter
    if not compact:
        res["available_collections"] = [c["collection"] for c in cols]
        res["note"] = "No documents matched these filters."
    else:
        res["note"] = "List capped to fit context; narrow with filename_filter or search_vault_documents." if truncated else "Use read_vault_chunk(doc_id, 0) for text or inspect_vault_image(doc_id, question) for images."
    return res

def _tool_search_vault_documents(args: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    if ctx.get("vault_enabled") is False:
        return {"enabled": False, "note": "Local Document Vault is disabled in config.toml."}
    query = str(args.get("query", "")).strip()
    if not query:
        return {"ok": False, "error": "query is required."}
    store, vault_cfg = _get_vault_store(ctx)
    assert store is not None
    default_limit = int(getattr(vault_cfg, "default_search_limit", 6))
    limit = _safe_int(args.get("limit"), default_limit, 1, 15)
    media_type = str(args.get("media_type") or "").strip() or None
    collection = str(args.get("collection") or "").strip() or None
    filename_filter = str(args.get("filename_filter") or "").strip() or None

    res = store.search(
        query=query,
        collection=collection,
        filename_filter=filename_filter,
        limit=limit,
        media_type=media_type,
    )
    if res["hit_count"] == 0:
        cols = [c["collection"] for c in store.list_collections()]
        res["available_collections"] = cols
        res["note"] = (
            "No matching excerpts found. Consider broadening keywords, omitting the collection filter, "
            "or calling list_vault_documents to browse filenames directly."
        )
    else:
        res["note"] = (
            "Cite using each hit's 'citation' field. Use read_vault_chunk(doc_id, chunk_index) if you need "
            "full surrounding paragraphs. Distinguish 'text'/'ocr_text' from 'media_metadata'."
        )
    return res


def _tool_read_vault_chunk(args: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    if ctx.get("vault_enabled") is False:
        return {"enabled": False, "note": "Local Document Vault is disabled in config.toml."}
    if "doc_id" not in args:
        return {"ok": False, "error": "doc_id is required."}
    store, vault_cfg = _get_vault_store(ctx)
    assert store is not None
    max_win = int(getattr(vault_cfg, "max_chunk_window", 2))
    doc_id = _safe_int(args.get("doc_id"), 0, 1, 10_000_000)
    chunk_index = _safe_int(args.get("chunk_index"), 0, 0, 1_000_000)
    window = _safe_int(args.get("window"), 1, 0, max_win)
    return store.read_chunk(doc_id=doc_id, chunk_index=chunk_index, window=window)


def _tool_inspect_vault_image(args: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    if ctx.get("vault_enabled") is False:
        return {"enabled": False, "note": "Local Document Vault is disabled in config.toml."}
    if "doc_id" not in args:
        return {"ok": False, "error": "doc_id is required."}

    question = str(args.get("question", "")).strip() or "Describe this image accurately, including any legible text."
    store, vault_cfg = _get_vault_store(ctx)
    assert store is not None
    doc_id = _safe_int(args.get("doc_id"), 0, 1, 10_000_000)
    doc = store.get_document_by_id(doc_id)
    if doc is None:
        return {"ok": False, "error": f"Document doc_id={doc_id} not found."}

    ext = str(doc.get("ext") or "").lower()
    if ext not in IMAGE_EXTS:
        return {
            "ok": False,
            "error": f"Document '{doc['rel_path']}' ({ext}) is not an image file. Use read_vault_chunk for text documents.",
        }

    img_path = Path(doc["abs_path"])
    if not img_path.exists():
        return {"ok": False, "error": f"Image file missing on disk: {doc['rel_path']}"}

    inspect_fn = ctx.get("inspect_image_fn")
    if not callable(inspect_fn):
        return {"ok": False, "error": "Live LFM3 vision callback is unavailable in this context."}

    try:
        max_dim = int(getattr(vault_cfg, "vision_archival_max_dim", 896))
        pil_img, meta = load_image_for_lfm3(img_path, max_dim=max_dim)
        obs, vis_ms = inspect_fn(pil_img, question)
        return {
            "ok": True,
            "doc_id": doc_id,
            "collection": doc["collection"],
            "rel_path": doc["rel_path"],
            "title": doc["title"],
            "image_meta": meta,
            "vision_ms": round(float(vis_ms), 1),
            "visual_observation": obs or "(No visual description returned.)",
            "note": "Live LFM3-Omni-2B visual inspection (model inference; double-check fine print if critical).",
        }
    except Exception as exc:
        logger.error("inspect_vault_image failed for doc_id=%d: %s", doc_id, exc, exc_info=True)
        return {"ok": False, "error": f"Vision inspection error: {exc}"}


_TOOL_HANDLERS: Dict[str, Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]]] = {
    "get_current_datetime": _tool_get_current_datetime,
    "get_system_telemetry": _tool_get_system_telemetry,
    "get_vocal_biometrics": _tool_get_vocal_biometrics,
    "update_core_profile": _tool_update_core_profile,
    "list_vault_collections": _tool_list_vault_collections,
    "list_vault_documents": _tool_list_vault_documents,
    "search_vault_documents": _tool_search_vault_documents,
    "read_vault_chunk": _tool_read_vault_chunk,
    "inspect_vault_image": _tool_inspect_vault_image,
}


def execute_tool(
    name: str,
    arguments_json: str,
    runtime_ctx: Dict[str, Any] | None = None,
) -> tuple[str, float]:
    """Execute a registered local tool and return (json_result, elapsed_ms)."""
    t0 = time.perf_counter()
    handler = _TOOL_HANDLERS.get(name)
    if handler is None:
        elapsed = (time.perf_counter() - t0) * 1000.0
        return json.dumps({"error": f"Unknown or disallowed tool: {name}"}), elapsed

    try:
        args = json.loads(arguments_json) if arguments_json and arguments_json.strip() else {}
        if not isinstance(args, dict):
            args = {}
    except json.JSONDecodeError as exc:
        elapsed = (time.perf_counter() - t0) * 1000.0
        return json.dumps({"error": f"Invalid tool arguments JSON: {exc}"}), elapsed

    try:
        result = handler(args, runtime_ctx or {})
        elapsed = (time.perf_counter() - t0) * 1000.0
        out = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
        if len(out) > 10000:
            out = json.dumps({"truncated": True, "tool": name, "original_chars": len(out), "note": "Tool output capped to fit context window; narrow filters or lower limit.", "preview": out[:9700]}, ensure_ascii=False, separators=(",", ":"))
        return out, elapsed
    except Exception as exc:
        logger.error("Tool '%s' failed: %s", name, exc, exc_info=True)
        elapsed = (time.perf_counter() - t0) * 1000.0
        return json.dumps({"error": f"Tool execution error: {exc}"}), elapsed