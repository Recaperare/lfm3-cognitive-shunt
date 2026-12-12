from __future__ import annotations

import logging
import os
import shutil
import subprocess
import threading
import time
import wave
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageOps

from audio_dsp import resample_audio

try:
    import pymupdf
except ImportError:  # pragma: no cover
    pymupdf = None  # type: ignore[assignment]

logger = logging.getLogger("LFM3-VaultMedia")

VISION_ARCHIVAL_SYSTEM_PROMPT = (
    "You are an accurate archival image cataloger. Describe the image thoroughly and factually "
    "for future full-text search. Transcribe all clearly legible headings, dates, names, amounts, "
    "brand/model/serial numbers, and diagram labels verbatim. Never invent illegible text."
)

VISION_CATALOG_PROMPT = (
    "Provide a factual archival description of this image for future search. "
    "Include: (1) main subject, objects, people, or setting; "
    "(2) any clearly legible text, titles, dates, brand names, model/serial numbers, or totals "
    "if it is a receipt, label, scanned page, document, or diagram. "
    "Do not invent or guess illegible small text."
)

_FFMPEG_CANDIDATES = (
    Path(r"C:\AI\ffmpeg\bin\ffmpeg.exe"),
    Path(r"C:\AI\ffmpeg\ffmpeg.exe"),
)

_TESSDATA_CANDIDATES = (
    Path(r"C:\AI\tessdata"),
    Path(r"C:\Program Files\Tesseract-OCR\tessdata"),
    Path(r"C:\Program Files (x86)\Tesseract-OCR\tessdata"),
)


def find_ffmpeg() -> Optional[str]:
    found = shutil.which("ffmpeg")
    if found:
        return found
    for cand in _FFMPEG_CANDIDATES:
        if cand.exists():
            return str(cand)
    return None


def find_tessdata(preferred_dir: Optional[str | Path] = None) -> Optional[str]:
    """Locate an offline Tesseract tessdata directory containing at least one *.traineddata file."""
    candidates: List[Path] = []
    if preferred_dir:
        candidates.append(Path(preferred_dir))
    env_td = os.environ.get("TESSDATA_PREFIX")
    if env_td:
        candidates.append(Path(env_td))
    candidates.extend(_TESSDATA_CANDIDATES)

    for cand in candidates:
        try:
            if cand.is_dir() and any(cand.glob("*.traineddata")):
                return str(cand)
        except OSError:
            continue

    if pymupdf is not None and hasattr(pymupdf, "get_tessdata"):
        try:
            td = pymupdf.get_tessdata()
            if td and Path(td).is_dir() and any(Path(td).glob("*.traineddata")):
                return str(td)
        except Exception:
            pass
    return None


def available_ocr_languages(tessdata_dir: Optional[str | Path]) -> List[str]:
    if not tessdata_dir:
        return []
    p = Path(tessdata_dir)
    if not p.is_dir():
        return []
    return sorted(f.stem for f in p.glob("*.traineddata"))


def resolve_ocr_language(
    collection: str,
    rel_path: str,
    tessdata_dir: str,
    default_lang: str = "eng",
    multilang_lang: str = "eng+ara",
    multilang_collections: Sequence[str] = ("religion",),
) -> str:
    """
    Pick OCR language(s) for a PDF:
      - Collections in multilang_collections (e.g., 'religion') or paths mentioning
        'arabic' / 'arab' use multilang_lang (e.g., 'eng+ara') when traineddata is installed.
      - Everything else uses default_lang ('eng') for maximum speed and English precision.
    """
    avail = set(available_ocr_languages(tessdata_dir))
    col_l = (collection or "").strip().lower()
    rel_l = (rel_path or "").strip().lower()

    wants_multi = (
        col_l in {c.lower() for c in multilang_collections}
        or "arabic" in rel_l
        or "/arab" in rel_l
        or "\\arab" in rel_l
    )

    desired = multilang_lang if wants_multi else default_lang
    valid_parts = [part.strip() for part in desired.split("+") if part.strip() in avail]
    if valid_parts:
        return "+".join(valid_parts)
    if "eng" in avail:
        return "eng"
    return sorted(avail)[0] if avail else default_lang


def ocr_pdf_cpu(
    path: Path,
    tessdata_dir: str,
    language: str = "eng",
    dpi: int = 240,
    stop_event: Optional[threading.Event] = None,
    on_page: Optional[Callable[[int, int], None]] = None,
    wait_if_busy: Optional[Callable[[], bool]] = None,
    min_native_chars: int = 80,
) -> Dict[str, Any]:
    """
    100% CPU-only offline PDF OCR using PyMuPDF's built-in Tesseract engine (0 VRAM).
    Preserves existing embedded digital text on mixed PDFs (only runs OCR on pages
    with fewer than `min_native_chars` non-whitespace characters).
    """
    t0 = time.perf_counter()
    if pymupdf is None:
        return {"ok": False, "error": "PyMuPDF (pymupdf) is not installed.", "aborted": False}
    if not hasattr(pymupdf.Page, "get_textpage_ocr"):
        return {"ok": False, "error": "Installed PyMuPDF lacks built-in OCR support.", "aborted": False}

    segments: List[Tuple[int, str, str]] = []
    ocr_pages = 0
    native_pages = 0
    empty_pages = 0

    doc = pymupdf.open(str(path))
    try:
        total_pages = len(doc)
        for idx in range(total_pages):
            if stop_event is not None and stop_event.is_set():
                return {"ok": False, "aborted": True, "pages_done": idx, "total_pages": total_pages}
            if wait_if_busy is not None:
                if not wait_if_busy():
                    return {"ok": False, "aborted": True, "pages_done": idx, "total_pages": total_pages}

            page = doc.load_page(idx)
            native_txt = (page.get_text("text") or "").strip()
            native_non_ws = len("".join(native_txt.split()))

            if native_non_ws >= min_native_chars:
                page_txt = native_txt
                native_pages += 1
            else:
                tp = page.get_textpage_ocr(
                    language=language,
                    dpi=dpi,
                    full=True,
                    tessdata=tessdata_dir,
                )
                page_txt = (page.get_text("text", textpage=tp) or "").strip()
                ocr_pages += 1

            if page_txt:
                segments.append((idx + 1, "", page_txt))
            else:
                empty_pages += 1

            if on_page is not None:
                try:
                    on_page(idx + 1, total_pages)
                except Exception:
                    pass

        elapsed_s = round(time.perf_counter() - t0, 2)
        return {
            "ok": True,
            "aborted": False,
            "segments": segments,
            "total_pages": total_pages,
            "ocr_pages": ocr_pages,
            "native_pages": native_pages,
            "empty_pages": empty_pages,
            "language": language,
            "elapsed_s": elapsed_s,
        }
    finally:
        doc.close()


def format_ts(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def load_image_for_lfm3(
    path: Path,
    max_dim: int = 896,
) -> Tuple[Image.Image, Dict[str, Any]]:
    """
    Load an image safely for LFM3-Omni vision:
      - Auto-orients via EXIF
      - Extracts lightweight EXIF date/camera metadata
      - Downscales oversized images to <= max_dim to keep VRAM & latency flat
    """
    meta: Dict[str, Any] = {}
    with Image.open(path) as raw_img:
        try:
            exif = raw_img.getexif()
            if exif:
                dt = exif.get(36867) or exif.get(306)
                if dt:
                    meta["exif_date"] = str(dt).strip()[:32]
                make = str(exif.get(271) or "").strip()
                model = str(exif.get(272) or "").strip()
                cam = " ".join(x for x in (make, model) if x).strip()
                if cam:
                    meta["camera"] = cam[:80]
        except Exception:
            pass

        img = ImageOps.exif_transpose(raw_img).convert("RGB")
        orig_w, orig_h = img.size
        meta["width"] = orig_w
        meta["height"] = orig_h

        if max(orig_w, orig_h) > max_dim:
            img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        return img, meta


def is_permanent_audio_skip(err_msg: str) -> bool:
    """
    Distinguish permanent media properties (no audio stream, silence, too short,
    unsupported/corrupt stream) from transient environment issues (missing ffmpeg).
    """
    low = (err_msg or "").strip().lower()
    if not low:
        return False
    if "requires ffmpeg" in low:
        return False
    permanent_markers = (
        "does not contain any stream",
        "no audio",
        "audio stream was empty",
        "contained no audio frames",
        "shorter than 0.4 seconds",
        "no audible speech energy",
        "no speech transcribed",
        "invalid data found when processing input",
        "could not find codec",
        "unsupported wav sample width",
    )
    return any(m in low for m in permanent_markers)


def _decode_wav_stdlib(path: Path) -> Tuple[np.ndarray, int]:
    """Decode uncompressed PCM WAV natively via Python stdlib (zero external deps)."""
    with wave.open(str(path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if not raw or sr <= 0:
        return np.zeros(0, dtype=np.float32), max(sr, 16000)

    if sampwidth == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        signed = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed >= 0x800000, signed - 0x1000000, signed)
        arr = signed.astype(np.float32) / 8388608.0
    elif sampwidth == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if n_channels > 1:
        arr = arr.reshape(-1, n_channels).mean(axis=1)
    return arr.astype(np.float32, copy=False), sr


def _decode_via_ffmpeg(path: Path, target_sr: int = 16000, max_seconds: int = 3600) -> Tuple[np.ndarray, Optional[str]]:
    ffmpeg_bin = find_ffmpeg()
    if not ffmpeg_bin:
        return (
            np.zeros(0, dtype=np.float32),
            "Requires ffmpeg (install to PATH or C:\\AI\\ffmpeg\\bin\\ffmpeg.exe) to decode compressed audio/video.",
        )

    cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-v", "error",
        "-i", str(path),
        "-t", str(max_seconds),
        "-vn",
        "-ac", "1",
        "-ar", str(target_sr),
        "-f", "s16le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=180)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()[:220]
        return np.zeros(0, dtype=np.float32), f"ffmpeg decode failed: {err or 'unknown error'}"

    if not proc.stdout:
        return np.zeros(0, dtype=np.float32), "Audio stream was empty."

    wav = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    return wav, None


def load_audio_chunks_16k(
    path: Path,
    target_sr: int = 16000,
    chunk_sec: float = 25.0,
    overlap_sec: float = 2.0,
    max_minutes: float = 60.0,
    silence_rms: float = 0.0025,
) -> Tuple[List[Tuple[float, float, np.ndarray]], Optional[str]]:
    """
    Decode audio (native stdlib .wav or auto-detected ffmpeg for compressed audio/video)
    into overlapping 16 kHz mono float32 segments ready for LFM3-Omni ASR.
    """
    ext = path.suffix.lower()
    max_seconds = int(max(60, max_minutes * 60))

    if ext == ".wav":
        try:
            audio, orig_sr = _decode_wav_stdlib(path)
            if audio.size == 0:
                return [], "WAV file contained no audio frames."
            if orig_sr != target_sr:
                audio = resample_audio(audio, orig_sr=orig_sr, target_sr=target_sr)
            max_samples = max_seconds * target_sr
            if audio.size > max_samples:
                audio = audio[:max_samples]
        except Exception as exc:
            return [], f"WAV decode error: {exc}"
    else:
        audio, err = _decode_via_ffmpeg(path, target_sr=target_sr, max_seconds=max_seconds)
        if err:
            return [], err

    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 1e-4 and peak < 0.25:
        gain = min(6.0, 0.85 / peak)
        audio = np.clip(audio * gain, -1.0, 1.0)

    chunk_samples = max(target_sr * 5, int(chunk_sec * target_sr))
    overlap_samples = max(0, min(chunk_samples // 3, int(overlap_sec * target_sr)))
    step = max(target_sr * 3, chunk_samples - overlap_samples)

    segments: List[Tuple[float, float, np.ndarray]] = []
    n = audio.size
    if n < int(target_sr * 0.4):
        return [], "Audio shorter than 0.4 seconds."

    start = 0
    while start < n:
        end = min(n, start + chunk_samples)
        seg = audio[start:end]
        if seg.size >= int(target_sr * 0.4):
            rms = float(np.sqrt(np.mean(seg * seg)))
            if rms >= silence_rms:
                segments.append((start / target_sr, end / target_sr, seg))
        if end >= n:
            break
        start += step

    if not segments:
        return [], "No audible speech energy detected above silence threshold."
    return segments, None