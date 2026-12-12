from __future__ import annotations

import hashlib
import logging
import os
import posixpath
import re
import sqlite3
import threading
import time
import zipfile
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from xml.etree import ElementTree as ET

import numpy as np

try:
    import pymupdf  # PyMuPDF >= 1.24 / 2.x
except ImportError:  # pragma: no cover
    pymupdf = None  # type: ignore[assignment]

try:
    from bs4 import BeautifulSoup
except ImportError:  # pragma: no cover
    BeautifulSoup = None  # type: ignore[assignment]

logger = logging.getLogger("LFM3-Vault")

DEFAULT_VAULT_DOCS_ROOT = r"V:\Vault_Docs"
DEFAULT_VAULT_DB_PATH = r"V:\vault\vault.db"
VAULT_SCHEMA_VERSION = 2

TEXT_EXTS = {
    ".md", ".markdown", ".txt", ".rst", ".csv", ".tsv",
    ".json", ".yaml", ".yml", ".toml", ".log", ".tex", ".org",
}
HTML_EXTS = {".html", ".htm", ".xhtml"}
DOCX_EXTS = {".docx"}
PPTX_EXTS = {".pptx"}
XLSX_EXTS = {".xlsx"}
EPUB_EXTS = {".epub"}
RTF_EXTS = {".rtf"}
PDF_EXTS = {".pdf"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif", ".heic"}
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".wma"}
VIDEO_EXTS = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".wmv"}

NEWLY_SUPPORTED_EXTS = PPTX_EXTS | XLSX_EXTS | EPUB_EXTS | RTF_EXTS
MUSIC_COLLECTION_HINTS = {"music", "songs", "albums", "audio_music"}
_ALL_MEDIA_EXTS = IMAGE_EXTS | VIDEO_EXTS | AUDIO_EXTS

def _normalize_media_type(mt: Optional[str]) -> Optional[str]:
    v = (mt or "").strip().lower()
    if v in ("image", "images", "photo", "photos", "picture", "pictures"): return "image"
    if v in ("video", "videos", "movie", "movies"): return "video"
    if v in ("audio", "sound"): return "audio"
    if v in ("document", "documents", "doc", "docs", "text"): return "document"
    return None

def _ext_media_kind(rel_path: str) -> str:
    ext = posixpath.splitext((rel_path or "").lower())[1]
    return "image" if ext in IMAGE_EXTS else ("video" if ext in VIDEO_EXTS else ("audio" if ext in AUDIO_EXTS else "document"))

def _matches_media_type(rel_path_lower: str, norm_mt: Optional[str]) -> bool:
    if not norm_mt: return True
    ext = posixpath.splitext(rel_path_lower)[1]
    return (ext in IMAGE_EXTS) if norm_mt == "image" else ((ext in VIDEO_EXTS) if norm_mt == "video" else ((ext in AUDIO_EXTS) if norm_mt == "audio" else (ext not in _ALL_MEDIA_EXTS)))

def _media_type_sql(norm_mt: Optional[str], prefix: str = "") -> Tuple[Optional[str], List[Any]]:
    if not norm_mt: return None, []
    col = f"LOWER({prefix}ext)"
    exts, op = (sorted(IMAGE_EXTS), "IN") if norm_mt == "image" else ((sorted(VIDEO_EXTS), "IN") if norm_mt == "video" else ((sorted(AUDIO_EXTS), "IN") if norm_mt == "audio" else (sorted(_ALL_MEDIA_EXTS), "NOT IN")))
    return f"{col} {op} ({','.join('?' for _ in exts)})", exts

# Unicode word matcher: preserves Arabic, Greek, Hebrew, Latin accents, and digits
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_WS_RE = re.compile(r"\s+")
_HEADER_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*$")
_SLIDE_NUM_RE = re.compile(r"slide(\d+)\.xml$", re.IGNORECASE)
_SHEET_NUM_RE = re.compile(r"sheet(\d+)\.xml$", re.IGNORECASE)

_EN_STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "if", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "as", "into", "about", "like", "through",
    "after", "before", "between", "under", "over", "above", "below", "during",
    "is", "am", "are", "was", "were", "be", "been", "being", "have", "has",
    "had", "do", "does", "did", "will", "would", "shall", "should", "can",
    "could", "may", "might", "must", "that", "this", "these", "those", "it",
    "its", "they", "them", "their", "we", "us", "our", "you", "your", "he",
    "him", "his", "she", "her", "me", "my", "what", "which", "who", "whom",
    "when", "where", "why", "how", "all", "any", "both", "each", "more",
    "most", "other", "some", "such", "no", "nor", "not", "only", "own",
    "same", "so", "than", "too", "very", "just", "there", "here", "then",
})


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(block_size)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _derive_collection(rel_posix: str) -> str:
    parts = [p for p in rel_posix.split("/") if p]
    if len(parts) >= 2:
        return parts[0].strip().lower()
    return "general"


def _is_music_path(collection: str, rel_posix: str) -> bool:
    if collection.lower() in MUSIC_COLLECTION_HINTS:
        return True
    parts = {p.lower() for p in rel_posix.split("/")[:-1]}
    return bool(parts & MUSIC_COLLECTION_HINTS)


def _chunk_text_stream(
    segments: List[Tuple[int, str, str]],
    chunk_chars: int = 1400,
    chunk_overlap: int = 200,
) -> List[Dict[str, Any]]:
    """
    Pack (page_num, section, text) segments into overlapping chunks while tracking
    accurate page_start / page_end and section headers for scholarly citations.
    """
    chunk_chars = max(300, int(chunk_chars))
    chunk_overlap = max(0, min(int(chunk_overlap), chunk_chars // 2))

    units: List[Tuple[int, str, str]] = []
    for page_num, section, raw_text in segments:
        cleaned = _clean_text(raw_text)
        if not cleaned:
            continue
        cur_sec = section
        for para in cleaned.split("\n\n"):
            p = para.strip()
            if not p:
                continue
            m = _HEADER_RE.match(p)
            if m:
                cur_sec = m.group(1).strip()[:120]
            if len(p) <= chunk_chars:
                units.append((page_num, cur_sec, p))
            else:
                start = 0
                while start < len(p):
                    end = min(len(p), start + chunk_chars)
                    if end < len(p):
                        cut = p.rfind(". ", start + chunk_chars // 2, end)
                        if cut == -1:
                            cut = p.rfind(" ", start + chunk_chars // 2, end)
                        if cut > start:
                            end = cut + 1
                    piece = p[start:end].strip()
                    if piece:
                        units.append((page_num, cur_sec, piece))
                    if end >= len(p):
                        break
                    start = max(start + 1, end - chunk_overlap)

    if not units:
        return []

    chunks: List[Dict[str, Any]] = []
    buf_texts: List[str] = []
    buf_len = 0
    buf_page_start = units[0][0]
    buf_page_end = units[0][0]
    buf_section = units[0][1]

    def _flush() -> None:
        nonlocal buf_texts, buf_len, buf_page_start, buf_page_end, buf_section
        if not buf_texts:
            return
        content = "\n\n".join(buf_texts).strip()
        if content:
            chunks.append({
                "chunk_index": len(chunks),
                "page_start": buf_page_start,
                "page_end": buf_page_end,
                "section": buf_section,
                "content": content,
                "char_len": len(content),
            })

    for page_num, sec, para in units:
        add_len = len(para) + (2 if buf_texts else 0)
        if buf_texts and (buf_len + add_len) > chunk_chars:
            _flush()
            if chunk_overlap > 0 and buf_texts:
                tail = buf_texts[-1]
                if len(tail) > chunk_overlap:
                    tail = tail[-chunk_overlap:].lstrip()
                buf_texts = [tail] if tail else []
                buf_len = len(tail) if tail else 0
                buf_page_start = buf_page_end if buf_texts else page_num
                buf_page_end = max(buf_page_end, page_num) if buf_texts else page_num
                buf_section = sec or buf_section
            else:
                buf_texts = []
                buf_len = 0
                buf_page_start = page_num
                buf_page_end = page_num
                buf_section = sec

        if not buf_texts:
            buf_page_start = page_num
            buf_page_end = page_num
            buf_section = sec
        else:
            if page_num > 0:
                if buf_page_start == 0:
                    buf_page_start = page_num
                buf_page_end = max(buf_page_end, page_num)
            if sec and not buf_section:
                buf_section = sec

        buf_texts.append(para)
        buf_len += len(para) + (2 if len(buf_texts) > 1 else 0)

    _flush()
    return chunks


def _read_ooxml_core_props(zf: zipfile.ZipFile, default_title: str) -> Tuple[str, str]:
    title = default_title
    author = ""
    if "docProps/core.xml" in zf.namelist():
        try:
            core_root = ET.fromstring(zf.read("docProps/core.xml"))
            for elem in core_root.iter():
                tag = elem.tag.split("}")[-1]
                if tag == "title" and elem.text and elem.text.strip():
                    title = elem.text.strip()[:200]
                elif tag == "creator" and elem.text and elem.text.strip():
                    author = elem.text.strip()[:140]
        except Exception:
            pass
    return title, author


def _extract_docx(path: Path) -> Tuple[str, str, List[Tuple[int, str, str]]]:
    """Extract paragraphs cleanly from .docx using pure stdlib zipfile + XML."""
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    paras: List[str] = []
    with zipfile.ZipFile(path, "r") as zf:
        title, author = _read_ooxml_core_props(zf, path.stem)
        if "word/document.xml" in zf.namelist():
            doc_root = ET.fromstring(zf.read("word/document.xml"))
            for p_el in doc_root.findall(".//w:p", ns):
                runs = [t.text for t in p_el.findall(".//w:t", ns) if t.text]
                line = "".join(runs).strip()
                if line:
                    paras.append(line)
    full = "\n\n".join(paras)
    return title, author, [(0, "", full)] if full else []


def _extract_pptx(path: Path) -> Tuple[str, str, int, List[Tuple[int, str, str]]]:
    """Extract slide-indexed text from .pptx using pure stdlib zipfile + XML."""
    ns = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
    segments: List[Tuple[int, str, str]] = []
    with zipfile.ZipFile(path, "r") as zf:
        title, author = _read_ooxml_core_props(zf, path.stem)
        slide_entries: List[Tuple[int, str]] = []
        for name in zf.namelist():
            if name.startswith("ppt/slides/slide") and name.endswith(".xml"):
                m = _SLIDE_NUM_RE.search(name)
                if m:
                    slide_entries.append((int(m.group(1)), name))
        slide_entries.sort(key=lambda x: x[0])

        for slide_num, sname in slide_entries:
            try:
                root = ET.fromstring(zf.read(sname))
            except Exception:
                continue
            lines: List[str] = []
            for p_el in root.findall(".//a:p", ns):
                runs = [t.text for t in p_el.findall(".//a:t", ns) if t.text]
                line = "".join(runs).strip()
                if line:
                    lines.append(line)
            if lines:
                segments.append((slide_num, f"Slide {slide_num}", "\n".join(lines)))
        return title, author, len(slide_entries), segments


def _extract_xlsx(path: Path) -> Tuple[str, str, List[Tuple[int, str, str]]]:
    """Extract worksheet rows from .xlsx using pure stdlib zipfile + XML."""
    segments: List[Tuple[int, str, str]] = []
    with zipfile.ZipFile(path, "r") as zf:
        title, author = _read_ooxml_core_props(zf, path.stem)
        shared: List[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            try:
                ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
                for si in ss_root:
                    if si.tag.split("}")[-1] != "si":
                        continue
                    parts = [el.text for el in si.iter() if el.tag.split("}")[-1] == "t" and el.text]
                    shared.append("".join(parts))
            except Exception:
                pass

        sheet_names: List[str] = []
        if "xl/workbook.xml" in zf.namelist():
            try:
                wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
                for el in wb_root.iter():
                    if el.tag.split("}")[-1] == "sheet" and el.attrib.get("name"):
                        sheet_names.append(el.attrib["name"].strip()[:80])
            except Exception:
                pass

        sheet_files: List[Tuple[int, str]] = []
        for name in zf.namelist():
            if name.startswith("xl/worksheets/sheet") and name.endswith(".xml"):
                m = _SHEET_NUM_RE.search(name)
                if m:
                    sheet_files.append((int(m.group(1)), name))
        sheet_files.sort(key=lambda x: x[0])

        for idx, (sheet_num, sname) in enumerate(sheet_files):
            label = sheet_names[idx] if idx < len(sheet_names) else f"Sheet {sheet_num}"
            try:
                s_root = ET.fromstring(zf.read(sname))
            except Exception:
                continue
            rows_txt: List[str] = []
            for row_el in s_root.iter():
                if row_el.tag.split("}")[-1] != "row":
                    continue
                cells: List[str] = []
                for c_el in row_el:
                    if c_el.tag.split("}")[-1] != "c":
                        continue
                    c_type = c_el.attrib.get("t", "")
                    val = ""
                    if c_type == "inlineStr":
                        val = "".join(
                            t.text for t in c_el.iter()
                            if t.tag.split("}")[-1] == "t" and t.text
                        )
                    else:
                        v_el = next((ch for ch in c_el if ch.tag.split("}")[-1] == "v"), None)
                        if v_el is not None and v_el.text:
                            raw_v = v_el.text.strip()
                            if c_type == "s":
                                try:
                                    val = shared[int(raw_v)]
                                except (ValueError, IndexError):
                                    val = raw_v
                            else:
                                val = raw_v
                    val = val.strip()
                    if val:
                        cells.append(val)
                if cells:
                    rows_txt.append(" | ".join(cells))
            if rows_txt:
                segments.append((sheet_num, label, "\n".join(rows_txt)))
    return title, author, segments


def _html_bytes_to_text(raw_bytes: bytes) -> Tuple[str, str]:
    raw = raw_bytes.decode("utf-8", errors="replace")
    title = ""
    if BeautifulSoup is not None:
        soup = BeautifulSoup(raw, "html.parser")
        if soup.title and soup.title.string and soup.title.string.strip():
            title = soup.title.string.strip()[:200]
        for tag in soup(["script", "style", "noscript", "svg"]):
            tag.decompose()
        text = soup.get_text("\n")
    else:
        text = re.sub(r"<[^>]+>", " ", raw)
    return title, _clean_text(text)


def _extract_epub(path: Path) -> Tuple[str, str, int, List[Tuple[int, str, str]]]:
    """Extract chapter text in spine order from .epub using pure stdlib zipfile + XML."""
    title = path.stem
    author = ""
    segments: List[Tuple[int, str, str]] = []
    with zipfile.ZipFile(path, "r") as zf:
        names = set(zf.namelist())
        spine_files: List[str] = []

        opf_path = ""
        if "META-INF/container.xml" in names:
            try:
                c_root = ET.fromstring(zf.read("META-INF/container.xml"))
                for el in c_root.iter():
                    if el.tag.split("}")[-1] == "rootfile" and el.attrib.get("full-path"):
                        opf_path = el.attrib["full-path"]
                        break
            except Exception:
                pass

        if opf_path and opf_path in names:
            try:
                opf_root = ET.fromstring(zf.read(opf_path))
                opf_dir = posixpath.dirname(opf_path)
                manifest: Dict[str, str] = {}
                for el in opf_root.iter():
                    tag = el.tag.split("}")[-1].lower()
                    if tag == "title" and el.text and el.text.strip() and title == path.stem:
                        title = el.text.strip()[:200]
                    elif tag == "creator" and el.text and el.text.strip() and not author:
                        author = el.text.strip()[:140]
                    elif tag == "item" and el.attrib.get("id") and el.attrib.get("href"):
                        href = el.attrib["href"]
                        full_href = posixpath.normpath(posixpath.join(opf_dir, href)) if opf_dir else href
                        manifest[el.attrib["id"]] = full_href
                for el in opf_root.iter():
                    if el.tag.split("}")[-1].lower() == "itemref":
                        idref = el.attrib.get("idref", "")
                        if idref in manifest and manifest[idref] in names:
                            spine_files.append(manifest[idref])
            except Exception:
                pass

        if not spine_files:
            spine_files = sorted(
                n for n in names
                if n.lower().endswith((".xhtml", ".html", ".htm"))
            )

        chap_idx = 0
        for item_path in spine_files:
            try:
                chap_title, text = _html_bytes_to_text(zf.read(item_path))
            except Exception:
                continue
            if text:
                chap_idx += 1
                sec = chap_title or Path(item_path).stem
                segments.append((chap_idx, sec[:80], text))
    return title, author, chap_idx, segments


_RTF_SKIP_DESTS = frozenset({
    "fonttbl", "colortbl", "stylesheet", "info", "pict", "object",
    "header", "footer", "headerl", "headerr", "headerf", "footerl",
    "footerr", "footerf", "listtable", "listoverridetable", "revtbl",
    "rsidtbl", "generator", "themedata", "colorschememapping", "datastore",
    "latentstyles", "mmathPr", "xmlnstbl", "pntext",
})


def _extract_rtf(path: Path) -> Tuple[str, str, List[Tuple[int, str, str]]]:
    """Pure-Python linear-scan RTF text extractor (zero external dependencies)."""
    raw = path.read_bytes().decode("latin1", errors="replace")
    out: List[str] = []
    stack: List[Tuple[int, bool]] = []
    uc_skip = 1
    ignorable = False
    i = 0
    n = len(raw)

    while i < n:
        ch = raw[i]
        if ch == "{":
            stack.append((uc_skip, ignorable))
            i += 1
        elif ch == "}":
            if stack:
                uc_skip, ignorable = stack.pop()
            i += 1
        elif ch == "\\":
            i += 1
            if i >= n:
                break
            nxt = raw[i]
            if nxt in ("\\", "{", "}"):
                if not ignorable:
                    out.append(nxt)
                i += 1
            elif nxt == "*":
                ignorable = True
                i += 1
            elif nxt == "~":
                if not ignorable:
                    out.append(" ")
                i += 1
            elif nxt in ("-", "_"):
                if not ignorable and nxt == "_":
                    out.append("-")
                i += 1
            elif nxt == "'":
                hex_part = raw[i + 1:i + 3]
                if len(hex_part) == 2:
                    try:
                        b_val = bytes([int(hex_part, 16)])
                        if not ignorable:
                            out.append(b_val.decode("cp1252", errors="replace"))
                    except ValueError:
                        pass
                    i += 3
                else:
                    i += 1
            elif nxt in ("\r", "\n"):
                if not ignorable:
                    out.append("\n")
                i += 1
            elif nxt.isalpha():
                j = i
                while j < n and raw[j].isalpha():
                    j += 1
                word = raw[i:j]
                k = j
                if k < n and raw[k] == "-":
                    k += 1
                num_start = k
                while k < n and raw[k].isdigit():
                    k += 1
                param_str = raw[j:k] if k > num_start else ""
                i = k + 1 if (k < n and raw[k] == " ") else k

                if word in _RTF_SKIP_DESTS:
                    ignorable = True
                elif word == "uc" and param_str:
                    try:
                        uc_skip = max(0, int(param_str))
                    except ValueError:
                        pass
                elif word == "u" and param_str:
                    try:
                        codepoint = int(param_str)
                        if codepoint < 0:
                            codepoint += 65536
                        if not ignorable:
                            out.append(chr(codepoint))
                    except (ValueError, OverflowError):
                        pass
                    skipped = 0
                    while skipped < uc_skip and i < n:
                        if raw[i] == "\\" and i + 3 < n and raw[i + 1] == "'":
                            i += 4
                        else:
                            i += 1
                        skipped += 1
                elif not ignorable:
                    if word in ("par", "line"):
                        out.append("\n")
                    elif word == "tab":
                        out.append("\t")
                    elif word in ("emdash", "endash"):
                        out.append("-")
                    elif word in ("lquote", "rquote"):
                        out.append("'")
                    elif word in ("ldblquote", "rdblquote"):
                        out.append('"')
            else:
                i += 1
        elif ch in ("\r", "\n"):
            i += 1
        else:
            if not ignorable:
                out.append(ch)
            i += 1

    cleaned = _clean_text("".join(out))
    return path.stem, "", [(0, "", cleaned)] if cleaned else []


def _extract_html(path: Path) -> Tuple[str, str, List[Tuple[int, str, str]]]:
    title, cleaned = _html_bytes_to_text(path.read_bytes())
    return title or path.stem, "", [(0, "", cleaned)] if cleaned else []


def _extract_plain_text(path: Path) -> Tuple[str, str, List[Tuple[int, str, str]]]:
    raw = path.read_text(encoding="utf-8-sig", errors="replace")
    cleaned = _clean_text(raw)
    title = path.stem
    for line in cleaned.splitlines()[:15]:
        m = _HEADER_RE.match(line)
        if m:
            title = m.group(1).strip()[:200]
            break
    return title, "", [(0, "", cleaned)] if cleaned else []


def _extract_pdf(
    path: Path,
    ocr_min_chars_per_page: int = 60,
    ocr_min_readable_ratio: float = 0.25,
) -> Dict[str, Any]:
    """
    Extract page-indexed text from a PDF via PyMuPDF and automatically classify
    scanned/image-only PDFs as 'needs_ocr'.
    """
    if pymupdf is None:
        return {
            "parse_status": "error",
            "source_type": "none",
            "parse_note": "PyMuPDF (pymupdf) is not installed.",
            "title": path.stem,
            "author": "",
            "page_count": 0,
            "segments": [],
        }

    doc = pymupdf.open(str(path))
    try:
        meta = doc.metadata or {}
        title = (meta.get("title") or "").strip()[:200] or path.stem
        author = (meta.get("author") or "").strip()[:140]
        page_count = len(doc)

        segments: List[Tuple[int, str, str]] = []
        total_non_ws = 0
        readable_pages = 0

        for idx in range(page_count):
            page = doc.load_page(idx)
            page_text = _clean_text(page.get_text("text") or "")
            non_ws = len(_WS_RE.sub("", page_text))
            total_non_ws += non_ws
            if non_ws >= 40:
                readable_pages += 1
            if page_text:
                segments.append((idx + 1, "", page_text))

        avg_chars = (total_non_ws / page_count) if page_count > 0 else 0.0
        readable_ratio = (readable_pages / page_count) if page_count > 0 else 0.0

        if page_count > 0 and (
            avg_chars < ocr_min_chars_per_page
            or readable_ratio < ocr_min_readable_ratio
        ):
            return {
                "parse_status": "needs_ocr",
                "source_type": "media_metadata",
                "parse_note": (
                    f"Scanned/low-text PDF ({readable_pages}/{page_count} readable pages, "
                    f"~{avg_chars:.0f} chars/page). Queued for CPU OCR."
                ),
                "title": title,
                "author": author,
                "page_count": page_count,
                "segments": [],
            }

        return {
            "parse_status": "indexed",
            "source_type": "text",
            "parse_note": f"Extracted {readable_pages}/{page_count} text pages.",
            "title": title,
            "author": author,
            "page_count": page_count,
            "segments": segments,
        }
    finally:
        doc.close()


def build_fts_query(raw_query: str, mode: str = "and") -> str:
    """
    Convert a user or LLM search query into safe SQLite FTS5 MATCH syntax.
    Unicode-safe (supports Arabic & accented scripts) and strips English stopwords
    outside quoted phrases so natural-language queries stay sharp.
    """
    q = (raw_query or "").strip()
    if not q:
        return ""

    phrases: List[str] = []
    for m in re.finditer(r'"([^"]+)"', q):
        words = _WORD_RE.findall(m.group(1))
        if words:
            phrases.append('"' + " ".join(words) + '"')
    remainder = re.sub(r'"[^"]+"', " ", q)

    raw_tokens = [w for w in _WORD_RE.findall(remainder) if len(w) >= 2 or w.isdigit()]
    filtered_tokens = [w for w in raw_tokens if w.lower() not in _EN_STOPWORDS]
    tokens = filtered_tokens if (filtered_tokens or phrases) else raw_tokens

    seen = set()
    terms: List[str] = []
    for ph in phrases:
        key = ph.lower()
        if key not in seen:
            seen.add(key)
            terms.append(ph)
    for tok in tokens:
        key = tok.lower()
        if key not in seen:
            seen.add(key)
            terms.append(f'"{tok}"')

    if not terms:
        fallback = _WORD_RE.findall(q)
        terms = [f'"{w}"' for w in fallback[:8]]
    if not terms:
        return ""

    joiner = " OR " if mode == "or" else " AND "
    return joiner.join(terms[:12])


def format_citation(
    title: str,
    rel_path: str,
    page_start: int = 0,
    page_end: int = 0,
    section: str = "",
) -> str:
    label = (title or Path(rel_path).stem).strip()
    parts = [label]
    if page_start > 0:
        if page_end > page_start:
            parts.append(f"pp. {page_start}-{page_end}")
        else:
            parts.append(f"p. {page_start}")
    if section:
        parts.append(section[:60])
    return "[" + ", ".join(parts) + "]"


def _make_excerpt(content: str, max_chars: int = 340) -> str:
    flat = _WS_RE.sub(" ", (content or "").strip())
    if len(flat) <= max_chars:
        return flat
    cut = flat.rfind(" ", max_chars - 60, max_chars)
    if cut <= 0:
        cut = max_chars
    return flat[:cut].rstrip() + " ..."


class VaultStore:
    """
    WAL-mode SQLite FTS5 + CPU-side int8 semantic vector local document vault.
    Uses contextlib.closing() for immediate OS handle release on Windows.
    """

    def __init__(self, db_path: str | Path = DEFAULT_VAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        # Optional CPU embedder + lazy memory-disciplined int8 NumPy cache
        self._embedder: Optional[Any] = None
        self._hybrid_rrf_k: int = 60
        self._semantic_candidate_k: int = 30
        self._vec_lock = threading.Lock()
        self._vec_dirty: bool = True
        self._vec_model: str = ""
        self._vec_dim: int = 0
        self._vec_chunk_ids: Optional[np.ndarray] = None
        self._vec_doc_ids: Optional[np.ndarray] = None
        self._vec_col_ids: Optional[np.ndarray] = None
        self._vec_col_map: Dict[str, int] = {}
        self._vec_doc_rel_lower: Dict[int, str] = {}
        self._vec_scales: Optional[np.ndarray] = None
        self._vec_matrix: Optional[np.ndarray] = None

        self._init_db()

    def attach_embedder(
        self,
        embedder: Optional[Any],
        rrf_k: int = 60,
        candidate_k: int = 30,
    ) -> None:
        """Attach (or detach) a LocalCpuEmbedder for hybrid RRF semantic+lexical search."""
        self._embedder = embedder
        self._hybrid_rrf_k = max(10, min(200, int(rrf_k)))
        self._semantic_candidate_k = max(10, min(100, int(candidate_k)))
        self._invalidate_vec_cache()

    def _invalidate_vec_cache(self) -> None:
        with self._vec_lock:
            self._vec_dirty = True

    def clear_vec_cache(self) -> None:
        """Explicitly release in-memory int8 vector matrix if reclaiming RAM."""
        with self._vec_lock:
            self._vec_dirty = True
            self._vec_chunk_ids = None
            self._vec_doc_ids = None
            self._vec_col_ids = None
            self._vec_col_map = {}
            self._vec_doc_rel_lower = {}
            self._vec_scales = None
            self._vec_matrix = None

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(str(self.db_path), timeout=20.0)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA journal_mode=WAL;")
        con.execute("PRAGMA synchronous=NORMAL;")
        con.execute("PRAGMA foreign_keys=ON;")
        return con

    def _init_db(self) -> None:
        with closing(self._connect()) as con:
            with con:
                con.execute(
                    """
                    CREATE TABLE IF NOT EXISTS vault_meta (
                        key TEXT PRIMARY KEY,
                        value TEXT NOT NULL
                    )
                    """
                )
                con.execute(
                    """
                    INSERT OR REPLACE INTO vault_meta (key, value)
                    VALUES ('schema_version', ?)
                    """,
                    (str(VAULT_SCHEMA_VERSION),),
                )
                con.execute(
                    """
                    CREATE TABLE IF NOT EXISTS documents (
                        doc_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        collection TEXT NOT NULL,
                        rel_path TEXT NOT NULL UNIQUE,
                        abs_path TEXT NOT NULL,
                        filename TEXT NOT NULL,
                        ext TEXT NOT NULL,
                        title TEXT NOT NULL,
                        author TEXT NOT NULL DEFAULT '',
                        sha256 TEXT NOT NULL,
                        file_size INTEGER NOT NULL,
                        mtime REAL NOT NULL,
                        page_count INTEGER NOT NULL DEFAULT 0,
                        char_count INTEGER NOT NULL DEFAULT 0,
                        chunk_count INTEGER NOT NULL DEFAULT 0,
                        parse_status TEXT NOT NULL,
                        source_type TEXT NOT NULL DEFAULT 'text',
                        parse_note TEXT NOT NULL DEFAULT '',
                        indexed_at TEXT NOT NULL
                    )
                    """
                )
                con.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_docs_collection
                    ON documents(collection, parse_status)
                    """
                )
                con.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_docs_status
                    ON documents(parse_status)
                    """
                )
                con.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_docs_sha_size
                    ON documents(sha256, file_size)
                    """
                )
                con.execute(
                    """
                    CREATE TABLE IF NOT EXISTS chunks (
                        chunk_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        doc_id INTEGER NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
                        chunk_index INTEGER NOT NULL,
                        page_start INTEGER NOT NULL DEFAULT 0,
                        page_end INTEGER NOT NULL DEFAULT 0,
                        section TEXT NOT NULL DEFAULT '',
                        source_type TEXT NOT NULL DEFAULT 'text',
                        content TEXT NOT NULL,
                        char_len INTEGER NOT NULL,
                        UNIQUE(doc_id, chunk_index)
                    )
                    """
                )
                con.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_chunks_doc
                    ON chunks(doc_id, chunk_index)
                    """
                )
                con.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                        content,
                        title,
                        section,
                        collection,
                        rel_path,
                        tokenize='porter unicode61'
                    )
                    """
                )
                con.execute(
                    """
                    CREATE TABLE IF NOT EXISTS chunk_embeddings (
                        chunk_id INTEGER PRIMARY KEY REFERENCES chunks(chunk_id) ON DELETE CASCADE,
                        model TEXT NOT NULL,
                        dim INTEGER NOT NULL,
                        scale REAL NOT NULL,
                        vec BLOB NOT NULL
                    )
                    """
                )
                con.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_chunk_emb_model
                    ON chunk_embeddings(model)
                    """
                )

    def _delete_doc_chunks(self, con: sqlite3.Connection, doc_id: int) -> None:
        rows = con.execute("SELECT chunk_id FROM chunks WHERE doc_id = ?", (doc_id,)).fetchall()
        for r in rows:
            con.execute("DELETE FROM chunks_fts WHERE rowid = ?", (r["chunk_id"],))
        # ON DELETE CASCADE removes matching rows from chunk_embeddings automatically
        con.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))

    def _upsert_document_and_chunks(
        self,
        con: sqlite3.Connection,
        doc_rec: Dict[str, Any],
        chunks: List[Dict[str, Any]],
    ) -> int:
        existing = con.execute(
            "SELECT doc_id FROM documents WHERE rel_path = ?",
            (doc_rec["rel_path"],),
        ).fetchone()
        if existing is not None:
            doc_id = int(existing["doc_id"])
            self._delete_doc_chunks(con, doc_id)
            con.execute(
                """
                UPDATE documents
                SET collection=?, abs_path=?, filename=?, ext=?, title=?, author=?,
                    sha256=?, file_size=?, mtime=?, page_count=?, char_count=?,
                    chunk_count=?, parse_status=?, source_type=?, parse_note=?, indexed_at=?
                WHERE doc_id=?
                """,
                (
                    doc_rec["collection"],
                    doc_rec["abs_path"],
                    doc_rec["filename"],
                    doc_rec["ext"],
                    doc_rec["title"],
                    doc_rec["author"],
                    doc_rec["sha256"],
                    doc_rec["file_size"],
                    doc_rec["mtime"],
                    doc_rec["page_count"],
                    doc_rec["char_count"],
                    len(chunks),
                    doc_rec["parse_status"],
                    doc_rec["source_type"],
                    doc_rec["parse_note"],
                    doc_rec["indexed_at"],
                    doc_id,
                ),
            )
        else:
            cur = con.execute(
                """
                INSERT INTO documents (
                    collection, rel_path, abs_path, filename, ext, title, author,
                    sha256, file_size, mtime, page_count, char_count, chunk_count,
                    parse_status, source_type, parse_note, indexed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_rec["collection"],
                    doc_rec["rel_path"],
                    doc_rec["abs_path"],
                    doc_rec["filename"],
                    doc_rec["ext"],
                    doc_rec["title"],
                    doc_rec["author"],
                    doc_rec["sha256"],
                    doc_rec["file_size"],
                    doc_rec["mtime"],
                    doc_rec["page_count"],
                    doc_rec["char_count"],
                    len(chunks),
                    doc_rec["parse_status"],
                    doc_rec["source_type"],
                    doc_rec["parse_note"],
                    doc_rec["indexed_at"],
                ),
            )
            doc_id = int(cur.lastrowid)

        for ch in chunks:
            cur = con.execute(
                """
                INSERT INTO chunks (
                    doc_id, chunk_index, page_start, page_end, section,
                    source_type, content, char_len
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_id,
                    int(ch["chunk_index"]),
                    int(ch.get("page_start", 0)),
                    int(ch.get("page_end", 0)),
                    str(ch.get("section", "")),
                    str(ch.get("source_type", doc_rec["source_type"])),
                    str(ch["content"]),
                    int(ch["char_len"]),
                ),
            )
            chunk_id = int(cur.lastrowid)
            con.execute(
                """
                INSERT INTO chunks_fts (rowid, content, title, section, collection, rel_path)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    chunk_id,
                    str(ch["content"]),
                    doc_rec["title"],
                    str(ch.get("section", "")),
                    doc_rec["collection"],
                    doc_rec["rel_path"],
                ),
            )

        return doc_id

    @staticmethod
    def _build_metadata_chunk(
        kind_label: str,
        stem: str,
        rel_posix: str,
        collection: str,
        mtime: float,
        file_size: int,
        extra: str = "",
    ) -> List[Dict[str, Any]]:
        mtime_iso = datetime.fromtimestamp(mtime, tz=timezone.utc).strftime("%Y-%m-%d")
        bits = [
            f"{kind_label}: {stem}",
            f"File: {rel_posix}",
            f"Collection: {collection}",
            f"Date: {mtime_iso}",
            f"Size: {round(file_size / 1024.0, 1)} KB",
        ]
        if extra:
            bits.append(extra)
        meta_text = " | ".join(bits)
        return [{
            "chunk_index": 0,
            "page_start": 0,
            "page_end": 0,
            "section": "Metadata",
            "source_type": "media_metadata",
            "content": meta_text,
            "char_len": len(meta_text),
        }]

    def _parse_single_file(
        self,
        path: Path,
        rel_posix: str,
        collection: str,
        chunk_chars: int,
        chunk_overlap: int,
        ocr_min_chars_per_page: int,
        ocr_min_readable_ratio: float,
        precomputed_sha: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        st = path.stat()
        ext = path.suffix.lower()
        now_iso = _utc_now_iso()

        base_rec: Dict[str, Any] = {
            "collection": collection,
            "rel_path": rel_posix,
            "abs_path": str(path),
            "filename": path.name,
            "ext": ext,
            "title": path.stem,
            "author": "",
            "sha256": precomputed_sha or _sha256_file(path),
            "file_size": int(st.st_size),
            "mtime": float(st.st_mtime),
            "page_count": 0,
            "char_count": 0,
            "parse_status": "error",
            "source_type": "none",
            "parse_note": "",
            "indexed_at": now_iso,
        }

        def _meta(kind_label: str, extra: str = "") -> List[Dict[str, Any]]:
            return self._build_metadata_chunk(
                kind_label, path.stem, rel_posix, collection, float(st.st_mtime), int(st.st_size), extra
            )

        try:
            if ext in PDF_EXTS:
                res = _extract_pdf(
                    path,
                    ocr_min_chars_per_page=ocr_min_chars_per_page,
                    ocr_min_readable_ratio=ocr_min_readable_ratio,
                )
                base_rec["title"] = res["title"]
                base_rec["author"] = res["author"]
                base_rec["page_count"] = int(res["page_count"])
                base_rec["parse_status"] = res["parse_status"]
                base_rec["source_type"] = res["source_type"]
                base_rec["parse_note"] = res["parse_note"]
                if res["parse_status"] == "indexed":
                    chunks = _chunk_text_stream(res["segments"], chunk_chars, chunk_overlap)
                    base_rec["char_count"] = sum(c["char_len"] for c in chunks)
                    return base_rec, chunks
                if res["parse_status"] == "needs_ocr":
                    extra = f"Pages: {res['page_count']}" if res["page_count"] else ""
                    chunks = _meta("Scanned PDF (queued for CPU OCR)", extra=extra)
                    base_rec["char_count"] = chunks[0]["char_len"]
                    return base_rec, chunks
                return base_rec, []

            if ext in DOCX_EXTS:
                title, author, segs = _extract_docx(path)
                chunks = _chunk_text_stream(segs, chunk_chars, chunk_overlap)
                base_rec["title"] = title
                base_rec["author"] = author
                base_rec["parse_status"] = "indexed" if chunks else "metadata_only"
                base_rec["source_type"] = "text" if chunks else "media_metadata"
                base_rec["char_count"] = sum(c["char_len"] for c in chunks)
                base_rec["parse_note"] = "DOCX extracted via stdlib XML."
                return base_rec, chunks if chunks else _meta("Empty DOCX")

            if ext in PPTX_EXTS:
                title, author, slide_cnt, segs = _extract_pptx(path)
                chunks = _chunk_text_stream(segs, chunk_chars, chunk_overlap)
                base_rec["title"] = title
                base_rec["author"] = author
                base_rec["page_count"] = slide_cnt
                base_rec["parse_status"] = "indexed" if chunks else "metadata_only"
                base_rec["source_type"] = "text" if chunks else "media_metadata"
                base_rec["char_count"] = sum(c["char_len"] for c in chunks)
                base_rec["parse_note"] = f"PPTX extracted ({slide_cnt} slides) via stdlib XML."
                return base_rec, chunks if chunks else _meta("Empty PPTX")

            if ext in XLSX_EXTS:
                title, author, segs = _extract_xlsx(path)
                chunks = _chunk_text_stream(segs, chunk_chars, chunk_overlap)
                base_rec["title"] = title
                base_rec["author"] = author
                base_rec["page_count"] = len(segs)
                base_rec["parse_status"] = "indexed" if chunks else "metadata_only"
                base_rec["source_type"] = "text" if chunks else "media_metadata"
                base_rec["char_count"] = sum(c["char_len"] for c in chunks)
                base_rec["parse_note"] = f"XLSX extracted ({len(segs)} sheet(s)) via stdlib XML."
                return base_rec, chunks if chunks else _meta("Empty XLSX")

            if ext in EPUB_EXTS:
                title, author, chap_cnt, segs = _extract_epub(path)
                chunks = _chunk_text_stream(segs, chunk_chars, chunk_overlap)
                base_rec["title"] = title
                base_rec["author"] = author
                base_rec["page_count"] = chap_cnt
                base_rec["parse_status"] = "indexed" if chunks else "metadata_only"
                base_rec["source_type"] = "text" if chunks else "media_metadata"
                base_rec["char_count"] = sum(c["char_len"] for c in chunks)
                base_rec["parse_note"] = f"EPUB extracted ({chap_cnt} chapter(s)) via stdlib."
                return base_rec, chunks if chunks else _meta("Empty EPUB")

            if ext in RTF_EXTS:
                title, author, segs = _extract_rtf(path)
                chunks = _chunk_text_stream(segs, chunk_chars, chunk_overlap)
                base_rec["title"] = title
                base_rec["author"] = author
                base_rec["parse_status"] = "indexed" if chunks else "metadata_only"
                base_rec["source_type"] = "text" if chunks else "media_metadata"
                base_rec["char_count"] = sum(c["char_len"] for c in chunks)
                base_rec["parse_note"] = "RTF extracted via stdlib parser."
                return base_rec, chunks if chunks else _meta("Empty RTF")

            if ext in HTML_EXTS:
                title, author, segs = _extract_html(path)
                chunks = _chunk_text_stream(segs, chunk_chars, chunk_overlap)
                base_rec["title"] = title
                base_rec["author"] = author
                base_rec["parse_status"] = "indexed" if chunks else "metadata_only"
                base_rec["source_type"] = "text" if chunks else "media_metadata"
                base_rec["char_count"] = sum(c["char_len"] for c in chunks)
                base_rec["parse_note"] = "HTML parsed cleanly."
                return base_rec, chunks if chunks else _meta("Empty HTML")

            if ext in TEXT_EXTS:
                title, author, segs = _extract_plain_text(path)
                chunks = _chunk_text_stream(segs, chunk_chars, chunk_overlap)
                base_rec["title"] = title
                base_rec["author"] = author
                base_rec["parse_status"] = "indexed" if chunks else "metadata_only"
                base_rec["source_type"] = "text" if chunks else "media_metadata"
                base_rec["char_count"] = sum(c["char_len"] for c in chunks)
                base_rec["parse_note"] = "Plain text/Markdown indexed."
                return base_rec, chunks if chunks else _meta("Empty Text")

            if ext in IMAGE_EXTS:
                chunks = _meta("Image (queued for LFM3 vision captioning)")
                base_rec["parse_status"] = "needs_vision"
                base_rec["source_type"] = "media_metadata"
                base_rec["char_count"] = chunks[0]["char_len"]
                base_rec["parse_note"] = "Cataloged by metadata; queued for LFM3 vision pass."
                return base_rec, chunks

            if ext in AUDIO_EXTS or ext in VIDEO_EXTS:
                if ext in AUDIO_EXTS and _is_music_path(collection, rel_posix):
                    chunks = _meta("Music Audio")
                    base_rec["parse_status"] = "metadata_only"
                    base_rec["source_type"] = "media_metadata"
                    base_rec["char_count"] = chunks[0]["char_len"]
                    base_rec["parse_note"] = "Music collection: metadata indexed only (ASR skipped)."
                    return base_rec, chunks
                kind = "Video (queued for LFM3 ASR)" if ext in VIDEO_EXTS else "Audio (queued for LFM3 ASR)"
                chunks = _meta(kind)
                base_rec["parse_status"] = "needs_asr"
                base_rec["source_type"] = "media_metadata"
                base_rec["char_count"] = chunks[0]["char_len"]
                base_rec["parse_note"] = "Cataloged by metadata; queued for LFM3 ASR pass."
                return base_rec, chunks

            chunks = _meta(f"File ({ext or 'binary'})")
            base_rec["parse_status"] = "metadata_only"
            base_rec["source_type"] = "media_metadata"
            base_rec["char_count"] = chunks[0]["char_len"]
            base_rec["parse_note"] = f"Unsupported content type ({ext}); filename metadata indexed."
            return base_rec, chunks

        except Exception as exc:
            logger.warning("Failed parsing %s: %s", rel_posix, exc)
            err_note = f"Parse error: {exc}"[:300]
            chunks = _meta(f"Unreadable/Encrypted File ({ext})", extra=err_note[:120])
            base_rec["parse_status"] = "error"
            base_rec["source_type"] = "media_metadata"
            base_rec["char_count"] = chunks[0]["char_len"]
            base_rec["parse_note"] = err_note
            return base_rec, chunks

    def _relocate_document(
        self,
        con: sqlite3.Connection,
        doc_id: int,
        new_collection: str,
        new_rel_posix: str,
        new_abs_path: str,
        new_filename: str,
        new_mtime: float,
    ) -> None:
        """
        Relocate an existing document record in place after a folder move/rename,
        preserving 100% of its chunks, OCR, vision captions, ASR transcripts, AND embeddings.
        """
        con.execute(
            """
            UPDATE documents
            SET collection = ?, rel_path = ?, abs_path = ?, filename = ?, mtime = ?
            WHERE doc_id = ?
            """,
            (new_collection, new_rel_posix, new_abs_path, new_filename, new_mtime, doc_id),
        )
        con.execute(
            """
            UPDATE chunks_fts
            SET collection = ?, rel_path = ?
            WHERE rowid IN (SELECT chunk_id FROM chunks WHERE doc_id = ?)
            """,
            (new_collection, new_rel_posix, doc_id),
        )

    def scan_directory(
        self,
        docs_root: str | Path = DEFAULT_VAULT_DOCS_ROOT,
        collection_filter: Optional[str] = None,
        chunk_chars: int = 1400,
        chunk_overlap: int = 200,
        ocr_min_chars_per_page: int = 60,
        ocr_min_readable_ratio: float = 0.25,
        force: bool = False,
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        root = Path(docs_root)
        root.mkdir(parents=True, exist_ok=True)
        norm_filter = (collection_filter or "").strip().lower() or None

        counts = {
            "scanned": 0,
            "unchanged": 0,
            "moved": 0,
            "updated": 0,
            "indexed": 0,
            "needs_ocr": 0,
            "needs_vision": 0,
            "needs_asr": 0,
            "metadata_only": 0,
            "errors": 0,
            "removed": 0,
        }

        with closing(self._connect()) as con:
            existing_map: Dict[str, Dict[str, Any]] = {}
            q_sql = (
                "SELECT doc_id, rel_path, file_size, mtime, sha256, parse_status, ext, chunk_count, page_count "
                "FROM documents"
            )
            params: Tuple[Any, ...] = ()
            if norm_filter:
                q_sql += " WHERE collection = ?"
                params = (norm_filter,)
            for row in con.execute(q_sql, params).fetchall():
                existing_map[row["rel_path"]] = {
                    "doc_id": int(row["doc_id"]),
                    "file_size": int(row["file_size"]),
                    "mtime": float(row["mtime"]),
                    "sha256": str(row["sha256"]),
                    "parse_status": str(row["parse_status"]),
                    "ext": str(row["ext"]).lower(),
                    "chunk_count": int(row["chunk_count"]),
                    "page_count": int(row["page_count"]),
                }

            seen_paths: set[str] = set()
            to_process: List[Tuple[Path, str, str, os.stat_result]] = []
            ocr_meta_backfill: List[Tuple[int, Path, str, str, os.stat_result, int]] = []

            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = [
                    d for d in sorted(dirnames)
                    if not d.startswith(".") and not d.startswith("_") and d != "__pycache__"
                ]
                for fname in sorted(filenames):
                    if fname.startswith(".") or fname.startswith("~$") or fname.lower() in ("thumbs.db", "desktop.ini"):
                        continue
                    fpath = Path(dirpath) / fname
                    try:
                        rel_posix = fpath.relative_to(root).as_posix()
                    except ValueError:
                        continue
                    collection = _derive_collection(rel_posix)
                    if norm_filter and collection != norm_filter:
                        continue

                    seen_paths.add(rel_posix)
                    counts["scanned"] += 1

                    try:
                        st = fpath.stat()
                    except OSError:
                        counts["errors"] += 1
                        continue

                    prev = existing_map.get(rel_posix)
                    ext = fpath.suffix.lower()
                    if (
                        not force
                        and prev is not None
                        and prev["file_size"] == int(st.st_size)
                        and abs(prev["mtime"] - float(st.st_mtime)) < 1e-3
                    ):
                        if prev["parse_status"] == "metadata_only" and ext in NEWLY_SUPPORTED_EXTS:
                            to_process.append((fpath, rel_posix, collection, st))
                            continue
                        if prev["parse_status"] in ("needs_ocr", "error") and prev["chunk_count"] == 0:
                            ocr_meta_backfill.append(
                                (prev["doc_id"], fpath, rel_posix, collection, st, prev["page_count"])
                            )
                            counts["unchanged"] += 1
                            continue
                        counts["unchanged"] += 1
                        continue

                    to_process.append((fpath, rel_posix, collection, st))

            if ocr_meta_backfill:
                with con:
                    for doc_id, fpath, rel_posix, collection, st, page_cnt in ocr_meta_backfill:
                        row = con.execute(
                            "SELECT title, parse_status, parse_note FROM documents WHERE doc_id = ?",
                            (doc_id,),
                        ).fetchone()
                        if row is None:
                            continue
                        if row["parse_status"] == "needs_ocr":
                            extra = f"Pages: {page_cnt}" if page_cnt else ""
                            chunks = self._build_metadata_chunk(
                                "Scanned PDF (queued for CPU OCR)",
                                fpath.stem, rel_posix, collection, float(st.st_mtime), int(st.st_size), extra,
                            )
                        else:
                            chunks = self._build_metadata_chunk(
                                f"Unreadable/Encrypted File ({fpath.suffix.lower()})",
                                fpath.stem, rel_posix, collection, float(st.st_mtime), int(st.st_size),
                                str(row["parse_note"] or "")[:120],
                            )
                        ch = chunks[0]
                        cur = con.execute(
                            """
                            INSERT INTO chunks (
                                doc_id, chunk_index, page_start, page_end, section,
                                source_type, content, char_len
                            ) VALUES (?, 0, 0, 0, 'Metadata', 'media_metadata', ?, ?)
                            """,
                            (doc_id, ch["content"], ch["char_len"]),
                        )
                        con.execute(
                            """
                            INSERT INTO chunks_fts (rowid, content, title, section, collection, rel_path)
                            VALUES (?, ?, ?, 'Metadata', ?, ?)
                            """,
                            (int(cur.lastrowid), ch["content"], row["title"], collection, rel_posix),
                        )
                        con.execute(
                            """
                            UPDATE documents
                            SET char_count = ?, chunk_count = 1, source_type = 'media_metadata'
                            WHERE doc_id = ?
                            """,
                            (ch["char_len"], doc_id),
                        )

            stale_set = {rp for rp in existing_map.keys() if rp not in seen_paths}
            stale_by_sig: Dict[Tuple[str, int], List[Tuple[int, str]]] = {}
            stale_sizes: set[int] = set()
            if not force and stale_set:
                for rp in sorted(stale_set):
                    info = existing_map[rp]
                    sig = (info["sha256"], info["file_size"])
                    stale_by_sig.setdefault(sig, []).append((info["doc_id"], rp))
                    stale_sizes.add(info["file_size"])

            for fpath, rel_posix, collection, st in to_process:
                pre_sha: Optional[str] = None
                if not force and rel_posix not in existing_map and int(st.st_size) in stale_sizes:
                    try:
                        pre_sha = _sha256_file(fpath)
                    except OSError:
                        counts["errors"] += 1
                        continue
                    candidates = stale_by_sig.get((pre_sha, int(st.st_size)))
                    if candidates:
                        old_doc_id, old_rel = candidates.pop(0)
                        stale_set.discard(old_rel)
                        with con:
                            self._relocate_document(
                                con,
                                doc_id=old_doc_id,
                                new_collection=collection,
                                new_rel_posix=rel_posix,
                                new_abs_path=str(fpath),
                                new_filename=fpath.name,
                                new_mtime=float(st.st_mtime),
                            )
                        counts["moved"] += 1
                        continue

                doc_rec, chunks = self._parse_single_file(
                    path=fpath,
                    rel_posix=rel_posix,
                    collection=collection,
                    chunk_chars=chunk_chars,
                    chunk_overlap=chunk_overlap,
                    ocr_min_chars_per_page=ocr_min_chars_per_page,
                    ocr_min_readable_ratio=ocr_min_readable_ratio,
                    precomputed_sha=pre_sha,
                )
                with con:
                    self._upsert_document_and_chunks(con, doc_rec, chunks)

                counts["updated"] += 1
                st_key = doc_rec["parse_status"]
                if st_key in counts:
                    counts[st_key] += 1
                else:
                    counts["errors"] += 1

            if stale_set:
                with con:
                    for rp in sorted(stale_set):
                        doc_id = existing_map[rp]["doc_id"]
                        self._delete_doc_chunks(con, doc_id)
                        con.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
                        counts["removed"] += 1

        if counts["moved"] or counts["updated"] or counts["removed"]:
            self._invalidate_vec_cache()

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {
            "ok": True,
            "docs_root": str(root),
            "collection_filter": norm_filter,
            "elapsed_ms": elapsed_ms,
            **counts,
        }

    def get_stats(self, embed_model_id: Optional[str] = None) -> Dict[str, Any]:
        target_model = embed_model_id or (getattr(self._embedder, "model_id", None) if self._embedder else None)
        with closing(self._connect()) as con:
            ver_row = con.execute(
                "SELECT value FROM vault_meta WHERE key = 'schema_version'"
            ).fetchone()
            schema_version = int(ver_row["value"]) if ver_row else VAULT_SCHEMA_VERSION

            status_rows = con.execute(
                "SELECT parse_status, COUNT(*) AS cnt FROM documents GROUP BY parse_status"
            ).fetchall()
            by_status = {r["parse_status"]: int(r["cnt"]) for r in status_rows}
            total_docs = sum(by_status.values())
            total_chunks = int(con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
            col_count = int(con.execute("SELECT COUNT(DISTINCT collection) FROM documents").fetchone()[0])
            if target_model:
                embedded_chunks = int(
                    con.execute("SELECT COUNT(*) FROM chunk_embeddings WHERE model = ?", (target_model,)).fetchone()[0]
                )
            else:
                embedded_chunks = int(con.execute("SELECT COUNT(*) FROM chunk_embeddings").fetchone()[0])

        db_size_mb = round(self.db_path.stat().st_size / (1024 * 1024), 2) if self.db_path.exists() else 0.0
        return {
            "schema_version": schema_version,
            "db_path": str(self.db_path),
            "db_size_mb": db_size_mb,
            "total_documents": total_docs,
            "total_chunks": total_chunks,
            "embedded_chunks": embedded_chunks,
            "unembedded_chunks": max(0, total_chunks - embedded_chunks),
            "collections_count": col_count,
            "indexed": by_status.get("indexed", 0),
            "needs_ocr": by_status.get("needs_ocr", 0),
            "needs_vision": by_status.get("needs_vision", 0),
            "needs_asr": by_status.get("needs_asr", 0),
            "metadata_only": by_status.get("metadata_only", 0),
            "errors": by_status.get("error", 0),
        }

    def list_collections(self) -> List[Dict[str, Any]]:
        with closing(self._connect()) as con:
            rows = con.execute(
                """
                SELECT
                    collection,
                    COUNT(*) AS total_docs,
                    SUM(CASE WHEN LOWER(ext) IN ('.bmp','.gif','.heic','.jpeg','.jpg','.png','.tif','.tiff','.webp') THEN 1 ELSE 0 END) AS images,
                    SUM(CASE WHEN LOWER(ext) IN ('.avi','.m4v','.mkv','.mov','.mp4','.webm','.wmv') THEN 1 ELSE 0 END) AS videos,
                    SUM(CASE WHEN LOWER(ext) NOT IN ('.aac','.avi','.bmp','.flac','.gif','.heic','.jpeg','.jpg','.m4a','.m4v','.mkv','.mov','.mp3','.mp4','.ogg','.opus','.png','.tif','.tiff','.wav','.webm','.webp','.wma','.wmv') THEN 1 ELSE 0 END) AS documents,
                    SUM(CASE WHEN parse_status = 'indexed' THEN 1 ELSE 0 END) AS indexed,
                    SUM(CASE WHEN parse_status = 'needs_ocr' THEN 1 ELSE 0 END) AS needs_ocr,
                    SUM(CASE WHEN parse_status = 'needs_vision' THEN 1 ELSE 0 END) AS needs_vision,
                    SUM(CASE WHEN parse_status = 'needs_asr' THEN 1 ELSE 0 END) AS needs_asr,
                    SUM(CASE WHEN parse_status = 'metadata_only' THEN 1 ELSE 0 END) AS metadata_only,
                    SUM(CASE WHEN parse_status = 'error' THEN 1 ELSE 0 END) AS errors,
                    COALESCE(SUM(chunk_count), 0) AS total_chunks,
                    COALESCE(SUM(page_count), 0) AS total_pages
                FROM documents
                GROUP BY collection
                ORDER BY collection ASC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def list_documents(
        self,
        collection: Optional[str] = None,
        parse_status: Optional[str] = None,
        limit: int = 100,
        filename_filter: Optional[str] = None,
        media_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        limit = max(1, min(500, int(limit)))
        clauses: List[str] = []
        params: List[Any] = []
        if collection and collection.strip():
            clauses.append("collection = ?")
            params.append(collection.strip().lower())
        if parse_status and parse_status.strip():
            clauses.append("parse_status = ?")
            params.append(parse_status.strip().lower())
        if filename_filter and filename_filter.strip():
            clauses.append("LOWER(rel_path) LIKE ?")
            params.append(f"%{filename_filter.strip().lower()}%")
        mt_sql, mt_p = _media_type_sql(_normalize_media_type(media_type))
        if mt_sql:
            clauses.append(mt_sql); params.extend(mt_p)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"""
            SELECT doc_id, collection, rel_path, filename, ext, title, author,
                   file_size, page_count, char_count, chunk_count,
                   parse_status, source_type, parse_note, indexed_at
            FROM documents
            {where}
            ORDER BY collection ASC, rel_path ASC
            LIMIT ?
        """
        params.append(limit)
        with closing(self._connect()) as con:
            out = [dict(r) for r in con.execute(sql, params).fetchall()]
            for d in out: d["media_kind"] = _ext_media_kind(str(d.get("rel_path") or ""))
            return out

    # ------------------------------------------------------------------
    # CPU-Side Semantic Vector Storage, Queue & Blocked int8 Search
    # ------------------------------------------------------------------
    def count_unembedded_chunks(
        self,
        model_id: str,
        collection: Optional[str] = None,
    ) -> int:
        norm_col = (collection or "").strip().lower() or None
        with closing(self._connect()) as con:
            if norm_col:
                sql = """
                    SELECT COUNT(*)
                    FROM chunks c
                    JOIN documents d ON d.doc_id = c.doc_id
                    LEFT JOIN chunk_embeddings e
                        ON e.chunk_id = c.chunk_id AND e.model = ?
                    WHERE e.chunk_id IS NULL AND d.collection = ?
                """
                return int(con.execute(sql, (model_id, norm_col)).fetchone()[0])
            sql = """
                SELECT COUNT(*)
                FROM chunks c
                LEFT JOIN chunk_embeddings e
                    ON e.chunk_id = c.chunk_id AND e.model = ?
                WHERE e.chunk_id IS NULL
            """
            return int(con.execute(sql, (model_id,)).fetchone()[0])

    def get_unembedded_chunks(
        self,
        model_id: str,
        collection: Optional[str] = None,
        limit: int = 32,
    ) -> List[Dict[str, Any]]:
        """
        Fetch chunks missing an embedding for `model_id`.
        Orders smaller documents first so personal/medical/SSA/legal/advocacy/active-project
        records become semantically searchable quickly ahead of multi-hundred-page volumes.
        """
        limit = max(1, min(256, int(limit)))
        norm_col = (collection or "").strip().lower() or None
        clauses = ["e.chunk_id IS NULL"]
        params: List[Any] = [model_id]
        if norm_col:
            clauses.append("d.collection = ?")
            params.append(norm_col)
        where = " AND ".join(clauses)
        sql = f"""
            SELECT c.chunk_id, c.doc_id, d.collection, d.rel_path, d.title, c.section, c.content
            FROM chunks c
            JOIN documents d ON d.doc_id = c.doc_id
            LEFT JOIN chunk_embeddings e
                ON e.chunk_id = c.chunk_id AND e.model = ?
            WHERE {where}
            ORDER BY d.chunk_count ASC, c.chunk_id ASC
            LIMIT ?
        """
        params.append(limit)
        with closing(self._connect()) as con:
            return [dict(r) for r in con.execute(sql, params).fetchall()]

    def save_chunk_embeddings(
        self,
        rows: Sequence[Tuple[int, str, int, float, bytes]],
    ) -> int:
        """Bulk-insert (chunk_id, model, dim, scale, int8_vec_bytes) inside one transaction."""
        if not rows:
            return 0
        with closing(self._connect()) as con:
            with con:
                con.executemany(
                    """
                    INSERT OR REPLACE INTO chunk_embeddings (chunk_id, model, dim, scale, vec)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    rows,
                )
        self._invalidate_vec_cache()
        return len(rows)

    def _ensure_vec_cache(self, model_id: str) -> bool:
        """
        Lazily load normalized int8 embeddings for `model_id` into contiguous NumPy arrays.
        Memory footprint: ~786 bytes/chunk (~210 MB for 267k chunks at 768-dim).
        """
        with self._vec_lock:
            if not self._vec_dirty and self._vec_model == model_id:
                return self._vec_matrix is not None and self._vec_matrix.shape[0] > 0

            t0 = time.perf_counter()
            with closing(self._connect()) as con:
                meta = con.execute(
                    "SELECT COUNT(*) AS cnt, MAX(dim) AS dim FROM chunk_embeddings WHERE model = ?",
                    (model_id,),
                ).fetchone()
                n = int(meta["cnt"]) if meta else 0
                dim = int(meta["dim"] or 0) if meta else 0

                if n == 0 or dim == 0:
                    self._vec_model = model_id
                    self._vec_dim = 0
                    self._vec_chunk_ids = None
                    self._vec_doc_ids = None
                    self._vec_col_ids = None
                    self._vec_col_map = {}
                    self._vec_doc_rel_lower = {}
                    self._vec_scales = None
                    self._vec_matrix = None
                    self._vec_dirty = False
                    return False

                chunk_ids = np.empty(n, dtype=np.int64)
                doc_ids = np.empty(n, dtype=np.int64)
                col_ids = np.empty(n, dtype=np.int16)
                scales = np.empty(n, dtype=np.float32)
                matrix = np.empty((n, dim), dtype=np.int8)
                col_map: Dict[str, int] = {}
                doc_rel_lower: Dict[int, str] = {}

                cur = con.execute(
                    """
                    SELECT e.chunk_id, c.doc_id, d.collection, d.rel_path, e.scale, e.vec
                    FROM chunk_embeddings e
                    JOIN chunks c ON c.chunk_id = e.chunk_id
                    JOIN documents d ON d.doc_id = c.doc_id
                    WHERE e.model = ? AND e.dim = ?
                    """,
                    (model_id, dim),
                )
                i = 0
                for row in cur:
                    blob = row["vec"]
                    if len(blob) != dim:
                        continue
                    cid = int(row["chunk_id"])
                    did = int(row["doc_id"])
                    col = str(row["collection"])
                    col_idx = col_map.get(col)
                    if col_idx is None:
                        col_idx = len(col_map)
                        col_map[col] = col_idx
                    if did not in doc_rel_lower:
                        doc_rel_lower[did] = str(row["rel_path"]).lower()

                    chunk_ids[i] = cid
                    doc_ids[i] = did
                    col_ids[i] = col_idx
                    scales[i] = float(row["scale"])
                    matrix[i] = np.frombuffer(blob, dtype=np.int8)
                    i += 1

                if i < n:
                    chunk_ids = chunk_ids[:i]
                    doc_ids = doc_ids[:i]
                    col_ids = col_ids[:i]
                    scales = scales[:i]
                    matrix = matrix[:i]

            self._vec_model = model_id
            self._vec_dim = dim
            self._vec_chunk_ids = chunk_ids
            self._vec_doc_ids = doc_ids
            self._vec_col_ids = col_ids
            self._vec_col_map = col_map
            self._vec_doc_rel_lower = doc_rel_lower
            self._vec_scales = scales
            self._vec_matrix = matrix
            self._vec_dirty = False
            logger.info(
                "Loaded %d int8 chunk embeddings (%d-dim, ~%.1f MB) in %.0fms",
                int(matrix.shape[0]),
                dim,
                (matrix.nbytes + scales.nbytes + chunk_ids.nbytes + doc_ids.nbytes) / (1024 * 1024),
                (time.perf_counter() - t0) * 1000.0,
            )
            return int(matrix.shape[0]) > 0

    def _semantic_search_ids(
        self,
        query_vec: np.ndarray,
        model_id: str,
        collection: Optional[str] = None,
        filename_filter: Optional[str] = None,
        top_k: int = 30,
        media_type: Optional[str] = None,
        min_cosine: float = 0.55,
    ) -> List[Tuple[int, float]]:
        """
        Blocked int8 cosine similarity over cached vectors (zero giant float32 allocation).
        Returns [(chunk_id, cosine_score), ...] sorted descending.
        """
        if not self._ensure_vec_cache(model_id):
            return []

        with self._vec_lock:
            if self._vec_matrix is None or self._vec_chunk_ids is None or self._vec_scales is None:
                return []
            if query_vec.shape[0] != self._vec_dim:
                return []

            n = int(self._vec_matrix.shape[0])
            indices: Optional[np.ndarray] = None

            if collection:
                col_idx = self._vec_col_map.get(collection)
                if col_idx is None:
                    return []
                assert self._vec_col_ids is not None
                indices = np.flatnonzero(self._vec_col_ids == col_idx)
                if indices.size == 0:
                    return []

            if filename_filter:
                allowed_dids = {
                    did for did, rp_l in self._vec_doc_rel_lower.items()
                    if filename_filter in rp_l
                }
                if not allowed_dids:
                    return []
                assert self._vec_doc_ids is not None
                if indices is None:
                    mask = np.isin(self._vec_doc_ids, list(allowed_dids))
                    indices = np.flatnonzero(mask)
                else:
                    mask = np.isin(self._vec_doc_ids[indices], list(allowed_dids))
                    indices = indices[mask]
                if indices.size == 0:
                    return []

            if media_type:
                allowed_mt = {did for did, rp_l in self._vec_doc_rel_lower.items() if _matches_media_type(rp_l, media_type)}
                if not allowed_mt: return []
                assert self._vec_doc_ids is not None
                indices = np.flatnonzero(np.isin(self._vec_doc_ids, list(allowed_mt))) if indices is None else indices[np.isin(self._vec_doc_ids[indices], list(allowed_mt))]
                if indices.size == 0: return []
            q_f32 = np.asarray(query_vec, dtype=np.float32)
            block_size = 16384

            if indices is not None:
                m = int(indices.size)
                scores = np.empty(m, dtype=np.float32)
                for start in range(0, m, block_size):
                    end = min(m, start + block_size)
                    blk_idx = indices[start:end]
                    blk_mat = self._vec_matrix[blk_idx].astype(np.float32)
                    scores[start:end] = (blk_mat @ q_f32) * self._vec_scales[blk_idx]
                cand_cids = self._vec_chunk_ids[indices]
            else:
                scores = np.empty(n, dtype=np.float32)
                for start in range(0, n, block_size):
                    end = min(n, start + block_size)
                    blk_mat = self._vec_matrix[start:end].astype(np.float32)
                    scores[start:end] = (blk_mat @ q_f32) * self._vec_scales[start:end]
                cand_cids = self._vec_chunk_ids

            k = min(int(top_k), int(scores.size))
            if k <= 0:
                return []
            if scores.size > k:
                part = np.argpartition(scores, -k)[-k:]
                order = part[np.argsort(scores[part])[::-1]]
            else:
                order = np.argsort(scores)[::-1]

            results: List[Tuple[int, float]] = []
            for pos in order:
                sc = float(scores[pos])
                if sc >= min_cosine:
                    results.append((int(cand_cids[pos]), sc))
            return results

    def _fetch_chunks_metadata(self, chunk_ids: Sequence[int]) -> Dict[int, sqlite3.Row]:
        if not chunk_ids:
            return {}
        placeholders = ",".join("?" for _ in chunk_ids)
        sql = f"""
            SELECT
                c.chunk_id,
                c.doc_id,
                c.chunk_index,
                c.page_start,
                c.page_end,
                c.section,
                c.source_type,
                c.char_len,
                c.content,
                d.collection,
                d.rel_path,
                d.title,
                d.author,
                d.parse_status
            FROM chunks c
            JOIN documents d ON d.doc_id = c.doc_id
            WHERE c.chunk_id IN ({placeholders})
        """
        with closing(self._connect()) as con:
            rows = con.execute(sql, list(chunk_ids)).fetchall()
        return {int(r["chunk_id"]): r for r in rows}

    def search(
        self,
        query: str,
        collection: Optional[str] = None,
        filename_filter: Optional[str] = None,
        limit: int = 6,
        use_semantic: bool = True,
        media_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        limit = max(1, min(20, int(limit)))
        norm_col = (collection or "").strip().lower() or None
        norm_fn = (filename_filter or "").strip().lower() or None
        norm_mt = _normalize_media_type(media_type)

        q_clean = (query or "").strip()
        if not q_clean:
            return {"query": query, "collection": norm_col, "match_mode": "none", "hit_count": 0, "hits": []}

        # 1. Lexical FTS5 BM25 pass
        cand_k = max(limit * 4, self._semantic_candidate_k)
        fts_and = build_fts_query(q_clean, mode="and")
        lex_mode = "none"
        lex_rows: List[sqlite3.Row] = []

        def _run_fts(fts_expr: str, fetch_limit: int) -> List[sqlite3.Row]:
            clauses = ["chunks_fts MATCH ?"]
            params: List[Any] = [fts_expr]
            if norm_col:
                clauses.append("d.collection = ?")
                params.append(norm_col)
            if norm_fn:
                clauses.append("LOWER(d.rel_path) LIKE ?")
                params.append(f"%{norm_fn}%")
            mt_sql, mt_p = _media_type_sql(norm_mt, "d.")
            if mt_sql:
                clauses.append(mt_sql); params.extend(mt_p)
            where = " AND ".join(clauses)
            sql = f"""
                SELECT
                    c.chunk_id,
                    c.doc_id,
                    c.chunk_index,
                    c.page_start,
                    c.page_end,
                    c.section,
                    c.source_type,
                    c.char_len,
                    d.collection,
                    d.rel_path,
                    d.title,
                    d.author,
                    d.parse_status,
                    bm25(chunks_fts, 10.0, 4.0, 2.0, 1.0, 1.5) AS score,
                    snippet(chunks_fts, 0, '<<', '>>', ' ... ', 44) AS snippet
                FROM chunks_fts
                JOIN chunks c ON c.chunk_id = chunks_fts.rowid
                JOIN documents d ON d.doc_id = c.doc_id
                WHERE {where}
                ORDER BY score ASC
                LIMIT ?
            """
            params.append(fetch_limit)
            with closing(self._connect()) as con:
                return con.execute(sql, params).fetchall()

        if fts_and:
            lex_rows = _run_fts(fts_and, cand_k)
            if lex_rows:
                lex_mode = "and"
            else:
                fts_or = build_fts_query(q_clean, mode="or")
                if fts_or and fts_or != fts_and:
                    lex_rows = _run_fts(fts_or, cand_k)
                    if lex_rows:
                        lex_mode = "or_fallback"

        # 2. Optional CPU semantic pass
        sem_hits: List[Tuple[int, float]] = []
        if use_semantic and self._embedder is not None:
            model_id = str(getattr(self._embedder, "model_id", ""))
            if model_id and self._ensure_vec_cache(model_id):
                q_vec = self._embedder.embed_query(q_clean)
                if q_vec is not None:
                    sem_hits = self._semantic_search_ids(
                        query_vec=q_vec,
                        model_id=model_id,
                        collection=norm_col,
                        filename_filter=norm_fn,
                        top_k=cand_k,
                        media_type=norm_mt,
                    )

        # 3. Pure BM25 fast path if semantic unavailable or no embeddings yet
        if not sem_hits:
            hits: List[Dict[str, Any]] = []
            for r in lex_rows[:limit]:
                hits.append({
                    "doc_id": int(r["doc_id"]),
                    "chunk_index": int(r["chunk_index"]),
                    "collection": r["collection"],
                    "title": r["title"],
                    "author": r["author"],
                    "rel_path": r["rel_path"],
                    "ext": posixpath.splitext(str(r["rel_path"] or "").lower())[1],
                    "media_kind": _ext_media_kind(str(r["rel_path"] or "")),
                    "page_start": int(r["page_start"]),
                    "page_end": int(r["page_end"]),
                    "section": r["section"],
                    "source_type": r["source_type"],
                    "match_source": "lexical",
                    "citation": format_citation(
                        r["title"], r["rel_path"], int(r["page_start"]), int(r["page_end"]), r["section"]
                    ),
                    "snippet": r["snippet"],
                    "bm25_score": round(float(r["score"]), 3),
                })
            return {
                "query": query,
                "collection": norm_col,
                "match_mode": lex_mode,
                "hit_count": len(hits),
                "hits": hits,
            }

        # 4. Reciprocal Rank Fusion (RRF) of BM25 + Semantic
        rrf_k = float(self._hybrid_rrf_k)
        # Down-weight noisy OR-fallback lexical matches relative to semantic hits
        lex_weight = 1.0 if lex_mode == "and" else 0.60
        sem_weight = 1.0

        lex_by_cid: Dict[int, Tuple[int, sqlite3.Row]] = {}
        for rank, row in enumerate(lex_rows, start=1):
            lex_by_cid[int(row["chunk_id"])] = (rank, row)

        sem_by_cid: Dict[int, Tuple[int, float]] = {}
        for rank, (cid, cos) in enumerate(sem_hits, start=1):
            sem_by_cid[cid] = (rank, cos)

        all_cids = set(lex_by_cid.keys()) | set(sem_by_cid.keys())
        scored: List[Tuple[float, int]] = []
        for cid in all_cids:
            score = 0.0
            if cid in lex_by_cid:
                score += lex_weight / (rrf_k + lex_by_cid[cid][0])
            if cid in sem_by_cid:
                score += sem_weight / (rrf_k + sem_by_cid[cid][0])
            scored.append((score, cid))

        scored.sort(key=lambda x: x[0], reverse=True)
        top_scored = scored[:limit]

        # Hydrate metadata for semantic-only winners in one batched query
        missing_cids = [cid for _, cid in top_scored if cid not in lex_by_cid]
        hydrated = self._fetch_chunks_metadata(missing_cids)

        hits_out: List[Dict[str, Any]] = []
        for rrf_sc, cid in top_scored:
            in_lex = cid in lex_by_cid
            in_sem = cid in sem_by_cid
            if in_lex:
                r = lex_by_cid[cid][1]
                snippet = r["snippet"]
                bm25_val: Optional[float] = round(float(r["score"]), 3)
            else:
                r = hydrated.get(cid)
                if r is None:
                    continue
                snippet = _make_excerpt(r["content"])
                bm25_val = None

            sem_val: Optional[float] = round(sem_by_cid[cid][1], 3) if in_sem else None
            match_src = "hybrid" if (in_lex and in_sem) else ("lexical" if in_lex else "semantic")

            hit_dict: Dict[str, Any] = {
                "doc_id": int(r["doc_id"]),
                "chunk_index": int(r["chunk_index"]),
                "collection": r["collection"],
                "title": r["title"],
                "author": r["author"],
                "rel_path": r["rel_path"],
                "ext": posixpath.splitext(str(r["rel_path"] or "").lower())[1],
                "media_kind": _ext_media_kind(str(r["rel_path"] or "")),
                "page_start": int(r["page_start"]),
                "page_end": int(r["page_end"]),
                "section": r["section"],
                "source_type": r["source_type"],
                "match_source": match_src,
                "citation": format_citation(
                    r["title"], r["rel_path"], int(r["page_start"]), int(r["page_end"]), r["section"]
                ),
                "snippet": snippet,
                "rrf_score": round(rrf_sc, 5),
            }
            if bm25_val is not None:
                hit_dict["bm25_score"] = bm25_val
            if sem_val is not None:
                hit_dict["semantic_score"] = sem_val
            hits_out.append(hit_dict)

        final_mode = "hybrid_rrf" if lex_rows else "semantic_only"
        return {
            "query": query,
            "collection": norm_col,
            "match_mode": final_mode,
            "hit_count": len(hits_out),
            "hits": hits_out,
        }

    def read_chunk(
        self,
        doc_id: int,
        chunk_index: int = 0,
        window: int = 1,
    ) -> Dict[str, Any]:
        window = max(0, min(3, int(window)))
        lo = max(0, int(chunk_index) - window)
        hi = int(chunk_index) + window

        with closing(self._connect()) as con:
            doc = con.execute(
                """
                SELECT doc_id, collection, rel_path, title, author, page_count,
                       chunk_count, parse_status, source_type
                FROM documents
                WHERE doc_id = ?
                """,
                (int(doc_id),),
            ).fetchone()
            if doc is None:
                return {"ok": False, "error": f"Document doc_id={doc_id} not found."}

            rows = con.execute(
                """
                SELECT chunk_index, page_start, page_end, section, source_type, content, char_len
                FROM chunks
                WHERE doc_id = ? AND chunk_index BETWEEN ? AND ?
                ORDER BY chunk_index ASC
                """,
                (int(doc_id), lo, hi),
            ).fetchall()

        chunks_out = [
            {
                "chunk_index": int(r["chunk_index"]),
                "page_start": int(r["page_start"]),
                "page_end": int(r["page_end"]),
                "section": r["section"],
                "source_type": r["source_type"],
                "citation": format_citation(
                    doc["title"], doc["rel_path"], int(r["page_start"]), int(r["page_end"]), r["section"]
                ),
                "content": r["content"],
            }
            for r in rows
        ]
        return {
            "ok": True,
            "doc_id": int(doc["doc_id"]),
            "collection": doc["collection"],
            "rel_path": doc["rel_path"],
            "title": doc["title"],
            "author": doc["author"],
            "page_count": int(doc["page_count"]),
            "total_chunks": int(doc["chunk_count"]),
            "parse_status": doc["parse_status"],
            "chunks": chunks_out,
        }

    def get_document_by_id(self, doc_id: int) -> Optional[Dict[str, Any]]:
        with closing(self._connect()) as con:
            row = con.execute(
                """
                SELECT doc_id, collection, rel_path, abs_path, filename, ext, title, author,
                       file_size, page_count, char_count, chunk_count,
                       parse_status, source_type, parse_note, indexed_at
                FROM documents
                WHERE doc_id = ?
                """,
                (int(doc_id),),
            ).fetchone()
            return dict(row) if row is not None else None

    def count_enrichment_queue(
        self,
        kind: str = "all",
        collection: Optional[str] = None,
    ) -> int:
        norm_kind = (kind or "all").strip().lower()
        status_map = {
            "ocr": ("needs_ocr",),
            "vision": ("needs_vision",),
            "asr": ("needs_asr",),
            "media": ("needs_asr", "needs_vision"),
            "all": ("needs_ocr", "needs_asr", "needs_vision"),
        }
        statuses = status_map.get(norm_kind, ("needs_ocr", "needs_asr", "needs_vision"))
        placeholders = ",".join("?" for _ in statuses)
        clauses = [f"parse_status IN ({placeholders})"]
        params: List[Any] = list(statuses)
        if collection and collection.strip():
            clauses.append("collection = ?")
            params.append(collection.strip().lower())
        sql = f"SELECT COUNT(*) FROM documents WHERE {' AND '.join(clauses)}"
        with closing(self._connect()) as con:
            return int(con.execute(sql, params).fetchone()[0])

    def get_enrichment_queue(
        self,
        kind: str = "all",
        collection: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        """
        Fetch queued items in priority order:
          1. needs_ocr (CPU-only, smallest page_count first)
          2. needs_asr (small queue, clears fast)
          3. needs_vision (idle GPU background)
        """
        limit = max(1, min(500, int(limit)))
        norm_kind = (kind or "all").strip().lower()
        status_map = {
            "ocr": ("needs_ocr",),
            "vision": ("needs_vision",),
            "asr": ("needs_asr",),
            "media": ("needs_asr", "needs_vision"),
            "all": ("needs_ocr", "needs_asr", "needs_vision"),
        }
        statuses = status_map.get(norm_kind, ("needs_ocr", "needs_asr", "needs_vision"))

        placeholders = ",".join("?" for _ in statuses)
        clauses = [f"parse_status IN ({placeholders})"]
        params: List[Any] = list(statuses)

        if collection and collection.strip():
            clauses.append("collection = ?")
            params.append(collection.strip().lower())

        where = " AND ".join(clauses)
        sql = f"""
            SELECT doc_id, collection, rel_path, abs_path, filename, ext, title,
                   file_size, page_count, parse_status, source_type, parse_note
            FROM documents
            WHERE {where}
            ORDER BY
                CASE parse_status
                    WHEN 'needs_ocr' THEN 1
                    WHEN 'needs_asr' THEN 2
                    WHEN 'needs_vision' THEN 3
                    ELSE 4
                END ASC,
                CASE WHEN parse_status = 'needs_ocr' THEN page_count ELSE 0 END ASC,
                collection ASC,
                rel_path ASC
            LIMIT ?
        """
        params.append(limit)
        with closing(self._connect()) as con:
            return [dict(r) for r in con.execute(sql, params).fetchall()]

    def mark_document_metadata_only(
        self,
        doc_id: int,
        parse_note: str,
        kind_label: str = "Archived Media",
    ) -> bool:
        """
        Transition permanently skipped/silent/empty media out of needs_asr / needs_vision / needs_ocr
        into metadata_only while keeping a searchable filename metadata chunk.
        """
        now_iso = _utc_now_iso()
        with closing(self._connect()) as con:
            doc = con.execute(
                "SELECT doc_id, collection, rel_path, filename, title, file_size, mtime FROM documents WHERE doc_id = ?",
                (int(doc_id),),
            ).fetchone()
            if doc is None:
                return False

            chunks = self._build_metadata_chunk(
                kind_label,
                Path(doc["filename"]).stem,
                doc["rel_path"],
                doc["collection"],
                float(doc["mtime"]),
                int(doc["file_size"]),
                extra=parse_note[:140],
            )
            ch = chunks[0]
            with con:
                self._delete_doc_chunks(con, int(doc_id))
                cur = con.execute(
                    """
                    INSERT INTO chunks (
                        doc_id, chunk_index, page_start, page_end, section,
                        source_type, content, char_len
                    ) VALUES (?, 0, 0, 0, 'Metadata', 'media_metadata', ?, ?)
                    """,
                    (int(doc_id), ch["content"], ch["char_len"]),
                )
                con.execute(
                    """
                    INSERT INTO chunks_fts (rowid, content, title, section, collection, rel_path)
                    VALUES (?, ?, ?, 'Metadata', ?, ?)
                    """,
                    (int(cur.lastrowid), ch["content"], doc["title"], doc["collection"], doc["rel_path"]),
                )
                con.execute(
                    """
                    UPDATE documents
                    SET char_count = ?, chunk_count = 1, parse_status = 'metadata_only',
                        source_type = 'media_metadata', parse_note = ?, indexed_at = ?
                    WHERE doc_id = ?
                    """,
                    (ch["char_len"], parse_note[:300], now_iso, int(doc_id)),
                )
        self._invalidate_vec_cache()
        return True

    def save_ocr_segments(
        self,
        doc_id: int,
        segments: List[Tuple[int, str, str]],
        parse_note: str,
        chunk_chars: int = 1400,
        chunk_overlap: int = 200,
    ) -> int:
        """
        Chunk OCR'd page segments with full page_start/page_end citations and atomically
        promote the PDF from needs_ocr -> indexed. Returns number of chunks saved.
        """
        chunks = _chunk_text_stream(segments, chunk_chars=chunk_chars, chunk_overlap=chunk_overlap)
        if not chunks:
            self.mark_document_metadata_only(
                doc_id,
                parse_note=parse_note or "CPU OCR completed: no legible text detected.",
                kind_label="Scanned PDF (no legible text)",
            )
            return 0
        self.save_enriched_chunks(
            doc_id=doc_id,
            chunks=chunks,
            source_type="ocr_text",
            parse_note=parse_note,
            new_status="indexed",
        )
        return len(chunks)

    def save_enriched_chunks(
        self,
        doc_id: int,
        chunks: List[Dict[str, Any]],
        source_type: str,
        parse_note: str,
        new_status: str = "indexed",
    ) -> bool:
        """
        Atomically replace a queued file's placeholder chunk with CPU OCR text,
        LFM3-Omni vision captions, or timestamped ASR transcripts and update FTS5.
        """
        now_iso = _utc_now_iso()
        with closing(self._connect()) as con:
            doc = con.execute(
                "SELECT doc_id, collection, rel_path, title FROM documents WHERE doc_id = ?",
                (int(doc_id),),
            ).fetchone()
            if doc is None:
                return False

            with con:
                self._delete_doc_chunks(con, int(doc_id))
                total_chars = 0
                saved_cnt = 0
                for ch in chunks:
                    content = str(ch.get("content") or "").strip()
                    if not content:
                        continue
                    char_len = len(content)
                    total_chars += char_len
                    section = str(ch.get("section") or "")
                    cur = con.execute(
                        """
                        INSERT INTO chunks (
                            doc_id, chunk_index, page_start, page_end, section,
                            source_type, content, char_len
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            int(doc_id),
                            saved_cnt,
                            int(ch.get("page_start", 0)),
                            int(ch.get("page_end", 0)),
                            section,
                            source_type,
                            content,
                            char_len,
                        ),
                    )
                    chunk_id = int(cur.lastrowid)
                    con.execute(
                        """
                        INSERT INTO chunks_fts (rowid, content, title, section, collection, rel_path)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            chunk_id,
                            content,
                            doc["title"],
                            section,
                            doc["collection"],
                            doc["rel_path"],
                        ),
                    )
                    saved_cnt += 1

                con.execute(
                    """
                    UPDATE documents
                    SET char_count = ?, chunk_count = ?, parse_status = ?,
                        source_type = ?, parse_note = ?, indexed_at = ?
                    WHERE doc_id = ?
                    """,
                    (
                        total_chars,
                        saved_cnt,
                        new_status,
                        source_type,
                        parse_note[:300],
                        now_iso,
                        int(doc_id),
                    ),
                )
        self._invalidate_vec_cache()
        return True