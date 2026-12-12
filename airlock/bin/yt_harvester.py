"""CSVA Airlock YouTube Channel & Video Transcript Harvester (yt-dlp + stdlib)."""
from __future__ import annotations

import argparse
import html
import json
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import airlock_db as db

_VTT_TIME_RE = re.compile(r"^\d{2}:\d{2}:\d{2}\.\d{3}\s*-->\s*\d{2}:\d{2}:\d{2}\.\d{3}")
_TAG_RE = re.compile(r"<[^>]+>")


def _run_ytdlp(args: List[str], timeout: int = 90) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-m", "yt_dlp", "--no-warnings", "--no-color"] + args
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def _fmt_duration(sec: int) -> str:
    sec = max(0, int(sec or 0))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _parse_upload_date(raw: str) -> Tuple[str, str]:
    raw = (raw or "").strip()
    if len(raw) == 8 and raw.isdigit():
        ymd = f"{raw[:4]}-{raw[4:6]}-{raw[6:8]}"
        return f"{ymd}T00:00:00Z", ymd
    now = datetime.now(timezone.utc)
    return now.strftime("%Y-%m-%dT%H:%M:%SZ"), now.strftime("%Y-%m-%d")


def clean_vtt(vtt_text: str) -> str:
    """Strip WebVTT headers, timestamps, tags, and rolling YouTube auto-caption duplicates."""
    lines: List[str] = []
    last_clean = ""
    for raw in vtt_text.splitlines():
        s = raw.strip()
        if not s or s.startswith(("WEBVTT", "Kind:", "Language:", "NOTE")):
            continue
        if _VTT_TIME_RE.match(s) or s.isdigit():
            continue
        s = _TAG_RE.sub("", s)
        s = html.unescape(s)
        s = re.sub(r"\s+", " ", s).strip()
        if not s:
            continue
        if s == last_clean:
            continue
        if last_clean and s.startswith(last_clean):
            lines[-1] = s
            last_clean = s
            continue
        if last_clean and last_clean.endswith(s):
            continue
        lines.append(s)
        last_clean = s

    paragraphs: List[str] = []
    buf: List[str] = []
    char_count = 0
    for line in lines:
        buf.append(line)
        char_count += len(line) + 1
        if char_count >= 550:
            paragraphs.append(" ".join(buf))
            buf = []
            char_count = 0
    if buf:
        paragraphs.append(" ".join(buf))
    return "\n\n".join(paragraphs).strip()


def fetch_video_details_and_subs(
    video_url: str,
    sub_lang: str = "en",
    with_subs: bool = True,
) -> Tuple[Dict[str, Any], str, str]:
    """Fetch video metadata + optional single-language transcript (429-resilient)."""
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        out_tpl = str(tmp / "%(id)s.%(ext)s")
        args = [
            "--skip-download",
            "--write-info-json",
            "--ignore-errors",
            "--no-playlist",
            "-o", out_tpl,
        ]
        if with_subs:
            args += [
                "--write-subs",
                "--write-auto-subs",
                "--sub-langs", sub_lang,
                "--sub-format", "vtt",
                "--sleep-subtitles", "3",
            ]
        args.append(video_url)
        res = _run_ytdlp(args, timeout=90)

        info_files = list(tmp.glob("*.info.json"))
        meta: Dict[str, Any] = {}
        if info_files:
            try:
                meta = json.loads(info_files[0].read_text(encoding="utf-8", errors="replace"))
            except Exception:
                meta = {}

        vtt_files = sorted(tmp.glob("*.vtt"))
        transcript = ""
        found_lang = "none"
        if vtt_files:
            best = vtt_files[0]
            parts = best.name.split(".")
            found_lang = parts[-2] if len(parts) >= 3 else sub_lang
            transcript = clean_vtt(best.read_text(encoding="utf-8", errors="replace"))
        elif with_subs and "429" in (res.stderr or ""):
            found_lang = "rate_limited_retry_later"

        if not meta and res.returncode != 0:
            err_lines = [l for l in (res.stderr or "").splitlines() if l.strip()]
            raise RuntimeError(err_lines[-1] if err_lines else "yt-dlp failed")
        return meta, transcript, found_lang


def download_audio(video_url: str, dest_dir: Path, base_name: str) -> Optional[Path]:
    out_tpl = str(dest_dir / f"{base_name}.%(ext)s")
    res = _run_ytdlp(
        [
            "-x",
            "--audio-format", "m4a",
            "--audio-quality", "5",
            "--no-playlist",
            "-o", out_tpl,
            video_url,
        ],
        timeout=600,
    )
    if res.returncode != 0:
        return None
    matches = list(dest_dir.glob(f"{base_name}.*"))
    audio = [p for p in matches if p.suffix.lower() in (".m4a", ".opus", ".mp3", ".webm")]
    return audio[0] if audio else None


def _render_video_md(
    *,
    title: str,
    source_name: str,
    channel: str,
    category: str,
    iso_dt: str,
    ymd: str,
    duration: int,
    video_url: str,
    sub_lang: str,
    vault_folder: str,
    desc: str,
    transcript: str,
    audio_note: str = "",
) -> str:
    safe_title = title.replace('"', "'")
    dur_str = _fmt_duration(duration)
    body = transcript if transcript else "*Transcript not fetched yet (use Triage UI 'Fetch Transcript' or --url to grab captions on demand).*"
    return (
        f"---\n"
        f'title: "{safe_title}"\n'
        f'source: "{source_name}"\n'
        f'channel: "{channel}"\n'
        f'category: "{category}"\n'
        f'published: "{iso_dt}"\n'
        f"duration_sec: {duration}\n"
        f'duration: "{dur_str}"\n'
        f'url: "{video_url}"\n'
        f'transcript_lang: "{sub_lang}"\n'
        f'vault_folder: "{vault_folder}"\n'
        f"---\n\n"
        f"# {title}\n\n"
        f"**Channel:** {channel} | **Date:** {ymd} | **Duration:** {dur_str} | **Watch:** {video_url}\n"
        f"{audio_note}\n"
        f"## Description\n\n{desc[:1200] if desc else '(None)'}\n\n"
        f"## Transcript ({sub_lang})\n\n{body}\n"
    )


def save_video_item(
    conn,
    *,
    video_id: str,
    video_url: str,
    source_name: str,
    category: str,
    vault_folder: str,
    root: Path,
    flat_entry: Optional[Dict[str, Any]] = None,
    with_subs: bool = True,
    sub_lang: str = "en",
    grab_audio: bool = False,
) -> Tuple[bool, str]:
    item_key = f"yt:{video_id}"
    if db.has_item(conn, item_key):
        return False, "already tracked"

    if not with_subs and flat_entry:
        meta = flat_entry
        transcript = ""
        found_lang = "pending"
    else:
        meta, transcript, found_lang = fetch_video_details_and_subs(
            video_url, sub_lang=sub_lang, with_subs=with_subs
        )

    title = str(meta.get("title") or (flat_entry or {}).get("title") or video_id).strip()
    channel = str(meta.get("channel") or meta.get("uploader") or source_name).strip()
    duration = int(meta.get("duration") or (flat_entry or {}).get("duration") or 0)
    iso_dt, ymd = _parse_upload_date(str(meta.get("upload_date") or ""))
    desc = str(meta.get("description") or "").strip()
    desc_short = re.sub(r"\s+", " ", desc)[:320]

    inbox = root / db.STATUS_DIRS["inbox"]
    inbox.mkdir(parents=True, exist_ok=True)
    src_slug = db.safe_filename(source_name, max_len=28).replace(" ", "_")
    title_slug = db.safe_filename(title, max_len=64).replace(" ", "_")
    base_name = f"{ymd}_YT_{src_slug}_{title_slug}"
    out_path = db._unique_dest(inbox, f"{base_name}.md")

    audio_note = ""
    if grab_audio:
        audio_path = download_audio(video_url, inbox, out_path.stem)
        if audio_path:
            audio_note = f"\n**Local Audio Saved:** `{audio_path.name}`\n"

    md = _render_video_md(
        title=title,
        source_name=source_name,
        channel=channel,
        category=category,
        iso_dt=iso_dt,
        ymd=ymd,
        duration=duration,
        video_url=video_url,
        sub_lang=found_lang,
        vault_folder=vault_folder,
        desc=desc,
        transcript=transcript,
        audio_note=audio_note,
    )
    out_path.write_bytes(md.encode("utf-8"))

    dur_str = _fmt_duration(duration)
    summary_text = (transcript[:320] if transcript else desc_short) or f"{dur_str} video from {channel}"
    db.add_item(
        conn,
        item_key=item_key,
        source_type="youtube",
        source_name=source_name,
        category=category,
        title=title,
        url=video_url,
        published=iso_dt,
        duration_sec=duration,
        summary=summary_text,
        local_file=out_path,
        vault_folder=vault_folder,
        status="inbox",
        root=root,
    )
    return True, f"{dur_str} | subs={found_lang} ({len(transcript)} chars) | {title[:65]}"


def enrich_item_transcript(item_id: int, sub_lang: str = "en") -> Tuple[bool, str]:
    """Fetch/refresh transcript for an existing YouTube item in airlock.db."""
    cfg = db.load_config()
    root = Path(cfg.get("settings", {}).get("airlock_root", r"C:\Airlock"))
    conn = db.get_conn(root / "airlock.db")
    row = conn.execute("SELECT * FROM items WHERE id = ?", (item_id,)).fetchone()
    if not row or row["source_type"] != "youtube" or not row["url"]:
        conn.close()
        return False, "Item is not a YouTube entry"
    local_abs = root / row["local_path"] if row["local_path"] else None
    if not local_abs or not local_abs.is_file():
        conn.close()
        return False, "Local file missing"

    meta, transcript, found_lang = fetch_video_details_and_subs(row["url"], sub_lang=sub_lang, with_subs=True)
    if not transcript:
        conn.close()
        return False, f"No transcript returned ({found_lang})"

    iso_dt, ymd = _parse_upload_date(str(meta.get("upload_date") or ""))
    title = str(meta.get("title") or row["title"])
    channel = str(meta.get("channel") or meta.get("uploader") or row["source_name"])
    duration = int(meta.get("duration") or row["duration_sec"] or 0)
    desc = str(meta.get("description") or "").strip()

    md = _render_video_md(
        title=title,
        source_name=row["source_name"],
        channel=channel,
        category=row["category"],
        iso_dt=iso_dt,
        ymd=ymd,
        duration=duration,
        video_url=row["url"],
        sub_lang=found_lang,
        vault_folder=row["vault_folder"],
        desc=desc,
        transcript=transcript,
    )
    local_abs.write_bytes(md.encode("utf-8"))
    conn.execute(
        "UPDATE items SET sha256=?, size_bytes=?, summary=?, updated_at=? WHERE id=?",
        (db.sha256_file(local_abs), local_abs.stat().st_size, transcript[:320], db.utc_now(), item_id),
    )
    conn.commit()
    conn.close()
    return True, f"Fetched {found_lang} transcript ({len(transcript):,} chars)"


def harvest_youtube(
    source_filter: Optional[str] = None,
    limit_override: Optional[int] = None,
    single_url: Optional[str] = None,
    vault_folder_override: Optional[str] = None,
    grab_audio: bool = False,
    fast_mode: bool = False,
    sub_lang: str = "en",
) -> Dict[str, int]:
    cfg = db.load_config()
    settings = cfg.get("settings", {})
    root = Path(settings.get("airlock_root", r"C:\Airlock"))
    max_per_chan = int(limit_override or settings.get("max_videos_per_channel", 6))
    default_vf = str(settings.get("default_vault_folder", "Project_Active/Airlock"))

    conn = db.get_conn(root / "airlock.db")
    added_total = 0
    skipped_total = 0
    errors = 0

    if single_url:
        try:
            res = _run_ytdlp(["--dump-json", "--no-playlist", "--skip-download", single_url], timeout=60)
            if res.returncode != 0 or not res.stdout.strip():
                raise RuntimeError(res.stderr.strip() or "Failed to resolve URL")
            info = json.loads(res.stdout.strip().splitlines()[0])
            vid = str(info.get("id") or "")
            chan = str(info.get("channel") or info.get("uploader") or "YouTube")
            vf = vault_folder_override or default_vf
            ok, msg = save_video_item(
                conn,
                video_id=vid,
                video_url=f"https://www.youtube.com/watch?v={vid}",
                source_name=chan,
                category="adhoc_youtube",
                vault_folder=vf,
                root=root,
                with_subs=not fast_mode,
                sub_lang=sub_lang,
                grab_audio=grab_audio,
            )
            if ok:
                added_total += 1
                print(f"[OK ]  {chan}: {msg}")
            else:
                skipped_total += 1
                print(f"[SKIP] {chan}: {msg}")
        except Exception as exc:
            errors += 1
            print(f"[ERR]  {single_url}: {exc}")
        conn.close()
        return {"added": added_total, "skipped": skipped_total, "errors": errors}

    for ch in cfg.get("youtube", []):
        if not ch.get("enabled", True):
            continue
        name = str(ch["name"])
        url = str(ch["url"])
        if source_filter and source_filter.lower() not in name.lower():
            continue
        category = str(ch.get("category", "youtube"))
        vault_folder = str(ch.get("vault_folder", default_vf))
        min_sec = int(ch.get("min_duration_min", 0)) * 60

        try:
            res = _run_ytdlp(
                ["--flat-playlist", "--dump-json", "--playlist-end", str(max_per_chan), url],
                timeout=60,
            )
            if res.returncode != 0 and not res.stdout.strip():
                raise RuntimeError(res.stderr.strip().splitlines()[-1] if res.stderr.strip() else "flat-playlist error")
            entries = [json.loads(line) for line in res.stdout.splitlines() if line.strip()]
        except Exception as exc:
            print(f"[ERR]  {name}: {exc}")
            errors += 1
            continue

        added = 0
        filtered_short = 0
        for e in entries:
            vid = str(e.get("id") or "").strip()
            if not vid:
                continue
            dur = int(e.get("duration") or 0)
            if min_sec and dur and dur < min_sec:
                filtered_short += 1
                continue
            if db.has_item(conn, f"yt:{vid}"):
                skipped_total += 1
                continue
            vurl = f"https://www.youtube.com/watch?v={vid}"
            try:
                ok, msg = save_video_item(
                    conn,
                    video_id=vid,
                    video_url=vurl,
                    source_name=name,
                    category=category,
                    vault_folder=vault_folder,
                    root=root,
                    flat_entry=e,
                    with_subs=not fast_mode,
                    sub_lang=sub_lang,
                    grab_audio=grab_audio,
                )
                if ok:
                    added += 1
                    added_total += 1
                    print(f"   + {msg}")
                if not fast_mode:
                    time.sleep(2.0)
            except Exception as exc:
                errors += 1
                print(f"   [ERR] {vid}: {exc}")

        extra = f", {filtered_short} short skipped" if filtered_short else ""
        print(f"[OK ]  {name}: +{added} new (checked {len(entries)}{extra})")

    conn.close()
    print(f"--- YouTube harvest complete: +{added_total} new, {skipped_total} already tracked, {errors} errors ---")
    return {"added": added_total, "skipped": skipped_total, "errors": errors}


def main() -> None:
    ap = argparse.ArgumentParser(description="Harvest YouTube channel transcripts into CSVA Airlock.")
    ap.add_argument("--source", help="Only harvest channels matching this substring")
    ap.add_argument("--limit", type=int, help="Override max videos checked per channel")
    ap.add_argument("--url", help="Harvest a single ad-hoc YouTube video URL")
    ap.add_argument("--vault-folder", help="Override destination Vault folder (for --url)")
    ap.add_argument("--fast", action="store_true", help="Fast morning watch-list mode (metadata + links only, zero subtitle hits)")
    ap.add_argument("--sub-lang", default="en", help="Subtitle language code (default: en)")
    ap.add_argument("--audio", action="store_true", help="Also download .m4a audio for offline LFM3 ASR")
    args = ap.parse_args()
    harvest_youtube(
        source_filter=args.source,
        limit_override=args.limit,
        single_url=args.url,
        vault_folder_override=args.vault_folder,
        grab_audio=args.audio,
        fast_mode=args.fast,
        sub_lang=args.sub_lang,
    )


if __name__ == "__main__":
    main()