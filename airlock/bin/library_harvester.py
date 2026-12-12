"""CSVA Airlock Scholarly Library Harvester: Project Gutenberg, Stanford Encyclopedia of Philosophy, Internet Archive."""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import airlock_db as db
from feed_harvester import html_to_markdown

DEFAULT_UA = "CSVA-Airlock-Library/1.0 (Personal Local Research Reader)"


def _http_get(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": DEFAULT_UA})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _http_json(url: str, timeout: int = 30) -> Dict[str, Any]:
    return json.loads(_http_get(url, timeout=timeout).decode("utf-8", errors="replace"))


# ==============================================================================
# 1. PROJECT GUTENBERG (Direct official gutenberg.org OPDS XML + CDN)
# ==============================================================================

def search_gutenberg(query: str, limit: int = 8) -> List[Dict[str, Any]]:
    q = urllib.parse.quote(query.strip())
    raw_xml = _http_get(f"https://www.gutenberg.org/ebooks/search.opds/?query={q}", timeout=25)
    root_el = ET.fromstring(raw_xml)
    out: List[Dict[str, Any]] = []
    for entry in root_el:
        if not entry.tag.endswith("entry"):
            continue
        eid = title = authors = summary = ""
        for child in entry:
            tag = child.tag.rsplit("}", 1)[-1].lower()
            txt = (child.text or "").strip()
            if tag == "id":
                m = re.search(r"/ebooks/(\d+)", txt)
                if m:
                    eid = m.group(1)
            elif tag == "title":
                title = html.unescape(txt)
            elif tag == "content":
                summary = html.unescape(txt)
            elif tag == "author":
                names = [c.text.strip() for c in child if c.tag.endswith("name") and c.text]
                if names:
                    authors = ", ".join(names)
        if not eid:
            continue
        m_dl = re.search(r"(\d+)\s+downloads?", summary, re.I)
        dls = int(m_dl.group(1)) if m_dl else 0
        out.append({
            "id": eid,
            "title": title or f"Gutenberg #{eid}",
            "authors": authors or summary or "Unknown",
            "downloads": dls,
            "url": f"https://www.gutenberg.org/ebooks/{eid}",
        })
        if len(out) >= limit:
            break
    return out


def _strip_gutenberg_boilerplate(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    start_m = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text, re.I)
    if start_m:
        text = text[start_m.end():]
    end_m = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text, re.I)
    if end_m:
        text = text[:end_m.start()]
    return text.strip()


def fetch_gutenberg(book_id: str, vault_folder: str = "Library/Literature") -> Tuple[bool, str]:
    book_id = str(book_id).strip()
    cfg = db.load_config()
    root = Path(cfg.get("settings", {}).get("airlock_root", r"C:\Airlock"))
    conn = db.get_conn(root / "airlock.db")
    item_key = f"gutenberg:{book_id}"
    if db.has_item(conn, item_key):
        conn.close()
        return False, f"Already tracked: {item_key}"

    txt_url = f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt"
    raw_txt = _http_get(txt_url, timeout=60).decode("utf-8", errors="replace")
    header = raw_txt[:2500]
    tm = re.search(r"^Title:\s*(.+)$", header, re.M)
    am = re.search(r"^Author:\s*(.+)$", header, re.M)
    title = tm.group(1).strip() if tm else f"Gutenberg #{book_id}"
    authors = am.group(1).strip() if am else "Unknown"
    clean_body = _strip_gutenberg_boilerplate(raw_txt)

    inbox = root / db.STATUS_DIRS["inbox"]
    inbox.mkdir(parents=True, exist_ok=True)
    slug = db.safe_filename(f"{authors}_{title}", max_len=75).replace(" ", "_")
    out_path = db._unique_dest(inbox, f"Gutenberg_{book_id}_{slug}.md")
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    book_url = f"https://www.gutenberg.org/ebooks/{book_id}"
    safe_title = title.replace('"', "'")
    md = (
        f"---\n"
        f'title: "{safe_title}"\n'
        f'author: "{authors.replace(chr(34), chr(39))}"\n'
        f'source: "Project Gutenberg"\n'
        f'gutenberg_id: "{book_id}"\n'
        f'url: "{book_url}"\n'
        f'vault_folder: "{vault_folder}"\n'
        f"---\n\n"
        f"# {title}\n\n"
        f"**Author:** {authors} | **Source:** Project Gutenberg #{book_id} | **URL:** {book_url}\n\n"
        f"{clean_body}\n"
    )
    out_path.write_bytes(md.encode("utf-8"))
    db.add_item(
        conn,
        item_key=item_key,
        source_type="gutenberg",
        source_name="Project Gutenberg",
        category="literature",
        title=f"{title} — {authors}",
        url=book_url,
        published=now_iso,
        summary=f"Project Gutenberg #{book_id} ({len(clean_body):,} chars).",
        local_file=out_path,
        vault_folder=vault_folder,
        status="inbox",
        root=root,
    )
    conn.close()
    return True, f"Saved {out_path.name} ({len(clean_body):,} chars)"


# ==============================================================================
# 2. STANFORD ENCYCLOPEDIA OF PHILOSOPHY (plato.stanford.edu)
# ==============================================================================

def search_sep(query: str, limit: int = 8) -> List[Dict[str, str]]:
    q = urllib.parse.quote(query.strip())
    raw = _http_get(f"https://plato.stanford.edu/search/searcher.py?query={q}", timeout=25).decode("utf-8", errors="replace")
    seen = set()
    results: List[Dict[str, str]] = []
    for m in re.finditer(r'href="(?:https://plato\.stanford\.edu)?/entries/([a-z0-9\-]+)/"[^>]*>(.*?)</a>', raw, re.I | re.S):
        slug = m.group(1).strip().lower()
        if slug in seen:
            continue
        title = html.unescape(re.sub(r"<[^>]+>", "", m.group(2))).strip()
        if not title or len(title) < 2:
            continue
        seen.add(slug)
        results.append({
            "slug": slug,
            "title": title,
            "url": f"https://plato.stanford.edu/entries/{slug}/",
        })
        if len(results) >= limit:
            break
    return results


def fetch_sep(slug: str, vault_folder: str = "Library/Philosophy") -> Tuple[bool, str]:
    slug = slug.strip().strip("/").lower()
    cfg = db.load_config()
    root = Path(cfg.get("settings", {}).get("airlock_root", r"C:\Airlock"))
    conn = db.get_conn(root / "airlock.db")
    item_key = f"sep:{slug}"
    if db.has_item(conn, item_key):
        conn.close()
        return False, f"Already tracked: {item_key}"

    url = f"https://plato.stanford.edu/entries/{slug}/"
    raw_html = _http_get(url, timeout=30).decode("utf-8", errors="replace")

    title_m = re.search(r"<h1[^>]*>(.*?)</h1>", raw_html, re.I | re.S)
    title = html.unescape(re.sub(r"<[^>]+>", "", title_m.group(1))).strip() if title_m else slug

    body_m = re.search(r'<div id="aueditable"[^>]*>(.*?)<div id="article-copyright"', raw_html, re.I | re.S)
    if not body_m:
        body_m = re.search(r'<div id="main-text"[^>]*>(.*?)<div id="bibliography"', raw_html, re.I | re.S)
    body_html = body_m.group(1) if body_m else raw_html
    body_md = html_to_markdown(body_html)

    inbox = root / db.STATUS_DIRS["inbox"]
    inbox.mkdir(parents=True, exist_ok=True)
    out_path = db._unique_dest(inbox, f"SEP_{db.safe_filename(slug, max_len=60)}.md")
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    safe_title = title.replace('"', "'")
    md = (
        f"---\n"
        f'title: "{safe_title}"\n'
        f'source: "Stanford Encyclopedia of Philosophy"\n'
        f'sep_slug: "{slug}"\n'
        f'url: "{url}"\n'
        f'vault_folder: "{vault_folder}"\n'
        f"---\n\n"
        f"# {title}\n\n"
        f"**Source:** Stanford Encyclopedia of Philosophy | **URL:** {url}\n\n"
        f"{body_md}\n"
    )
    out_path.write_bytes(md.encode("utf-8"))
    db.add_item(
        conn,
        item_key=item_key,
        source_type="sep",
        source_name="Stanford Encyclopedia of Philosophy",
        category="philosophy",
        title=title,
        url=url,
        published=now_iso,
        summary=re.sub(r"\s+", " ", body_md)[:320],
        local_file=out_path,
        vault_folder=vault_folder,
        status="inbox",
        root=root,
    )
    conn.close()
    return True, f"Saved {out_path.name} ({len(body_md):,} chars)"


# ==============================================================================
# 3. INTERNET ARCHIVE (archive.org public JSON API)
# ==============================================================================

def search_ia(query: str, lang: Optional[str] = None, limit: int = 8) -> List[Dict[str, Any]]:
    q_parts = [f"({query.strip()})", "mediatype:texts"]
    if lang:
        q_parts.append(f"language:{lang.strip()}")
    params = urllib.parse.urlencode([
        ("q", " AND ".join(q_parts)),
        ("fl[]", "identifier"),
        ("fl[]", "title"),
        ("fl[]", "creator"),
        ("fl[]", "date"),
        ("fl[]", "language"),
        ("fl[]", "downloads"),
        ("sort[]", "downloads desc"),
        ("rows", str(limit)),
        ("page", "1"),
        ("output", "json"),
    ])
    data = _http_json(f"https://archive.org/advancedsearch.php?{params}", timeout=30)
    docs = data.get("response", {}).get("docs", [])
    out: List[Dict[str, Any]] = []
    for d in docs:
        creator = d.get("creator", "")
        if isinstance(creator, list):
            creator = ", ".join(str(x) for x in creator[:2])
        out.append({
            "identifier": str(d.get("identifier", "")),
            "title": str(d.get("title", "Untitled")),
            "creator": str(creator or "Unknown"),
            "date": str(d.get("date", ""))[:10],
            "language": str(d.get("language", "")),
            "downloads": int(d.get("downloads", 0) or 0),
            "url": f"https://archive.org/details/{d.get('identifier', '')}",
        })
    return out


def fetch_ia(identifier: str, prefer: str = "text", vault_folder: str = "Library/History") -> Tuple[bool, str]:
    identifier = identifier.strip()
    cfg = db.load_config()
    root = Path(cfg.get("settings", {}).get("airlock_root", r"C:\Airlock"))
    conn = db.get_conn(root / "airlock.db")
    item_key = f"ia:{identifier}"
    if db.has_item(conn, item_key):
        conn.close()
        return False, f"Already tracked: {item_key}"

    meta = _http_json(f"https://archive.org/metadata/{urllib.parse.quote(identifier)}", timeout=30)
    md_info = meta.get("metadata", {})
    title = str(md_info.get("title") or identifier)
    creator = md_info.get("creator", "Unknown")
    if isinstance(creator, list):
        creator = ", ".join(str(x) for x in creator[:2])
    files = meta.get("files", [])

    if prefer == "pdf":
        order = (".pdf", ".epub", "_djvu.txt", ".txt")
    elif prefer == "epub":
        order = (".epub", "_djvu.txt", ".txt", ".pdf")
    else:
        order = ("_djvu.txt", ".txt", ".epub", ".pdf")

    chosen = None
    for suffix in order:
        matches = [f for f in files if str(f.get("name", "")).lower().endswith(suffix) and not str(f.get("name", "")).endswith("_meta.txt")]
        if matches:
            chosen = matches[0]
            break
    if not chosen:
        conn.close()
        return False, f"No downloadable text/epub/pdf found in IA item '{identifier}'"

    fname_remote = str(chosen["name"])
    dl_url = f"https://archive.org/download/{urllib.parse.quote(identifier)}/{urllib.parse.quote(fname_remote)}"
    raw_bytes = _http_get(dl_url, timeout=120)

    inbox = root / db.STATUS_DIRS["inbox"]
    inbox.mkdir(parents=True, exist_ok=True)
    slug = db.safe_filename(f"{identifier}_{title}", max_len=70).replace(" ", "_")
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    item_url = f"https://archive.org/details/{identifier}"

    if fname_remote.lower().endswith(".txt"):
        text_body = raw_bytes.decode("utf-8", errors="replace").replace("\r\n", "\n").strip()
        out_path = db._unique_dest(inbox, f"IA_{slug}.md")
        md = (
            f"---\n"
            f'title: "{title.replace(chr(34), chr(39))}"\n'
            f'author: "{str(creator).replace(chr(34), chr(39))}"\n'
            f'source: "Internet Archive"\n'
            f'ia_identifier: "{identifier}"\n'
            f'url: "{item_url}"\n'
            f'vault_folder: "{vault_folder}"\n'
            f"---\n\n"
            f"# {title}\n\n"
            f"**Creator:** {creator} | **Source:** Internet Archive | **URL:** {item_url}\n\n"
            f"{text_body}\n"
        )
        out_path.write_bytes(md.encode("utf-8"))
    else:
        ext = Path(fname_remote).suffix.lower() or ".bin"
        out_path = db._unique_dest(inbox, f"IA_{slug}{ext}")
        out_path.write_bytes(raw_bytes)

    db.add_item(
        conn,
        item_key=item_key,
        source_type="ia",
        source_name="Internet Archive",
        category="history",
        title=f"{title} — {creator}",
        url=item_url,
        published=now_iso,
        summary=f"Internet Archive ({fname_remote}, {len(raw_bytes):,} bytes)",
        local_file=out_path,
        vault_folder=vault_folder,
        status="inbox",
        root=root,
    )
    conn.close()
    return True, f"Saved {out_path.name} ({len(raw_bytes):,} bytes)"


def main() -> None:
    ap = argparse.ArgumentParser(description="Search and fetch from Gutenberg, Stanford Philosophy (SEP), and Internet Archive.")
    ap.add_argument("archive", choices=["gutenberg", "sep", "ia"], help="Which library archive to query")
    ap.add_argument("--search", help="Search query")
    ap.add_argument("--fetch", help="Exact ID (Gutenberg book ID, SEP slug, or IA identifier) to download")
    ap.add_argument("--lang", help="Optional IA language filter (e.g., eng, ara)")
    ap.add_argument("--prefer", choices=["text", "epub", "pdf"], default="text", help="Preferred format for IA downloads")
    ap.add_argument("--vault-folder", help="Override target Vault folder")
    ap.add_argument("--limit", type=int, default=8, help="Max search results")
    args = ap.parse_args()

    if args.archive == "gutenberg":
        if args.search:
            for r in search_gutenberg(args.search, limit=args.limit):
                print(f"[{r['id']:>6}] {r['title']} — {r['authors']} ({r['downloads']} dls)")
        if args.fetch:
            ok, msg = fetch_gutenberg(args.fetch, vault_folder=args.vault_folder or "Library/Literature")
            print(("[OK] " if ok else "[SKIP] ") + msg)
    elif args.archive == "sep":
        if args.search:
            for r in search_sep(args.search, limit=args.limit):
                print(f"[{r['slug']}] {r['title']} — {r['url']}")
        if args.fetch:
            ok, msg = fetch_sep(args.fetch, vault_folder=args.vault_folder or "Library/Philosophy")
            print(("[OK] " if ok else "[SKIP] ") + msg)
    elif args.archive == "ia":
        if args.search:
            for r in search_ia(args.search, lang=args.lang, limit=args.limit):
                print(f"[{r['identifier']}] {r['title']} — {r['creator']} ({r['date']}, {r['downloads']} dls)")
        if args.fetch:
            ok, msg = fetch_ia(args.fetch, prefer=args.prefer, vault_folder=args.vault_folder or "Library/History")
            print(("[OK] " if ok else "[SKIP] ") + msg)


if __name__ == "__main__":
    main()