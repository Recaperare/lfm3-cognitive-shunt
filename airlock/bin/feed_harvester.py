"""CSVA Airlock RSS / Atom / Substack / Podcast Harvester (pure Python stdlib)."""
from __future__ import annotations

import argparse
import email.utils
import html
import re
import sys
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import airlock_db as db


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower() if "}" in tag else tag.lower()


def _parse_date(raw: str) -> Tuple[str, str]:
    """Return (iso_utc, yyyy_mm_dd) from RFC-2822 or ISO-8601 date strings."""
    raw = (raw or "").strip()
    if not raw:
        now = datetime.now(timezone.utc)
        return now.strftime("%Y-%m-%dT%H:%M:%SZ"), now.strftime("%Y-%m-%d")
    try:
        dt = email.utils.parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        dt = dt.astimezone(timezone.utc)
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ"), dt.strftime("%Y-%m-%d")
    except Exception:
        pass
    try:
        iso = raw.replace("Z", "+00:00")
        dt = datetime.fromisoformat(iso)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        dt = dt.astimezone(timezone.utc)
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ"), dt.strftime("%Y-%m-%d")
    except Exception:
        m = re.search(r"(\d{4}-\d{2}-\d{2})", raw)
        d = m.group(1) if m else datetime.now(timezone.utc).strftime("%Y-%m-%d")
        return f"{d}T00:00:00Z", d


class _HTMLToMarkdown(HTMLParser):
    SKIP_TAGS = {"script", "style", "noscript", "svg", "iframe", "button", "form"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._out: List[str] = []
        self._skip_depth = 0
        self._link_href: Optional[str] = None
        self._link_buf: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t in self.SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        attr_map = dict(attrs)
        if t in ("p", "div", "section", "article"):
            self._out.append("\n\n")
        elif t == "br":
            self._out.append("\n")
        elif t in ("h1", "h2", "h3", "h4"):
            lvl = int(t[1])
            self._out.append("\n\n" + "#" * min(lvl + 1, 5) + " ")
        elif t == "li":
            self._out.append("\n- ")
        elif t == "blockquote":
            self._out.append("\n\n> ")
        elif t == "a":
            href = (attr_map.get("href") or "").strip()
            if href.startswith(("http://", "https://")):
                self._link_href = href
                self._link_buf = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self.SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth:
            return
        if t == "a" and self._link_href is not None:
            label = "".join(self._link_buf).strip()
            if label and label != self._link_href:
                self._out.append(f"[{label}]({self._link_href})")
            elif label:
                self._out.append(label)
            self._link_href = None
            self._link_buf = []
        elif t in ("p", "h1", "h2", "h3", "h4", "blockquote", "ul", "ol"):
            self._out.append("\n\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        if self._link_href is not None:
            self._link_buf.append(data)
        else:
            self._out.append(data)

    def markdown(self) -> str:
        text = "".join(self._out)
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"[ \t]+\n", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()


def html_to_markdown(raw_html: str) -> str:
    if not raw_html:
        return ""
    if "<" not in raw_html and ">" not in raw_html:
        return html.unescape(raw_html).strip()
    parser = _HTMLToMarkdown()
    parser.feed(raw_html)
    parser.close()
    return parser.markdown()


def fetch_xml(url: str, user_agent: str, timeout: int) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": user_agent,
            "Accept": "application/rss+xml, application/atom+xml, application/xml, text/xml;q=0.9, */*;q=0.5",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def parse_feed(xml_bytes: bytes) -> List[Dict[str, str]]:
    root = ET.fromstring(xml_bytes)
    entries: List[Dict[str, str]] = []
    root_name = _local(root.tag)

    if root_name == "feed":
        # Atom feed
        for el in root:
            if _local(el.tag) != "entry":
                continue
            title = link = published = content = summary = guid = audio_url = ""
            for child in el:
                name = _local(child.tag)
                text = (child.text or "").strip()
                if name == "title":
                    title = html.unescape(text)
                elif name == "id":
                    guid = text
                elif name == "link":
                    rel = (child.attrib.get("rel") or "alternate").lower()
                    href = (child.attrib.get("href") or "").strip()
                    if rel == "alternate" and href and not link:
                        link = href
                    elif rel == "enclosure" and href:
                        audio_url = href
                elif name in ("published", "updated") and not published:
                    published = text
                elif name == "content" and len(text) > len(content):
                    content = text
                elif name == "summary" and not summary:
                    summary = text
            entries.append({
                "guid": guid or link or title,
                "title": title or "(Untitled)",
                "url": link,
                "published": published,
                "body_html": content or summary,
                "summary_html": summary or content,
                "audio_url": audio_url,
            })
    else:
        # RSS 2.0 / RDF
        items = [el for el in root.iter() if _local(el.tag) == "item"]
        for el in items:
            title = link = published = content = desc = guid = audio_url = ""
            for child in el:
                name = _local(child.tag)
                text = (child.text or "").strip()
                if name == "title":
                    title = html.unescape(text)
                elif name == "link" and text:
                    link = text
                elif name == "guid" and text:
                    guid = text
                elif name in ("pubdate", "date", "published") and not published:
                    published = text
                elif name == "encoded" and len(text) > len(content):
                    content = text
                elif name == "description" and len(text) > len(desc):
                    desc = text
                elif name == "enclosure":
                    enc_url = (child.attrib.get("url") or "").strip()
                    enc_type = (child.attrib.get("type") or "").lower()
                    if enc_url and ("audio" in enc_type or enc_url.lower().endswith((".mp3", ".m4a", ".ogg", ".opus"))):
                        audio_url = enc_url
            entries.append({
                "guid": guid or link or title,
                "title": title or "(Untitled)",
                "url": link,
                "published": published,
                "body_html": content or desc,
                "summary_html": desc or content,
                "audio_url": audio_url,
            })
    return entries


def harvest_feeds(
    source_filter: Optional[str] = None,
    limit_override: Optional[int] = None,
    dry_run: bool = False,
) -> Dict[str, int]:
    cfg = db.load_config()
    settings = cfg.get("settings", {})
    root = Path(settings.get("airlock_root", r"C:\Airlock"))
    inbox = root / db.STATUS_DIRS["inbox"]
    inbox.mkdir(parents=True, exist_ok=True)
    max_per_feed = int(limit_override or settings.get("max_items_per_feed", 10))
    timeout = int(settings.get("fetch_timeout_sec", 20))
    ua = str(settings.get("user_agent", "CSVA-Airlock-Research/1.0"))
    default_vf = str(settings.get("default_vault_folder", "Project_Active/Airlock"))

    conn = db.get_conn(root / "airlock.db")
    added_total = 0
    skipped_total = 0
    errors = 0

    for feed in cfg.get("feeds", []):
        if not feed.get("enabled", True):
            continue
        name = str(feed["name"])
        url = str(feed["url"])
        if source_filter and source_filter.lower() not in name.lower():
            continue
        category = str(feed.get("category", "news"))
        vault_folder = str(feed.get("vault_folder", default_vf))

        try:
            raw_xml = fetch_xml(url, ua, timeout)
            entries = parse_feed(raw_xml)[:max_per_feed]
        except (urllib.error.URLError, TimeoutError, ET.ParseError, OSError) as exc:
            print(f"[ERR]  {name}: {exc}")
            errors += 1
            continue

        added = 0
        for entry in entries:
            item_key = f"feed:{entry['url'] or entry['guid']}"
            if db.has_item(conn, item_key):
                skipped_total += 1
                continue

            iso_dt, ymd = _parse_date(entry["published"])
            body_md = html_to_markdown(entry["body_html"])
            summary_txt = re.sub(r"\s+", " ", html_to_markdown(entry["summary_html"])).strip()[:320]

            if dry_run:
                added += 1
                continue

            src_slug = db.safe_filename(name, max_len=28).replace(" ", "_")
            title_slug = db.safe_filename(entry["title"], max_len=64).replace(" ", "_")
            fname = f"{ymd}_{src_slug}_{title_slug}.md"
            out_path = db._unique_dest(inbox, fname)

            audio_line = f'audio_url: "{entry["audio_url"]}"\n' if entry["audio_url"] else ""
            audio_md = f"\n**Audio Enclosure:** {entry['audio_url']}\n" if entry["audio_url"] else ""
            safe_title = entry["title"].replace('"', "'")
            md = (
                f"---\n"
                f'title: "{safe_title}"\n'
                f'source: "{name}"\n'
                f'category: "{category}"\n'
                f'published: "{iso_dt}"\n'
                f'url: "{entry["url"]}"\n'
                f"{audio_line}"
                f'vault_folder: "{vault_folder}"\n'
                f"---\n\n"
                f"# {entry['title']}\n\n"
                f"**Source:** {name} | **Published:** {ymd} | **Link:** {entry['url']}\n"
                f"{audio_md}\n"
                f"{body_md}\n"
            )
            out_path.write_bytes(md.encode("utf-8"))

            db.add_item(
                conn,
                item_key=item_key,
                source_type="feed",
                source_name=name,
                category=category,
                title=entry["title"],
                url=entry["url"],
                published=iso_dt,
                summary=summary_txt,
                local_file=out_path,
                vault_folder=vault_folder,
                status="inbox",
                root=root,
            )
            added += 1
            added_total += 1

        tag = "DRY" if dry_run else "OK "
        print(f"[{tag}]  {name}: +{added} new (checked {len(entries)})")

    conn.close()
    print(f"--- Feed harvest complete: +{added_total} new, {skipped_total} already tracked, {errors} errors ---")
    return {"added": added_total, "skipped": skipped_total, "errors": errors}


def main() -> None:
    ap = argparse.ArgumentParser(description="Harvest RSS/Atom/Substack feeds into CSVA Airlock.")
    ap.add_argument("--source", help="Only harvest feeds whose name matches this substring")
    ap.add_argument("--limit", type=int, help="Override max items per feed")
    ap.add_argument("--dry-run", action="store_true", help="Check feeds without writing files or DB rows")
    args = ap.parse_args()
    harvest_feeds(source_filter=args.source, limit_override=args.limit, dry_run=args.dry_run)


if __name__ == "__main__":
    main()