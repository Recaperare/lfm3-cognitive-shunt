from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from config import load_config
from vault_store import (
    DEFAULT_VAULT_DB_PATH,
    DEFAULT_VAULT_DOCS_ROOT,
    VaultStore,
)


def main() -> int:
    cfg = load_config()
    v_cfg = getattr(cfg, "vault", None)
    default_root = getattr(v_cfg, "docs_root", DEFAULT_VAULT_DOCS_ROOT)
    default_db = getattr(v_cfg, "db_path", DEFAULT_VAULT_DB_PATH)
    default_chunk_chars = int(getattr(v_cfg, "chunk_chars", 1400))
    default_chunk_overlap = int(getattr(v_cfg, "chunk_overlap", 200))
    default_ocr_chars = int(getattr(v_cfg, "ocr_min_chars_per_page", 60))
    default_ocr_ratio = float(getattr(v_cfg, "ocr_min_readable_ratio", 0.25))

    parser = argparse.ArgumentParser(
        description="CSVA Local Scholarly Document Vault Ingestor & Inspector"
    )
    parser.add_argument("--root", default=default_root, help=f"Raw docs root (default: {default_root})")
    parser.add_argument("--db", default=default_db, help=f"SQLite vault DB (default: {default_db})")
    parser.add_argument("--collection", default=None, help="Limit scan/list/search to one collection")
    parser.add_argument("--force", action="store_true", help="Re-parse all files even if unchanged")
    parser.add_argument("--stats", action="store_true", help="Show vault stats & collections without scanning")
    parser.add_argument(
        "--queue",
        choices=["needs_ocr", "needs_vision", "needs_asr", "error", "indexed", "metadata_only"],
        default=None,
        help="List documents with the given parse_status without scanning",
    )
    parser.add_argument("--search", default=None, help="Run a quick BM25 FTS5 test query without scanning")
    parser.add_argument("--limit", type=int, default=20, help="Result limit for --queue or --search")
    parser.add_argument("--json", action="store_true", help="Emit raw JSON output")
    args = parser.parse_args()

    store = VaultStore(args.db)

    if args.search:
        res = store.search(args.search, collection=args.collection, limit=args.limit)
        if args.json:
            print(json.dumps(res, indent=2, ensure_ascii=False))
            return 0
        print(f"Query: {res['query']!r} | Mode: {res['match_mode']} | Hits: {res['hit_count']}")
        for idx, h in enumerate(res["hits"], 1):
            print(f"  {idx}. {h['citation']} ({h['collection']}/{h['rel_path']}) [{h['source_type']}]")
            print(f"     {h['snippet']}")
        return 0

    if args.queue:
        docs = store.list_documents(
            collection=args.collection,
            parse_status=args.queue,
            limit=args.limit,
        )
        if args.json:
            print(json.dumps(docs, indent=2, ensure_ascii=False))
            return 0
        print(f"Queue '{args.queue}' ({len(docs)} shown):")
        for d in docs:
            pg = f" ({d['page_count']}p)" if d["page_count"] else ""
            print(f"  [{d['collection']}] {d['rel_path']}{pg} - {d['parse_note']}")
        return 0

    if args.stats:
        stats = store.get_stats()
        cols = store.list_collections()
        if args.json:
            print(json.dumps({"stats": stats, "collections": cols}, indent=2, ensure_ascii=False))
            return 0
        print("Vault Stats:", stats)
        for c in cols:
            print(
                f"  - {c['collection']}: total={c['total_docs']} indexed={c['indexed']} "
                f"ocr={c['needs_ocr']} vision={c['needs_vision']} asr={c['needs_asr']} "
                f"chunks={c['total_chunks']}"
            )
        return 0

    summary = store.scan_directory(
        docs_root=args.root,
        collection_filter=args.collection,
        chunk_chars=default_chunk_chars,
        chunk_overlap=default_chunk_overlap,
        ocr_min_chars_per_page=default_ocr_chars,
        ocr_min_readable_ratio=default_ocr_ratio,
        force=args.force,
    )
    if args.json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    print(
        f"Vault scan complete in {summary['elapsed_ms']}ms "
        f"(root={summary['docs_root']}):"
    )
    print(
        f"  scanned={summary['scanned']} unchanged={summary['unchanged']} updated={summary['updated']} "
        f"removed={summary['removed']}"
    )
    print(
        f"  indexed={summary['indexed']} needs_ocr={summary['needs_ocr']} "
        f"needs_vision={summary['needs_vision']} needs_asr={summary['needs_asr']} "
        f"metadata_only={summary['metadata_only']} errors={summary['errors']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
