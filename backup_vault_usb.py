"""WAL-safe, enrichment-aware rolling backup of CSVA/CSMA to BitLocker USB (E:)."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import shutil
import sqlite3
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

EXPECTED_USB_LABEL = "AI_BACKUP"
USB_DRIVE = Path("E:\\")
BACKUP_ROOT = USB_DRIVE / "CSVA_Backup"

VAULT_DOCS_ROOT = Path(r"V:\Vault_Docs")
STAGE_DIR = Path(r"V:\backups")
BRIDGE_ROOT = Path(r"C:\AI\lfm3_bridge")
LLAMA_ROOT = Path(r"C:\AI\llama_server")

SMALL_DBS = {
    "memory.db": Path(r"V:\memory\memory.db"),
    "biometrics.db": Path(r"V:\biometrics\biometrics.db"),
}
VAULT_DB = Path(r"V:\vault\vault.db")

DEFAULT_PERSONAL_FOLDERS = [
    "personal",
    "Project_Active",
    "legal",
    "hoa",
    "finance",
    "manuals",
    "Social_Security",
    "Medical",
    "Advocacy",
    "AI_Stack",
]

CHUNK_BYTES = 4 * 1024 * 1024  # 4 MB sequential USB copy chunks


def get_volume_label(drive_root: str) -> str:
    buf = ctypes.create_unicode_buffer(261)
    ok = ctypes.windll.kernel32.GetVolumeInformationW(
        drive_root, buf, len(buf), None, None, None, None, 0
    )
    return buf.value if ok else ""


def _db_activity_sig(db_path: Path) -> tuple[tuple[float, int], tuple[float, int]]:
    wal_path = Path(str(db_path) + "-wal")
    def _stat(p: Path) -> tuple[float, int]:
        if not p.exists():
            return (0.0, 0)
        st = p.stat()
        return (st.st_mtime, st.st_size)
    return (_stat(db_path), _stat(wal_path))


def is_db_busy(db_path: Path, watch_sec: float = 2.0, recent_sec: float = 5.0) -> bool:
    """Return True if DB or its WAL file is actively being written to."""
    now = time.time()
    sig1 = _db_activity_sig(db_path)
    wal_mtime, wal_size = sig1[1]
    if wal_size > 0 and (now - wal_mtime) < recent_sec:
        return True
    time.sleep(watch_sec)
    sig2 = _db_activity_sig(db_path)
    return sig1 != sig2


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK_BYTES):
            h.update(chunk)
    return h.hexdigest()


def stream_copy_and_verify(src: Path, dst: Path) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_suffix(dst.suffix + ".tmp")
    tmp_dst.unlink(missing_ok=True)

    h_src = hashlib.sha256()
    with src.open("rb") as fin, tmp_dst.open("wb") as fout:
        while chunk := fin.read(CHUNK_BYTES):
            h_src.update(chunk)
            fout.write(chunk)
    src_hex = h_src.hexdigest()
    dst_hex = sha256_file(tmp_dst)
    if src_hex != dst_hex:
        tmp_dst.unlink(missing_ok=True)
        raise RuntimeError(f"USB SHA-256 mismatch on {dst.name}")
    tmp_dst.replace(dst)
    return src_hex[:12]


def backup_sqlite_staged(src_path: Path, dst_path: Path, stage_name: str) -> tuple[float, str]:
    """Atomic WAL-safe snapshot onto fast NVMe -> quick_check -> verified sequential copy to USB."""
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    stage_path = STAGE_DIR / f"_usb_stage_{stage_name}"
    stage_path.unlink(missing_ok=True)

    t0 = time.perf_counter()
    try:
        src = sqlite3.connect(str(src_path), timeout=30.0)
        dst = sqlite3.connect(str(stage_path))
        try:
            src.backup(dst, pages=-1)
            check = dst.execute("PRAGMA quick_check").fetchone()[0]
        finally:
            dst.close()
            src.close()

        if check != "ok":
            raise RuntimeError(f"SQLite quick_check failed for {src_path.name}: {check}")

        short_hash = stream_copy_and_verify(stage_path, dst_path)
        return time.perf_counter() - t0, short_hash
    finally:
        stage_path.unlink(missing_ok=True)


def cleanup_stale_temps() -> None:
    for pattern_dir, pat in [
        (BACKUP_ROOT / "vault_db_snapshots", "*.tmp"),
        (STAGE_DIR, "_usb_stage_*"),
    ]:
        if pattern_dir.exists():
            for p in pattern_dir.glob(pat):
                p.unlink(missing_ok=True)


def prune_old_entries(parent: Path, keep: int, is_dir: bool) -> list[str]:
    if not parent.exists():
        return []
    entries = sorted(
        [
            p for p in parent.iterdir()
            if (p.is_dir() if is_dir else p.is_file()) and not p.name.endswith(".tmp")
        ],
        key=lambda p: p.name,
        reverse=True,
    )
    removed: list[str] = []
    for old in entries[keep:]:
        if is_dir:
            shutil.rmtree(old, ignore_errors=True)
        else:
            old.unlink(missing_ok=True)
        removed.append(old.name)
    return removed


def run_robocopy(src: Path, dst: Path, extra_args: list[str]) -> int:
    dst.mkdir(parents=True, exist_ok=True)
    cmd = ["robocopy", str(src), str(dst), *extra_args, "/R:1", "/W:1", "/FFT", "/NFL", "/NDL", "/NP"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode >= 8:
        print(f"  [ERROR] robocopy failed ({res.returncode}) for {src} -> {dst}")
        print(res.stdout[-600:])
    return res.returncode


def _safe_exists(path: Path) -> bool:
    try:
        return path.exists()
    except OSError:
        return False


def main() -> int:
    ap = argparse.ArgumentParser(description="CSVA/CSMA rolling backup to BitLocker USB (E:).")
    ap.add_argument("--keep-small", type=int, default=7, help="Rolling snapshots of memory.db & biometrics.db")
    ap.add_argument("--keep-vault", type=int, default=2, help="Rolling snapshots of vault.db")
    ap.add_argument("--skip-vault-db", action="store_true", help="Skip vault.db snapshot for fast personal doc sync")
    ap.add_argument("--dbs-only", action="store_true", help="Fast ~1s backup of memory.db + biometrics.db only (for quick gaming lock)")
    ap.add_argument("--force-vault-db", action="store_true", help="Attempt vault.db snapshot even if WAL was recently active")
    ap.add_argument("--extra", nargs="*", default=[], help="Extra V:\\Vault_Docs subfolders to include")
    ap.add_argument("--quiet-if-locked", action="store_true", help="Exit 0 silently if V: or E: is locked/dismounted")
    args = ap.parse_args()

    t_start = time.perf_counter()
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")

    usb_label = get_volume_label(str(USB_DRIVE))
    v_ready = _safe_exists(VAULT_DOCS_ROOT) and VAULT_DB.exists()
    e_ready = _safe_exists(USB_DRIVE) and usb_label.upper() == EXPECTED_USB_LABEL.upper()

    if not (v_ready and e_ready):
        print(f"SKIP: Drives not ready (V_ready={v_ready}, E_label='{usb_label}', expected='{EXPECTED_USB_LABEL}')")
        return 0 if args.quiet_if_locked else 2

    BACKUP_ROOT.mkdir(parents=True, exist_ok=True)
    cleanup_stale_temps()

    free_before = shutil.disk_usage(USB_DRIVE).free / (1024 ** 3)
    print(f"=== CSVA USB Backup Started ({stamp}) | E: Free: {free_before:.2f} GB ===")

    failures = 0
    deferred = False

    # 1) Small critical DBs (memory + biometrics)
    small_dir = BACKUP_ROOT / "db_snapshots" / stamp
    for name, src in SMALL_DBS.items():
        if not src.exists():
            print(f"  [WARN] Missing {src}")
            continue
        secs, sha = backup_sqlite_staged(src, small_dir / name, name)
        sz_mb = (small_dir / name).stat().st_size / (1024 ** 2)
        print(f"  [OK] {name}: {sz_mb:.2f} MB in {secs:.1f}s (quick_check=ok, sha={sha})")
    pruned_small = prune_old_entries(BACKUP_ROOT / "db_snapshots", args.keep_small, is_dir=True)
    if pruned_small:
        print(f"  [PRUNE] Removed old small DB snapshots: {pruned_small}")

    # 2) vault.db (enrichment-aware: defers gracefully if DB is actively evolving)
    if not args.skip_vault_db and not args.dbs_only:
        if (not args.force_vault_db) and is_db_busy(VAULT_DB):
            deferred = True
            print("  [DEFER] vault.db is actively evolving (enrichment/worker active) — postponing vault.db snapshot until idle.")
        else:
            vault_snap_dir = BACKUP_ROOT / "vault_db_snapshots"
            vault_dst = vault_snap_dir / f"vault_{stamp}.db"
            print("  Snapshotting vault.db on NVMe -> streaming + SHA-256 verifying to E:...")
            try:
                secs, sha = backup_sqlite_staged(VAULT_DB, vault_dst, "vault.db")
                sz_gb = vault_dst.stat().st_size / (1024 ** 3)
                print(f"  [OK] vault.db: {sz_gb:.2f} GB in {secs:.1f}s (quick_check=ok, sha={sha})")
                pruned_v = prune_old_entries(vault_snap_dir, args.keep_vault, is_dir=False)
                if pruned_v:
                    print(f"  [PRUNE] Removed old vault.db snapshots: {pruned_v}")
            except sqlite3.Error as exc:
                deferred = True
                print(f"  [DEFER] vault.db became busy mid-snapshot ({exc}) — postponed until idle.")

    if not args.dbs_only:
        # 3) Code & launcher scripts
        rc = run_robocopy(
            BRIDGE_ROOT,
            BACKUP_ROOT / "lfm3_bridge",
            ["/MIR", "/COPY:DAT", "/XD", "__pycache__", ".pytest_cache", "debug_audio", "/XF", "*.pyc"],
        )
        print(f"  [{'OK' if rc < 8 else 'FAIL'}] lfm3_bridge code mirror (robocopy={rc})", flush=True)
        if rc >= 8:
            failures += 1

        if LLAMA_ROOT.exists():
            rc = run_robocopy(LLAMA_ROOT, BACKUP_ROOT / "llama_launchers", ["*.bat", "/COPY:DAT"])
            print(f"  [{'OK' if rc < 8 else 'FAIL'}] llama_server .bat launchers (robocopy={rc})", flush=True)
            if rc >= 8:
                failures += 1

        # 4) Incremental mirror of personal vault folders
        folders = list(dict.fromkeys(DEFAULT_PERSONAL_FOLDERS + args.extra))
        for folder in folders:
            src = VAULT_DOCS_ROOT / folder
            if not src.exists():
                continue
            dst = BACKUP_ROOT / "Vault_Docs" / folder
            print(f"  [SYNC] Vault_Docs\\{folder}...", end=" ", flush=True)
            rc = run_robocopy(src, dst, ["/MIR", "/COPY:DAT", "/MT:4"])
            status = "OK" if rc < 8 else "FAIL"
            print(f"[{status}] (robocopy={rc})", flush=True)
            if rc >= 8:
                failures += 1

    elapsed = time.perf_counter() - t_start
    free_after = shutil.disk_usage(USB_DRIVE).free / (1024 ** 3)
    state = "FAIL" if failures else ("OK_VAULT_DEFERRED" if deferred else "OK")
    summary = (
        f"{stamp} | status={state} | failures={failures} | "
        f"elapsed={elapsed:.1f}s | E_free={free_after:.2f}GB"
    )
    print(f"=== {summary} ===")
    with (BACKUP_ROOT / "backup_log.txt").open("a", encoding="utf-8") as fh:
        fh.write(summary + "\n")

    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())