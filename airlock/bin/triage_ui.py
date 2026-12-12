"""CSVA Airlock Local Triage Console (pure stdlib, 127.0.0.1:8787, <20 MB RAM)."""
from __future__ import annotations

import json
import sys
import threading
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict

sys.path.insert(0, str(Path(__file__).resolve().parent))
import airlock_db as db
import feed_harvester
import library_harvester
import push_to_vault
import yt_harvester

HOST = "127.0.0.1"
PORT = 8787

_JOB_LOCK = threading.Lock()
_JOB_STATE: Dict[str, Any] = {"running": False, "label": "", "last_result": ""}

HTML_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CSVA Airlock — Research Triage Console</title>
<style>
  :root { --bg:#0f172a; --panel:#1e293b; --card:#162033; --border:#334155; --text:#e2e8f0; --muted:#94a3b8; --accent:#38bdf8; --green:#22c55e; --amber:#f59e0b; --red:#ef4444; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); }
  header { position:sticky; top:0; z-index:20; background:#0b1220; border-bottom:1px solid var(--border); padding:12px 18px; display:flex; flex-wrap:wrap; gap:10px; align-items:center; justify-content:space-between; }
  h1 { margin:0; font-size:17px; letter-spacing:.3px; color:var(--accent); }
  .bar { display:flex; flex-wrap:wrap; gap:8px; align-items:center; }
  button, select, input { font:inherit; font-size:13px; border-radius:6px; border:1px solid var(--border); background:var(--panel); color:var(--text); padding:6px 10px; }
  button { cursor:pointer; transition:filter .12s; }
  button:hover { filter:brightness(1.15); }
  button:disabled { opacity:.5; cursor:not-allowed; }
  .btn-primary { background:#0284c7; border-color:#0369a1; color:#fff; font-weight:600; }
  .btn-green { background:#15803d; border-color:#166534; color:#fff; font-weight:600; }
  .btn-amber { background:#b45309; border-color:#92400e; color:#fff; }
  .btn-red { background:#991b1b; border-color:#7f1d1d; color:#fff; }
  .btn-ghost { background:transparent; }
  .badge { font-size:11px; padding:2px 7px; border-radius:99px; background:#334155; color:#cbd5e1; }
  .badge.ok { background:#14532d; color:#86efac; }
  .badge.warn { background:#78350f; color:#fde68a; }
  .badge.yt { background:#7f1d1d; color:#fecaca; }
  .badge.feed { background:#1e3a5f; color:#bae6fd; }
  .badge.lib { background:#3b0764; color:#e9d5ff; }
  main { max-width:1180px; margin:0 auto; padding:14px 18px 40px; }
  .tabs { display:flex; flex-wrap:wrap; gap:8px; border-bottom:1px solid var(--border); padding-bottom:10px; margin-bottom:14px; }
  .tab { padding:7px 13px; border-radius:8px; background:var(--panel); cursor:pointer; font-size:13px; font-weight:600; }
  .tab.active { background:var(--accent); color:#0f172a; }
  .toolbar { display:flex; flex-wrap:wrap; gap:8px; margin-bottom:12px; align-items:center; }
  .status-strip { background:#0b1220; border:1px solid var(--border); border-radius:8px; padding:8px 12px; margin-bottom:14px; font-size:13px; color:var(--muted); display:flex; justify-content:space-between; align-items:center; gap:10px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:12px 14px; margin-bottom:10px; }
  .card-top { display:flex; flex-wrap:wrap; gap:8px; align-items:center; justify-content:space-between; margin-bottom:6px; }
  .card-title { font-size:15px; font-weight:600; color:#f8fafc; text-decoration:none; }
  .card-title:hover { color:var(--accent); text-decoration:underline; }
  .meta { font-size:12px; color:var(--muted); display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-bottom:6px; }
  .summary { font-size:13px; color:#cbd5e1; line-height:1.45; margin:6px 0 10px; }
  .actions { display:flex; flex-wrap:wrap; gap:7px; align-items:center; }
  .modal-bg { position:fixed; inset:0; background:rgba(0,0,0,.72); display:none; align-items:center; justify-content:center; z-index:50; padding:18px; }
  .modal { background:var(--panel); border:1px solid var(--border); border-radius:10px; max-width:900px; width:100%; max-height:85vh; display:flex; flex-direction:column; }
  .modal-head { padding:10px 14px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; }
  .modal-body { padding:14px; overflow:auto; white-space:pre-wrap; font-family:ui-monospace,Consolas,monospace; font-size:12.5px; line-height:1.5; color:#e2e8f0; }
  .lib-row { display:flex; justify-content:space-between; align-items:center; gap:10px; padding:9px 12px; border:1px solid var(--border); border-radius:8px; background:var(--card); margin-bottom:8px; }
</style>
</head>
<body>
<header>
  <div class="bar">
    <h1>CSVA Airlock</h1>
    <span id="vaultBadge" class="badge">Checking Vault...</span>
  </div>
  <div class="bar">
    <button class="btn-primary" onclick="runHarvest('feeds')">Harvest Feeds</button>
    <button class="btn-primary" onclick="runHarvest('youtube_fast')" title="Fast ~6s scan of all YouTube channels (no subtitle throttling)">Harvest YouTube (Fast)</button>
    <button onclick="runHarvest('youtube_subs')" title="Scan YouTube channels + fetch English transcripts">YouTube + Subs</button>
    <button class="btn-green" id="pushBtn" onclick="pushApproved()">Send Approved to Vault (0)</button>
  </div>
</header>

<main>
  <div class="status-strip">
    <span id="jobMsg">Ready.</span>
    <div class="bar">
      <input id="adhocUrl" type="text" placeholder="Paste any YouTube URL to grab transcript..." style="width:290px">
      <button onclick="grabAdhocUrl()">+ Grab URL</button>
    </div>
  </div>

  <div class="tabs">
    <div class="tab active" data-tab="inbox" onclick="switchTab('inbox')">Inbox (<span id="c_inbox">0</span>)</div>
    <div class="tab" data-tab="review" onclick="switchTab('review')">Double-Check (<span id="c_review">0</span>)</div>
    <div class="tab" data-tab="approved" onclick="switchTab('approved')">Approved (<span id="c_approved">0</span>)</div>
    <div class="tab" data-tab="sent" onclick="switchTab('sent')">Sent (<span id="c_sent">0</span>)</div>
    <div class="tab" data-tab="library" onclick="switchTab('library')">Library Search (Gutenberg / SEP / IA)</div>
  </div>

  <div id="listView">
    <div class="toolbar">
      <select id="typeFilter" onchange="renderItems()">
        <option value="">All types</option>
        <option value="youtube">YouTube</option>
        <option value="feed">Feeds / Substack / News</option>
        <option value="gutenberg">Project Gutenberg</option>
        <option value="sep">Stanford Philosophy</option>
        <option value="ia">Internet Archive</option>
      </select>
      <input id="searchBox" type="text" placeholder="Filter by title, source, or topic..." oninput="renderItems()" style="width:260px">
      <button class="btn-ghost" onclick="refreshAll()">Refresh</button>
    </div>
    <div id="cards"></div>
  </div>

  <div id="libraryView" style="display:none">
    <div class="toolbar">
      <select id="libArchive">
        <option value="gutenberg">Project Gutenberg (Public Domain Books)</option>
        <option value="sep">Stanford Encyclopedia of Philosophy</option>
        <option value="ia">Internet Archive (Historical / Arabic / Texts)</option>
      </select>
      <input id="libQuery" type="text" placeholder="Search author, topic, or title (e.g. ibn khaldun, stoicism, palestine)..." style="width:380px" onkeydown="if(event.key==='Enter')searchLibrary()">
      <input id="libLang" type="text" placeholder="IA lang (eng / ara)" style="width:125px" title="Optional Internet Archive language code (eng, ara)">
      <select id="libVaultFolder"></select>
      <button class="btn-primary" onclick="searchLibrary()">Search</button>
    </div>
    <div id="libResults"></div>
  </div>
</main>

<div id="modalBg" class="modal-bg" onclick="if(event.target===this)closeModal()">
  <div class="modal">
    <div class="modal-head">
      <strong id="modalTitle">Preview</strong>
      <button onclick="closeModal()">Close</button>
    </div>
    <div id="modalBody" class="modal-body"></div>
  </div>
</div>

<script>
let currentTab = 'inbox';
let itemsCache = [];
let vaultFolders = [];

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  return await res.json();
}

function fmtDur(sec) {
  sec = Number(sec || 0);
  if (!sec) return '';
  const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60), s = sec % 60;
  return h ? `${h}:${String(m).padStart(2,'0')}:${String(s).padStart(2,'0')}` : `${m}:${String(s).padStart(2,'0')}`;
}

function fmtSize(b) {
  b = Number(b || 0);
  if (b < 1024) return `${b} B`;
  if (b < 1048576) return `${(b/1024).toFixed(1)} KB`;
  return `${(b/1048576).toFixed(1)} MB`;
}

function esc(s) {
  return String(s || '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

async function checkVault() {
  const b = document.getElementById('vaultBadge');
  try {
    const d = await api('/api/ping');
    if (d.ok && d.vault_mounted) { b.textContent = 'Vault Online (V: Mounted)'; b.className = 'badge ok'; }
    else if (d.ok) { b.textContent = 'AI Server Online — V: Dismounted'; b.className = 'badge warn'; }
    else { b.textContent = 'AI Server Offline'; b.className = 'badge warn'; }
  } catch { b.textContent = 'AI Server Offline'; b.className = 'badge warn'; }
}

async function refreshAll() {
  const state = await api('/api/state?status=' + encodeURIComponent(currentTab === 'library' ? 'inbox' : currentTab));
  vaultFolders = state.vault_folders || ['Project_Active/Airlock'];
  const libSel = document.getElementById('libVaultFolder');
  if (!libSel.options.length) {
    vaultFolders.forEach(f => {
      const o = document.createElement('option');
      o.value = f; o.textContent = f;
      if (f === 'Library/History') o.selected = true;
      libSel.appendChild(o);
    });
  }
  const st = state.stats || {};
  ['inbox','review','approved','sent'].forEach(k => document.getElementById('c_' + k).textContent = st[k] || 0);
  document.getElementById('pushBtn').textContent = `Send Approved to Vault (${st.approved || 0})`;
  itemsCache = state.items || [];
  if (state.job && state.job.running) {
    document.getElementById('jobMsg').textContent = 'Running: ' + state.job.label + '...';
  } else if (state.job && state.job.last_result) {
    document.getElementById('jobMsg').textContent = state.job.last_result;
  }
  renderItems();
}

function switchTab(tab) {
  currentTab = tab;
  document.querySelectorAll('.tab').forEach(el => el.classList.toggle('active', el.dataset.tab === tab));
  document.getElementById('listView').style.display = tab === 'library' ? 'none' : '';
  document.getElementById('libraryView').style.display = tab === 'library' ? '' : 'none';
  if (tab !== 'library') refreshAll();
}

function renderItems() {
  const tf = document.getElementById('typeFilter').value;
  const q = document.getElementById('searchBox').value.trim().toLowerCase();
  const filtered = itemsCache.filter(it => {
    if (tf && it.source_type !== tf) return false;
    if (q && !(it.title + ' ' + it.source_name + ' ' + it.category + ' ' + it.summary).toLowerCase().includes(q)) return false;
    return true;
  });
  const box = document.getElementById('cards');
  if (!filtered.length) {
    box.innerHTML = `<div class="card" style="color:var(--muted)">No items in ${esc(currentTab)}.</div>`;
    return;
  }
  box.innerHTML = filtered.map(it => {
    const cls = it.source_type === 'youtube' ? 'yt' : (it.source_type === 'feed' ? 'feed' : 'lib');
    const dur = it.duration_sec ? `<span class="badge">${fmtDur(it.duration_sec)}</span>` : '';
    const vfOpts = vaultFolders.map(f => `<option value="${esc(f)}"${f===it.vault_folder?' selected':''}>${esc(f)}</option>`).join('');
    const sentInfo = it.vault_rel_path ? `<span class="badge ok">V:\\Vault_Docs\\${esc(it.vault_rel_path)}</span>` : '';
    const subBtn = (it.source_type === 'youtube' && currentTab !== 'sent')
      ? `<button onclick="fetchSubs(${it.id})">Grab Transcript</button>` : '';
    const actionBtns = currentTab === 'sent'
      ? `<button onclick="previewItem(${it.id})">Preview</button>`
      : `<select id="vf_${it.id}" onchange="setItem(${it.id}, '${it.status}')">${vfOpts}</select>
         <button onclick="previewItem(${it.id})">Preview</button>
         ${subBtn}
         ${currentTab !== 'approved' ? `<button class="btn-green" onclick="setItem(${it.id},'approved')">Approve</button>` : ''}
         ${currentTab !== 'review' ? `<button class="btn-amber" onclick="setItem(${it.id},'review')">Double-Check</button>` : ''}
         ${currentTab !== 'inbox' ? `<button onclick="setItem(${it.id},'inbox')">Back to Inbox</button>` : ''}
         <button class="btn-red" onclick="setItem(${it.id},'rejected')">Skip / Delete</button>`;
    return `<div class="card">
      <div class="card-top">
        <a class="card-title" href="${esc(it.url || '#')}" target="_blank" rel="noopener">${esc(it.title)}</a>
        <div class="bar"><span class="badge ${cls}">${esc(it.source_type)}</span>${dur}<span class="badge">${fmtSize(it.size_bytes)}</span></div>
      </div>
      <div class="meta">
        <strong>${esc(it.source_name)}</strong>
        <span>${esc((it.published || '').slice(0,10))}</span>
        <span>${esc(it.category)}</span>
        ${sentInfo}
      </div>
      <div class="summary">${esc(it.summary || '')}</div>
      <div class="actions">${actionBtns}</div>
    </div>`;
  }).join('');
}

async function setItem(id, status) {
  const sel = document.getElementById('vf_' + id);
  const vault_folder = sel ? sel.value : null;
  await api('/api/item/status', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({id, status, vault_folder})
  });
  refreshAll();
}

async function previewItem(id) {
  const d = await api('/api/item/preview?id=' + id);
  document.getElementById('modalTitle').textContent = d.title || 'Preview';
  document.getElementById('modalBody').textContent = d.content || d.error || '(Empty)';
  document.getElementById('modalBg').style.display = 'flex';
}
function closeModal() { document.getElementById('modalBg').style.display = 'none'; }

async function fetchSubs(id) {
  document.getElementById('jobMsg').textContent = 'Fetching YouTube transcript...';
  const d = await api('/api/item/transcript', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({id})
  });
  document.getElementById('jobMsg').textContent = d.message || (d.ok ? 'Done' : 'Failed');
  refreshAll();
}

async function runHarvest(kind) {
  const d = await api('/api/harvest', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({kind})
  });
  document.getElementById('jobMsg').textContent = d.message || 'Started...';
  pollJob();
}

async function grabAdhocUrl() {
  const url = document.getElementById('adhocUrl').value.trim();
  if (!url) return;
  document.getElementById('adhocUrl').value = '';
  const d = await api('/api/harvest', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({kind: 'youtube_url', url})
  });
  document.getElementById('jobMsg').textContent = d.message || 'Grabbing URL...';
  pollJob();
}

async function pushApproved() {
  document.getElementById('jobMsg').textContent = 'Pushing approved files to V:\\Vault_Docs over LAN HTTPS...';
  const d = await api('/api/push', {method: 'POST'});
  document.getElementById('jobMsg').textContent = d.error ? ('Error: ' + d.error) : `Sent ${d.sent} file(s) to Vault (${d.failed} failed).`;
  checkVault();
  refreshAll();
}

async function searchLibrary() {
  const archive = document.getElementById('libArchive').value;
  const query = document.getElementById('libQuery').value.trim();
  const lang = document.getElementById('libLang').value.trim();
  if (!query) return;
  const box = document.getElementById('libResults');
  box.innerHTML = '<div class="card">Searching ' + esc(archive) + '...</div>';
  const d = await api(`/api/library/search?archive=${encodeURIComponent(archive)}&q=${encodeURIComponent(query)}&lang=${encodeURIComponent(lang)}`);
  if (!d.ok) { box.innerHTML = `<div class="card">Error: ${esc(d.error)}</div>`; return; }
  if (!d.results.length) { box.innerHTML = '<div class="card">No results found.</div>'; return; }
  box.innerHTML = d.results.map(r => {
    const id = r.id || r.slug || r.identifier;
    const sub = r.authors || r.creator || r.url || '';
    return `<div class="lib-row">
      <div>
        <a class="card-title" href="${esc(r.url)}" target="_blank" rel="noopener">${esc(r.title)}</a>
        <div class="meta"><span>ID: ${esc(id)}</span><span>${esc(sub)}</span></div>
      </div>
      <button class="btn-primary" onclick="fetchLibrary('${esc(archive)}','${esc(id)}',this)">Download to Inbox</button>
    </div>`;
  }).join('');
}

async function fetchLibrary(archive, id, btn) {
  btn.disabled = true; btn.textContent = 'Downloading...';
  const vault_folder = document.getElementById('libVaultFolder').value;
  const d = await api('/api/library/fetch', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({archive, id, vault_folder})
  });
  btn.textContent = d.ok ? 'Saved to Inbox!' : 'Skip / Exists';
  document.getElementById('jobMsg').textContent = d.message || '';
  refreshAll();
}

function pollJob() {
  const iv = setInterval(async () => {
    const st = await api('/api/state?status=' + encodeURIComponent(currentTab === 'library' ? 'inbox' : currentTab));
    if (!st.job.running) { clearInterval(iv); refreshAll(); }
    else { document.getElementById('jobMsg').textContent = 'Running: ' + st.job.label + '...'; }
  }, 1500);
}

checkVault();
refreshAll();
</script>
</body>
</html>
"""


def _start_bg_job(label: str, fn) -> bool:
    with _JOB_LOCK:
        if _JOB_STATE["running"]:
            return False
        _JOB_STATE["running"] = True
        _JOB_STATE["label"] = label

    def _worker() -> None:
        try:
            msg = fn()
            with _JOB_LOCK:
                _JOB_STATE["last_result"] = msg
        except Exception as exc:
            with _JOB_LOCK:
                _JOB_STATE["last_result"] = f"{label} error: {exc}"
        finally:
            with _JOB_LOCK:
                _JOB_STATE["running"] = False

    threading.Thread(target=_worker, daemon=True).start()
    return True


class AirlockHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        return  # Keep console clean

    def _send_json(self, obj: Dict[str, Any], code: int = 200) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            return {}
        return json.loads(self.rfile.read(length).decode("utf-8"))

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)

        if parsed.path == "/":
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if parsed.path == "/api/ping":
            try:
                self._send_json(push_to_vault.ping_vault())
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)})
            return

        if parsed.path == "/api/state":
            status = (qs.get("status") or ["inbox"])[0]
            cfg = db.load_config()
            conn = db.get_conn()
            items = db.list_items(conn, status=status, limit=300)
            stats = db.get_stats(conn)
            conn.close()
            with _JOB_LOCK:
                job = dict(_JOB_STATE)
            self._send_json({
                "ok": True,
                "stats": stats,
                "items": items,
                "vault_folders": cfg.get("settings", {}).get("vault_folders", ["Project_Active/Airlock"]),
                "job": job,
            })
            return

        if parsed.path == "/api/item/preview":
            item_id = int((qs.get("id") or ["0"])[0])
            conn = db.get_conn()
            row = conn.execute("SELECT title, local_path FROM items WHERE id = ?", (item_id,)).fetchone()
            conn.close()
            if not row or not row["local_path"]:
                self._send_json({"ok": False, "error": "No local file available"}, 404)
                return
            p = db.AIRLOCK_ROOT / row["local_path"]
            if not p.is_file():
                self._send_json({"ok": False, "error": "File not found on disk"}, 404)
                return
            text = p.read_text(encoding="utf-8", errors="replace")
            if len(text) > 40000:
                text = text[:40000] + "\n\n... [truncated preview — full file will be sent to Vault] ..."
            self._send_json({"ok": True, "title": row["title"], "content": text})
            return

        if parsed.path == "/api/library/search":
            archive = (qs.get("archive") or ["gutenberg"])[0]
            q = (qs.get("q") or [""])[0].strip()
            lang = (qs.get("lang") or [""])[0].strip() or None
            try:
                if archive == "gutenberg":
                    res = library_harvester.search_gutenberg(q, limit=10)
                elif archive == "sep":
                    res = library_harvester.search_sep(q, limit=10)
                elif archive == "ia":
                    res = library_harvester.search_ia(q, lang=lang, limit=10)
                else:
                    res = []
                self._send_json({"ok": True, "results": res})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, 500)
            return

        self._send_json({"ok": False, "error": "not_found"}, 404)

    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        body = self._read_json()

        if parsed.path == "/api/item/status":
            conn = db.get_conn()
            ok = db.set_status(
                conn,
                int(body["id"]),
                str(body["status"]),
                vault_folder=body.get("vault_folder"),
            )
            conn.close()
            self._send_json({"ok": ok})
            return

        if parsed.path == "/api/item/transcript":
            ok, msg = yt_harvester.enrich_item_transcript(int(body["id"]))
            self._send_json({"ok": ok, "message": msg})
            return

        if parsed.path == "/api/push":
            self._send_json(push_to_vault.push_approved())
            return

        if parsed.path == "/api/harvest":
            kind = str(body.get("kind") or "")
            if kind == "feeds":
                ok = _start_bg_job("Feeds harvest", lambda: (
                    lambda r: f"Feeds harvest done: +{r['added']} new, {r['skipped']} tracked, {r['errors']} errors."
                )(feed_harvester.harvest_feeds()))
            elif kind == "youtube_fast":
                ok = _start_bg_job("YouTube fast scan", lambda: (
                    lambda r: f"YouTube fast scan done: +{r['added']} new, {r['skipped']} tracked, {r['errors']} errors."
                )(yt_harvester.harvest_youtube(fast_mode=True)))
            elif kind == "youtube_subs":
                ok = _start_bg_job("YouTube + transcripts", lambda: (
                    lambda r: f"YouTube harvest done: +{r['added']} new, {r['skipped']} tracked, {r['errors']} errors."
                )(yt_harvester.harvest_youtube(fast_mode=False)))
            elif kind == "youtube_url":
                url = str(body.get("url") or "").strip()
                ok = _start_bg_job("YouTube URL", lambda: (
                    lambda r: f"YouTube URL done: +{r['added']} new, {r['errors']} errors."
                )(yt_harvester.harvest_youtube(single_url=url, fast_mode=False)))
            else:
                self._send_json({"ok": False, "message": "Unknown harvest kind"}, 400)
                return
            self._send_json({"ok": ok, "message": "Started background harvest..." if ok else "Another harvest is already running."})
            return

        if parsed.path == "/api/library/fetch":
            archive = str(body.get("archive") or "")
            item_id = str(body.get("id") or "")
            vf = str(body.get("vault_folder") or "Library/History")
            try:
                if archive == "gutenberg":
                    ok, msg = library_harvester.fetch_gutenberg(item_id, vault_folder=vf)
                elif archive == "sep":
                    ok, msg = library_harvester.fetch_sep(item_id, vault_folder=vf)
                elif archive == "ia":
                    ok, msg = library_harvester.fetch_ia(item_id, vault_folder=vf)
                else:
                    ok, msg = False, "Unknown archive"
                self._send_json({"ok": ok, "message": msg})
            except Exception as exc:
                self._send_json({"ok": False, "message": str(exc)}, 500)
            return

        self._send_json({"ok": False, "error": "not_found"}, 404)


def main() -> None:
    no_browser = "--no-browser" in sys.argv
    srv = ThreadingHTTPServer((HOST, PORT), AirlockHandler)
    url = f"http://{HOST}:{PORT}/"
    print(f"CSVA Airlock Triage Console running at {url} (Ctrl+C to stop)")
    if not no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()