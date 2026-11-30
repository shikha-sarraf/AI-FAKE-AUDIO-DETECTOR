'use strict';

// ─── Config ────────────────────────────────────────────────────────────────
const WS_URL        = 'ws://localhost:5000';
const BACKEND_URL   = 'http://localhost:5000';
const AI_ENGINE_URL = 'http://localhost:8000';

// ─── State ─────────────────────────────────────────────────────────────────
let ws = null;
let wsRetryTimer = null;
let wsRetryCount = 0;
const MAX_WS_RETRIES = 10;
const rows = [];           // all result rows, newest first

// ─── DOM refs ──────────────────────────────────────────────────────────────
const connPill      = document.getElementById('conn-pill');
const connDot       = document.getElementById('conn-dot');
const connLabel     = document.getElementById('conn-label');

const statTotal     = document.getElementById('stat-total');
const statReal      = document.getElementById('stat-real');
const statFake      = document.getElementById('stat-fake');

const tbody         = document.getElementById('results-tbody');
const rowCount      = document.getElementById('row-count');

// Upload row
const chooseBtn     = document.getElementById('choose-btn');
const fileInput     = document.getElementById('file-input');
const fileChip      = document.getElementById('file-chip');
const analyzeBtn    = document.getElementById('analyze-btn');
const analyzeBtnLbl = document.getElementById('analyze-btn-label');
const uploadProgress = document.getElementById('upload-progress');
const progressFill  = document.getElementById('progress-fill');
const progressLabel = document.getElementById('progress-label');

// Result card
const resultCard       = document.getElementById('result-card');
const resultIcon       = document.getElementById('result-icon');
const resultVerdict    = document.getElementById('result-verdict');
const resultConfidence = document.getElementById('result-confidence');
const resultFilename   = document.getElementById('result-filename');
const resultModel      = document.getElementById('result-model');
const resultTime       = document.getElementById('result-time');
const resultMessage    = document.getElementById('result-message');

const toastContainer = document.getElementById('toast-container');

// Currently selected file (set when user picks via button)
let pendingFile = null;

// ─── WebSocket ─────────────────────────────────────────────────────────────
function connectWS() {
  setConnStatus('connecting');
  ws = new WebSocket(WS_URL);

  ws.addEventListener('open', () => {
    wsRetryCount = 0;
    setConnStatus('connected');
    toast('✅ Live feed connected', 'success');
  });

  ws.addEventListener('message', (evt) => {
    let data;
    try { data = JSON.parse(evt.data); } catch { return; }
    if (data.event === 'audio_analyzed') {
      prependRow({
        time:       formatTime(data.timestamp),
        filename:   data.filename  || '—',
        verdict:    data.verdict   || '—',
        confidence: data.confidence || '—',
        source:     'Live',
      });
      updateStats();
    }
  });

  ws.addEventListener('close', () => {
    setConnStatus('error');
    scheduleWSRetry();
  });

  ws.addEventListener('error', () => {
    setConnStatus('error');
  });
}

function scheduleWSRetry() {
  if (wsRetryCount >= MAX_WS_RETRIES) return;
  wsRetryCount++;
  const delay = Math.min(1000 * 2 ** wsRetryCount, 30000);
  wsRetryTimer = setTimeout(() => connectWS(), delay);
}

function setConnStatus(state) {
  connPill.className = 'conn-pill ' + (state === 'connected' ? 'connected' : state === 'error' ? 'error' : '');
  const labels = { connecting: 'Connecting…', connected: 'Live', error: 'Reconnecting…' };
  connLabel.textContent = labels[state] || state;
}

// ─── Past results from /logs ───────────────────────────────────────────────
/**
 * Log line format:  [2026-06-18 09:14:19] file=test.wav score=3.5261 verdict=fake
 */
function parseLogLine(line) {
  const m = line.match(/^\[([^\]]+)\]\s+file=(\S+)\s+score=([\d.\-]+)\s+verdict=(\w+)/);
  if (!m) return null;
  const score = parseFloat(m[3]);
  // score is a raw logit / confidence float — convert to a display string
  const confidence = isNaN(score) ? '—' : `${Math.min(Math.abs(score) * 100, 100).toFixed(1)}%`;
  return {
    time:       m[1],
    filename:   m[2],
    verdict:    m[4],
    confidence,
    source:     'History',
  };
}

async function loadHistory() {
  showSkeleton();
  try {
    const res  = await fetch(`${AI_ENGINE_URL}/logs`);
    const data = await res.json();
    const parsed = (data.logs || [])
      .map(parseLogLine)
      .filter(Boolean)
      .reverse();           // newest first

    clearTable();
    parsed.forEach(appendRow);
    updateStats();

    if (parsed.length === 0) showEmpty();
  } catch (err) {
    console.warn('[history] Could not load /logs:', err.message);
    showEmpty('Could not reach AI engine. Start it on port 8000.');
  }
}

// ─── Table helpers ──────────────────────────────────────────────────────────
function buildRow(data) {
  const tr = document.createElement('tr');
  tr.className = `verdict-${data.verdict.toLowerCase()}`;

  const badgeClass = data.verdict.toLowerCase() === 'real' ? 'real' : 'fake';
  const badgeIcon  = badgeClass === 'real' ? '✔' : '✖';

  tr.innerHTML = `
    <td class="td-time">${escHtml(data.time)}</td>
    <td class="td-file" title="${escHtml(data.filename)}">${escHtml(truncate(data.filename, 30))}</td>
    <td><span class="badge ${badgeClass}">${badgeIcon} ${escHtml(data.verdict.toUpperCase())}</span></td>
    <td class="td-confidence">${escHtml(data.confidence)}</td>
    <td class="td-source">${escHtml(data.source)}</td>
  `;
  return tr;
}

/** Add to top (for live events) */
function prependRow(data) {
  rows.unshift(data);
  clearSkeletonOrEmpty();
  const tr = buildRow(data);
  tbody.prepend(tr);
  updateRowCount();
}

/** Add to bottom (for history load) */
function appendRow(data) {
  rows.push(data);
  clearSkeletonOrEmpty();
  const tr = buildRow(data);
  tbody.appendChild(tr);
  updateRowCount();
}

function clearTable() {
  rows.length = 0;
  tbody.innerHTML = '';
}

function showSkeleton() {
  tbody.innerHTML = Array.from({ length: 5 }, (_, i) => `
    <tr>
      <td><span class="skeleton" style="width:${70 + i * 5}px"></span></td>
      <td><span class="skeleton" style="width:${100 + i * 8}px"></span></td>
      <td><span class="skeleton" style="width:52px;height:20px;border-radius:999px"></span></td>
      <td><span class="skeleton" style="width:48px"></span></td>
      <td><span class="skeleton" style="width:56px"></span></td>
    </tr>
  `).join('');
}

function showEmpty(msg = 'No results yet. Upload an audio file to begin.') {
  tbody.innerHTML = `
    <tr><td colspan="5">
      <div class="empty-state">
        <div class="icon">🎙️</div>
        <p>${escHtml(msg)}</p>
      </div>
    </td></tr>
  `;
}

function clearSkeletonOrEmpty() {
  // Remove skeleton/empty rows once real data arrives
  const empties = tbody.querySelectorAll('.empty-state, .skeleton');
  if (empties.length) tbody.innerHTML = '';
}

function updateStats() {
  const total = rows.length;
  const real  = rows.filter(r => r.verdict.toLowerCase() === 'real').length;
  const fake  = total - real;
  statTotal.textContent = total;
  statReal.textContent  = real;
  statFake.textContent  = fake;
}

function updateRowCount() {
  rowCount.textContent = `${rows.length} record${rows.length !== 1 ? 's' : ''}`;
}

// ─── Result card ────────────────────────────────────────────────────────────
function showResultCard(r, filename) {
  const verdict = (r.verdict || '').toLowerCase();
  const isReal  = verdict === 'real';

  resultCard.hidden = false;
  resultCard.className = `result-card ${isReal ? 'real' : 'fake'}`;

  resultIcon.textContent    = isReal ? '✅' : '❌';
  resultVerdict.textContent = isReal ? 'REAL VOICE' : 'FAKE / SPOOFED';
  resultConfidence.textContent = r.confidence  || '—';
  resultFilename.textContent   = r.filename || filename || '—';
  resultModel.textContent      = r.model       || 'Custom CNN+Attention';
  resultTime.textContent       = formatTime(r.timestamp);
  resultMessage.textContent    = r.message     || '';

  // Smooth scroll into view
  resultCard.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
}

function hideResultCard() {
  resultCard.hidden = true;
  resultCard.className = 'result-card';
}

// ─── Upload ─────────────────────────────────────────────────────────────────
function showUploadProgress(visible, msg = 'Analyzing…') {
  uploadProgress.className = visible ? 'upload-progress visible' : 'upload-progress';
  progressLabel.textContent = msg;
  if (visible) {
    progressFill.className = 'progress-fill indeterminate';
  } else {
    progressFill.className = 'progress-fill';
    progressFill.style.width = '0%';
  }
}

async function uploadFile(file) {
  if (!file) return;

  const allowed = /\.(wav|mp3|ogg|flac|webm)$/i;
  if (!allowed.test(file.name)) {
    toast('⚠️ Only audio files are accepted (.wav .mp3 .ogg .flac .webm)', 'error');
    return;
  }

  // Lock UI during analysis
  hideResultCard();
  analyzeBtn.disabled = true;
  analyzeBtn.classList.add('loading');
  analyzeBtnLbl.textContent = 'Analyzing…';
  showUploadProgress(true, `Sending ${file.name} to AI engine…`);

  const form = new FormData();
  form.append('audio', file);

  try {
    const res = await fetch(`${BACKEND_URL}/api/audio`, {
      method: 'POST',
      body: form,
    });

    const data = await res.json();

    if (!res.ok) {
      throw new Error(data.error || `HTTP ${res.status}`);
    }

    const r = data.result;

    // ── Show result card ──────────────────────────────────────────────────
    showResultCard(r, file.name);

    toast(
      `${r.verdict === 'real' ? '✅' : '❌'} ${file.name} → ${(r.verdict || '').toUpperCase()} (${r.confidence})`,
      r.verdict === 'real' ? 'success' : 'error'
    );

    // The WS broadcast will add the row; if WS is offline, add manually
    if (!ws || ws.readyState !== WebSocket.OPEN) {
      prependRow({
        time:       formatTime(r.timestamp),
        filename:   r.filename || file.name,
        verdict:    r.verdict  || '—',
        confidence: r.confidence || '—',
        source:     'Upload',
      });
      updateStats();
    }
  } catch (err) {
    console.error('[upload]', err);
    toast(`❌ Upload failed: ${err.message}`, 'error');
  } finally {
    showUploadProgress(false);
    // Restore button
    analyzeBtn.classList.remove('loading');
    analyzeBtnLbl.textContent = 'Analyze';
    // Keep button enabled so user can re-analyze the same file
    analyzeBtn.disabled = !pendingFile;
  }
}

// ─── Button + file input wiring ─────────────────────────────────────────────

// "Choose file" button opens the hidden file input
chooseBtn.addEventListener('click', () => fileInput.click());

// When the user picks a file, update the chip and enable Analyze
fileInput.addEventListener('change', (e) => {
  const file = e.target.files[0];
  if (!file) return;
  pendingFile = file;
  fileChip.textContent = file.name;
  fileChip.classList.add('has-file');
  analyzeBtn.disabled = false;
  hideResultCard();
});

// "Analyze" button submits the chosen file
analyzeBtn.addEventListener('click', () => {
  if (pendingFile) uploadFile(pendingFile);
});

// ─── Toast ─────────────────────────────────────────────────────────────────
function toast(msg, type = 'info') {
  const el = document.createElement('div');
  el.className = `toast ${type}`;
  el.textContent = msg;
  toastContainer.appendChild(el);
  setTimeout(() => el.remove(), 4500);
}

// ─── Utilities ──────────────────────────────────────────────────────────────
function escHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function truncate(str, max) {
  return str.length > max ? `…${str.slice(-(max - 1))}`  : str;
}

function formatTime(ts) {
  if (!ts) return '—';
  try {
    const d = new Date(ts);
    if (isNaN(d)) return ts;   // already a formatted string
    return d.toLocaleString(undefined, {
      year: 'numeric', month: '2-digit', day: '2-digit',
      hour: '2-digit', minute: '2-digit', second: '2-digit',
      hour12: false,
    });
  } catch { return ts; }
}

// ─── Boot ───────────────────────────────────────────────────────────────────
loadHistory();
connectWS();
