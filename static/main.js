/* ═══════════════════════════════════════════════════════════════
   PostureAI — Client-side Logic
   ═══════════════════════════════════════════════════════════════ */

// ── State ────────────────────────────────────────────────────
let webcamStream = null;
let webcamInterval = null;
let isWebcamRunning = false;
let currentSessionId = null;
let currentPatientId = null;
let frameBuffer = [];

const SEQ_LEN = 30;
const SEND_INTERVAL_MS = 200; // ~5 fps to server

// ── Toast System ─────────────────────────────────────────────
function showToast(msg, type = 'info') {
  let container = document.getElementById('toast-container');
  if (!container) {
    container = document.createElement('div');
    container.id = 'toast-container';
    container.className = 'toast-container';
    document.body.appendChild(container);
  }
  const t = document.createElement('div');
  t.className = `toast ${type}`;
  t.textContent = msg;
  container.appendChild(t);
  setTimeout(() => { t.style.opacity = '0'; t.style.transform = 'translateX(20px)'; setTimeout(() => t.remove(), 300); }, 3500);
}

// ── Tab Navigation ───────────────────────────────────────────
function switchTab(tab) {
  document.querySelectorAll('.tab-content').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('.nav-pill').forEach(el => el.classList.remove('active'));
  const tabEl = document.getElementById('tab-' + tab);
  const navEl = document.getElementById('nav-' + tab);
  if (tabEl) tabEl.classList.add('active');
  if (navEl) navEl.classList.add('active');

  if (tab === 'dashboard') loadDashboard();
  if (tab === 'retrain') loadRetrainStatus();
  if (tab === 'gallery') loadGallery();
}

// ── Patient Management ───────────────────────────────────────
async function loadPatients() {
  try {
    const res = await fetch('/api/patients');
    const data = await res.json();
    const sel = document.getElementById('patient-select');
    if (!sel) return;
    sel.innerHTML = '<option value="">Anonymous</option>';
    data.patients.forEach(p => {
      const opt = document.createElement('option');
      opt.value = p.id;
      opt.textContent = p.name;
      sel.appendChild(opt);
    });
    if (currentPatientId) sel.value = currentPatientId;
  } catch (e) { /* silent */ }
}

function onPatientChange(select) {
  currentPatientId = select.value ? parseInt(select.value) : null;
}

function showAddPatientModal() {
  const overlay = document.createElement('div');
  overlay.className = 'modal-overlay';
  overlay.id = 'patient-modal';
  overlay.innerHTML = `
    <div class="modal">
      <h3>Add New Patient</h3>
      <p>Enter the patient's name to create a profile.</p>
      <input type="text" id="new-patient-name" placeholder="Patient name" autofocus />
      <div class="modal-actions">
        <button class="btn btn-ghost" onclick="closeModal()">Cancel</button>
        <button class="btn btn-primary" onclick="createPatient()">Create</button>
      </div>
    </div>`;
  document.body.appendChild(overlay);
  setTimeout(() => document.getElementById('new-patient-name')?.focus(), 100);
}

function closeModal() {
  document.getElementById('patient-modal')?.remove();
}

async function createPatient() {
  const name = document.getElementById('new-patient-name')?.value?.trim();
  if (!name) return;
  try {
    const res = await fetch('/api/patients', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name })
    });
    const data = await res.json();
    currentPatientId = data.patient.id;
    showToast(`Patient "${name}" created`, 'success');
    closeModal();
    await loadPatients();
    const sel = document.getElementById('patient-select');
    if (sel) sel.value = currentPatientId;
  } catch (e) {
    showToast('Failed to create patient', 'error');
  }
}

// ── Session Management ───────────────────────────────────────
async function startSession(mode, exerciseType) {
  try {
    const res = await fetch('/api/sessions', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        patient_id: currentPatientId,
        mode: mode,
        exercise_type: exerciseType || 'Unknown'
      })
    });
    const data = await res.json();
    currentSessionId = data.session.id;
  } catch (e) {
    console.error('Failed to start session:', e);
  }
}

async function endSession(label, confidence, isCorrect) {
  if (!currentSessionId) return;
  try {
    await fetch(`/api/sessions/${currentSessionId}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        overall_label: label,
        overall_confidence: confidence,
        overall_is_correct: isCorrect
      })
    });
  } catch (e) { /* silent */ }
  currentSessionId = null;
}

async function saveResult(result) {
  if (!currentSessionId) return;
  try {
    await fetch('/api/results', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        session_id: currentSessionId,
        predicted_label: result.label,
        confidence: result.confidence,
        is_correct: result.is_correct,
        probabilities_json: JSON.stringify(result.probs || [])
      })
    });
  } catch (e) { /* silent */ }
}

// ── Webcam ───────────────────────────────────────────────────
async function startWebcam() {
  try {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error('Camera API not supported or insecure origin. Please access via http://localhost:5000 or HTTPS.');
    }

    try {
      webcamStream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' }
      });
    } catch (constraintErr) {
      // Fallback for webcams that don't support custom constraints or facingMode
      console.warn('Initial webcam constraint failed, falling back to basic video constraint:', constraintErr);
      webcamStream = await navigator.mediaDevices.getUserMedia({ video: true });
    }

    const video = document.getElementById('webcam-video');
    video.srcObject = webcamStream;
    await video.play();

    document.getElementById('video-placeholder').style.display = 'none';
    document.getElementById('frame-counter').style.display = 'flex';
    document.getElementById('btn-start').disabled = true;
    document.getElementById('btn-stop').disabled = false;
    const dot = document.querySelector('.pulse-dot');
    if (dot) dot.classList.add('live');

    updateStatus('Webcam active', true);
    isWebcamRunning = true;

    // Reset server buffer
    await fetch('/reset_buffer', { method: 'POST' });
    await startSession('webcam');

    // Start sending frames
    webcamInterval = setInterval(sendFrame, SEND_INTERVAL_MS);
  } catch (e) {
    let errorMsg = e.message;
    if (e.name === 'NotAllowedError' || e.name === 'PermissionDeniedError') {
      errorMsg = 'Camera permission blocked. Please enable camera access in your browser address bar/settings.';
    } else if (e.name === 'NotFoundError' || e.name === 'DevicesNotFoundError') {
      errorMsg = 'No camera found. Please connect a webcam.';
    } else if (e.name === 'NotReadableError' || e.name === 'TrackStartError') {
      errorMsg = 'Camera is in use by another application or tab.';
    }
    showToast('Camera error: ' + errorMsg, 'error');
    console.error('Webcam initialization error:', e);
  }
}

function stopWebcam() {
  isWebcamRunning = false;
  if (webcamInterval) { clearInterval(webcamInterval); webcamInterval = null; }
  if (webcamStream) {
    webcamStream.getTracks().forEach(t => t.stop());
    webcamStream = null;
  }
  const video = document.getElementById('webcam-video');
  video.srcObject = null;
  document.getElementById('video-placeholder').style.display = 'flex';
  document.getElementById('frame-counter').style.display = 'none';
  document.getElementById('btn-start').disabled = false;
  document.getElementById('btn-stop').disabled = true;
  const dot = document.querySelector('.pulse-dot');
  if (dot) dot.classList.remove('live');

  updateStatus('Ready', true);

  // End session with last known result
  const label = document.getElementById('pred-label')?.textContent;
  endSession(label, null, null);
}

async function sendFrame() {
  if (!isWebcamRunning) return;
  const video = document.getElementById('webcam-video');
  const canvas = document.getElementById('webcam-canvas');
  if (!video || video.readyState < 2) return;

  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(video, 0, 0);

  const b64 = canvas.toDataURL('image/jpeg', 0.7);

  try {
    const res = await fetch('/predict_frame', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ frame: b64 })
    });
    const data = await res.json();
    if (data.error) return;

    // Update annotated frame
    if (data.annotated_frame) {
      const img = new Image();
      img.onload = () => {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      };
      img.src = data.annotated_frame;
    }

    // Update frame counter
    updateFrameCounter(data.buffer_size || 0);

    // Update prediction
    if (data.label) {
      updatePrediction(data);
      saveResult(data);

      // Update session exercise type
      if (currentSessionId && data.label) {
        const exercise = data.label.replace(' Correct', '').replace(' Incorrect', '');
        // Lightweight update
      }
    }
  } catch (e) { /* network blip, skip */ }
}

function updateFrameCounter(count) {
  const pct = Math.min(count / SEQ_LEN * 100, 100);
  const fill = document.getElementById('fc-fill');
  const label = document.getElementById('fc-label');
  if (fill) fill.style.width = pct + '%';
  if (label) label.textContent = `${count} / ${SEQ_LEN} frames`;
}

function updatePrediction(data) {
  const card = document.getElementById('pred-card');
  const labelEl = document.getElementById('pred-label');
  const subEl = document.getElementById('pred-sublabel');
  const confFill = document.getElementById('conf-fill');
  const confPct = document.getElementById('conf-pct');
  const confWrap = document.getElementById('conf-bar-wrap');

  const exNameEl = document.getElementById('detected-ex-name');
  const exSubEl = document.getElementById('detected-ex-subtext');
  const exConfFill = document.getElementById('ex-conf-fill');
  const exConfPct = document.getElementById('ex-conf-pct');
  const feedbackEl = document.getElementById('coaching-feedback-text');
  const validityCard = document.getElementById('validity-card');
  const validityLabel = document.getElementById('validity-label');
  const validityDetail = document.getElementById('validity-detail');

  const iconWait = document.getElementById('pred-icon-wait');
  const iconGood = document.getElementById('pred-icon-good');
  const iconBad = document.getElementById('pred-icon-bad');

  if (!card) return;

  // ── Stage 1: Exercise Detection UI ─────────────────────────────
  const isValid = data.is_valid_exercise !== false;
  const isUncertain = data.is_uncertain === true;
  if (data.detected_exercise) {
    if (exNameEl) exNameEl.textContent = isValid ? data.detected_exercise : 'Unsupported movement';
    const exMatchPct = Math.round((data.exercise_confidence || 0) * 100);
    if (exConfPct) exConfPct.textContent = exMatchPct + '% Match';
    if (exConfFill) exConfFill.style.width = exMatchPct + '%';
    if (exSubEl) {
      exSubEl.textContent = isValid ? 'AI identified exercise type' : 'Closest model match only — not validated';
    }
  }
  if (validityCard) validityCard.setAttribute('data-state', isValid ? 'valid' : (isUncertain ? 'uncertain' : 'invalid'));
  if (validityLabel) validityLabel.textContent = data.validity_status || (isValid ? 'Valid exercise match' : (isUncertain ? 'Uncertain' : 'Not valid / unsupported'));
  if (validityDetail) validityDetail.textContent = data.validity_reason || '';

  // ── Stage 2: Posture Quality Gauge UI ─────────────────────────
  const isCorrect = data.is_correct;
  const state = !isValid ? (isUncertain ? 'uncertain' : 'invalid') : (isCorrect ? 'correct' : 'incorrect');
  card.setAttribute('data-state', state);

  const postureScorePct = Math.round((data.posture_score !== undefined ? data.posture_score : data.confidence) * 100);
  labelEl.textContent = !isValid ? (isUncertain ? 'Uncertain' : 'Not valid / unsupported') : (data.posture_status ? `${data.posture_status} Posture` : data.label);
  subEl.textContent = !isValid ? (isUncertain ? 'Movement recognized, but form cannot be judged reliably' : 'This movement is not a confirmed supported exercise') : (isCorrect ? '✓ Good posture alignment' : '✗ Posture needs correction');

  confWrap.style.display = 'flex';
  confFill.style.width = isValid ? postureScorePct + '%' : '0%';
  confFill.className = 'confidence-fill ' + state;
  confPct.textContent = isValid ? postureScorePct + '% Form Score' : (isUncertain ? 'Uncertain' : 'Not scored');

  // Coaching Advice
  if (feedbackEl && data.feedback) {
    feedbackEl.textContent = data.feedback;
  }

  // Icons
  iconWait?.classList.add('hidden');
  if (isCorrect && isValid) {
    iconGood?.classList.remove('hidden');
    iconBad?.classList.add('hidden');
  } else {
    iconGood?.classList.add('hidden');
    iconBad?.classList.remove('hidden');
  }

  // Probabilities & Breakdown
  if (data.probs && data.class_names) {
    data.class_names.forEach((name, i) => {
      const bar = document.getElementById('prob-bar-' + i);
      const pctEl = document.getElementById('prob-pct-' + i);
      if (bar) {
        const p = Math.round(data.probs[i] * 100);
        bar.style.width = p + '%';
        bar.className = 'prob-bar-fill ' + (name.includes('Correct') && !name.includes('Incorrect') ? 'is-correct' : 'is-incorrect');
        if (pctEl) pctEl.textContent = p + '%';
      }
    });
  }
}

// ── Video Upload ─────────────────────────────────────────────
function onDragOver(e) { e.preventDefault(); e.currentTarget.classList.add('drag-over'); }
function onDragLeave(e) { e.currentTarget.classList.remove('drag-over'); }
function onDrop(e) {
  e.preventDefault();
  e.currentTarget.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file) uploadVideo(file);
}
function onFileSelected(e) {
  const file = e.target.files[0];
  if (file) uploadVideo(file);
}

async function uploadVideo(file) {
  if (!file.type.startsWith('video/')) {
    showToast('Please select a video file', 'error');
    return;
  }

  // Show progress
  document.getElementById('upload-progress').style.display = 'flex';
  document.getElementById('up-status').textContent = 'Analyzing video…';
  document.getElementById('upload-result')?.style.setProperty('display', 'none');
  updateStatus('Analyzing…', false);

  await startSession('upload');

  const formData = new FormData();
  formData.append('video', file);

  try {
    const res = await fetch('/predict_video', { method: 'POST', body: formData });
    const data = await res.json();

    if (data.error) {
      showToast(data.error, 'error');
      document.getElementById('upload-progress').style.display = 'none';
      return;
    }

    // Show preview
    const preview = document.getElementById('upload-preview');
    preview.src = URL.createObjectURL(file);
    preview.style.display = 'block';

    // Show results
    showUploadResult(data);
    await saveResult(data);
    await endSession(data.label, data.confidence, data.is_correct);
    showToast('Analysis complete!', 'success');
  } catch (e) {
    showToast('Upload failed: ' + e.message, 'error');
  } finally {
    document.getElementById('upload-progress').style.display = 'none';
    updateStatus('Ready', true);
  }
}

function showUploadResult(data) {
  const panel = document.getElementById('upload-result');
  panel.style.display = 'flex';

  // Stage 1 Exercise
  const vExName = document.getElementById('v-ex-name');
  const vExSub = document.getElementById('v-ex-subtext');
  const vExConfFill = document.getElementById('v-ex-conf-fill');
  const vExConfPct = document.getElementById('v-ex-conf-pct');

  if (vExName && data.detected_exercise) {
    vExName.textContent = data.is_valid_exercise === false ? 'Unsupported movement' : data.detected_exercise;
    const exMatchPct = Math.round((data.exercise_confidence || 0) * 100);
    if (vExConfPct) vExConfPct.textContent = exMatchPct + '% Match';
    if (vExConfFill) vExConfFill.style.width = exMatchPct + '%';
    if (vExSub) vExSub.textContent = `Identified with ${exMatchPct}% model confidence`;
  }

  // Stage 2 Verdict
  const vLabel = document.getElementById('v-label');
  const vSub = document.getElementById('v-sublabel');
  const vConfFill = document.getElementById('v-conf-fill');
  const vConfPct = document.getElementById('v-conf-pct');
  const vIconGood = document.getElementById('v-icon-good');
  const vIconBad = document.getElementById('v-icon-bad');
  const vCard = document.getElementById('verdict-card');
  const vFeedbackEl = document.getElementById('v-coaching-feedback-text');
  const vValidityCard = document.getElementById('v-validity-card');
  const vValidityLabel = document.getElementById('v-validity-label');
  const vValidityDetail = document.getElementById('v-validity-detail');
  const isValid = data.is_valid_exercise !== false;
  const isUncertain = data.is_uncertain === true;

  if (vValidityCard) vValidityCard.setAttribute('data-state', isValid ? 'valid' : (isUncertain ? 'uncertain' : 'invalid'));
  if (vValidityLabel) vValidityLabel.textContent = data.validity_status || (isValid ? 'Valid exercise match' : (isUncertain ? 'Uncertain' : 'Not valid /unsupported'));
  if (vValidityDetail) vValidityDetail.textContent = data.validity_reason || '';

  vLabel.textContent = !isValid ? (isUncertain ? 'Uncertain' : 'Not valid / unsupported') : (data.posture_status ? `${data.posture_status} Posture` : data.label);
  const postureScorePct = Math.round((data.posture_score !== undefined ? data.posture_score : data.confidence) * 100);
  vConfFill.style.width = isValid ? postureScorePct + '%' : '0%';
  vConfPct.textContent = isValid ? postureScorePct + '% Form Score' : (isUncertain ? 'Uncertain' : 'Not scored');

  if (vFeedbackEl && data.feedback) {
    vFeedbackEl.textContent = data.feedback;
  }

  if (data.is_correct && isValid) {
    vCard.setAttribute('data-state', 'correct');
    vSub.textContent = `✓ Good posture — ${data.frame_count} frames analyzed`;
    vConfFill.className = 'confidence-fill correct';
    vIconGood?.classList.remove('hidden');
    vIconBad?.classList.add('hidden');
  } else {
    vCard.setAttribute('data-state', isValid ? 'incorrect' : (isUncertain ? 'uncertain' : 'invalid'));
    vSub.textContent = isValid ? `✗ Posture needs correction — ${data.frame_count} frames analyzed` : (isUncertain ? `Movement recognized, but form cannot be judged reliably — ${data.frame_count} frames analyzed` : `This movement is not a confirmed supported exercise — ${data.frame_count} frames analyzed`);
    vConfFill.className = 'confidence-fill ' + (isValid ? 'incorrect' : (isUncertain ? 'uncertain' : 'invalid'));
    vIconGood?.classList.add('hidden');
    vIconBad?.classList.remove('hidden');
  }

  // Probabilities
  const probsList = document.getElementById('v-probs-list');
  probsList.innerHTML = '';
  if (data.class_names && data.probs) {
    data.class_names.forEach((name, i) => {
      const p = Math.round(data.probs[i] * 100);
      const cls = name.includes('Correct') && !name.includes('Incorrect') ? 'is-correct' : 'is-incorrect';
      probsList.innerHTML += `
        <div class="prob-row">
          <span class="prob-name">${name}</span>
          <div class="prob-bar-wrap"><div class="prob-bar-fill ${cls}" style="width:${p}%"></div></div>
          <span class="prob-pct">${p}%</span>
        </div>`;
    });
  }

  // Frames strip
  const strip = document.getElementById('frames-strip');
  strip.innerHTML = '';
  if (data.frames) {
    data.frames.forEach((src, i) => {
      const img = document.createElement('img');
      img.src = src;
      img.alt = `Frame ${i + 1}`;
      strip.appendChild(img);
    });
  }
}

// ── Collect Sample for Retraining ────────────────────────────
async function collectSample(labelOverride) {
  // Collect current buffer landmarks from the last prediction
  try {
    const res = await fetch('/api/collect_sample', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ label: labelOverride })
    });
    const data = await res.json();
    if (data.error) {
      showToast(data.error, 'error');
    } else {
      showToast(`Sample saved: ${data.label} (${data.total_live_samples} total)`, 'success');
    }
  } catch (e) {
    showToast('Failed to save sample', 'error');
  }
}

// ── Dashboard ────────────────────────────────────────────────
async function loadDashboard() {
  try {
    const [statsRes, histRes] = await Promise.all([
      fetch('/api/stats'),
      fetch('/api/history?limit=20')
    ]);
    const stats = await statsRes.json();
    const hist = await histRes.json();

    // Stats cards
    const el = (id) => document.getElementById(id);
    if (el('stat-sessions')) el('stat-sessions').textContent = stats.total_sessions || 0;
    if (el('stat-correct')) el('stat-correct').textContent = Math.round((stats.correct_rate || 0) * 100) + '%';
    if (el('stat-predictions')) el('stat-predictions').textContent = stats.total_predictions || 0;
    if (el('stat-samples')) el('stat-samples').textContent = stats.live_samples || 0;

    // History table
    const tbody = document.getElementById('history-tbody');
    if (!tbody) return;
    tbody.innerHTML = '';

    if (!hist.sessions || hist.sessions.length === 0) {
      tbody.innerHTML = '<tr><td colspan="6" class="text-center" style="padding:2rem;color:var(--text-muted)">No sessions yet. Start analyzing!</td></tr>';
      return;
    }

    hist.sessions.forEach(s => {
      const date = s.started_at ? new Date(s.started_at).toLocaleDateString() : '—';
      const time = s.started_at ? new Date(s.started_at).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) : '';
      const correctBadge = s.overall_is_correct === true
        ? '<span class="badge badge-correct">✓ Correct</span>'
        : s.overall_is_correct === false
          ? '<span class="badge badge-incorrect">✗ Incorrect</span>'
          : '<span class="badge">—</span>';
      const modeBadge = s.mode === 'webcam'
        ? '<span class="badge badge-webcam">Webcam</span>'
        : '<span class="badge badge-upload">Upload</span>';
      const conf = s.overall_confidence ? Math.round(s.overall_confidence * 100) + '%' : '—';

      tbody.innerHTML += `
        <tr>
          <td>${date} ${time}</td>
          <td>${s.patient_name}</td>
          <td>${s.exercise_type || '—'}</td>
          <td>${correctBadge}</td>
          <td>${conf}</td>
          <td>${modeBadge}</td>
        </tr>`;
    });
  } catch (e) {
    console.error('Dashboard load error:', e);
  }
}

// ── Retrain ──────────────────────────────────────────────────
async function loadRetrainStatus() {
  try {
    const res = await fetch('/api/retrain/status');
    const data = await res.json();

    const el = (id) => document.getElementById(id);
    if (el('live-sample-count')) el('live-sample-count').textContent = data.live_samples || 0;
    if (el('original-sample-count')) el('original-sample-count').textContent = data.original_samples || 0;

    const logEl = el('retrain-log');
    if (logEl && data.last_run) {
      const r = data.last_run;
      logEl.innerHTML = `<div>Last run: ${r.status} | Epochs: ${r.epochs_completed} | Acc: ${r.best_accuracy ? (r.best_accuracy * 100).toFixed(1) + '%' : '—'} | ${r.completed_at || 'In progress…'}</div>`;
    }

    // Update button state
    const btn = el('btn-retrain');
    if (btn) {
      if (data.is_training) {
        btn.disabled = true;
        btn.textContent = 'Training in progress…';
      } else {
        btn.disabled = false;
        btn.innerHTML = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M23 4v6h-6M1 20v-6h6"/><path d="M3.51 9a9 9 0 0 1 14.85-3.36L23 10M1 14l4.64 4.36A9 9 0 0 0 20.49 15"/></svg> Retrain Model';
      }
    }
  } catch (e) { /* silent */ }
}

async function triggerRetrain() {
  const btn = document.getElementById('btn-retrain');
  if (btn) { btn.disabled = true; btn.textContent = 'Starting…'; }

  try {
    const res = await fetch('/api/retrain', { method: 'POST' });
    const data = await res.json();
    if (data.error) {
      showToast(data.error, 'error');
      if (btn) { btn.disabled = false; btn.textContent = 'Retrain Model'; }
      return;
    }
    showToast('Retraining started!', 'success');
    // Poll status
    const pollId = setInterval(async () => {
      await loadRetrainStatus();
      const statusRes = await fetch('/api/retrain/status');
      const status = await statusRes.json();
      if (!status.is_training) {
        clearInterval(pollId);
        showToast('Retraining complete!', 'success');
        loadRetrainStatus();
      }
    }, 3000);
  } catch (e) {
    showToast('Failed to start retraining', 'error');
    if (btn) { btn.disabled = false; btn.textContent = 'Retrain Model'; }
  }
}

// ── Status Badge ─────────────────────────────────────────────
function updateStatus(text, ok) {
  const badge = document.getElementById('status-badge');
  const textEl = document.getElementById('status-text');
  if (textEl) textEl.textContent = text;
  if (badge) {
    badge.style.background = ok ? 'var(--correct-bg)' : 'var(--warn-bg)';
    badge.style.color = ok ? 'var(--correct)' : 'var(--warn)';
  }
}

// ── Data Gallery ─────────────────────────────────────────────
let _galleryLoaded = false;

async function loadGallery() {
  const container = document.getElementById('gallery-container');
  if (!container) return;

  // Only fetch once per session unless forced
  if (_galleryLoaded) return;
  _galleryLoaded = true;

  try {
    const res  = await fetch('/api/gallery');
    const data = await res.json();

    if (!data.classes || data.classes.length === 0) {
      container.innerHTML = `<div class="empty-state">
        <svg width="64" height="64" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" opacity=".3"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/></svg>
        <p>No gallery images found. Run <code>python generate_gallery.py</code> to generate them.</p>
      </div>`;
      return;
    }

    let html = '';
    data.classes.forEach(cls => {
      const isCorrectClass = cls.class_name.includes('Correct') && !cls.class_name.includes('Incorrect');
      const accentClass = isCorrectClass ? 'class-correct' : 'class-incorrect';

      html += `<div class="gallery-section">
        <div class="gallery-section-header">
          <h3>
            <span class="class-dot ${accentClass}"></span>
            ${cls.class_name}
          </h3>
          <span class="gallery-count">${cls.images.length} samples</span>
        </div>
        <div class="gallery-grid">`;

      cls.images.forEach(img => {
        const m = img.model;
        const hasModel = m && m.confidence !== undefined;
        const pct = hasModel ? Math.round(m.confidence * 100) : null;
        const correct = hasModel ? m.is_correct : null;
        const badgeClass = hasModel ? (correct ? 'badge-correct' : 'badge-incorrect') : 'badge-pending';
        const badgeLabel = hasModel ? `${pct}%` : '...';

        html += `<div class="gallery-item" onclick="showImageModal('${img.img_url}','${img.meta_url}','${cls.class_name}')" data-meta="${img.meta_url}">
          <img src="${img.img_url}" loading="lazy" alt="${cls.class_name}">
          <div class="gallery-item-overlay">
            <span class="gallery-badge ${badgeClass}">${badgeLabel}</span>
            <span class="gallery-name">${img.name}</span>
          </div>
        </div>`;
      });

      html += `</div></div>`;
    });

    container.innerHTML = html;
  } catch (e) {
    container.innerHTML = '<div class="empty-state"><p>Failed to load gallery.</p></div>';
  }
}

async function showImageModal(imgSrc, metaUrl, className) {
  const overlay = document.getElementById('image-modal-overlay');
  const img     = document.getElementById('image-modal-img');
  const panel   = document.getElementById('image-modal-panel');
  if (!overlay || !img) return;

  // Show modal with image immediately
  img.src = imgSrc;
  overlay.classList.remove('hidden');

  if (!panel) return;
  panel.innerHTML = `<div class="modal-loading"><div class="up-spinner"></div> Loading details…</div>`;

  // Lazy-load metadata
  try {
    const res  = await fetch(metaUrl);
    const meta = await res.json();
    if (meta.error) { panel.innerHTML = '<p style="color:var(--text-muted);font-size:.8rem">No metadata available.</p>'; return; }

    const m = meta.model || {};
    const hasModel = m.confidence !== undefined;
    const pct = hasModel ? Math.round(m.confidence * 100) : null;
    const isCorrect = hasModel ? m.is_correct : null;
    const stateClass = hasModel ? (isCorrect ? 'correct' : 'incorrect') : '';

    // Verdict header
    let html = `<div class="modal-class-label">${className}</div>`;

    if (hasModel) {
      html += `<div class="modal-verdict ${stateClass}">
        <span class="modal-verdict-icon">${isCorrect ? '✓' : '✗'}</span>
        <div>
          <div class="modal-verdict-label">${m.predicted_label}</div>
          <div class="modal-confidence-bar-wrap">
            <div class="modal-confidence-bar">
              <div class="modal-confidence-fill ${stateClass}" style="width:${pct}%"></div>
            </div>
            <span class="modal-conf-pct">${pct}%</span>
          </div>
        </div>
      </div>`;

      // All class probabilities
      html += `<div class="modal-probs">`;
      if (m.all_probs) {
        Object.entries(m.all_probs)
          .sort((a,b) => b[1] - a[1])
          .forEach(([name, prob]) => {
            const p = Math.round(prob * 100);
            const cls = name.includes('Correct') && !name.includes('Incorrect') ? 'is-correct' : 'is-incorrect';
            html += `<div class="prob-row">
              <span class="prob-name" title="${name}">${name}</span>
              <div class="prob-bar-wrap"><div class="prob-bar-fill ${cls}" style="width:${p}%"></div></div>
              <span class="prob-pct">${p}%</span>
            </div>`;
          });
      }
      html += `</div>`;
    }

    // Joint weights section
    const joints = (meta.joint_weights || []).filter(j => j.visibility > 0.01);
    if (joints.length > 0) {
      html += `<div class="modal-joints-title">Joint Visibility Weights</div>
        <div class="modal-joints">`;
      joints.forEach(j => {
        const v = Math.round(j.visibility * 100);
        const col = v >= 70 ? 'var(--correct)' : v >= 40 ? 'var(--warn)' : 'var(--incorrect)';
        html += `<div class="joint-row">
          <span class="joint-name">${j.name.replace(/_/g,' ')}</span>
          <div class="joint-bar-wrap"><div class="joint-bar-fill" style="width:${v}%;background:${col}"></div></div>
          <span class="joint-pct" style="color:${col}">${v}%</span>
        </div>`;
      });
      html += `</div>`;
    }

    panel.innerHTML = html;
  } catch(e) {
    panel.innerHTML = '<p style="color:var(--text-muted);font-size:.8rem">Could not load metadata.</p>';
  }
}

function closeImageModal(e, force = false) {
  const overlay = document.getElementById('image-modal-overlay');
  if (!overlay) return;
  if (force || e.target === overlay) {
    overlay.classList.add('hidden');
    setTimeout(() => {
      const img   = document.getElementById('image-modal-img');
      const panel = document.getElementById('image-modal-panel');
      if (img)   img.src = '';
      if (panel) panel.innerHTML = '';
    }, 300);
  }
}

// Keyboard close for modal
document.addEventListener('keydown', e => {
  if (e.key === 'Escape') {
    const overlay = document.getElementById('image-modal-overlay');
    if (overlay && !overlay.classList.contains('hidden')) {
      overlay.classList.add('hidden');
    }
  }
});

// ── Init ─────────────────────────────────────────────────────
document.addEventListener('DOMContentLoaded', () => {
  loadPatients();
});
