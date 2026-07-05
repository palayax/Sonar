/**
 * App orchestrator: wires the sonar engine, feature extraction, model,
 * detector and all UI elements together. Main loop runs at ~10 fps.
 */

import { logger } from './logger.js';
import { SonarEngine } from './sonar.js';
import { extractFrame, FeatureWindow, MotionScorer } from './features.js';
import { PresenceModel } from './model.js';
import { PresenceDetector, STATES } from './detector.js';

const $ = (id) => document.getElementById(id);

const FRAME_MS = 100;
const LABEL_SESSION_MS = 10000;
const SETTINGS_KEY = 'sonarPresence.settings.v1';

const engine = new SonarEngine();
const model = new PresenceModel();
const detector = new PresenceDetector(model);
const scorer = new MotionScorer();
let featWindow = new FeatureWindow();

let loopTimer = null;
let labeling = null; // { y, until, count, btn }
let lastUserActivity = 0;
let lastAutoLabelAt = 0;
let autoLabelNewSamples = 0;
let lastSpectrumFrame = null;

// ---------------------------------------------------------------- settings
function loadSettings() {
  try { return JSON.parse(localStorage.getItem(SETTINGS_KEY)) ?? {}; } catch { return {}; }
}
function saveSettings() {
  const s = {
    stealth: $('chkStealth').checked,
    freq: +$('sldFreq').value,
    vol: +$('sldVol').value,
    sens: +$('sldSens').value,
    timeout: +$('sldTimeout').value,
    notify: $('chkNotify').checked,
    webhook: $('txtWebhook').value,
    autoLabel: $('chkAutoLabel').checked,
  };
  localStorage.setItem(SETTINGS_KEY, JSON.stringify(s));
}

function applySettings() {
  const s = loadSettings();
  if (s.stealth !== undefined) $('chkStealth').checked = s.stealth;
  updateFreqSliderRange();
  if (s.freq) $('sldFreq').value = s.freq;
  if (s.vol !== undefined) $('sldVol').value = s.vol;
  if (s.sens) $('sldSens').value = s.sens;
  if (s.timeout) $('sldTimeout').value = s.timeout;
  if (s.notify) $('chkNotify').checked = s.notify;
  if (s.webhook) $('txtWebhook').value = s.webhook;
  if (s.autoLabel) $('chkAutoLabel').checked = s.autoLabel;
  refreshControlLabels();
}

function refreshControlLabels() {
  $('freqVal').textContent = $('sldFreq').value;
  $('volVal').textContent = $('sldVol').value;
  $('sensVal').textContent = $('sldSens').value;
  $('timeoutVal').textContent = $('sldTimeout').value;
  detector.sensitivityDb = +$('sldSens').value;
  detector.absenceTimeoutMs = +$('sldTimeout').value * 1000;
}

function updateFreqSliderRange() {
  const stealth = $('chkStealth').checked;
  const sld = $('sldFreq');
  const nyq = engine.nyquist || 24000;
  sld.min = stealth ? 18500 : 5000;
  sld.max = Math.min(21500, nyq - 1500);
  if (+sld.value < +sld.min) sld.value = sld.min;
  if (+sld.value > +sld.max) sld.value = sld.max;
  $('freqVal').textContent = sld.value;
}

// ---------------------------------------------------------------- main loop
function startLoop() {
  loopTimer = setInterval(() => {
    try { tick(); } catch (e) {
      logger.error('loop.tickError', { message: e.message, stack: e.stack?.split('\n')[1] });
    }
  }, FRAME_MS);
}
function stopLoop() { clearInterval(loopTimer); loopTimer = null; }

function tick() {
  const spectrum = engine.getSpectrum();
  if (!spectrum) return;
  lastSpectrumFrame = spectrum;

  const ambientToBin = Math.round(4000 / engine.binHz);
  const frame = extractFrame(spectrum, engine.carrierBin, engine.binHz, ambientToBin);
  const { scoreDb, band } = scorer.score(frame);
  const motion = scoreDb >= detector.sensitivityDb;
  featWindow.push(frame, motion);
  const vec = featWindow.ready ? featWindow.vector() : null;

  const { probability, state } = detector.update(scoreDb, band, vec);

  // --- supervised labeling ---
  const now = Date.now();
  if (labeling && vec) {
    if (now < labeling.until) {
      model.addSample(vec, labeling.y, 'manual');
      labeling.count++;
    } else {
      finishLabeling();
    }
  }
  if ($('chkAutoLabel').checked && vec && !labeling &&
      now - lastUserActivity < 2000 && now - lastAutoLabelAt > 5000) {
    model.addSample(vec, 1, 'auto-activity');
    lastAutoLabelAt = now;
    if (++autoLabelNewSamples >= 20) { autoLabelNewSamples = 0; model.train(); }
    renderTrainStats();
  }

  renderGauge(probability, state);
  renderSpectrum(spectrum, motion);
  renderWaterfall(spectrum);
  renderEngineStats(frame, scoreDb);
}

// ---------------------------------------------------------------- labeling
function beginLabeling(y, btn) {
  if (labeling) { finishLabeling(true); return; }
  labeling = { y, until: Date.now() + LABEL_SESSION_MS, count: 0, btn };
  btn.classList.add('recording');
  logger.info('train.sessionStart', { label: y === 1 ? 'present' : 'absent', durationMs: LABEL_SESSION_MS });
  const countdown = setInterval(() => {
    if (!labeling) { clearInterval(countdown); return; }
    const left = Math.ceil((labeling.until - Date.now()) / 1000);
    btn.textContent = `recording… ${left}s (click to cancel)`;
  }, 250);
}

function finishLabeling(cancelled = false) {
  if (!labeling) return;
  const { y, count, btn } = labeling;
  labeling = null;
  btn.classList.remove('recording');
  btn.textContent = y === 1 ? "✅ I'm present" : '\u{1F6AB} Room is empty';
  logger.info('train.sessionEnd', { label: y === 1 ? 'present' : 'absent', samples: count, cancelled });
  if (!cancelled && count > 0) model.train();
  renderTrainStats();
}

// ---------------------------------------------------------------- rendering
function renderGauge(prob, state) {
  const c = $('gauge');
  const ctx = c.getContext('2d');
  const W = c.width, H = c.height;
  const cx = W / 2, cy = H - 20, r = 95;
  ctx.clearRect(0, 0, W, H);

  // Colored arc background (red → amber → green).
  const grad = ctx.createLinearGradient(cx - r, 0, cx + r, 0);
  grad.addColorStop(0, '#f85149');
  grad.addColorStop(0.5, '#d29922');
  grad.addColorStop(1, '#3fb950');
  ctx.lineWidth = 18;
  ctx.strokeStyle = grad;
  ctx.beginPath();
  ctx.arc(cx, cy, r, Math.PI, 2 * Math.PI);
  ctx.stroke();

  // Needle.
  const p = prob ?? 0.5;
  const ang = Math.PI + p * Math.PI;
  ctx.strokeStyle = '#e6edf3';
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.moveTo(cx, cy);
  ctx.lineTo(cx + (r - 26) * Math.cos(ang), cy + (r - 26) * Math.sin(ang));
  ctx.stroke();
  ctx.fillStyle = '#e6edf3';
  ctx.beginPath();
  ctx.arc(cx, cy, 6, 0, 2 * Math.PI);
  ctx.fill();

  $('probText').textContent = prob === null ? '--%' : `${Math.round(prob * 100)}%`;
  $('probText').style.color = state === STATES.PRESENT ? '#3fb950'
    : state === STATES.ABSENT ? '#f85149' : '#8b949e';

  const badge = $('stateBadge');
  badge.className = `badge ${state}`;
  badge.textContent = state.toUpperCase();
  document.title = `${state === STATES.PRESENT ? '\u{1F7E2}' : state === STATES.ABSENT ? '\u{1F534}' : '⚪'} Sonar Presence`;
}

function renderSpectrum(spectrum, motion) {
  const c = $('spectrum');
  const ctx = c.getContext('2d');
  const W = c.width, H = c.height;
  const center = engine.carrierBin;
  const halfBins = 170; // ≈ ±500 Hz @48 kHz
  const dbTop = -20, dbBottom = -140;

  ctx.fillStyle = '#010409';
  ctx.fillRect(0, 0, W, H);

  // Carrier center line.
  ctx.strokeStyle = '#30363d';
  ctx.beginPath();
  ctx.moveTo(W / 2, 0);
  ctx.lineTo(W / 2, H);
  ctx.stroke();

  ctx.strokeStyle = motion ? '#d29922' : '#58a6ff';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  for (let i = -halfBins; i <= halfBins; i++) {
    const v = spectrum[center + i] ?? dbBottom;
    const x = ((i + halfBins) / (2 * halfBins)) * W;
    const y = H * (1 - (v - dbBottom) / (dbTop - dbBottom));
    if (i === -halfBins) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();

  ctx.fillStyle = '#8b949e';
  ctx.font = '10px Consolas';
  ctx.fillText(`-500Hz`, 4, H - 4);
  ctx.fillText(`${engine.frequency}Hz`, W / 2 + 4, H - 4);
  ctx.fillText(`+500Hz`, W - 44, H - 4);
}

function renderWaterfall(spectrum) {
  const c = $('waterfall');
  const ctx = c.getContext('2d');
  const W = c.width, H = c.height;
  // Scroll left one column.
  ctx.drawImage(c, 1, 0, W - 1, H, 0, 0, W - 1, H);
  const center = engine.carrierBin;
  const halfBins = 170;
  const img = ctx.createImageData(1, H);
  for (let y = 0; y < H; y++) {
    const bin = center - halfBins + Math.round(((H - 1 - y) / (H - 1)) * 2 * halfBins);
    const v = spectrum[bin] ?? -140;
    const t = Math.min(1, Math.max(0, (v + 120) / 80)); // -120..-40 dB → 0..1
    const idx = y * 4;
    img.data[idx] = t * 255;            // R
    img.data[idx + 1] = t * t * 190;    // G
    img.data[idx + 2] = 60 + t * 60;    // B
    img.data[idx + 3] = 255;
  }
  ctx.putImageData(img, W - 1, 0);
}

function renderEngineStats(frame, scoreDb) {
  const snr = engine.measureSNR(lastSpectrumFrame);
  $('engineStats').textContent =
    `carrier ${engine.frequency} Hz @ ${engine.sampleRate} Hz  ` +
    `SNR ${snr ? snr.snrDb.toFixed(0) : '--'} dB\n` +
    `motion score ${scoreDb.toFixed(1)} dB (threshold ${detector.sensitivityDb})\n` +
    `heuristic ${fmtP(detector.heuristicProb)}  model ${fmtP(detector.modelProb)}`;
}
const fmtP = (p) => (p === null || p === undefined ? '--' : `${Math.round(p * 100)}%`);

function renderTrainStats() {
  $('trainStats').textContent =
    `samples: ${model.presentCount} present / ${model.absentCount} absent\n` +
    (model.trained
      ? `model trained — accuracy ${Math.round((model.trainAccuracy ?? 0) * 100)}% (on training data)`
      : `model inactive — need ≥10 samples of each class (heuristic only)`);
}

// ---------------------------------------------------------------- log panel
function renderLog() {
  const entries = logger.filtered($('logLevel').value, $('logFilter').value).slice(-300);
  $('logView').innerHTML = entries.map(logLine).join('\n');
  $('logView').scrollTop = $('logView').scrollHeight;
}
function logLine(e) {
  const time = e.t.slice(11, 19);
  const data = JSON.stringify(e.data);
  const hint = e.hint ? `  ↳ ${escapeHtml(e.hint)}` : '';
  return `<span class="${e.level}">${time} [${e.level}] ${escapeHtml(e.event)} ${escapeHtml(data)}${hint}</span>`;
}
function escapeHtml(s) {
  return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

// ---------------------------------------------------------------- automation
detector.onStateChange = async (newState, oldState, probability) => {
  if ($('chkNotify').checked && 'Notification' in window && Notification.permission === 'granted') {
    new Notification('Sonar Presence', {
      body: `State changed: ${oldState} → ${newState} (${Math.round(probability * 100)}%)`,
    });
  }
  const url = $('txtWebhook').value.trim();
  if (url) {
    try {
      await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          event: 'presence.stateChange',
          from: oldState,
          to: newState,
          probability: +probability.toFixed(3),
          ts: new Date().toISOString(),
        }),
      });
      logger.info('webhook.sent', { url, to: newState });
    } catch (e) {
      logger.warn('webhook.failed', { url, message: e.message },
        'Webhook POST failed — check the URL, and note the target must allow CORS ' +
        'from this origin (or use a local automation listener).');
    }
  }
};

// ---------------------------------------------------------------- wiring
async function onStart() {
  $('btnStart').disabled = true;
  try {
    await engine.start(+$('sldFreq').value, +$('sldVol').value / 100);
  } catch {
    $('btnStart').disabled = false;
    return;
  }
  updateFreqSliderRange();
  scorer.reset();
  featWindow = new FeatureWindow();
  detector.start();
  startLoop();
  $('btnStop').disabled = false;
  $('btnCalibrate').disabled = false;
  $('btnLabelPresent').disabled = false;
  $('btnLabelAbsent').disabled = false;
  $('modeText').textContent = 'listening…';
}

async function onStop() {
  finishLabeling(true);
  stopLoop();
  await engine.stop();
  detector.stop();
  $('btnStart').disabled = false;
  $('btnStop').disabled = true;
  $('btnCalibrate').disabled = true;
  $('btnLabelPresent').disabled = true;
  $('btnLabelAbsent').disabled = true;
  $('modeText').textContent = 'engine stopped';
  renderGauge(null, STATES.UNKNOWN);
}

async function onCalibrate() {
  $('btnCalibrate').disabled = true;
  $('modeText').textContent = 'calibrating…';
  stopLoop();
  try {
    const stealth = $('chkStealth').checked;
    const { chosen } = await engine.calibrate(stealth ? 18500 : 17000, 21500, 250);
    $('sldFreq').value = chosen;
    $('freqVal').textContent = chosen;
    scorer.reset(); // baselines are carrier-specific
    featWindow = new FeatureWindow();
    saveSettings();
  } finally {
    startLoop();
    $('btnCalibrate').disabled = false;
    $('modeText').textContent = 'listening…';
  }
}

function wire() {
  $('btnStart').onclick = onStart;
  $('btnStop').onclick = onStop;
  $('btnCalibrate').onclick = onCalibrate;
  $('btnBeep').onclick = () => engine.beep();

  $('chkStealth').onchange = () => {
    updateFreqSliderRange();
    if (engine.running) engine.setFrequency(+$('sldFreq').value);
    saveSettings();
  };
  $('sldFreq').oninput = () => {
    $('freqVal').textContent = $('sldFreq').value;
    if (engine.running) { engine.setFrequency(+$('sldFreq').value); scorer.reset(); }
    saveSettings();
  };
  $('sldVol').oninput = () => {
    $('volVal').textContent = $('sldVol').value;
    if (engine.running) engine.setVolume(+$('sldVol').value / 100);
    saveSettings();
  };
  $('sldSens').oninput = () => { refreshControlLabels(); saveSettings(); };
  $('sldTimeout').oninput = () => { refreshControlLabels(); saveSettings(); };

  $('btnLabelPresent').onclick = () => beginLabeling(1, $('btnLabelPresent'));
  $('btnLabelAbsent').onclick = () => beginLabeling(0, $('btnLabelAbsent'));
  $('btnResetModel').onclick = () => { model.reset(); renderTrainStats(); };
  $('chkAutoLabel').onchange = saveSettings;

  $('chkNotify').onchange = async () => {
    if ($('chkNotify').checked && Notification.permission !== 'granted') {
      const perm = await Notification.requestPermission();
      logger.info('notify.permission', { permission: perm });
      if (perm !== 'granted') $('chkNotify').checked = false;
    }
    saveSettings();
  };
  $('txtWebhook').onchange = saveSettings;

  $('logLevel').onchange = renderLog;
  $('logFilter').oninput = renderLog;
  $('btnLogCopy').onclick = () => logger.copyToClipboard();
  $('btnLogDownload').onclick = () => logger.download();
  $('btnLogClear').onclick = () => { $('logView').innerHTML = ''; };
  logger.onEntry(() => renderLog());

  // Track user activity for auto-labeling (page-scoped only).
  for (const ev of ['mousemove', 'keydown', 'mousedown', 'wheel']) {
    window.addEventListener(ev, () => { lastUserActivity = Date.now(); }, { passive: true });
  }
}

// ---------------------------------------------------------------- boot
logger.info('app.boot', {
  userAgent: navigator.userAgent,
  secureContext: window.isSecureContext,
  href: location.href,
}, window.isSecureContext ? undefined
  : 'Page is NOT a secure context — getUserMedia will fail. Serve over HTTPS or localhost.');

if (!navigator.mediaDevices?.getUserMedia) {
  logger.error('app.unsupported', {},
    'navigator.mediaDevices.getUserMedia missing — use a Chromium browser over HTTPS/localhost.');
}

wire();
applySettings();
renderTrainStats();
renderGauge(null, STATES.UNKNOWN);
renderLog();
