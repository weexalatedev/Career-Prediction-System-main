/* CareerPath AI — frontend logic (vanilla ES module, zero dependencies) */
import {
  ruleProbabilities, categoryScoresFromProbs, improvementHints,
  roleCatalog, encodeShareState, decodeShareState,
} from '/engine.js';

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

/* Fallback vocabularies (mirror data/mldata.csv) — replaced by /api/meta */
const FALLBACK_OPTIONS = {
  interestedSubjects: ['Computer Architecture', 'IOT', 'Management', 'Software Engineering', 'cloud computing', 'data engineering', 'hacking', 'networks', 'parallel computing', 'programming'],
  interestedBooks: ['Action and Adventure', 'Anthology', 'Art', 'Autobiographies', 'Biographies', 'Childrens', 'Comics', 'Cookbooks', 'Diaries', 'Dictionaries', 'Drama', 'Encyclopedias', 'Fantasy', 'Guide', 'Health', 'History', 'Horror', 'Journals', 'Math', 'Mystery', 'Poetry', 'Prayer books', 'Religion-Spirituality', 'Romance', 'Satire', 'Science', 'Science fiction', 'Self help', 'Series', 'Travel', 'Trilogy'],
  certifications: ['app development', 'distro making', 'full stack', 'hadoop', 'information security', 'machine learning', 'python', 'r programming', 'shell programming'],
  workshops: ['cloud computing', 'data science', 'database security', 'game development', 'hacking', 'system designing', 'testing', 'web technologies'],
  companyType: ['BPA', 'Cloud Services', 'Finance', 'Product based', 'SAaS services', 'Sales and Marketing', 'Service Based', 'Testing and Maintainance Services', 'Web Services', 'product development'],
  careerArea: ['Business process analyst', 'cloud computing', 'developer', 'security', 'system developer', 'testing'],
};

const SEG_DEFAULTS = {
  selfLearning: 'yes', extraCourses: 'no', seniorsInput: 'no', teamWork: 'yes',
  introvert: 'no', readingWriting: 'medium', memory: 'medium',
  workStyle: 'smart', managementTechnical: 'Technical',
};

const state = { step: 0, steps: 5, options: FALLBACK_OPTIONS, busy: false };

/* ------------------------------ toast ------------------------------ */
let toastTimer;
function toast(msg, isError = false) {
  const el = $('#toast');
  el.textContent = msg;
  el.classList.toggle('error', isError);
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, 3200);
}

/* --------------------------- theme toggle -------------------------- */
function initTheme() {
  const saved = localStorage.getItem('cp_theme') || 'dark';
  document.documentElement.dataset.theme = saved;
  const btn = document.createElement('button');
  btn.className = 'btn ghost sm';
  btn.type = 'button';
  btn.textContent = saved === 'dark' ? '☀️ Light' : '🌙 Dark';
  btn.addEventListener('click', () => {
    const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    document.documentElement.dataset.theme = next;
    localStorage.setItem('cp_theme', next);
    btn.textContent = next === 'dark' ? '☀️ Light' : '🌙 Dark';
  });
  $('#historyBtn').before(btn);
}

/* ------------------------ segmented controls ----------------------- */
function buildSegments() {
  $$('.seg').forEach((seg) => {
    const name = seg.dataset.name;
    const opts = (seg.dataset.options || 'yes,no').split(',').map((s) => s.trim());
    const labels = (seg.dataset.labels || '').split(',').filter(Boolean);
    seg.innerHTML = '';
    opts.forEach((opt, i) => {
      const b = document.createElement('button');
      b.type = 'button';
      b.textContent = labels[i] || opt[0].toUpperCase() + opt.slice(1);
      b.dataset.value = opt;
      b.addEventListener('click', () => {
        $$('button', seg).forEach((x) => x.classList.remove('on'));
        b.classList.add('on');
        seg.dataset.value = opt;
      });
      seg.appendChild(b);
    });
    const def = SEG_DEFAULTS[name];
    const initial = opts.includes(def) ? def : opts[0];
    seg.dataset.value = initial;
    const onBtn = $$('button', seg).find((b) => b.dataset.value === initial);
    if (onBtn) onBtn.classList.add('on');
  });
}

/* ---------------------------- sliders ------------------------------ */
function initSliders() {
  $$('input[type=range]').forEach((r) => {
    const sync = () => {
      const pct = ((r.value - r.min) / (r.max - r.min)) * 100;
      r.style.setProperty('--fill', pct + '%');
      const out = $(`b[data-out="${r.name}"]`);
      if (out) out.textContent = r.value;
    };
    r.addEventListener('input', sync);
    sync();
  });
}

/* ---------------------------- selects ------------------------------ */
function fillSelect(name, options) {
  const sel = $(`select[name="${name}"]`);
  if (!sel) return;
  sel.innerHTML = '<option value="" disabled selected>Select…</option>' +
    options.map((o) => `<option value="${o}">${o}</option>`).join('');
}

function populateOptions(options) {
  state.options = options;
  for (const [key, list] of Object.entries(options)) fillSelect(key, list);
}

async function loadMeta() {
  try {
    const res = await fetch('/api/meta');
    if (!res.ok) throw new Error('meta ' + res.status);
    const data = await res.json();
    populateOptions(data.options);
  } catch {
    populateOptions(FALLBACK_OPTIONS); // static-only hosting fallback
  }
}

/* --------------------------- wizard nav ----------------------------- */
function showStep(i) {
  state.step = Math.max(0, Math.min(state.steps - 1, i));
  $$('fieldset.step').forEach((f) => f.classList.toggle('active', +f.dataset.step === state.step));
  $('#backBtn').disabled = state.step === 0;
  const last = state.step === state.steps - 1;
  $('#nextBtn').hidden = last;
  $('#predictBtn').hidden = !last;
  $('#stepCount').textContent = `Step ${state.step + 1} of ${state.steps}`;
  $('#progressBar').style.width = `${((state.step + 1) / state.steps) * 100}%`;
  $$('#stepDots .dot').forEach((d, k) => d.classList.toggle('active', k <= state.step));
}

function buildDots() {
  const dots = $('#stepDots');
  dots.innerHTML = '';
  for (let i = 0; i < state.steps; i++) {
    const d = document.createElement('span');
    d.className = 'dot';
    d.title = ['About you', 'Core skills', 'Learning style', 'Work style', 'Interests'][i];
    dots.appendChild(d);
  }
}

function validateStep(i) {
  const fs = $(`fieldset.step[data-step="${i}"]`);
  let ok = true;
  $$('select[data-required]', fs).forEach((sel) => {
    const bad = !sel.value;
    sel.classList.toggle('err', bad);
    if (bad) ok = false;
  });
  if (!ok) toast('Please choose an option for each highlighted field.', true);
  return ok;
}

function collectAnswers() {
  const form = $('#wizardForm');
  const answers = {};
  $$('input[type=range]', form).forEach((r) => { answers[r.name] = Number(r.value); });
  $$('.seg', form).forEach((seg) => { answers[seg.dataset.name] = seg.dataset.value; });
  $$('select', form).forEach((sel) => { if (sel.value) answers[sel.name] = sel.value; });
  const who = {};
  for (const k of ['name', 'email', 'contact']) {
    const v = $(`input[name="${k}"]`, form).value.trim();
    if (v) who[k] = v;
  }
  return { answers, who };
}

/* ----------------------------- predict ------------------------------ */
async function predict(answers) {
  try {
    const res = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({ answers }),
    });
    if (!res.ok) {
      const data = await res.json().catch(() => ({}));
      throw new Error(data.error || `API ${res.status}`);
    }
    const data = await res.json();
    return { ...data, mode: 'server' };
  } catch (err) {
    // Offline / static-hosting fallback: rule engine runs in the browser.
    const { probs, reasons, roleNames } = ruleProbabilities(answers);
    const total = Object.values(probs).reduce((s, v) => s + v, 0);
    const top = Object.entries(probs)
      .map(([role, prob]) => ({ role, prob: prob / total }))
      .sort((a, b) => b.prob - a.prob);
    const code = Object.keys(roleNames).find((c) => roleNames[c] === top[0].role);
    const why = (reasons[code] || []).sort((a, b) => b.points - a.points).slice(0, 5).map((r) => r.label);
    const categories = categoryScoresFromProbs(Object.fromEntries(top.map((t) => [t.role, t.prob])));
    return {
      predictions: top, confidence: top[0].prob, why, categories,
      improvements: improvementHints(answers, top[0].role),
      mode: 'local', error: String(err.message || err),
    };
  }
}

/* --------------------------- result view ---------------------------- */
function gaugeSVG(pct) {
  const r = 66, c = 2 * Math.PI * r;
  const dash = c * pct;
  return `<svg width="168" height="168" viewBox="0 0 168 168">
    <defs><linearGradient id="gaugeGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0" stop-color="#6366f1"/><stop offset="0.55" stop-color="#a855f7"/><stop offset="1" stop-color="#22d3ee"/>
    </linearGradient></defs>
    <circle cx="84" cy="84" r="${r}" fill="none" stroke="rgba(255,255,255,0.08)" stroke-width="14"/>
    <circle cx="84" cy="84" r="${r}" fill="none" stroke="url(#gaugeGrad)" stroke-width="14"
      stroke-linecap="round" stroke-dasharray="${dash} ${c}" style="transition: stroke-dasharray 1s cubic-bezier(.22,1,.36,1)"/>
  </svg>`;
}

function esc(s) {
  const d = document.createElement('div');
  d.textContent = String(s);
  return d.innerHTML;
}

function renderResult(res, modelMeta, answers, who) {
  const card = $('#resultCard');
  const top = res.predictions.slice(0, 6);
  const pct = Math.round(res.confidence * 100);
  const when = new Date().toLocaleString();
  const cats = res.categories || {};
  const catRows = Object.entries(cats)
    .sort((a, b) => b[1] - a[1])
    .map(([cat, p]) => `
      <div class="bar-row">
        <span class="name">${esc(cat)}</span>
        <div class="bar-track"><div class="bar-fill" data-w="${Math.round(p * 100)}"></div></div>
        <span class="pct">${Math.round(p * 100)}%</span>
      </div>`).join('');
  const steps = (res.improvements || [])
    .map((t) => `<li>${esc(t)}</li>`).join('');
  // Shareable permalink for this exact profile.
  const shareToken = encodeShareState({ a: answers, w: who });
  history.replaceState(null, '', '#p=' + shareToken);
  card.innerHTML = `
    <div class="result-top">
      <div class="gauge">${gaugeSVG(res.confidence)}<div class="val">${pct}%<small>fit match</small></div></div>
      <div class="winner">
        <span class="tag">Best-match career · ${esc(when)}</span>
        <h3>${esc(top[0].role)}</h3>
        <div class="why">${res.why.map((w) => `<span>${esc(w)}</span>`).join('')}</div>
      </div>
    </div>
    <div class="runners">
      <h4>Also strong for you</h4>
      ${top.slice(1, 5).map((p) => `
        <div class="bar-row">
          <span class="name">${esc(p.role)}</span>
          <div class="bar-track"><div class="bar-fill" data-w="${Math.round(p.prob * 100)}"></div></div>
          <span class="pct">${Math.round(p.prob * 100)}%</span>
        </div>`).join('')}
    </div>
    <div class="cats">
      <h4>Where you fit across fields</h4>
      ${catRows}
    </div>
    ${steps ? `<div class="next-steps"><h4>Next steps to strengthen your top fit</h4><ul>${steps}</ul></div>` : ''}
    <div class="result-actions">
      <button class="btn primary" id="againBtn">↻ New prediction</button>
      <button class="btn ghost" id="shareBtn">🔗 Copy share link</button>
      <button class="btn ghost" id="copyBtn">⧉ Copy summary</button>
    </div>
    <p class="mode-note">${res.mode === 'server'
      ? `⚡ Predicted server-side on Cloudflare Workers — hybrid engine (rules + ${modelMeta ? modelMeta.nTrees : 80}-tree forest).`
      : '📵 Serverless API unreachable — used the built-in browser engine (rules only).'} </p>`;
  requestAnimationFrame(() => {
    $$('.bar-fill', card).forEach((b) => { b.style.width = b.dataset.w + '%'; });
  });
  $('#result').hidden = false;
  $('#result').scrollIntoView({ behavior: 'smooth', block: 'start' });
  $('#againBtn').addEventListener('click', () => {
    showStep(0);
    $('#predict').scrollIntoView({ behavior: 'smooth' });
  });
  $('#shareBtn').addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(location.origin + location.pathname + location.hash);
      toast('Share link copied ✓ anyone opening it sees this prediction.');
    } catch { toast('Could not access clipboard.', true); }
  });
  $('#copyBtn').addEventListener('click', async () => {
    const lines = [
      `CareerPath AI — recommendation (${when})`,
      ...top.map((p, i) => `${i + 1}. ${p.role} — ${Math.round(p.prob * 100)}% fit`),
      '',
      'Why: ' + (res.why.join('; ') || '—'),
    ];
    try { await navigator.clipboard.writeText(lines.join('\n')); toast('Summary copied to clipboard ✓'); }
    catch { toast('Could not access clipboard.', true); }
  });
  if (res.mode === 'server') confettiBurst();
}

function confettiBurst() {
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  const cv = $('#confetti');
  cv.hidden = false;
  const ctx = cv.getContext('2d');
  cv.width = innerWidth; cv.height = innerHeight;
  const colors = ['#6366f1', '#a855f7', '#22d3ee', '#34d399', '#fbbf24'];
  const parts = Array.from({ length: 140 }, () => ({
    x: cv.width / 2 + (Math.random() - 0.5) * 260,
    y: cv.height * 0.35,
    vx: (Math.random() - 0.5) * 11,
    vy: -Math.random() * 12 - 3,
    s: 4 + Math.random() * 6,
    c: colors[(Math.random() * colors.length) | 0],
    rot: Math.random() * Math.PI,
    vr: (Math.random() - 0.5) * 0.3,
  }));
  const t0 = performance.now();
  (function tick(t) {
    ctx.clearRect(0, 0, cv.width, cv.height);
    for (const p of parts) {
      p.vy += 0.32; p.x += p.vx; p.y += p.vy; p.rot += p.vr;
      ctx.save(); ctx.translate(p.x, p.y); ctx.rotate(p.rot);
      ctx.fillStyle = p.c; ctx.fillRect(-p.s / 2, -p.s / 2, p.s, p.s * 0.6);
      ctx.restore();
    }
    if (t - t0 < 2400) requestAnimationFrame(tick);
    else { ctx.clearRect(0, 0, cv.width, cv.height); cv.hidden = true; }
  })(t0);
}

/* ----------------------------- history ------------------------------ */
const HKEY = 'cp_history_v1';
const loadHistory = () => { try { return JSON.parse(localStorage.getItem(HKEY)) || []; } catch { return []; } };
const saveHistory = (list) => localStorage.setItem(HKEY, JSON.stringify(list.slice(0, 50)));

function addHistory(entry) {
  const list = loadHistory();
  list.unshift(entry);
  saveHistory(list);
  renderHistory();
}
function renderHistory() {
  const list = loadHistory();
  const el = $('#historyList');
  if (!list.length) {
    el.innerHTML = '<div class="empty">No saved predictions yet.<br />Your results are stored only in this browser.</div>';
    return;
  }
  el.innerHTML = list.map((h, i) => `
    <div class="hist-item" data-i="${i}">
      <span class="role">${esc(h.predictions[0].role)}</span>
      <span class="meta"><span class="fit">${Math.round(h.confidence * 100)}% fit</span>
        <span>${esc((h.who && h.who.name) || 'Anonymous')}</span>
        <span>${esc(new Date(h.t).toLocaleString())}</span></span>
    </div>`).join('');
  $$('.hist-item', el).forEach((item) => {
    item.addEventListener('click', () => {
      const h = loadHistory()[+item.dataset.i];
      refillForm(h.answers, h.who);
    });
  });
}
function refillForm(answers, who) {
  if (!answers) return;
  const form = $('#wizardForm');
  for (const [k, v] of Object.entries(answers || {})) {
    const slider = $(`input[type=range][name="${k}"]`, form);
    if (slider) { slider.value = v; slider.dispatchEvent(new Event('input')); continue; }
    const seg = $(`.seg[data-name="${k}"]`, form);
    const segBtn = seg && $(`button[data-value="${CSS.escape(String(v))}"]`, seg);
    if (segBtn) {
      seg.dataset.value = String(v);
      $$('button', seg).forEach((b) => b.classList.toggle('on', b.dataset.value === String(v)));
      continue;
    }
    const sel = $(`select[name="${k}"]`, form);
    if (sel && $(`option[value="${CSS.escape(String(v))}"]`, sel)) sel.value = String(v);
  }
  for (const k of ['name', 'email', 'contact']) {
    const input = $(`input[name="${k}"]`, form);
    if (input && who && who[k]) input.value = who[k];
  }
  closeDrawer();
  showStep(0);
  $('#predict').scrollIntoView({ behavior: 'smooth' });
  toast('Profile loaded — review the steps and predict again.');
}

function openDrawer() { $('#historyDrawer').hidden = false; $('#drawerBackdrop').hidden = false; renderHistory(); }
function closeDrawer() { $('#historyDrawer').hidden = true; $('#drawerBackdrop').hidden = true; }
function exportCsv() {
  const list = loadHistory();
  if (!list.length) { toast('Nothing to export yet.', true); return; }
  const cols = ['timestamp', 'name', 'email', 'contact', 'topRole', 'confidence', 'runnerUp'];
  const rows = list.map((h) => [
    new Date(h.t).toISOString(), (h.who && h.who.name) || '', (h.who && h.who.email) || '',
    (h.who && h.who.contact) || '', h.predictions[0].role,
    (h.confidence * 100).toFixed(1) + '%', (h.predictions[1] && h.predictions[1].role) || '',
  ]);
  const csv = [cols, ...rows]
    .map((r) => r.map((v) => '"' + String(v).replace(/"/g, '""') + '"').join(','))
    .join('\n');
  const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv' }));
  const a = Object.assign(document.createElement('a'), { href: url, download: 'careerpath-history.csv' });
  a.click();
  URL.revokeObjectURL(url);
  toast('CSV exported ✓');
}

/* --------------------------- role explorer --------------------------- */
function renderRoles() {
  const { roles } = roleCatalog();
  const grid = $('#rolesGrid');
  grid.innerHTML = roles.map((r, i) => `
    <div class="role-card card">
      <span class="cat-tag">${esc(r.category)}</span>
      <h3>${esc(r.role)}</h3>
      <p>${esc(r.blurb)}</p>
      <button class="btn ghost sm" data-i="${i}" type="button">🎲 Load example profile</button>
    </div>`).join('');
  $$('button[data-i]', grid).forEach((btn) => {
    btn.addEventListener('click', () => {
      const r = roles[+btn.dataset.i];
      refillForm(r.example, null);
      showStep(0);
      $('#predict').scrollIntoView({ behavior: 'smooth' });
      toast(`Example profile for ${r.role} loaded — hit Predict!`);
    });
  });
}

/* ----------------------- prediction flow ---------------------------- */
async function runPrediction(answers, who) {
  if (state.busy) return;
  state.busy = true;
  const btn = $('#predictBtn');
  btn.disabled = true;
  btn.textContent = 'Analysing…';
  try {
    const res = await predict(answers);
    renderResult(res, res.meta, answers, who);
    addHistory({ t: Date.now(), who, answers, predictions: res.predictions, confidence: res.confidence, why: res.why });
    if (res.mode === 'local' && res.error) toast('API unavailable — used the built-in engine.', true);
  } catch (err) {
    toast('Prediction failed: ' + (err.message || err), true);
  } finally {
    state.busy = false;
    btn.disabled = false;
    btn.textContent = '✨ Predict my career';
  }
}

async function init() {
  initTheme();
  buildDots();
  buildSegments();
  initSliders();
  await loadMeta();
  renderRoles();

  $('#nextBtn').addEventListener('click', () => { if (validateStep(state.step)) showStep(state.step + 1); });
  $('#backBtn').addEventListener('click', () => showStep(state.step - 1));

  $('#exampleBtn').addEventListener('click', () => {
    const { roles } = roleCatalog();
    const r = roles[(Math.random() * roles.length) | 0];
    refillForm(r.example, null);
    toast(`Example profile for ${r.role} loaded — review and hit Predict.`);
  });

  $('#wizardForm').addEventListener('submit', (e) => {
    e.preventDefault();
    if (state.busy || !validateStep(state.step)) return;
    const { answers, who } = collectAnswers();
    runPrediction(answers, who);
  });

  $('#historyBtn').addEventListener('click', openDrawer);
  $('#closeHistory').addEventListener('click', closeDrawer);
  $('#drawerBackdrop').addEventListener('click', closeDrawer);
  $('#exportCsv').addEventListener('click', exportCsv);
  $('#clearHistory').addEventListener('click', () => {
    if (confirm('Delete all saved predictions from this browser?')) {
      localStorage.removeItem(HKEY);
      renderHistory();
      toast('History cleared.');
    }
  });
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeDrawer(); });

  // Shared link: #p=<token> pre-fills the wizard and predicts automatically.
  const shareMatch = location.hash.match(/^#p=([A-Za-z0-9_-]+)$/);
  if (shareMatch) {
    const shared = decodeShareState(shareMatch[1]);
    if (shared && shared.a) {
      refillForm(shared.a, shared.w || null);
      toast('Shared profile loaded — predicting…');
      runPrediction(collectAnswers().answers, shared.w || null);
      return;
    }
    toast('That share link looks malformed — showing a fresh form instead.', true);
  }
}

init();


