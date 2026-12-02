#!/usr/bin/env node
/**
 * Trains a Random Forest (pure JS, zero dependencies) on data/mldata.csv and
 * exports the model to public/model.json for the Cloudflare Worker + browser.
 *
 * Reproduces the feature engineering of the original sklearn pipeline:
 *   yes/no -> 1/0, poor/medium/excellent -> 0/1/2,
 *   pandas-style category codes (alphabetically sorted categories),
 *   dummy columns for Management/Technical and smart/hard worker.
 */
import { readFileSync, writeFileSync, mkdirSync, statSync } from 'node:fs';
import { FEATURE_NAMES } from '../src/encoding.js';

/* ---------------------------------- RNG ---------------------------------- */
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/* --------------------------------- CSV IO -------------------------------- */
function parseCSV(text) {
  const rows = [];
  let row = [], field = '', inQuotes = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inQuotes) {
      if (ch === '"') {
        if (text[i + 1] === '"') { field += '"'; i++; }
        else inQuotes = false;
      } else field += ch;
    } else if (ch === '"') inQuotes = true;
    else if (ch === ',') { row.push(field); field = ''; }
    else if (ch === '\n' || ch === '\r') {
      if (ch === '\r' && text[i + 1] === '\n') i++;
      row.push(field); field = '';
      if (row.length > 1 || row[0] !== '') rows.push(row);
      row = [];
    } else field += ch;
  }
  if (field !== '' || row.length) { row.push(field); rows.push(row); }
  return rows;
}

/* --------------------------- Data + encoding ----------------------------- */
const COLUMNS = {
  logicalQuotient: 'Logical quotient rating',
  hackathons: 'hackathons',
  codingSkills: 'coding skills rating',
  publicSpeaking: 'public speaking points',
  selfLearning: 'self-learning capability?',
  extraCourses: 'Extra-courses did',
  certifications: 'certifications',
  workshops: 'workshops',
  readingWriting: 'reading and writing skills',
  memory: 'memory capability score',
  interestedSubjects: 'Interested subjects',
  careerArea: 'interested career area ',
  companyType: 'Type of company want to settle in?',
  seniorsInput: 'Taken inputs from seniors or elders',
  interestedBooks: 'Interested Type of Books',
  managementTechnical: 'Management or Technical',
  workStyle: 'hard/smart worker',
  teamWork: 'worked in teams ever?',
  introvert: 'Introvert',
  target: 'Suggested Job Role',
};

const ORDINAL = { poor: 0, medium: 1, excellent: 2 };

const raw = readFileSync(new URL('../data/mldata.csv', import.meta.url), 'utf8');
const table = parseCSV(raw);
const header = table[0];
const colIdx = {};
for (const [key, name] of Object.entries(COLUMNS)) {
  const idx = header.indexOf(name);
  if (idx === -1) throw new Error(`column not found: ${name}`);
  colIdx[key] = idx;
}

// Category vocabulary (alphabetically sorted, pandas cat.codes compatible).
const categoricalKeys = ['interestedSubjects', 'interestedBooks', 'certifications', 'workshops', 'companyType', 'careerArea'];
const vocab = {};
for (const key of categoricalKeys) {
  const set = new Set();
  for (let r = 1; r < table.length; r++) set.add(table[r][colIdx[key]]);
  vocab[key] = Array.from(set).sort();
}
const classVocab = Array.from(new Set(table.slice(1).map((r) => r[colIdx.target]))).sort();

const n = table.length - 1;
const X = new Array(n);
const y = new Int32Array(n);
for (let r = 0; r < n; r++) {
  const row = table[r + 1];
  const x = new Array(21);
  x[0] = +row[colIdx.logicalQuotient];
  x[1] = +row[colIdx.codingSkills];
  x[2] = +row[colIdx.hackathons];
  x[3] = +row[colIdx.publicSpeaking];
  x[4] = row[colIdx.selfLearning] === 'yes' ? 1 : 0;
  x[5] = row[colIdx.extraCourses] === 'yes' ? 1 : 0;
  x[6] = row[colIdx.seniorsInput] === 'yes' ? 1 : 0;
  x[7] = row[colIdx.teamWork] === 'yes' ? 1 : 0;
  x[8] = row[colIdx.introvert] === 'yes' ? 1 : 0;
  x[9] = ORDINAL[row[colIdx.readingWriting]];
  x[10] = ORDINAL[row[colIdx.memory]];
  const ws = row[colIdx.workStyle];
  x[11] = ws === 'smart worker' ? 1 : 0;
  x[12] = ws === 'hard worker' ? 1 : 0;
  const mt = row[colIdx.managementTechnical];
  x[13] = mt === 'Management' ? 1 : 0;
  x[14] = mt === 'Technical' ? 1 : 0;
  x[15] = vocab.interestedSubjects.indexOf(row[colIdx.interestedSubjects]);
  x[16] = vocab.interestedBooks.indexOf(row[colIdx.interestedBooks]);
  x[17] = vocab.certifications.indexOf(row[colIdx.certifications]);
  x[18] = vocab.workshops.indexOf(row[colIdx.workshops]);
  x[19] = vocab.companyType.indexOf(row[colIdx.companyType]);
  x[20] = vocab.careerArea.indexOf(row[colIdx.careerArea]);
  X[r] = x;
  y[r] = classVocab.indexOf(row[colIdx.target]);
}

/* ------------------------------- Train/test ------------------------------ */
const rng = mulberry32(42);
const order = Array.from({ length: n }, (_, i) => i);
for (let i = n - 1; i > 0; i--) {
  const j = Math.floor(rng() * (i + 1));
  [order[i], order[j]] = [order[j], order[i]];
}
const testCount = Math.round(n * 0.2);
const trainIdx = order.slice(testCount);
const testIdx = order.slice(0, testCount);
console.log(`rows=${n} train=${trainIdx.length} test=${testIdx.length} classes=${classVocab.length}`);

/* ------------------------------ Tree builder ----------------------------- */
const N_CLASSES = classVocab.length;
const N_FEATURES = 21;
let MIN_LEAF = 6, MAX_DEPTH = 12;

function giniScan(rows, feature, classHist) {
  const pairs = new Array(rows.length);
  for (let i = 0; i < rows.length; i++) {
    const r = rows[i];
    pairs[i] = [X[r][feature], y[r]];
  }
  pairs.sort((a, b) => a[0] - b[0]);

  const left = new Float64Array(N_CLASSES);
  const right = Float64Array.from(classHist);
  const total = rows.length;
  let bestGini = Infinity, bestThreshold = null;
  let i = 0;
  while (i < pairs.length) {
    const v = pairs[i][0];
    while (i < pairs.length && pairs[i][0] === v) { left[pairs[i][1]]++; right[pairs[i][1]]--; i++; }
    if (i >= pairs.length) break;
    const nLeft = i, nRight = total - nLeft;
    if (nLeft < MIN_LEAF || nRight < MIN_LEAF) continue;
    let gLeft = 1, gRight = 1;
    for (let c = 0; c < N_CLASSES; c++) {
      const pl = left[c] / nLeft, pr = right[c] / nRight;
      gLeft -= pl * pl; gRight -= pr * pr;
    }
    const gini = (nLeft / total) * gLeft + (nRight / total) * gRight;
    if (gini < bestGini - 1e-12) { bestGini = gini; bestThreshold = (v + pairs[i][0]) / 2; }
  }
  return bestThreshold === null ? null : { gini: bestGini, threshold: bestThreshold };
}

function leafProbs(classHist, rows) {
  const probs = new Array(N_CLASSES);
  for (let c = 0; c < N_CLASSES; c++) probs[c] = Math.round((classHist[c] / rows.length) * 1000) / 1000;
  return probs;
}

function buildTree(rows, depth, featureSubset) {
  const classHist = new Float64Array(N_CLASSES);
  for (const r of rows) classHist[y[r]]++;

  let majority = 0, count = -1;
  for (let c = 0; c < N_CLASSES; c++) if (classHist[c] > count) { count = classHist[c]; majority = c; }

  if (depth >= MAX_DEPTH || rows.length < 2 * MIN_LEAF || count === rows.length) {
    return { kind: 'leaf', probs: leafProbs(classHist, rows) };
  }

  let best = null, bestFeature = -1;
  for (const f of featureSubset) {
    const res = giniScan(rows, f, classHist);
    if (res && (!best || res.gini < best.gini)) { best = res; bestFeature = f; }
  }
  if (!best) return { kind: 'leaf', probs: leafProbs(classHist, rows) };

  const leftRows = [], rightRows = [];
  for (const r of rows) (X[r][bestFeature] <= best.threshold ? leftRows : rightRows).push(r);
  return {
    kind: 'node', feature: bestFeature, threshold: best.threshold,
    left: buildTree(leftRows, depth + 1, featureSubset),
    right: buildTree(rightRows, depth + 1, featureSubset),
  };
}

function flatten(tree) {
  const nodes = [];
  function walk(t) {
    const idx = nodes.length;
    nodes.push(null);
    if (t.kind === 'leaf') nodes[idx] = [-1, -1, ...t.probs];
    else {
      const leftIdx = walk(t.left);
      const rightIdx = walk(t.right);
      nodes[idx] = [t.feature, t.threshold, leftIdx, rightIdx];
    }
    return idx;
  }
  walk(tree);
  return nodes;
}

/* ------------------------------ Random forest ---------------------------- */
function trainForest(nTrees, seed) {
  const rngF = mulberry32(seed);
  const mTry = Math.max(2, Math.round(Math.sqrt(N_FEATURES)));
  const trees = [];
  for (let t = 0; t < nTrees; t++) {
    const boot = new Array(trainIdx.length);
    for (let i = 0; i < boot.length; i++) boot[i] = trainIdx[Math.floor(rngF() * trainIdx.length)];
    const subset = Array.from({ length: N_FEATURES }, (_, i) => i);
    for (let i = subset.length - 1; i > 0; i--) {
      const j = Math.floor(rngF() * (i + 1));
      [subset[i], subset[j]] = [subset[j], subset[i]];
    }
    trees.push(flatten(buildTree(boot, 0, subset.slice(0, mTry))));
  }
  return trees;
}

function forestPredict(trees, x) {
  const dist = new Float64Array(N_CLASSES);
  for (const nodes of trees) {
    let i = 0;
    for (;;) {
      const nd = nodes[i];
      if (nd[0] === -1) { for (let c = 0; c < N_CLASSES; c++) dist[c] += nd[2 + c]; break; }
      i = x[nd[0]] <= nd[1] ? nd[2] : nd[3];
    }
  }
  return Array.from(dist, (v) => v / trees.length);
}

function accuracy(trees, idxs) {
  let correct = 0, top3 = 0;
  for (const r of idxs) {
    const dist = forestPredict(trees, X[r]);
    const ranked = dist.map((p, c) => [p, c]).sort((a, b) => b[0] - a[0]);
    if (ranked[0][1] === y[r]) correct++;
    if (ranked.slice(0, 3).some(([, c]) => c === y[r])) top3++;
  }
  return { acc: correct / idxs.length, top3: top3 / idxs.length };
}

/* ------------------------------- Run + export ---------------------------- */
console.log('Training forest...');
const nTrees = Number(process.env.TREES || 80);
const trees = trainForest(nTrees, 2026);

const testAcc = accuracy(trees, testIdx);
const trainAcc = accuracy(trees, trainIdx);
console.log(`train acc=${trainAcc.acc.toFixed(4)}  test acc=${testAcc.acc.toFixed(4)}  top3=${testAcc.top3.toFixed(4)}`);

// Global permutation importance on the test set (for UI insights).
const baseAcc = testAcc.acc;
const importances = new Array(N_FEATURES).fill(0);
const permRng = mulberry32(7);
for (let f = 0; f < N_FEATURES; f++) {
  let drops = 0;
  for (let rep = 0; rep < 3; rep++) {
    const shuffled = testIdx.map((r) => X[r].slice());
    for (const row of shuffled) row[f] = X[testIdx[Math.floor(permRng() * testIdx.length)]][f];
    let correct = 0;
    for (let i = 0; i < testIdx.length; i++) {
      const dist = forestPredict(trees, shuffled[i]);
      let bestC = 0, bestP = -1;
      for (let c = 0; c < N_CLASSES; c++) if (dist[c] > bestP) { bestP = dist[c]; bestC = c; }
      if (bestC === y[testIdx[i]]) correct++;
    }
    drops += baseAcc - correct / testIdx.length;
  }
  importances[f] = Math.max(0, drops / 3);
}
const impSum = importances.reduce((s, v) => s + v, 0) || 1;

const model = {
  version: 1,
  featureNames: FEATURE_NAMES,
  classes: classVocab,
  options: {
    interestedSubjects: vocab.interestedSubjects,
    interestedBooks: vocab.interestedBooks,
    certifications: vocab.certifications,
    workshops: vocab.workshops,
    companyType: vocab.companyType,
    careerArea: vocab.careerArea,
    workStyle: ['smart', 'hard'],
    managementTechnical: ['Management', 'Technical'],
  },
  meta: {
    trainedAt: new Date().toISOString(),
    algorithm: 'RandomForest (pure-JS CART, bootstrap + sqrt-feature splits)',
    rows: n,
    trainRows: trainIdx.length,
    testRows: testIdx.length,
    nTrees,
    testAccuracy: Math.round(testAcc.acc * 10000) / 10000,
    testTop3Accuracy: Math.round(testAcc.top3 * 10000) / 10000,
    trainAccuracy: Math.round(trainAcc.acc * 10000) / 10000,
    featureImportance: FEATURE_NAMES.map((f, i) => ({
      feature: f, weight: Math.round((importances[i] / impSum) * 1000) / 1000,
    })).sort((a, b) => b.weight - a.weight),
  },
  trees,
};

mkdirSync(new URL('../public/', import.meta.url), { recursive: true });
const outPath = new URL('../public/model.json', import.meta.url);
writeFileSync(outPath, JSON.stringify(model));
const sizeMB = statSync(outPath).size / 1024 / 1024;
console.log(`model.json written: ${sizeMB.toFixed(2)} MB, ${trees.length} trees`);

// Sanity check on samples from the held-out test set.
for (const k of [0, 1, 2]) {
  const r = testIdx[k];
  const dist = forestPredict(trees, X[r]);
  const ranked = dist.map((p, c) => ({ role: classVocab[c], prob: p })).sort((a, b) => b.prob - a.prob);
  console.log(`expected=${classVocab[y[r]]}  top3=${ranked.slice(0, 3).map((s) => `${s.role}:${s.prob.toFixed(3)}`).join('  ')}`);
}
