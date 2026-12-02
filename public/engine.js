/**
 * Rule-based career affinity engine ("CareerFit").
 *
 * The original dataset (data/mldata.csv) turned out to carry no learnable
 * signal — every feature's class purity is at chance level (~8-11%), so a
 * model trained on it only memorises noise (train 99% vs test 7%).
 *
 * This module provides the primary, explainable signal: hand-tuned domain
 * rules mapping each answer to the 12 job roles, producing calibrated
 * probabilities (softmax) plus per-role "why" reasons. The trained random
 * forest (see scripts/train.js) is blended in as a secondary dataset signal.
 */

const ROLES = {
  AD: 'Applications Developer',
  CRM: 'CRM Technical Developer',
  DBD: 'Database Developer',
  MAD: 'Mobile Applications Developer',
  NSE: 'Network Security Engineer',
  SWD: 'Software Developer',
  SWE: 'Software Engineer',
  QA: 'Software Quality Assurance (QA) / Testing',
  SSA: 'Systems Security Administrator',
  TS: 'Technical Support',
  UX: 'UX Designer',
  WD: 'Web Developer',
};

// ---- Static lookup tables (values must match the dataset vocabulary) ------
const TABLES = {
  certifications: {
    'information security': { NSE: 24, SSA: 22 },
    'shell programming': { SSA: 20, DBD: 14 },
    'r programming': { DBD: 20, SWE: 10 },
    'distro making': { SSA: 26, NSE: 10 },
    'machine learning': { DBD: 16, SWE: 14, SWD: 10 },
    'full stack': { WD: 26, SWD: 18 },
    hadoop: { DBD: 24 },
    'app development': { AD: 28, MAD: 22 },
    python: { SWD: 22, SWE: 14 },
  },
  workshops: {
    testing: { QA: 28, TS: 8 },
    'database security': { DBD: 20, SSA: 14 },
    'game development': { MAD: 22, AD: 16 },
    'data science': { DBD: 16, SWE: 10 },
    'system designing': { SWE: 18, SWD: 12 },
    hacking: { NSE: 20, SSA: 18 },
    'cloud computing': { SWE: 16 },
    'web technologies': { WD: 26 },
  },
  companyType: {
    BPA: { CRM: 20, TS: 16 },
    'Cloud Services': { SWE: 16, SSA: 10 },
    'product development': { AD: 16, SWD: 14, SWE: 12 },
    'Testing and Maintainance Services': { QA: 24, TS: 14 },
    'SAaS services': { WD: 14, AD: 12, CRM: 10 },
    'Web Services': { WD: 26 },
    Finance: { DBD: 16, CRM: 12 },
    'Sales and Marketing': { CRM: 24, TS: 8 },
    'Product based': { AD: 18, MAD: 12 },
    'Service Based': { TS: 18, CRM: 12 },
  },
  interestedBooks: {
    Art: { UX: 8 }, Comics: { UX: 8, MAD: 6 },
    'Science fiction': { SWE: 6, SWD: 6 }, Fantasy: { WD: 5, UX: 5 },
    Math: { SWE: 6, DBD: 6 }, Science: { SWE: 5, DBD: 5 },
    Mystery: { NSE: 6, SSA: 5 }, Horror: { NSE: 5, SSA: 4 },
    Travel: { TS: 5, CRM: 5 }, Guide: { QA: 6 },
    Dictionaries: { QA: 6, DBD: 5 }, Encyclopedias: { SSA: 5, DBD: 5 },
    Biographies: { CRM: 6 }, Autobiographies: { CRM: 6 },
    'Self help': { SWE: 6, CRM: 4 }, Journals: { QA: 5 },
    History: { TS: 4 }, Anthology: { UX: 5 }, Poetry: { UX: 6 },
    Drama: { UX: 4 }, Diaries: { AD: 4 },
    'Action and Adventure': { MAD: 6, AD: 5 },
    'Prayer books': { TS: 4 }, 'Religion-Spirituality': { TS: 4 },
    Romance: { WD: 4 }, Satire: { UX: 5 }, Childrens: { WD: 5 },
    Series: { AD: 5 }, Trilogy: { SWE: 4 }, Cookbooks: { CRM: 4 },
    Health: { TS: 4 },
  },

  careerArea: {
    testing: { QA: 34, TS: 10 },
    security: { NSE: 30, SSA: 28 },
    developer: { SWD: 26, AD: 24, WD: 16 },
    'system developer': { SWE: 20, SSA: 14, DBD: 12 },
    'cloud computing': { SWE: 20, WD: 10, SSA: 8 },
    'Business process analyst': { CRM: 24, TS: 18 },
  },
  interestedSubjects: {
    programming: { SWD: 26, AD: 22, SWE: 20 },
    'data engineering': { DBD: 30, SSA: 10 },
    networks: { NSE: 26, SSA: 14 },
    hacking: { NSE: 24, SSA: 24 },
    'Software Engineering': { SWE: 30, SWD: 16 },
    'cloud computing': { SWE: 18, WD: 12 },
    'parallel computing': { SWE: 22, SWD: 10 },
    IOT: { MAD: 20, AD: 18 },
    'Computer Architecture': { SSA: 16, DBD: 14 },
    Management: { CRM: 20, TS: 16 },
  },
};

/** How strongly each skill slider pushes each role (points per unit 0-10). */
const SLIDER_WEIGHTS = {
  codingSkills: { SWD: 3, SWE: 2.8, AD: 2.6, WD: 2.2, MAD: 2.2, DBD: 1.8, NSE: 1.6, SSA: 1.6, QA: 1.4, UX: 1, CRM: 0.8, TS: 0.6 },
  logicalQuotient: { SWE: 2.2, QA: 2.4, DBD: 1.8, NSE: 1.8, SSA: 1.8, SWD: 1.8, UX: 1.6, AD: 1.6, MAD: 1.4, WD: 1.4, CRM: 1.2, TS: 1.2 },
  hackathons: { AD: 2.5, MAD: 2.2, SWD: 2.2, SWE: 2, WD: 1.6, DBD: 0.8, NSE: 0.8, SSA: 0.8, QA: 0.6, UX: 0.6, CRM: 0.6, TS: 0.6 },
  publicSpeaking: { TS: 2.6, CRM: 2.4, UX: 2, SWE: 1, SWD: 0.8, AD: 0.8, WD: 0.8, MAD: 0.8, DBD: 0.6, QA: 0.6, NSE: 0.6, SSA: 0.6 },
};

const SOFTMAX_T = 18; // temperature controlling how "confident" the rules are

const REASONS = {
  logicalQuotient: (v) => `Strong logical quotient (${v}/10)`,
  codingSkills: (v) => `Coding skills rated ${v}/10`,
  hackathons: (v) => `${v} hackathon${v === 1 ? '' : 's'} participated`,
  publicSpeaking: (v) => `Public speaking rated ${v}/10`,
};

export function ruleScores(answers) {
  const scores = {}; // role code -> points
  const reasons = {}; // role code -> [{label, points}]
  for (const code of Object.keys(ROLES)) { scores[code] = 0; reasons[code] = []; }

  const add = (code, points, label) => {
    if (!points) return;
    scores[code] += points;
    if (label) reasons[code].push({ label, points });
  };

  // Categorical lookups (case-insensitive so UI casing never breaks matching)
  const catFields = [
    ['careerArea', 'careerArea', 'Career area interest: {v}'],
    ['interestedSubjects', 'interestedSubjects', 'Interested subject: {v}'],
    ['certifications', 'certifications', 'Certification: {v}'],
    ['workshops', 'workshops', 'Workshop: {v}'],
    ['companyType', 'companyType', 'Target company type: {v}'],
    ['interestedBooks', 'interestedBooks', 'Favourite book genre: {v}'],
  ];
  for (const [field, tableKey, labelTpl] of catFields) {
    const raw = String(answers[field] == null ? '' : answers[field]).trim();
    const key = Object.keys(TABLES[tableKey]).find((k) => k.toLowerCase() === raw.toLowerCase());
    if (!key) continue;
    const label = labelTpl.replace('{v}', raw);
    for (const [code, pts] of Object.entries(TABLES[tableKey][key])) add(code, pts, label);
  }

  // Sliders
  for (const [field, weights] of Object.entries(SLIDER_WEIGHTS)) {
    const v = Math.min(10, Math.max(0, Math.round(Number(answers[field]) || 0)));
    for (const [code, w] of Object.entries(weights)) {
      add(code, v * w, v > 0 ? REASONS[field](v) : null);
    }
  }

  // Binary / style signals
  const yn = (v) => String(v).trim().toLowerCase() === 'yes';
  if (yn(answers.introvert)) {
    for (const c of ['QA', 'DBD', 'SSA']) add(c, 8, 'Prefers focused, independent work');
    add('NSE', 6, 'Prefers focused, independent work');
  } else {
    for (const c of ['TS', 'CRM']) add(c, 10, 'Comfortable with people-facing work');
    add('UX', 8, 'Comfortable with people-facing work');
  }
  if (yn(answers.teamWork)) {
    for (const c of ['SWE', 'TS', 'CRM']) add(c, 8, 'Proven team collaboration');
    for (const c of ['UX', 'AD', 'MAD']) add(c, 6, 'Proven team collaboration');
  } else {
    for (const c of ['DBD', 'QA', 'SSA']) add(c, 5, 'Self-driven working style');
  }
  if (yn(answers.selfLearning)) {
    for (const c of ['SWE', 'SWD', 'NSE']) add(c, 6, 'Self-learning capability');
    for (const c of ['SSA', 'AD', 'MAD']) add(c, 4, 'Self-learning capability');
  }
  if (yn(answers.extraCourses)) {
    for (const c of ['SWE', 'SWD', 'AD', 'MAD', 'DBD', 'WD']) add(c, 4, 'Invests in extra courses');
  }
  if (yn(answers.seniorsInput)) {
    for (const c of ['SWE', 'SWD']) add(c, 4, 'Seeks mentorship from seniors');
  }
  const rw = String(answers.readingWriting || '').toLowerCase();
  if (rw === 'excellent') { for (const c of ['QA', 'UX', 'CRM', 'TS']) add(c, 5, 'Excellent reading & writing skills'); }
  else if (rw === 'poor') { for (const c of ['SWE', 'AD', 'MAD']) add(c, 3, 'Hands-on learner profile'); }
  if (String(answers.memory || '').toLowerCase() === 'excellent') {
    for (const c of ['DBD', 'SSA', 'NSE']) add(c, 6, 'Excellent memory capability');
  }

  const workStyle = String(answers.workStyle || '').toLowerCase();
  if (workStyle === 'smart') {
    for (const c of ['SWE', 'SWD', 'UX']) add(c, 6, 'Smart-worker approach');
    add('NSE', 5, 'Smart-worker approach');
  } else if (workStyle === 'hard') {
    add('QA', 10, 'Hard-worker approach');
    add('TS', 8, 'Hard-worker approach');
    add('CRM', 6, 'Hard-worker approach');
    add('DBD', 6, 'Hard-worker approach');
  }
  const mgmt = String(answers.managementTechnical || '');
  if (mgmt === 'Management') {
    add('CRM', 18, 'Management orientation');
    add('TS', 14, 'Management orientation');
    add('UX', 8, 'Management orientation');
  } else if (mgmt === 'Technical') {
    for (const c of ['NSE', 'SSA']) add(c, 10, 'Technical orientation');
    for (const c of ['SWE', 'SWD', 'DBD', 'AD', 'MAD', 'WD']) add(c, 8, 'Technical orientation');
    add('QA', 6, 'Technical orientation');
  }

  return { scores, reasons, roleNames: ROLES };
}

/** Softmax-normalise rule scores into probabilities. */
export function ruleProbabilities(answers) {
  const { scores, reasons, roleNames } = ruleScores(answers);
  const codes = Object.keys(ROLES);
  const maxScore = Math.max(...codes.map((c) => scores[c]));
  const exps = codes.map((c) => Math.exp((scores[c] - maxScore) / SOFTMAX_T));
  const z = exps.reduce((s, v) => s + v, 0);
  const probs = {};
  codes.forEach((c, i) => { probs[roleNames[c]] = exps[i] / z; });
  return { probs, scores, reasons, roleNames };
}

/**
 * Combine the rule engine with the trained forest.
 * @param {object} answers raw answers
 * @param {object|null} forestModel compiled forest (optional)
 * @param {function|null} forestPredict fn(model, vector) -> {top:[{role,prob}]}
 * @param {object} options vocabulary (for encoding)
 * @param {function|null} encodeAnswers encoder
 */
export function hybridPredict(answers, forestModel, forestPredict, options, encodeAnswers) {
  const { probs, scores, reasons, roleNames } = ruleProbabilities(answers);

  let forestTop = null;
  if (forestModel && forestPredict && options && encodeAnswers) {
    const { vector, errors } = encodeAnswers(answers, options);
    if (!errors) {
      const res = forestPredict(forestModel, vector);
      forestTop = res.top;
      for (const { role, prob } of res.top) probs[role] = 0.8 * probs[role] + 0.2 * prob;
    }
  }

  const total = Object.values(probs).reduce((s, v) => s + v, 0);
  const top = Object.entries(probs)
    .map(([role, prob]) => ({ role, prob: prob / total }))
    .sort((a, b) => b.prob - a.prob);

  // Explainability: contributions behind the winner.
  const winnerCode = Object.keys(roleNames).find((c) => roleNames[c] === top[0].role);
  const why = winnerCode
    ? (reasons[winnerCode] || []).sort((a, b) => b.points - a.points).slice(0, 5).map((r) => r.label)
    : [];

  return { top, why, ruleScores: scores, forestTop };
}
