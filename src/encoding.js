/**
 * Shared answer encoding used by the trainer (Node), the Worker API and the
 * browser fallback. Produces the exact 21-dimension feature vector the model
 * was trained on.
 *
 * Vector layout (must stay in sync with scripts/train.js):
 *  0 logicalQuotient   1 codingSkills     2 hackathons      3 publicSpeaking
 *  4 selfLearning      5 extraCourses     6 seniorsInput    7 teamWork
 *  8 introvert         9 readingWriting  10 memory         11 smartWorker
 * 12 hardWorker       13 management      14 technical      15 subjectsCode
 * 16 booksCode        17 certificationsCode 18 workshopsCode
 * 19 companyCode      20 careerAreaCode
 */

export const ORDINAL = { poor: 0, medium: 1, excellent: 2 };
export const BINARY = { yes: 1, no: 0 };

export const FEATURE_NAMES = [
  'logicalQuotient', 'codingSkills', 'hackathons', 'publicSpeaking',
  'selfLearning', 'extraCourses', 'seniorsInput', 'teamWork', 'introvert',
  'readingWriting', 'memory', 'smartWorker', 'hardWorker', 'management',
  'technical', 'subjectsCode', 'booksCode', 'certificationsCode',
  'workshopsCode', 'companyCode', 'careerAreaCode',
];

export const CATEGORICAL_FIELDS = [
  { key: 'interestedSubjects', options: 'interestedSubjects' },
  { key: 'interestedBooks', options: 'interestedBooks' },
  { key: 'certifications', options: 'certifications' },
  { key: 'workshops', options: 'workshops' },
  { key: 'companyType', options: 'companyType' },
  { key: 'careerArea', options: 'careerArea' },
];

function clampInt(value, min, max, fallback) {
  const n = Math.round(Number(value));
  if (!Number.isFinite(n)) return fallback;
  return Math.min(max, Math.max(min, n));
}

function yesNo(value) {
  if (typeof value === 'boolean') return value ? 1 : 0;
  return String(value).trim().toLowerCase() === 'yes' ? 1 : 0;
}

function pickOption(value, options) {
  const v = String(value == null ? '' : value).trim();
  // Exact match first (fast path), then case-insensitive match for resilience.
  let idx = options.indexOf(v);
  if (idx !== -1) return idx;
  const lower = v.toLowerCase();
  idx = options.findIndex((o) => o.toLowerCase() === lower);
  if (idx !== -1) return idx;
  return -1;
}

/**
 * Validate raw answers and encode them into the model's feature vector.
 * Returns { vector, errors } — vector is null when any error was found.
 */
export function encodeAnswers(answers, options) {
  const errors = [];
  const a = answers || {};
  const out = new Array(21).fill(0);

  out[0] = clampInt(a.logicalQuotient, 0, 10, 5);
  out[1] = clampInt(a.codingSkills, 0, 10, 5);
  out[2] = clampInt(a.hackathons, 0, 10, 0);
  out[3] = clampInt(a.publicSpeaking, 0, 10, 5);

  out[4] = yesNo(a.selfLearning);
  out[5] = yesNo(a.extraCourses);
  out[6] = yesNo(a.seniorsInput);
  out[7] = yesNo(a.teamWork);
  out[8] = yesNo(a.introvert);

  const rw = ORDINAL[String(a.readingWriting || '').toLowerCase()];
  const mem = ORDINAL[String(a.memory || '').toLowerCase()];
  if (rw === undefined) errors.push('readingWriting must be poor|medium|excellent');
  if (mem === undefined) errors.push('memory must be poor|medium|excellent');
  out[9] = rw === undefined ? 1 : rw;
  out[10] = mem === undefined ? 1 : mem;

  const workStyle = String(a.workStyle || '').toLowerCase();
  if (workStyle !== 'smart' && workStyle !== 'hard') {
    errors.push("workStyle must be 'smart' or 'hard'");
  }
  out[11] = workStyle === 'smart' ? 1 : 0;
  out[12] = workStyle === 'hard' ? 1 : 0;

  const mgmt = String(a.managementTechnical || '');
  if (mgmt !== 'Management' && mgmt !== 'Technical') {
    errors.push("managementTechnical must be 'Management' or 'Technical'");
  }
  out[13] = mgmt === 'Management' ? 1 : 0;
  out[14] = mgmt === 'Technical' ? 1 : 0;

  const catMap = [
    ['interestedSubjects', 'interestedSubjects', 15],
    ['interestedBooks', 'interestedBooks', 16],
    ['certifications', 'certifications', 17],
    ['workshops', 'workshops', 18],
    ['companyType', 'companyType', 19],
    ['careerArea', 'careerArea', 20],
  ];
  for (const [field, optionKey, slot] of catMap) {
    const idx = pickOption(a[field], options[optionKey] || []);
    if (idx === -1) {
      errors.push(`${field} must be one of: ${(options[optionKey] || []).join(', ')}`);
      out[slot] = 0;
    } else {
      out[slot] = idx;
    }
  }

  return errors.length ? { vector: null, errors } : { vector: out, errors };
}

/** Human-readable labels for features (used for "why" explanations). */
export const FEATURE_LABELS = {
  logicalQuotient: 'Logical quotient',
  codingSkills: 'Coding skills',
  hackathons: 'Hackathons participated',
  publicSpeaking: 'Public speaking',
  selfLearning: 'Self-learning capability',
  extraCourses: 'Extra courses',
  seniorsInput: 'Advice from seniors',
  teamWork: 'Team coordination',
  introvert: 'Introversion',
  readingWriting: 'Reading & writing skills',
  memory: 'Memory capability',
  smartWorker: 'Smart-worker style',
  hardWorker: 'Hard-worker style',
  management: 'Management orientation',
  technical: 'Technical orientation',
  subjectsCode: 'Interested subjects',
  booksCode: 'Book preferences',
  certificationsCode: 'Certifications',
  workshopsCode: 'Workshops attended',
  companyCode: 'Preferred company type',
  careerAreaCode: 'Interested career area',
};
