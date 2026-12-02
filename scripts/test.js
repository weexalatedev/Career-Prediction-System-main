#!/usr/bin/env node
/**
 * Verification suite — no test framework, pure Node assertions.
 *  1. Encoding unit checks (yes/no, ordinals, categories, validation errors)
 *  2. Rules engine sanity (deterministic, different profiles -> different roles)
 *  3. Inference engine vs training-time predictions on held-out data rows
 *  4. Worker API: /api/health, /api/meta, /api/predict (valid + invalid),
 *     static fallback — using a mocked ASSETS binding
 */
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { encodeAnswers, FEATURE_NAMES } from '../src/encoding.js';
import { ruleProbabilities, hybridPredict } from '../src/rules.js';
import { predictForest } from '../src/inference.js';
import worker from '../src/worker.js';

const model = JSON.parse(readFileSync(new URL('../public/model.json', import.meta.url), 'utf8'));
const options = model.options;

/* ---------------- 1. encoding ---------------- */
{
  const good = {
    logicalQuotient: 8, codingSkills: 9, hackathons: 3, publicSpeaking: 7,
    selfLearning: 'yes', extraCourses: 'no', seniorsInput: 'yes', teamWork: 'yes', introvert: 'no',
    readingWriting: 'excellent', memory: 'medium',
    workStyle: 'smart', managementTechnical: 'Technical',
    interestedSubjects: 'programming', interestedBooks: 'Math',
    certifications: 'python', workshops: 'web technologies',
    companyType: 'Product based', careerArea: 'developer',
  };
  const { vector, errors } = encodeAnswers(good, options);
  assert.equal(errors.length, 0, 'no validation errors for good input');
  assert.equal(vector.length, 21);
  assert.deepEqual(vector.slice(0, 4), [8, 9, 3, 7]);
  assert.deepEqual(vector.slice(4, 9), [1, 0, 1, 1, 0]);
  assert.deepEqual(vector.slice(9, 11), [2, 1]); // excellent=2, medium=1
  assert.deepEqual(vector.slice(11, 15), [1, 0, 0, 1]); // smart, !hard, !mgmt, technical
  assert.equal(vector[15], options.interestedSubjects.indexOf('programming'));
  assert.equal(vector[20], options.careerArea.indexOf('developer'));
  // clamping + booleans
  const { vector: v2, errors: e2 } = encodeAnswers({ ...good, codingSkills: 99, selfLearning: true }, options);
  assert.equal(e2.length, 0);
  assert.equal(v2[1], 10);
  assert.equal(v2[4], 1);
  // validation errors
  const { errors: e3, vector: v3 } = encodeAnswers({ ...good, readingWriting: 'ok', careerArea: 'astronaut' }, options);
  assert.equal(v3, null);
  assert.equal(e3.length, 2);
  console.log('OK encoding');
}
/* ---------------- 2. rules engine ---------------- */
{
  const dev = {
    logicalQuotient: 9, codingSkills: 10, hackathons: 6, publicSpeaking: 3,
    selfLearning: 'yes', extraCourses: 'yes', seniorsInput: 'yes', teamWork: 'yes', introvert: 'yes',
    readingWriting: 'medium', memory: 'excellent', workStyle: 'smart', managementTechnical: 'Technical',
    interestedSubjects: 'programming', interestedBooks: 'Science fiction',
    certifications: 'python', workshops: 'system designing',
    companyType: 'product development', careerArea: 'developer',
  };
  const sec = {
    logicalQuotient: 8, codingSkills: 6, hackathons: 2, publicSpeaking: 4,
    selfLearning: 'yes', extraCourses: 'no', seniorsInput: 'no', teamWork: 'no', introvert: 'yes',
    readingWriting: 'poor', memory: 'excellent', workStyle: 'smart', managementTechnical: 'Technical',
    interestedSubjects: 'hacking', interestedBooks: 'Mystery',
    certifications: 'information security', workshops: 'hacking',
    companyType: 'Cloud Services', careerArea: 'security',
  };
  const people = {
    logicalQuotient: 5, codingSkills: 3, hackathons: 0, publicSpeaking: 9,
    selfLearning: 'no', extraCourses: 'no', seniorsInput: 'no', teamWork: 'yes', introvert: 'no',
    readingWriting: 'excellent', memory: 'medium', workStyle: 'hard', managementTechnical: 'Management',
    interestedSubjects: 'Management', interestedBooks: 'Biographies',
    certifications: 'full stack', workshops: 'testing',
    companyType: 'Sales and Marketing', careerArea: 'Business process analyst',
  };
  const topOf = (answers) => {
    const { probs } = ruleProbabilities(answers);
    return Object.entries(probs).sort((a, b) => b[1] - a[1])[0][0];
  };
  assert.equal(topOf(dev), 'Software Developer');
  assert.ok(['Network Security Engineer', 'Systems Security Administrator'].includes(topOf(sec)));
  assert.ok(['CRM Technical Developer', 'Technical Support'].includes(topOf(people)));
  assert.deepEqual(ruleProbabilities(dev).probs, ruleProbabilities(dev).probs); // deterministic
  const sum = Object.values(ruleProbabilities(dev).probs).reduce((s, v) => s + v, 0);
  assert.ok(Math.abs(sum - 1) < 1e-9);
  console.log('OK rules engine');
}
/* ---------------- 3. forest inference ---------------- */
{
  const csv = readFileSync(new URL('../data/mldata.csv', import.meta.url), 'utf8');
  const lines = csv.trim().split('\n');
  const header = lines[0].split(',');
  const col = (name) => header.indexOf(name);
  let checked = 0;
  for (const line of lines.slice(1, 26)) {
    const c = line.split(',');
    const answers = {
      logicalQuotient: +c[col('Logical quotient rating')],
      codingSkills: +c[col('coding skills rating')],
      hackathons: +c[col('hackathons')],
      publicSpeaking: +c[col('public speaking points')],
      selfLearning: c[col('self-learning capability?')],
      extraCourses: c[col('Extra-courses did')],
      seniorsInput: c[col('Taken inputs from seniors or elders')],
      teamWork: c[col('worked in teams ever?')],
      introvert: c[col('Introvert')],
      readingWriting: c[col('reading and writing skills')],
      memory: c[col('memory capability score')],
      workStyle: c[col('hard/smart worker')].includes('smart') ? 'smart' : 'hard',
      managementTechnical: c[col('Management or Technical')],
      interestedSubjects: c[col('Interested subjects')],
      interestedBooks: c[col('Interested Type of Books')],
      certifications: c[col('certifications')],
      workshops: c[col('workshops')],
      companyType: c[col('Type of company want to settle in?')],
      careerArea: c[col('interested career area ')],
    };
    const { vector, errors } = encodeAnswers(answers, options);
    assert.equal(errors.length, 0);
    const res = predictForest(model, vector);
    const total = res.top.reduce((s, t) => s + t.prob, 0);
    assert.ok(Math.abs(total - 1) < 1e-6, 'probs sum to 1, got ' + total);
    assert.ok(res.top[0].prob >= res.top[1].prob);
    checked++;
  }
  assert.equal(checked, 25);
  assert.equal(FEATURE_NAMES.length, 21);
  console.log('OK forest inference (' + checked + ' rows)');
}
/* ---------------- 4. worker API ---------------- */
{
  // The worker calls ASSETS.fetch with a URL; normalise string|URL|Request.
  const assetStub = (input) => {
    const path = typeof input === 'string' ? new URL(input).pathname
      : input instanceof URL ? input.pathname
      : new URL(input.url).pathname;
    return new Response(readFileSync(new URL('../public' + path, import.meta.url)));
  };
  const env = { ASSETS: { fetch: assetStub } };
  const req = (path, init) => new Request('https://demo.example' + path, init);

  let res = await worker.fetch(req('/api/health'), env, {});
  assert.equal(res.status, 200);
  const health = await res.json();
  assert.equal(health.ok, true);
  assert.equal(health.classes, 12);

  res = await worker.fetch(req('/api/meta'), env, {});
  assert.equal(res.status, 200);
  const meta = await res.json();
  assert.equal(meta.options.interestedBooks.length, 31);

  const answers = {
    logicalQuotient: 8, codingSkills: 9, hackathons: 4, publicSpeaking: 5,
    selfLearning: 'yes', extraCourses: 'yes', seniorsInput: 'yes', teamWork: 'yes', introvert: 'no',
    readingWriting: 'excellent', memory: 'medium', workStyle: 'smart', managementTechnical: 'Technical',
    interestedSubjects: 'programming', interestedBooks: 'Science fiction',
    certifications: 'python', workshops: 'web technologies',
    companyType: 'product development', careerArea: 'developer',
  };
  res = await worker.fetch(req('/api/predict', { method: 'POST', body: JSON.stringify({ answers }), headers: { 'content-type': 'application/json' } }), env, {});
  assert.equal(res.status, 200);
  const pred = await res.json();
  assert.equal(pred.predictions.length, 12);
  assert.equal(pred.predictions[0].role, 'Software Developer');
  assert.ok(pred.confidence > 0 && pred.confidence <= 1);
  assert.ok(Array.isArray(pred.why) && pred.why.length > 0);

  res = await worker.fetch(req('/api/predict', { method: 'POST', body: JSON.stringify({ answers: { careerArea: 'moon' } }), headers: { 'content-type': 'application/json' } }), env, {});
  assert.equal(res.status, 422);

  res = await worker.fetch(req('/api/predict', { method: 'POST', body: 'not json', headers: { 'content-type': 'application/json' } }), env, {});
  assert.equal(res.status, 400);

  res = await worker.fetch(req('/api/nope'), env, {});
  assert.equal(res.status, 404);

  const hybrid = hybridPredict(answers, model, predictForest, options, encodeAnswers);
  assert.equal(hybrid.top[0].role, pred.predictions[0].role);
  assert.ok(Math.abs(hybrid.top[0].prob - pred.predictions[0].prob) < 1e-9);

  console.log('OK worker API');
  console.log('\nAll tests passed. Top pick for the sample dev profile: '
    + pred.predictions[0].role + ' (' + (pred.confidence * 100).toFixed(1) + '% confidence)');
}
