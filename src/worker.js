/**
 * Cloudflare Worker: serves the static UI (via the ASSETS binding) and a
 * serverless ML API under /api/*.
 */
import { predictForest, createModelCache } from './inference.js';
import { encodeAnswers, FEATURE_LABELS } from './encoding.js';
import {
  hybridPredict, roleCatalog, categoryScoresFromProbs, improvementHints,
} from './rules.js';

const JSON_HEADERS = {
  'content-type': 'application/json; charset=utf-8',
  'cache-control': 'no-store',
  'access-control-allow-origin': '*',
  'access-control-allow-headers': 'content-type',
  'access-control-allow-methods': 'GET, POST, OPTIONS',
};

const json = (data, status = 200) => new Response(JSON.stringify(data), { status, headers: JSON_HEADERS });

let modelCache = null;
function getModel(env) {
  if (!modelCache) {
    modelCache = createModelCache(() =>
      env.ASSETS.fetch(new URL('/model.json', 'https://assets.local'))
    );
  }
  return modelCache();
}

async function handleApi(request, env) {
  const { pathname } = new URL(request.url);

  if (request.method === 'OPTIONS') return new Response(null, { status: 204, headers: JSON_HEADERS });

  try {
    const model = await getModel(env);

    if (pathname === '/api/health' && request.method === 'GET') {
      return json({ ok: true, classes: model.classes.length, meta: model.meta });
    }

    if (pathname === '/api/meta' && request.method === 'GET') {
      return json({
        options: model.options,
        classes: model.classes,
        meta: model.meta,
        labels: FEATURE_LABELS,
      });
    }

    if (pathname === '/api/roles' && request.method === 'GET') {
      return json(roleCatalog());
    }

    if (pathname === '/api/predict' && request.method === 'POST') {
      let body;
      try {
        body = await request.json();
      } catch {
        return json({ error: 'Invalid JSON body' }, 400);
      }
      const answers = body && typeof body.answers === 'object' ? body.answers : body;
      if (!answers || typeof answers !== 'object') {
        return json({ error: 'Missing answers object' }, 400);
      }
      if (JSON.stringify(answers).length > 8192) {
        return json({ error: 'Payload too large' }, 413);
      }

      const { vector, errors } = encodeAnswers(answers, model.options);
      if (errors && errors.length) return json({ error: 'Validation failed', details: errors }, 422);

      const result = hybridPredict(answers, model, predictForest, model.options, encodeAnswers);
      const categories = categoryScoresFromProbs(
        Object.fromEntries(result.top.map((t) => [t.role, t.prob]))
      );

      return json({
        predictions: result.top,
        confidence: result.top[0].prob,
        why: result.why,
        categories,
        improvements: improvementHints(answers, result.top[0].role),
        forestTop: result.forestTop,
        meta: {
          nTrees: model.meta.nTrees,
          testAccuracy: model.meta.testAccuracy,
          trainedAt: model.meta.trainedAt,
        },
      });
    }

    return json({ error: 'Not found' }, 404);
  } catch (err) {
    console.error('[worker] error:', err && err.stack);
    return json({ error: 'Prediction failed', details: String(err && err.message) }, 500);
  }
}

export default {
  async fetch(request, env) {
    const { pathname } = new URL(request.url);
    if (pathname.startsWith('/api/')) return handleApi(request, env);
    // Static asset fallback (with run_worker_first = ["/api/*"] the worker is
    // normally only invoked for API routes; this keeps local/dev setups safe).
    return env.ASSETS.fetch(request);
  },
};
