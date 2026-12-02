# CareerPath AI — Career Prediction System (Cloudflare-ready)

A complete rebuild of the original Streamlit "Career Prediction System" as a
modern web app: a polished single-page UI, a serverless ML API, and one-command
deployment to **Cloudflare Workers** (static assets + API in one service).

```
+------------------------- Cloudflare Worker -------------------------+
|  /            static assets (index.html, styles.css, app.js, imgs)  |
|  /api/health  model status      /api/meta    options + labels       |
|  /api/predict hybrid prediction (rule engine + 80-tree forest)      |
+---------------------------------------------------------------------+
```

## Deploy in 3 commands

```bash
npm install
npm run deploy     # wrangler deploy (prompts you to log in the first time)
```

You get a live URL like `https://career-prediction-app.<your-subdomain>.workers.dev`.
Everything (UI + API + model) runs on Cloudflare's free plan — no databases,
no KV, no external services required.

Local development:

```bash
npm run dev        # wrangler dev -> http://localhost:8787
npm test           # encoding / rules / inference / worker API assertions
npm run train      # re-train + re-export public/model.json from data/mldata.csv
```

## The app

- **Hero landing page** with animated gradient design (dark/light themes).
- **5-step wizard** covering the original 19 signals: skill sliders
  (logical quotient, coding, hackathons, public speaking), yes/no learning
  traits, quality ratings, work style, and interest categories.
- **Result view** with an animated confidence gauge, ranked shortlist,
  and "why" chips explaining the top pick.
- **History drawer**: predictions are saved in `localStorage` only (no server
  storage), re-loadable with one click, exportable to CSV.
- **Resilience**: if the API is unreachable, the UI falls back to the same
  rule engine compiled into the browser — the app never breaks.
- **Role explorer**: browse all 12 roles with descriptions and a
  one-click "example profile" (auto-tuned so it actually scores as that
  role) — also reachable from the 🎲 Example profile button in the wizard.
- **Category fit breakdown**: results show where your probability mass sits
  across Software Engineering, Data, Security, People, Design and QA.
- **Next-step coaching**: each result lists concrete skill gaps vs the
  archetype for your top role (e.g. "coding skills 4/10 — strong
  Software Developers typically sit around 9/10").
- **Shareable permalinks**: every result updates the URL with an encoded
  profile (`#p=...`); "Copy share link" lets anyone reproduce your exact
  prediction — everything runs client-side from the token.

## API

| Endpoint | Method | Description |
| --- | --- | --- |
| `/api/health` | GET | `{ok, classes, meta}` — model status + metrics |
| `/api/meta` | GET | Option lists (populates the form), labels, metadata |
| `/api/roles` | GET | Catalog of all 12 roles: blurb, category, example profile |
| `/api/predict` | POST | `{answers:{...19 fields...}}` -> ranked roles, per-category fit, next-step hints, reasons |

Example:

```bash
curl -s https://your-worker.workers.dev/api/predict \
  -H 'content-type: application/json' \
  -d '{"answers":{"logicalQuotient":8,"codingSkills":9,"hackathons":4,
       "publicSpeaking":5,"selfLearning":"yes","extraCourses":"yes",
       "seniorsInput":"yes","teamWork":"yes","introvert":"no",
       "readingWriting":"excellent","memory":"medium","workStyle":"smart",
       "managementTechnical":"Technical","interestedSubjects":"programming",
       "interestedBooks":"Science fiction","certifications":"python",
       "workshops":"web technologies","companyType":"product development",
       "careerArea":"developer"}}'
```

```json
{
  "predictions": [
    { "role": "Software Developer", "prob": 0.779 },
    { "role": "Software Engineer", "prob": 0.129 }
  ],
  "confidence": 0.779,
  "why": ["Coding skills rated 9/10", "Career area interest: developer"]
}
```

## How the prediction works (and an honest note about the data)

The original project trained scikit-learn models on `data/mldata.csv`
(6,901 records x 19 features, 12 job roles) and served them through Streamlit —
which cannot run on Cloudflare. While porting, we measured the dataset and
found its features are **statistically independent of the label** (max class
purity per feature is at chance level; a random forest scores 99.5% on its own
training data but ~7% on held-out rows, below the 8.3% majority-class
baseline). In other words: the original model memorised noise, and the
Streamlit app shipped it silently.

This rebuild therefore uses a **hybrid engine**:

1. **Rule-based CareerFit engine** (`src/rules.js`) — the primary signal.
   Hand-tuned, fully explainable domain rules that map every answer onto the
   12 roles, softmax-calibrated into probabilities, with per-role reasons.
2. **Random forest** (`scripts/train.js` -> `public/model.json`) — the
   secondary signal. The same feature engineering as the original sklearn
   pipeline, re-implemented as a dependency-free JS CART trainer (bootstrap +
   sqrt-feature splits, 80 trees), exported to flat JSON and executed by
   `src/inference.js` inside the Worker. Final score = 0.8 x rules + 0.2 x forest.
   Each role also ships an **archetype profile**: seeded from the rule tables,
   then hill-climbed over the whole answer space until it maximises that
   role's probability — all 12 archetypes reproduce their role as the #1
   prediction, powering the role explorer and the next-step hints.

The result is deterministic, explainable, and honest about its limitations —
the "About" section in the UI states this too.

## Project structure

```
public/            static app (index.html, styles.css, app.js)
  engine.js        browser copy of the rule engine (offline fallback)
  model.json       exported forest (2.1 MB, served as a static asset)
  assets/          original project images
src/
  worker.js        Cloudflare Worker: /api/* + asset fallback
  inference.js     pure-JS forest inference (Worker + browser compatible)
  rules.js         rule-based CareerFit engine (shared source)
  encoding.js      answer validation + 21-dim feature encoding (shared)
scripts/
  train.js         trains + exports model.json from data/mldata.csv
  test.js          verification suite (npm test)
wrangler.toml      Cloudflare config (assets binding, /api/* worker-first)
```

`src/rules.js` is the single source of truth for the rule engine; after
editing it, refresh the browser copy with `cp src/rules.js public/engine.js`
(also done automatically by `npm run train`).

## The original Python project

The Streamlit app (`app.py`, `db.py`, `pythonFunctions/`) is kept for
reference. Note it contained an encoding bug: the UI sent `'Smart worker'` /
`'Hard Worker'` while the encoder dictionary expected the dataset's
`'smart worker'` / `'hard worker'` casing, so those inputs silently fell
through to default handling. The rebuilt app fixes this by encoding from a
single validated schema.
