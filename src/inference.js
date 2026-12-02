/**
 * Pure-JS inference engine for the exported random-forest model
 * (public/model.json). Runs unchanged in Cloudflare Workers and the browser.
 *
 * Model format:
 * {
 *   classes: [string, ...],
 *   trees: [ { nodes: FlatNode[] }, ... ],
 *   meta: {...}
 * }
 * FlatNode (array): internal  -> [feature, threshold, leftIdx, rightIdx]
 *                   leaf      -> [-1, -1, p0, p1, ... pK-1]  (sums to 1)
 */

/** Walk one tree, return the leaf class distribution. */
function treePredict(nodes, x) {
  let i = 0;
  for (;;) {
    const node = nodes[i];
    const feature = node[0];
    if (feature === -1) return node;
    i = x[feature] <= node[1] ? node[2] : node[3];
  }
}

/**
 * Predict with the forest.
 * @returns {{ distribution: number[], top: Array<{role: string, prob: number}>, factors: Array<{feature: string, weight: number}> }}
 */
export function predictForest(model, x) {
  const nClasses = model.classes.length;
  const dist = new Float64Array(nClasses);
  const featureHits = new Float64Array(x.length);

  for (const tree of model.trees) {
    const nodes = Array.isArray(tree) ? tree : tree.nodes;
    // Walk while recording which features were used on the path.
    let i = 0;
    const pathFeatures = [];
    for (;;) {
      const node = nodes[i];
      const feature = node[0];
      if (feature === -1) {
        const leaf = node;
        for (let c = 0; c < nClasses; c++) dist[c] += leaf[2 + c];
        break;
      }
      pathFeatures.push(feature);
      i = x[feature] <= node[1] ? node[2] : node[3];
    }
    // Weight path features by the leaf's confidence in its top class.
    const leaf = nodes[i];
    let best = 0;
    for (let c = 0; c < nClasses; c++) if (leaf[2 + c] > best) best = leaf[2 + c];
    for (const f of pathFeatures) featureHits[f] += best;
  }

  const nTrees = model.trees.length;
  for (let c = 0; c < nClasses; c++) dist[c] /= nTrees;

  // Leaf probabilities are stored rounded to 3 decimals; renormalise so the
  // final distribution always sums exactly to 1.
  const norm = dist.reduce((s, v) => s + v, 0) || 1;
  for (let c = 0; c < nClasses; c++) dist[c] /= norm;

  const top = model.classes
    .map((role, c) => ({ role, prob: dist[c] }))
    .sort((a, b) => b.prob - a.prob);

  const totalHits = featureHits.reduce((s, v) => s + v, 0) || 1;
  const factors = featureHits
    .map((v, f) => ({ feature: model.featureNames[f], weight: v / totalHits }))
    .filter((f) => f.weight > 0)
    .sort((a, b) => b.weight - a.weight)
    .slice(0, 6);

  return { distribution: Array.from(dist), top, factors };
}

/** Load-and-cache helper for Workers: fetch model.json once per isolate. */
export function createModelCache(fetcher) {
  let cached = null;
  return async function getModel() {
    if (cached) return cached;
    const res = await fetcher();
    if (!res.ok) throw new Error(`model fetch failed: ${res.status}`);
    cached = await res.json();
    return cached;
  };
}
