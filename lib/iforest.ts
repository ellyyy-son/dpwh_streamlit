/**
 * TypeScript port of the fitted sklearn pipeline:
 *   ColumnTransformer(median-impute + StandardScaler | most-frequent-impute + OneHotEncoder)
 *   -> IsolationForest.decision_function / predict
 *
 * Parameters come from model/isolation_forest.json (see scripts/export_model.py).
 * Verified against sklearn with `npm run check:model`.
 */

export type ForestParams = {
  numeric: { columns: string[]; median: number[]; mean: number[]; scale: number[] };
  categorical: { columns: string[]; mostFrequent: string[]; categories: string[][] };
  nFeatures: number;
  offset: number;
  denominator: number;
  trees: { f: number[]; t: number[]; l: number[]; r: number[]; v: number[] }[];
};

export type ModelInput = Record<string, number | string | boolean | null | undefined>;

export type Clue = { feature: string; value: number; z: number };

export type ScoreResult = {
  /** sklearn decision_function: negative = anomalous */
  decision: number;
  /** -decision, matching the dataset's anomaly_score_scaled: higher = more unusual */
  scaled: number;
  /** sklearn predict: -1 anomalous, 1 normal */
  label: -1 | 1;
  /** numeric inputs that sit far from the training average (|z| >= 2) */
  clues: Clue[];
  /** categorical inputs the model never saw during training */
  unknownCategories: string[];
};

export function createScorer(p: ForestParams) {
  function transform(input: ModelInput) {
    const x = new Float64Array(p.nFeatures);
    const clues: Clue[] = [];
    const unknownCategories: string[] = [];
    let k = 0;

    p.numeric.columns.forEach((col, i) => {
      let v = Number(input[col]);
      if (input[col] === null || input[col] === undefined || input[col] === "" || Number.isNaN(v)) {
        v = p.numeric.median[i];
      }
      const z = (v - p.numeric.mean[i]) / (p.numeric.scale[i] || 1);
      if (Math.abs(z) >= 2) clues.push({ feature: col, value: v, z });
      x[k++] = z;
    });

    p.categorical.columns.forEach((col, i) => {
      const raw = input[col];
      const v = raw === null || raw === undefined || raw === "" ? p.categorical.mostFrequent[i] : String(raw);
      const cats = p.categorical.categories[i];
      const hit = cats.indexOf(v);
      if (hit === -1) unknownCategories.push(col); // handle_unknown="ignore" -> all zeros
      for (let j = 0; j < cats.length; j++) x[k++] = j === hit ? 1 : 0;
    });

    // sklearn trees evaluate on float32 inputs
    for (let i = 0; i < x.length; i++) x[i] = Math.fround(x[i]);
    return { x, clues, unknownCategories };
  }

  function score(input: ModelInput): ScoreResult {
    const { x, clues, unknownCategories } = transform(input);
    let depth = 0;
    for (const tree of p.trees) {
      let node = 0;
      while (tree.f[node] !== -1) {
        node = x[tree.f[node]] <= tree.t[node] ? tree.l[node] : tree.r[node];
      }
      depth += tree.v[node];
    }
    const scoreSamples = -Math.pow(2, -depth / p.denominator);
    const decision = scoreSamples - p.offset;
    clues.sort((a, b) => Math.abs(b.z) - Math.abs(a.z));
    return { decision, scaled: -decision, label: decision < 0 ? -1 : 1, clues, unknownCategories };
  }

  return { score, params: p };
}
