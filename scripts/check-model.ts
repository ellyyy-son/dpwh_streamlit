/**
 * Verifies lib/iforest.ts against sklearn outputs.
 *   python scripts/export_model.py --fixtures   # writes scripts/model_fixtures.json
 *   npm run check:model
 */
import { readFileSync } from "node:fs";
import { createScorer, type ForestParams, type ModelInput } from "../lib/iforest.ts";

const params: ForestParams = JSON.parse(readFileSync("model/isolation_forest.json", "utf8"));
const fixtures: { input: ModelInput; decision: number; label: number }[] = JSON.parse(
  readFileSync("scripts/model_fixtures.json", "utf8"),
);

const { score } = createScorer(params);
let maxErr = 0;
let labelMismatch = 0;
for (const f of fixtures) {
  const r = score(f.input);
  maxErr = Math.max(maxErr, Math.abs(r.decision - f.decision));
  if (r.label !== f.label) labelMismatch++;
}
console.log(`fixtures: ${fixtures.length}, max |Δdecision|: ${maxErr.toExponential(2)}, label mismatches: ${labelMismatch}`);
if (maxErr > 1e-4 || labelMismatch > 0) process.exit(1);
