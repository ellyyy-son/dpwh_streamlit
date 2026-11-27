import { getDataset } from "./data";

export type Distribution = {
  min: number;
  max: number;
  bins: number[];
  /** sorted values, for percentile lookups */
  sorted: Float64Array;
};

const BINS = 48;
const cache: Record<string, Distribution> = {};

function build(values: number[], min: number, max: number): Distribution {
  const bins = new Array(BINS).fill(0);
  for (const v of values) {
    const i = Math.min(BINS - 1, Math.max(0, Math.floor(((v - min) / (max - min)) * BINS)));
    bins[i]++;
  }
  return { min, max, bins, sorted: Float64Array.from(values).sort() };
}

/** Distribution of risk scores (0–100) or anomaly scores across every project. */
export function getDistribution(kind: "risk" | "anomaly"): Distribution {
  if (cache[kind]) return cache[kind];
  const { projects } = getDataset();
  if (kind === "risk") {
    cache[kind] = build(projects.flatMap((p) => (p.risk == null ? [] : [p.risk])), 0, 100);
  } else {
    const vals = projects.flatMap((p) => (p.anomaly == null ? [] : [p.anomaly]));
    let lo = Infinity, hi = -Infinity;
    for (const v of vals) { if (v < lo) lo = v; if (v > hi) hi = v; }
    cache[kind] = build(vals, lo, hi);
  }
  return cache[kind];
}

/** Share of projects with a strictly lower value (0–1). */
export function percentileOf(d: Distribution, v: number) {
  let lo = 0, hi = d.sorted.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (d.sorted[mid] < v) lo = mid + 1;
    else hi = mid;
  }
  return d.sorted.length ? lo / d.sorted.length : 0;
}
