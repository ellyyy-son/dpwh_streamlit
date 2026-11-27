import { getDataset } from "./data";

/**
 * Bins every project into a ~9 km grid so the archipelago draws itself out of
 * the data: one dot per occupied cell, red where flagged projects cluster.
 */
export const BOUNDS = { lonMin: 116.6, lonMax: 127.0, latMin: 4.3, latMax: 21.3 };
export const STEP = 0.08; // degrees, ≈ 8.9 km
export const HOTSPOT_SHARE = 0.1;
export const HOTSPOT_MIN_PROJECTS = 3;

export type DotMapData = {
  width: number;
  height: number;
  /** path data per size bucket: "M x y h0" segments drawn with round caps */
  plain: string[];
  flagged: string[];
  flaggedCells: number;
  cells: number;
};

let cache: DotMapData | null = null;

export const project = (lon: number, lat: number) => ({
  x: (lon - BOUNDS.lonMin) / STEP,
  y: (BOUNDS.latMax - lat) / STEP,
});

export function getDotMap(): DotMapData {
  if (cache) return cache;
  const cells = new Map<string, { x: number; y: number; n: number; f: number }>();
  for (const p of getDataset().projects) {
    if (p.lat == null || p.lon == null) continue;
    if (p.lon < BOUNDS.lonMin || p.lon > BOUNDS.lonMax || p.lat < BOUNDS.latMin || p.lat > BOUNDS.latMax) continue;
    const cx = Math.floor((p.lon - BOUNDS.lonMin) / STEP);
    const cy = Math.floor((BOUNDS.latMax - p.lat) / STEP);
    const key = `${cx},${cy}`;
    let c = cells.get(key);
    if (!c) cells.set(key, (c = { x: cx + 0.5, y: cy + 0.5, n: 0, f: 0 }));
    c.n++;
    if (p.isAnomaly) c.f++;
  }

  const plain = ["", "", "", ""];
  const flagged = ["", "", ""];
  let flaggedCells = 0;
  for (const c of cells.values()) {
    const seg = `M${c.x} ${c.y}h0`;
    const share = c.f / c.n;
    // hotspot: at least 1 in 10 projects flagged (double the ~5% national rate), with enough projects to mean something
    if (c.n >= HOTSPOT_MIN_PROJECTS && share >= HOTSPOT_SHARE) {
      flaggedCells++;
      flagged[share >= 0.4 ? 2 : share >= 0.2 ? 1 : 0] += seg;
    } else {
      plain[c.n > 20 ? 3 : c.n > 5 ? 2 : c.n > 1 ? 1 : 0] += seg;
    }
  }

  cache = {
    width: (BOUNDS.lonMax - BOUNDS.lonMin) / STEP,
    height: (BOUNDS.latMax - BOUNDS.latMin) / STEP,
    plain,
    flagged,
    flaggedCells,
    cells: cells.size,
  };
  return cache;
}
