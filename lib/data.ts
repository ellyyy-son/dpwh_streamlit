/**
 * Server-side access to the preprocessed DPWH dataset (data/projects.json.gz).
 * Loaded synchronously once per server process and kept in memory; every page
 * filters / aggregates from it on request.
 */
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { gunzipSync } from "node:zlib";

export type Project = {
  id: string;
  desc: string;
  category: string;
  components: string;
  status: string;
  budget: number | null;
  progress: number | null;
  contractors: string[];
  start: string | null;
  completion: string | null;
  year: number | null;
  program: string;
  source: string;
  live: boolean;
  lat: number | null;
  lon: number | null;
  reports: number | null;
  satellite: boolean;
  effectiveEnd: string | null;
  duration: number | null;
  completed: boolean;
  region: string;
  province: string;
  group: string;
  /** anomaly_score_scaled: higher = more unusual */
  anomaly: number | null;
  isAnomaly: boolean;
  probNotCompleted: number | null;
  /** 0–100 */
  risk: number | null;
};

type Raw = {
  generatedAt: string;
  fields: string[];
  dicts: Record<string, string[]>;
  rows: unknown[][];
};

type Dataset = {
  generatedAt: string;
  projects: Project[];
  byId: Map<string, Project>;
  byContractor: Map<string, Project[]>;
  regions: string[];
  contractors: { name: string; count: number }[];
};

let cache: Dataset | null = null;

export function getDataset(): Dataset {
  if (cache) return cache;
  const file = join(process.cwd(), "data", "projects.json.gz");
  const raw: Raw = JSON.parse(gunzipSync(readFileSync(file)).toString("utf8"));
  const d = raw.dicts;
  const f = Object.fromEntries(raw.fields.map((name, i) => [name, i]));

  const projects: Project[] = raw.rows.map((r) => ({
    id: r[f.id] as string,
    desc: r[f.desc] as string,
    category: d.category[r[f.category] as number],
    components: d.components[r[f.components] as number],
    status: d.status[r[f.status] as number],
    budget: r[f.budget] as number | null,
    progress: r[f.progress] as number | null,
    contractors: (r[f.contractors] as number[]).map((i) => d.contractor[i]),
    start: r[f.start] as string | null,
    completion: r[f.completion] as string | null,
    year: r[f.year] as number | null,
    program: d.program[r[f.program] as number],
    source: d.source[r[f.source] as number],
    live: r[f.live] === 1,
    lat: r[f.lat] as number | null,
    lon: r[f.lon] as number | null,
    reports: r[f.reports] as number | null,
    satellite: r[f.satellite] === 1,
    effectiveEnd: r[f.effectiveEnd] as string | null,
    duration: r[f.duration] as number | null,
    completed: r[f.completed] === 1,
    region: d.region[r[f.region] as number],
    province: d.province[r[f.province] as number],
    group: d.group[r[f.group] as number],
    anomaly: r[f.anomaly] as number | null,
    isAnomaly: r[f.isAnomaly] === 1,
    probNotCompleted: r[f.probNotCompleted] as number | null,
    risk: r[f.risk] as number | null,
  }));

  const byId = new Map(projects.map((p) => [p.id, p]));
  const byContractor = new Map<string, Project[]>();
  for (const p of projects) {
    for (const c of p.contractors) {
      const list = byContractor.get(c);
      if (list) list.push(p);
      else byContractor.set(c, [p]);
    }
  }

  cache = {
    generatedAt: raw.generatedAt,
    projects,
    byId,
    byContractor,
    regions: uniqueSorted(projects.map((p) => p.region)),
    contractors: [...byContractor.entries()]
      .map(([name, list]) => ({ name, count: list.length }))
      .sort((a, b) => a.name.localeCompare(b.name)),
  };
  return cache;
}

// ---------------------------------------------------------------- helpers

export type RiskLevel = "Low" | "Medium" | "High";

/** Same thresholds as the original dashboards: <30 low, <60 medium, otherwise high. */
export function riskLevel(score: number | null | undefined): RiskLevel | null {
  if (score == null || Number.isNaN(score)) return null;
  if (score < 30) return "Low";
  if (score < 60) return "Medium";
  return "High";
}

export function uniqueSorted(values: string[]) {
  return [...new Set(values.filter(Boolean))].sort((a, b) =>
    a.localeCompare(b, undefined, { numeric: true }),
  );
}

export type Filters = {
  region?: string;
  province?: string;
  status?: string;
};

export function applyFilters(list: Project[], { region, province, status }: Filters) {
  return list.filter(
    (p) =>
      (!region || p.region === region) &&
      (!province || p.province === province) &&
      (!status || p.status === status),
  );
}

/**
 * Cascading filter options, like the Streamlit sidebars: provinces depend on the
 * chosen region, statuses on region + province.
 */
export function filterOptions(list: Project[], f: Filters) {
  const byRegion = f.region ? list.filter((p) => p.region === f.region) : list;
  const byProvince = f.province ? byRegion.filter((p) => p.province === f.province) : byRegion;
  return {
    regions: uniqueSorted(list.map((p) => p.region)),
    provinces: uniqueSorted(byRegion.map((p) => p.province)),
    statuses: uniqueSorted(byProvince.map((p) => p.status)),
  };
}

export type Summary = {
  count: number;
  budget: number;
  avgProgress: number | null;
  avgRisk: number | null;
  completionRate: number | null;
  anomalies: number;
  riskMix: Record<RiskLevel, number>;
};

export function summarize(list: Project[]): Summary {
  let budget = 0;
  let progressSum = 0, progressN = 0;
  let riskSum = 0, riskN = 0;
  let completed = 0, anomalies = 0;
  const riskMix: Record<RiskLevel, number> = { Low: 0, Medium: 0, High: 0 };
  for (const p of list) {
    if (p.budget != null) budget += p.budget;
    if (p.progress != null) { progressSum += p.progress; progressN++; }
    if (p.risk != null) { riskSum += p.risk; riskN++; }
    if (p.completed) completed++;
    if (p.isAnomaly) anomalies++;
    const lvl = riskLevel(p.risk);
    if (lvl) riskMix[lvl]++;
  }
  return {
    count: list.length,
    budget,
    avgProgress: progressN ? progressSum / progressN : null,
    avgRisk: riskN ? riskSum / riskN : null,
    completionRate: list.length ? completed / list.length : null,
    anomalies,
    riskMix,
  };
}

export type GroupRow = {
  key: string;
  count: number;
  budget: number;
  avgRisk: number | null;
  anomalies: number;
  avgProgress: number | null;
};

export function groupBy(list: Project[], keyOf: (p: Project) => string | string[]): GroupRow[] {
  const groups = new Map<string, Project[]>();
  for (const p of list) {
    const keys = keyOf(p);
    for (const k of Array.isArray(keys) ? keys : [keys]) {
      const g = groups.get(k);
      if (g) g.push(p);
      else groups.set(k, [p]);
    }
  }
  return [...groups.entries()]
    .map(([key, ps]) => {
      const s = summarize(ps);
      return {
        key,
        count: s.count,
        budget: s.budget,
        avgRisk: s.avgRisk,
        anomalies: s.anomalies,
        avgProgress: s.avgProgress,
      };
    })
    .sort((a, b) => b.count - a.count || (b.avgRisk ?? 0) - (a.avgRisk ?? 0));
}

const byRiskThenAnomaly = (a: Project, b: Project) =>
  (b.risk ?? -1) - (a.risk ?? -1) || (b.anomaly ?? -1) - (a.anomaly ?? -1);

/** The k best items by `cmp` in one pass (no full sort of large lists). */
function topK<T>(list: T[], k: number, cmp: (a: T, b: T) => number, keep: (x: T) => boolean = () => true): T[] {
  const out: T[] = [];
  for (const x of list) {
    if (!keep(x)) continue;
    if (out.length < k) {
      out.push(x);
      if (out.length === k) out.sort(cmp);
    } else if (cmp(x, out[k - 1]) < 0) {
      let i = k - 1;
      out[i] = x;
      while (i > 0 && cmp(out[i], out[i - 1]) < 0) {
        [out[i], out[i - 1]] = [out[i - 1], out[i]];
        i--;
      }
    }
  }
  return out.length < k ? out.sort(cmp) : out;
}

export function topRisk(list: Project[], n = 20, minRisk?: number) {
  return topK(list, n, byRiskThenAnomaly, minRisk == null ? undefined : (p) => (p.risk ?? -1) >= minRisk);
}

export function topAnomalies(list: Project[], n = 20) {
  return topK(list, n, (a, b) => (b.anomaly ?? -1) - (a.anomaly ?? -1), (p) => p.isAnomaly);
}

/**
 * Full risk ranking. Pass a `key` identifying the list (e.g. the report's
 * filters) to memoise it, so paging through a report doesn't re-sort every request.
 */
const sortedCache = new Map<string, Project[]>();
export function sortedByRisk(list: Project[], key?: string) {
  if (key === undefined) return [...list].sort(byRiskThenAnomaly);
  let sorted = sortedCache.get(key);
  if (!sorted) {
    sorted = [...list].sort(byRiskThenAnomaly);
    sortedCache.set(key, sorted);
    if (sortedCache.size > 64) sortedCache.delete(sortedCache.keys().next().value!);
  }
  return sorted;
}

/** Case-insensitive search on contract ID (prefix first) and description. */
export function searchProjects(list: Project[], q: string, limit = 12) {
  const needle = q.trim().toLowerCase();
  if (!needle) return [];
  const idHits: Project[] = [];
  const descHits: Project[] = [];
  for (const p of list) {
    const id = p.id.toLowerCase();
    if (id.startsWith(needle)) idHits.push(p);
    else if (id.includes(needle) || p.desc.toLowerCase().includes(needle)) descHits.push(p);
    if (idHits.length >= limit) break;
  }
  return [...idHits, ...descHits].slice(0, limit);
}

export function searchContractors(q: string, limit = 12) {
  const needle = q.trim().toLowerCase();
  const all = getDataset().contractors;
  if (!needle) return [...all].sort((a, b) => b.count - a.count).slice(0, limit);
  const starts = all.filter((c) => c.name.toLowerCase().startsWith(needle));
  const contains = all.filter(
    (c) => !c.name.toLowerCase().startsWith(needle) && c.name.toLowerCase().includes(needle),
  );
  return [...starts, ...contains].slice(0, limit);
}

/** First value of a search param, trimmed; empty / "All" become undefined. */
export function param(v: string | string[] | undefined) {
  const s = (Array.isArray(v) ? v[0] : v)?.trim();
  return s && s !== "All" ? s : undefined;
}

export const PAGE_SIZE = 25;

export function paginate<T>(list: T[], pageParam: string | undefined) {
  const pages = Math.max(1, Math.ceil(list.length / PAGE_SIZE));
  const page = Math.min(pages, Math.max(1, Number(pageParam) || 1));
  return { page, pages, rows: list.slice((page - 1) * PAGE_SIZE, page * PAGE_SIZE) };
}
