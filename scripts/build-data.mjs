/**
 * Preprocess the raw DPWH results CSV into a compact, dictionary-encoded,
 * gzipped JSON file the Next.js server loads once (data/projects.json.gz).
 *
 *   npm run build:data                 # reads dataset/final_results.csv
 *   HF_TOKEN=... npm run build:data    # downloads from Hugging Face if the CSV is missing
 *
 * The "exploded" contractor CSV used by the old Streamlit app is not needed:
 * each project keeps its full list of contractors and the app explodes it in memory.
 */
import { parse } from "csv-parse/sync";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { gzipSync } from "node:zlib";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const LOCAL_CSV = join(ROOT, "dataset", "final_results.csv");
const HF_URL =
  "https://huggingface.co/datasets/ell-ws/dpwh-tracking/resolve/main/final_results.csv";
const OUT = join(ROOT, "data", "projects.json.gz");

async function loadCsv() {
  if (existsSync(LOCAL_CSV)) {
    console.log(`reading ${LOCAL_CSV}`);
    return readFileSync(LOCAL_CSV, "utf8");
  }
  const token = process.env.HF_TOKEN;
  if (!token) throw new Error("dataset/final_results.csv not found and HF_TOKEN is not set");
  console.log("downloading final_results.csv from Hugging Face…");
  const res = await fetch(HF_URL, { headers: { Authorization: `Bearer ${token}` } });
  if (!res.ok) throw new Error(`download failed: ${res.status} ${res.statusText}`);
  return await res.text();
}

/** Parse a Python list repr like "['A', \"B's\"]" into a JS array. */
function parsePyList(s) {
  if (!s) return [];
  const t = s.trim();
  if (!t.startsWith("[")) return [t];
  const out = [];
  const re = /'((?:[^'\\]|\\.)*)'|"((?:[^"\\]|\\.)*)"/g;
  let m;
  while ((m = re.exec(t))) out.push((m[1] ?? m[2]).replace(/\\(.)/g, "$1").trim());
  return out.filter(Boolean);
}

const num = (v, digits) => {
  if (v === "" || v == null) return null;
  const n = Number(v);
  if (!Number.isFinite(n)) return null;
  return digits == null ? n : Number(n.toFixed(digits));
};
const bool = (v) => (v === "True" || v === "true" || v === "1" || v === "1.0" ? 1 : 0);
const date = (v) => (v ? String(v).slice(0, 10) : null);

class Dict {
  values = [];
  index = new Map();
  id(v) {
    const key = v ?? "";
    let i = this.index.get(key);
    if (i === undefined) {
      i = this.values.length;
      this.values.push(key);
      this.index.set(key, i);
    }
    return i;
  }
}

// Field order of each encoded row (kept in sync with lib/data.ts)
export const FIELDS = [
  "id", "desc", "category", "components", "status", "budget", "progress", "contractors",
  "start", "completion", "year", "program", "source", "live", "lat", "lon", "reports",
  "satellite", "effectiveEnd", "duration", "completed", "region", "province", "group",
  "anomaly", "isAnomaly", "probNotCompleted", "risk",
];

const csv = await loadCsv();
const records = parse(csv, { columns: true, skip_empty_lines: true, relax_quotes: true });
console.log(`parsed ${records.length.toLocaleString()} rows`);

const dicts = {
  category: new Dict(), components: new Dict(), status: new Dict(), program: new Dict(),
  source: new Dict(), region: new Dict(), province: new Dict(), group: new Dict(),
  contractor: new Dict(),
};

const rows = records.map((r) => [
  r.contractId,
  r.description,
  dicts.category.id(r.category),
  dicts.components.id(r.componentCategories),
  dicts.status.id(r.status),
  num(r.budget, 2),
  num(r.progress, 2),
  parsePyList(r.contractor).map((c) => dicts.contractor.id(c)),
  date(r.startDate),
  date(r.completionDate),
  num(r.infraYear),
  dicts.program.id(r.programName),
  dicts.source.id(r.sourceOfFunds),
  bool(r.isLive),
  num(r.latitude, 6),
  num(r.longitude, 6),
  num(r.reportCount),
  bool(r.hasSatelliteImage),
  date(r.effective_end_date),
  num(r.duration_days),
  bool(r.is_completed),
  dicts.region.id(r.region),
  dicts.province.id(r.province),
  dicts.group.id(r.category_grouped),
  num(r.anomaly_score_scaled, 6), // higher = more unusual
  bool(r.is_anomaly),
  num(r.prob_not_completed, 5),
  num(r.risk_score, 3),
]);

const payload = {
  generatedAt: new Date().toISOString(),
  fields: FIELDS,
  dicts: Object.fromEntries(Object.entries(dicts).map(([k, d]) => [k, d.values])),
  rows,
};

mkdirSync(dirname(OUT), { recursive: true });
const gz = gzipSync(JSON.stringify(payload), { level: 9 });
writeFileSync(OUT, gz);
console.log(
  `wrote ${OUT} (${(gz.length / 1e6).toFixed(1)} MB, ${dicts.contractor.values.length.toLocaleString()} contractors)`,
);
