import type { NextRequest } from "next/server";
import { applyFilters, getDataset, param, type Project, riskLevel, sortedByRisk } from "@/lib/data";

const COLUMNS: [string, (p: Project) => unknown][] = [
  ["contractId", (p) => p.id],
  ["description", (p) => p.desc],
  ["status", (p) => p.status],
  ["region", (p) => p.region],
  ["province", (p) => p.province],
  ["contractor", (p) => p.contractors.join("; ")],
  ["category", (p) => p.category],
  ["category_grouped", (p) => p.group],
  ["componentCategories", (p) => p.components],
  ["programName", (p) => p.program],
  ["sourceOfFunds", (p) => p.source],
  ["infraYear", (p) => p.year],
  ["budget", (p) => p.budget],
  ["progress", (p) => p.progress],
  ["startDate", (p) => p.start],
  ["completionDate", (p) => p.completion],
  ["effective_end_date", (p) => p.effectiveEnd],
  ["duration_days", (p) => p.duration],
  ["is_completed", (p) => (p.completed ? 1 : 0)],
  ["latitude", (p) => p.lat],
  ["longitude", (p) => p.lon],
  ["hasSatelliteImage", (p) => p.satellite],
  ["reportCount", (p) => p.reports],
  ["risk_score", (p) => p.risk],
  ["risk_level", (p) => riskLevel(p.risk)],
  ["is_anomaly", (p) => (p.isAnomaly ? 1 : 0)],
  ["anomaly_score_scaled", (p) => p.anomaly],
];

function cell(v: unknown) {
  if (v == null) return "";
  const s = String(v);
  return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
}

/** CSV of the projects behind a region or contractor report, same filters as the page. */
export async function GET(req: NextRequest) {
  const sp = req.nextUrl.searchParams;
  const contractor = param(sp.get("contractor") ?? undefined);
  const filters = {
    region: param(sp.get("region") ?? undefined),
    province: param(sp.get("province") ?? undefined),
    status: param(sp.get("status") ?? undefined),
  };
  if (!contractor && !filters.region) {
    return new Response("Pick a region or contractor first.", { status: 400 });
  }

  const ds = getDataset();
  const base = contractor ? (ds.byContractor.get(contractor) ?? []) : ds.projects;
  const rows = sortedByRisk(applyFilters(base, filters));

  const lines = [COLUMNS.map(([h]) => h).join(",")];
  for (const p of rows) lines.push(COLUMNS.map(([, get]) => cell(get(p))).join(","));

  const slug = (contractor ?? [filters.region, filters.province, filters.status].filter(Boolean).join("-"))
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-|-$/g, "")
    .slice(0, 60);

  return new Response("﻿" + lines.join("\r\n"), {
    headers: {
      "Content-Type": "text/csv; charset=utf-8",
      // CSVs only change on redeploy; serve repeats from the CDN
      "Cache-Control": "public, max-age=300, s-maxage=86400, stale-while-revalidate=604800",
      "X-Robots-Tag": "noindex",
      "Content-Disposition": `attachment; filename="case-file-${slug || "export"}.csv"`,
    },
  });
}
