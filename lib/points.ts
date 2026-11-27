import type { MapPoint } from "@/components/CaseMap";
import { type Project, riskLevel } from "./data";

/** Projects -> map points, skipping rows without usable coordinates. */
export function toPoints(projects: Project[]): MapPoint[] {
  return projects
    .filter((p) => p.lat != null && p.lon != null && Math.abs(p.lat) <= 90 && Math.abs(p.lon) <= 180)
    .map((p) => ({
      id: p.id,
      lat: p.lat!,
      lon: p.lon!,
      title: p.desc.length > 140 ? `${p.desc.slice(0, 137)}…` : p.desc,
      subtitle: `${p.province} · ${p.status}`,
      level: riskLevel(p.risk),
      flagged: p.isAnomaly,
    }));
}
