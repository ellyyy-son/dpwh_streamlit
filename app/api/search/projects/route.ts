import type { NextRequest } from "next/server";
import { applyFilters, getDataset, param, searchProjects, topRisk } from "@/lib/data";
import { qs } from "@/lib/format";

// Results only change on redeploy, so let the CDN answer repeat queries
const CDN_CACHE = { "Cache-Control": "public, max-age=300, s-maxage=86400, stale-while-revalidate=604800" };

export async function GET(req: NextRequest) {
  const sp = req.nextUrl.searchParams;
  const filters = {
    region: param(sp.get("region") ?? undefined),
    province: param(sp.get("province") ?? undefined),
    status: param(sp.get("status") ?? undefined),
  };
  const q = sp.get("q") ?? "";
  const pool = applyFilters(getDataset().projects, filters);
  const hits = q.trim() ? searchProjects(pool, q) : topRisk(pool, 12);

  return Response.json(
    hits.map((p) => ({
      key: p.id,
      label: p.id,
      sublabel: `${p.desc} · ${p.province}`,
      href: `/projects/${encodeURIComponent(p.id)}${qs(filters)}`,
    })),
    { headers: CDN_CACHE },
  );
}
