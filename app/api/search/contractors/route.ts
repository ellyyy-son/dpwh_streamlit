import type { NextRequest } from "next/server";
import { searchContractors } from "@/lib/data";
import { fmtInt, qs } from "@/lib/format";

export async function GET(req: NextRequest) {
  const q = req.nextUrl.searchParams.get("q") ?? "";
  return Response.json(
    searchContractors(q).map((c) => ({
      key: c.name,
      label: c.name,
      sublabel: `${fmtInt(c.count)} project${c.count === 1 ? "" : "s"}`,
      href: `/contractors${qs({ name: c.name })}`,
    })),
    { headers: { "Cache-Control": "public, max-age=300, s-maxage=86400, stale-while-revalidate=604800" } },
  );
}
