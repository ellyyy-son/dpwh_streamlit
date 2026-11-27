import { scorer } from "@/lib/model";

const NUMERIC = ["budget", "progress", "latitude", "longitude", "duration_days"] as const;
const FLAGS = ["isLive", "hasSatelliteImage", "is_completed"] as const;
const CATEGORICAL = ["region", "category_grouped", "programName"] as const;

export async function POST(req: Request) {
  let body: Record<string, unknown>;
  try {
    body = await req.json();
  } catch {
    return Response.json({ error: "Expected a JSON body." }, { status: 400 });
  }

  const input: Record<string, number | string> = {};
  for (const k of NUMERIC) {
    const v = Number(body[k]);
    if (!Number.isFinite(v)) return Response.json({ error: `"${k}" must be a number.` }, { status: 400 });
    input[k] = v;
  }
  if (Number(input.budget) < 0) return Response.json({ error: "Budget can't be negative." }, { status: 400 });
  if (Number(input.progress) < 0 || Number(input.progress) > 100)
    return Response.json({ error: "Progress must be between 0 and 100." }, { status: 400 });
  if (Number(input.duration_days) < 0) return Response.json({ error: "Duration can't be negative." }, { status: 400 });

  for (const k of FLAGS) input[k] = body[k] === true || body[k] === "true" ? 1 : 0;
  for (const k of CATEGORICAL) input[k] = String(body[k] ?? "");

  return Response.json({ input, ...scorer.score(input) });
}
