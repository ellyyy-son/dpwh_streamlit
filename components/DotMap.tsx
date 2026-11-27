import { getDotMap, HOTSPOT_SHARE, project } from "@/lib/dotmap";
import { fmtInt } from "@/lib/format";

const PLAIN = [
  { w: 0.42, o: 0.28 },
  { w: 0.55, o: 0.4 },
  { w: 0.68, o: 0.55 },
  { w: 0.8, o: 0.7 },
];
const FLAGGED = [0.62, 0.78, 0.95];

const LABELS: { text: string; lon: number; lat: number; anchor: "start" | "end" }[] = [
  { text: "Luzon", lon: 119.2, lat: 17.2, anchor: "end" },
  { text: "Visayas", lon: 121.75, lat: 10.2, anchor: "end" },
  { text: "Mindanao", lon: 121.0, lat: 6.9, anchor: "end" },
];

/** Dot-density map of every project, drawn from the data alone (no basemap). */
export function DotMap({ total }: { total: number }) {
  const m = getDotMap();
  const manila = project(121.0, 14.6);

  return (
    <figure className="m-0">
      <svg
        viewBox={`0 0 ${m.width} ${m.height}`}
        className="h-auto w-full"
        role="img"
        aria-label={`Map of the Philippines made of ${fmtInt(m.cells)} dots, one per 9 km area with projects. ${fmtInt(m.flaggedCells)} areas are flag hotspots.`}
      >
        <g fill="none" strokeLinecap="round">
          {m.plain.map((d, i) =>
            d ? <path key={`p${i}`} d={d} stroke="var(--ink)" strokeOpacity={PLAIN[i].o} strokeWidth={PLAIN[i].w} /> : null,
          )}
          {m.flagged.map((d, i) => (d ? <path key={`f${i}`} d={d} stroke="var(--flag)" strokeWidth={FLAGGED[i]} /> : null))}
        </g>
        <g className="fill-muted" fontSize={4.2} fontStyle="italic" style={{ fontFamily: "var(--font-body)" }}>
          {LABELS.map((l) => {
            const p = project(l.lon, l.lat);
            return (
              <text key={l.text} x={p.x} y={p.y} textAnchor={l.anchor}>
                {l.text}
              </text>
            );
          })}
          <line x1={manila.x - 2} y1={manila.y} x2={manila.x - 14} y2={manila.y} stroke="var(--muted)" strokeWidth={0.25} />
          <text x={manila.x - 15} y={manila.y + 1.3} textAnchor="end" fontSize={3.6}>
            Metro Manila
          </text>
        </g>
      </svg>
      <figcaption className="mt-3 border-t border-line-strong pt-2.5 text-xs leading-relaxed text-muted">
        <span className="mr-3 inline-flex items-center gap-1.5 font-semibold text-ink">
          <span className="inline-block size-2 rounded-full bg-[var(--ink)] opacity-60" aria-hidden /> Projects
        </span>
        <span className="inline-flex items-center gap-1.5 font-semibold text-ink">
          <span className="inline-block size-2 rounded-full bg-flag" aria-hidden /> Flag hotspot
        </span>
        <span className="mt-1 block">
          All {fmtInt(total)} projects in {fmtInt(m.cells)} areas about 9 km across. Red marks the{" "}
          {fmtInt(m.flaggedCells)} areas where at least 1 in {Math.round(1 / HOTSPOT_SHARE)} projects is flagged, double
          the national rate. No basemap: the islands are drawn by where the projects are.
        </span>
      </figcaption>
    </figure>
  );
}
