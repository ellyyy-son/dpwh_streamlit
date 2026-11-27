import type { Distribution } from "@/lib/distributions";
import { percentileOf } from "@/lib/distributions";
import { fmtInt } from "@/lib/format";

/** 0.997 → "99.7%", 0.42 → "42%" (never rounds up to 100%) */
const fmtShare = (p: number) => (p >= 0.99 ? `${(Math.floor(p * 1000) / 10).toFixed(1)}%` : `${Math.round(p * 100)}%`);

/**
 * "Where this case stands in the lineup": a histogram of every project with a
 * marker at this project's value.
 */
export function Lineup({
  title,
  dist,
  value,
  format,
  markers = [],
  higherLabel,
}: {
  title: string;
  dist: Distribution;
  value: number | null;
  format: (v: number) => string;
  /** reference lines, e.g. the anomaly flag line */
  markers?: { at: number; label: string }[];
  /** e.g. "riskier" → "Riskier than 97% of projects" */
  higherLabel: string;
}) {
  const W = 240;
  const H = 56;
  const max = Math.max(...dist.bins);
  const bw = W / dist.bins.length;
  const x = (v: number) => ((v - dist.min) / (dist.max - dist.min)) * W;
  const pct = value == null ? null : percentileOf(dist, value);
  const hit = value == null ? -1 : Math.min(dist.bins.length - 1, Math.max(0, Math.floor((x(value) / W) * dist.bins.length)));

  return (
    <figure className="m-0 min-w-0">
      <figcaption className="flex items-baseline justify-between gap-3">
        <span className="text-sm font-semibold">{title}</span>
        <span className="font-display tabular text-2xl">{value == null ? "—" : format(value)}</span>
      </figcaption>
      <svg viewBox={`0 0 ${W} ${H + 12}`} className="mt-2 h-auto w-full overflow-visible" role="img" aria-label={`${title}: ${value == null ? "no value" : format(value)}${pct != null ? `, ${higherLabel} than ${fmtShare(pct)} of projects` : ""}.`}>
        {dist.bins.map((n, i) => {
          const h = n === 0 ? 0 : Math.max(1, Math.sqrt(n / max) * H);
          return (
            <rect
              key={i}
              x={i * bw + 0.5}
              y={H - h}
              width={bw - 1}
              height={h}
              fill={i === hit ? "var(--flag)" : "var(--ink)"}
              opacity={i === hit ? 1 : 0.22}
            />
          );
        })}
        <line x1={0} x2={W} y1={H + 0.5} y2={H + 0.5} stroke="var(--ink)" strokeWidth={1} />
        {markers.map((m) => (
          <g key={m.label}>
            <line x1={x(m.at)} x2={x(m.at)} y1={0} y2={H} stroke="var(--ink)" strokeWidth={0.75} strokeDasharray="2 2" />
            <text x={x(m.at) + 3} y={7} fontSize={7} fill="var(--muted)" style={{ fontFamily: "var(--font-body)" }}>
              {m.label}
            </text>
          </g>
        ))}
        {value != null && (
          <g>
            <path d={`M${x(value)} ${H + 3} l-4 7 h8 z`} fill="var(--flag)" />
          </g>
        )}
      </svg>
      <p className="mt-1 text-xs text-muted">
        {pct == null ? (
          "No score on file."
        ) : (
          <>
            {higherLabel[0].toUpperCase() + higherLabel.slice(1)} than <strong className="text-ink">{fmtShare(pct)}</strong> of{" "}
            {fmtInt(dist.sorted.length)} projects.
          </>
        )}
      </p>
    </figure>
  );
}
