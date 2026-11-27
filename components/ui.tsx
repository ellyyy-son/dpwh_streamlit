import Link from "next/link";
import type { ReactNode } from "react";
import type { GroupRow, Project, RiskLevel } from "@/lib/data";
import { riskLevel } from "@/lib/data";
import { fmtInt, fmtPct, fmtPesoCompact, fmtRatio, fmtScore, qs } from "@/lib/format";
import { CheckIcon, FlagIcon, MagnifierIcon } from "./icons";

// ------------------------------------------------------------ page chrome

export function PageHeader({
  kicker,
  title,
  children,
  aside,
}: {
  kicker: string;
  title: ReactNode;
  children?: ReactNode;
  aside?: ReactNode;
}) {
  return (
    <div className="mb-10 flex flex-col gap-4 md:flex-row md:items-end md:justify-between">
      <div className="max-w-3xl">
        <p className="card-label mb-4!">{kicker}</p>
        <h1 className="font-display text-[2.6rem] leading-[1.05] sm:text-6xl">{title}</h1>
        {children && <div className="mt-4 max-w-2xl text-[1.05rem] leading-relaxed text-muted">{children}</div>}
      </div>
      {aside}
    </div>
  );
}

export function Section({
  title,
  note,
  children,
  tab,
  className = "",
  id,
}: {
  id?: string;
  title?: ReactNode;
  note?: ReactNode;
  children: ReactNode;
  tab?: string;
  className?: string;
}) {
  return (
    <section id={id} className={`card scroll-mt-28 p-5 sm:p-6 ${className}`}>
      {tab && <p className="card-label">{tab}</p>}
      {(title || note) && (
        <div className="mb-5">
          {title && <h2 className="font-display text-[1.65rem] leading-tight">{title}</h2>}
          {note && <p className="mt-1.5 text-sm text-muted">{note}</p>}
        </div>
      )}
      {children}
    </section>
  );
}

// ------------------------------------------------------------ figures

type Tone = "neutral" | RiskLevel;

const toneText: Record<Tone, string> = {
  neutral: "text-ink",
  Low: "text-low",
  Medium: "text-medium",
  High: "text-high",
};

export function StatTile({
  label,
  value,
  hint,
  tone = "neutral",
  title,
}: {
  label: string;
  value: ReactNode;
  hint?: ReactNode;
  tone?: Tone;
  title?: string;
}) {
  return (
    <div className="card flex flex-col gap-2 p-4 sm:p-5" title={title}>
      <p className="label-mono">{label}</p>
      <p className={`tabular text-[1.65rem] font-semibold leading-none tracking-tight sm:text-3xl ${toneText[tone]}`}>{value}</p>
      {hint && <p className="text-xs text-muted">{hint}</p>}
    </div>
  );
}

export function RiskStamp({ score, size = "sm" }: { score: number | null | undefined; size?: "sm" | "lg" }) {
  const lvl = riskLevel(score);
  if (!lvl) return <span className="text-muted">—</span>;
  return (
    <span
      className={`badge dot ${size === "lg" ? "badge-lg pop-in" : ""} ${toneText[lvl]}`}
      title={score != null ? `Risk score ${score.toFixed(1)} / 100` : undefined}
    >
      {lvl} risk
    </span>
  );
}

export function AnomalyBadge({ flagged, size = "sm" }: { flagged: boolean | null | undefined; size?: "sm" | "lg" }) {
  if (flagged == null) return <span className="text-muted">—</span>;
  return flagged ? (
    <span className={`badge ${size === "lg" ? "badge-lg pop-in" : ""} text-flag`}>
      <FlagIcon width={size === "lg" ? 15 : 11} height={size === "lg" ? 15 : 11} /> Flagged
    </span>
  ) : (
    <span className={`badge ${size === "lg" ? "badge-lg pop-in" : ""} text-muted`}>
      <CheckIcon width={size === "lg" ? 15 : 11} height={size === "lg" ? 15 : 11} /> Not flagged
    </span>
  );
}

/** Thin segmented bar of low / medium / high shares, with a legend so colour never stands alone. */
export function RiskMixBar({ mix }: { mix: Record<RiskLevel, number> }) {
  const total = mix.Low + mix.Medium + mix.High;
  const parts: { lvl: RiskLevel; fill: string; text: string }[] = [
    { lvl: "Low", fill: "var(--low-fill)", text: "text-low" },
    { lvl: "Medium", fill: "var(--medium-fill)", text: "text-medium" },
    { lvl: "High", fill: "var(--high-fill)", text: "text-high" },
  ];
  if (!total) return null;
  return (
    <div>
      <div className="flex h-2 w-full gap-[2px]" role="img" aria-label={parts.map((p) => `${p.lvl} risk ${fmtRatio(mix[p.lvl] / total)}`).join(", ")}>
        {parts.map((p) =>
          mix[p.lvl] > 0 ? (
            <div
              key={p.lvl}
              className="risk-seg h-full rounded-full"
              style={{ width: `${(mix[p.lvl] / total) * 100}%`, background: p.fill, minWidth: 4 }}
              title={`${p.lvl} risk: ${fmtInt(mix[p.lvl])} (${fmtRatio(mix[p.lvl] / total)})`}
            />
          ) : null,
        )}
      </div>
      <ul className="mt-2.5 flex flex-wrap gap-x-5 gap-y-1 text-sm">
        {parts.map((p) => (
          <li key={p.lvl} className="flex items-center gap-1.5">
            <span className="inline-block size-2.5 rounded-full" style={{ background: p.fill }} aria-hidden />
            <span>{p.lvl}</span>
            <span className="tabular text-muted">
              {fmtInt(mix[p.lvl])} · {fmtRatio(mix[p.lvl] / total)}
            </span>
          </li>
        ))}
      </ul>
    </div>
  );
}

/** Inline magnitude bar for table cells (single hue). */
function InlineBar({ value, max }: { value: number; max: number }) {
  const pct = max > 0 ? Math.max(2, (value / max) * 100) : 0;
  return (
    <span className="mt-1 block h-1.5 w-full rounded-full bg-[var(--track)]" aria-hidden>
      <span className="block h-full rounded-full bg-[var(--bar)]" style={{ width: `${pct}%` }} />
    </span>
  );
}

// ------------------------------------------------------------ tables

export function TableWrap({ children }: { children: ReactNode }) {
  return <div className="-mx-4 overflow-x-auto px-4 sm:mx-0 sm:px-0">{children}</div>;
}

export function GroupTable({
  rows,
  label,
  hrefFor,
  showBudget = true,
}: {
  rows: GroupRow[];
  label: string;
  hrefFor?: (key: string) => string;
  showBudget?: boolean;
}) {
  if (!rows.length) return <Empty compact />;
  const maxCount = Math.max(...rows.map((r) => r.count));
  return (
    <TableWrap>
      <table className="data-table">
        <thead>
          <tr>
            <th>{label}</th>
            <th className="num w-40">Projects</th>
            {showBudget && <th className="num">Total budget</th>}
            <th className="num">Avg risk</th>
            <th className="num">Flagged</th>
            <th className="num">Avg progress</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((r) => (
            <tr key={r.key}>
              <td className="min-w-48">
                {hrefFor && r.key ? <Link href={hrefFor(r.key)}>{r.key}</Link> : r.key || <span className="text-muted">Unknown</span>}
              </td>
              <td className="num">
                {fmtInt(r.count)}
                <InlineBar value={r.count} max={maxCount} />
              </td>
              {showBudget && <td className="num">{fmtPesoCompact(r.budget)}</td>}
              <td className="num">
                <span className={r.avgRisk == null ? "" : toneText[riskLevel(r.avgRisk)!]}>{fmtPct(r.avgRisk)}</span>
              </td>
              <td className="num">{r.anomalies ? <span className="text-flag">{fmtInt(r.anomalies)}</span> : "0"}</td>
              <td className="num">{fmtPct(r.avgProgress)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </TableWrap>
  );
}

type Col = "region" | "province" | "contractor" | "status" | "probNotCompleted";

export function ProjectTable({
  rows,
  columns = ["province", "status"],
  startIndex,
}: {
  rows: Project[];
  columns?: Col[];
  startIndex?: number;
}) {
  if (!rows.length) return <Empty compact />;
  return (
    <TableWrap>
      <table className="data-table">
        <thead>
          <tr>
            {startIndex != null && <th className="num">#</th>}
            <th>Contract</th>
            {columns.includes("region") && <th>Region</th>}
            {columns.includes("province") && <th>Province / DEO</th>}
            {columns.includes("contractor") && <th>Contractor</th>}
            {columns.includes("status") && <th>Status</th>}
            <th className="num">Budget</th>
            <th className="num">Progress</th>
            <th>Risk</th>
            {columns.includes("probNotCompleted") && <th className="num">P(not completed)</th>}
            <th>Anomaly</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((p, i) => (
            <tr key={p.id}>
              {startIndex != null && <td className="num text-muted">{startIndex + i}</td>}
              <td className="min-w-64 max-w-md">
                <Link href={`/projects/${encodeURIComponent(p.id)}`} className="font-mono text-[0.8rem] font-medium">
                  {p.id}
                </Link>
                <span className="mt-1 line-clamp-2 block text-[0.8rem] leading-snug text-muted" title={p.desc}>
                  {p.desc}
                </span>
              </td>
              {columns.includes("region") && (
                <td className="whitespace-nowrap">
                  <Link href={`/regions${qs({ region: p.region })}`}>{p.region}</Link>
                </td>
              )}
              {columns.includes("province") && <td className="min-w-36">{p.province}</td>}
              {columns.includes("contractor") && (
                <td className="min-w-48">
                  {p.contractors.map((c) => (
                    <Link key={c} href={`/contractors${qs({ name: c })}`} className="block">
                      {c}
                    </Link>
                  ))}
                </td>
              )}
              {columns.includes("status") && <td className="whitespace-nowrap">{p.status}</td>}
              <td className="num">{fmtPesoCompact(p.budget)}</td>
              <td className="num">{fmtPct(p.progress, 0)}</td>
              <td className="whitespace-nowrap">
                <RiskStamp score={p.risk} />
                <span className="tabular ml-1.5 text-xs text-muted">{p.risk != null ? p.risk.toFixed(0) : ""}</span>
              </td>
              {columns.includes("probNotCompleted") && <td className="num">{fmtRatio(p.probNotCompleted)}</td>}
              <td className="whitespace-nowrap">
                {p.isAnomaly ? <AnomalyBadge flagged /> : <span className="text-xs text-muted">—</span>}
                <span className="tabular ml-1.5 text-xs text-muted" title="Anomaly score (higher = more unusual)">
                  {fmtScore(p.anomaly)}
                </span>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </TableWrap>
  );
}

export function Pagination({
  page,
  pages,
  hrefFor,
  total,
}: {
  page: number;
  pages: number;
  total: number;
  hrefFor: (page: number) => string;
}) {
  if (pages <= 1) return null;
  return (
    <nav aria-label="Pagination" className="mt-4 flex flex-wrap items-center justify-between gap-3 text-sm">
      <p className="text-muted">
        Page <span className="tabular text-ink">{fmtInt(page)}</span> of <span className="tabular">{fmtInt(pages)}</span> ·{" "}
        {fmtInt(total)} files
      </p>
      <div className="flex gap-2">
        {page > 1 ? (
          <Link className="btn btn-ghost min-h-9! text-sm no-underline" href={hrefFor(page - 1)}>
            ← Previous
          </Link>
        ) : null}
        {page < pages ? (
          <Link className="btn btn-ghost min-h-9! text-sm no-underline" href={hrefFor(page + 1)}>
            Next →
          </Link>
        ) : null}
      </div>
    </nav>
  );
}

// ------------------------------------------------------------ states

export function Empty({ title = "The trail's gone cold.", children, compact }: { title?: string; children?: ReactNode; compact?: boolean }) {
  return (
    <div className={`flex flex-col items-center text-center text-muted ${compact ? "py-6" : "py-14"}`}>
      <span className={`mb-3 grid place-items-center rounded-full border border-line bg-surface-2 ${compact ? "size-10" : "size-14"}`}>
        <MagnifierIcon width={compact ? 18 : 24} height={compact ? 18 : 24} />
      </span>
      <p className={`font-display text-ink ${compact ? "text-xl" : "text-2xl"}`}>{title}</p>
      <p className="mt-1 text-sm">{children ?? "Nothing matches these filters."}</p>
    </div>
  );
}

export function Loading({ message = "Dusting for fingerprints…" }: { message?: string }) {
  return (
    <div className="flex flex-col items-center py-20 text-muted" role="status">
      <MagnifierIcon width={40} height={40} className="magnify-sweep text-ink" />
      <p className="label-mono mt-5">{message}</p>
      <div className="mt-5 flex w-56 flex-col gap-2" aria-hidden>
        <span className="redacted w-full" />
        <span className="redacted w-4/5" style={{ animationDelay: "0.2s" }} />
        <span className="redacted w-3/5" style={{ animationDelay: "0.4s" }} />
      </div>
    </div>
  );
}
