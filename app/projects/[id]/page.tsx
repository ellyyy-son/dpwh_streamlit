import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import type { ReactNode } from "react";
import { Suspense } from "react";
import { CaseMapLazy } from "@/components/CaseMapLazy";
import { AnomalyBadge, Loading, RiskStamp, Section, StatTile } from "@/components/ui";
import { getDataset, param, riskLevel } from "@/lib/data";
import { fmtDate, fmtInt, fmtPct, fmtPeso, fmtPesoCompact, fmtRatio, fmtScore, qs, yesNo } from "@/lib/format";
import { toPoints } from "@/lib/points";

export async function generateMetadata({ params }: PageProps<"/projects/[id]">): Promise<Metadata> {
  const { id } = await params;
  return { title: `Case ${decodeURIComponent(id)}` };
}

export default function CaseFilePage({ params, searchParams }: PageProps<"/projects/[id]">) {
  return (
    <Suspense fallback={<Loading message="Dusting the file for fingerprints…" />}>
      <CaseFile params={params} searchParams={searchParams} />
    </Suspense>
  );
}

async function CaseFile({
  params,
  searchParams,
}: {
  params: PageProps<"/projects/[id]">["params"];
  searchParams: PageProps<"/projects/[id]">["searchParams"];
}) {
  const { id } = await params;
  const sp = await searchParams;
  const p = getDataset().byId.get(decodeURIComponent(id));
  if (!p) notFound();

  const back = qs({ region: param(sp.region), province: param(sp.province), status: param(sp.status) });
  const level = riskLevel(p.risk);

  const details: [string, ReactNode][] = [
    ["Description", p.desc],
    ["Category", p.category],
    ["Component categories", p.components || "—"],
    ["Category group", p.group],
    ["Region", <Link key="r" href={`/regions${qs({ region: p.region })}`}>{p.region}</Link>],
    ["Province / DEO", p.province],
    [
      p.contractors.length > 1 ? "Contractors" : "Contractor",
      <span key="c" className="flex flex-col">
        {p.contractors.length
          ? p.contractors.map((c) => (
              <Link key={c} href={`/contractors${qs({ name: c })}`}>
                {c}
              </Link>
            ))
          : "—"}
      </span>,
    ],
    ["Program", p.program],
    ["Source of funds", p.source],
    ["Infrastructure year", p.year ?? "—"],
    ["Start date", fmtDate(p.start)],
    ["Completion date", fmtDate(p.completion)],
    ["Effective end date", fmtDate(p.effectiveEnd)],
    ["Duration", p.duration != null ? `${fmtInt(p.duration)} days` : "—"],
    ["Is live", yesNo(p.live)],
    ["Is completed", yesNo(p.completed)],
    ["Has satellite image", yesNo(p.satellite)],
    ["Citizen reports", fmtInt(p.reports)],
    ["Coordinates", p.lat != null && p.lon != null ? `${p.lat.toFixed(5)}, ${p.lon.toFixed(5)}` : "—"],
  ];

  return (
    <>
      <Link href={`/projects${back}`} className="text-sm">
        ← Back to the drawer
      </Link>

      <div className="folder clip mt-8 p-5 sm:p-8">
        <span className="folder-tab">Case file · {p.id}</span>
        <div className="flex flex-col gap-5 md:flex-row md:items-start md:justify-between">
          <div className="max-w-3xl">
            <p className="font-mono text-sm text-muted">{p.id}</p>
            <h1 className="font-display mt-1 text-2xl leading-snug sm:text-3xl">{p.desc}</h1>
            <p className="mt-2 text-muted">
              {p.province !== p.region && `${p.province} · `}
              {p.region} · {p.status}
            </p>
          </div>
          <div className="flex shrink-0 flex-wrap items-center gap-4 md:flex-col md:items-end">
            <RiskStamp score={p.risk} size="lg" />
            <AnomalyBadge flagged={p.isAnomaly} size="lg" />
          </div>
        </div>

        <div className="mt-6">
          <div className="flex justify-between text-xs text-muted">
            <span>Progress</span>
            <span className="tabular">{fmtPct(p.progress)}</span>
          </div>
          <div
            className="mt-1 h-2 rounded-full bg-[var(--track)]"
            role="progressbar"
            aria-valuenow={p.progress ?? 0}
            aria-valuemin={0}
            aria-valuemax={100}
            aria-label="Progress"
          >
            <div className="h-full rounded-full bg-[var(--bar)]" style={{ width: `${Math.min(100, Math.max(0, p.progress ?? 0))}%` }} />
          </div>
        </div>
      </div>

      <div className="mt-6 grid grid-cols-2 gap-3 lg:grid-cols-5">
        <StatTile label="Status" value={p.status} />
        <StatTile label="Budget" value={fmtPesoCompact(p.budget)} hint={fmtPeso(p.budget)} />
        <StatTile label="Risk score" value={fmtPct(p.risk)} tone={level ?? "neutral"} hint={level ? `${level} risk` : undefined} />
        <StatTile label="P(not completed)" value={fmtRatio(p.probNotCompleted)} hint={`P(completed) ${fmtRatio(p.probNotCompleted != null ? 1 - p.probNotCompleted : null)}`} />
        <StatTile
          label="Anomaly score"
          value={fmtScore(p.anomaly)}
          hint={p.isAnomaly ? "Above the flag line" : "Below the flag line"}
          title="Higher = more unusual. Projects above 0 are flagged."
        />
      </div>

      <div className="mt-6 grid gap-6 lg:grid-cols-5">
        <Section tab="Particulars" className="lg:col-span-3">
          <dl className="divide-y divide-dashed divide-line text-sm">
            {details.map(([k, v]) => (
              <div key={k} className="grid gap-1 py-2.5 sm:grid-cols-3 sm:gap-4">
                <dt className="font-medium text-muted">{k}</dt>
                <dd className="break-words sm:col-span-2">{v}</dd>
              </div>
            ))}
          </dl>
        </Section>
        <Section tab="Scene of the project" className="lg:col-span-2" note="Plotted from the coordinates on file.">
          <CaseMapLazy points={toPoints([p])} height={420} />
        </Section>
      </div>
    </>
  );
}
