import type { Metadata } from "next";
import Link from "next/link";
import { cacheLife } from "next/cache";
import { notFound } from "next/navigation";
import type { ReactNode } from "react";
import { Suspense } from "react";
import { BackToDrawer } from "@/components/BackToDrawer";
import { CaseMapLazy } from "@/components/CaseMapLazy";
import { Lineup } from "@/components/Lineup";
import { AnomalyBadge, Loading, RiskStamp, Section, StatTile } from "@/components/ui";
import { getDataset, riskLevel, topRisk } from "@/lib/data";
import { getDistribution } from "@/lib/distributions";
import { fmtDate, fmtInt, fmtPct, fmtPeso, fmtPesoCompact, qs, yesNo } from "@/lib/format";
import { toPoints } from "@/lib/points";

export async function generateMetadata({ params }: PageProps<"/projects/[id]">): Promise<Metadata> {
  const { id } = await params;
  const p = getDataset().byId.get(decodeURIComponent(id));
  if (!p) return { title: "Case not found" };

  const level = riskLevel(p.risk);
  const title = `${p.desc.length > 70 ? `${p.desc.slice(0, 69).trimEnd()}…` : p.desc} (${p.id})`;
  const description = [
    `${p.province !== p.region ? `${p.province}, ` : ""}${p.region} · ${p.status}.`,
    p.risk != null ? `Risk score ${p.risk.toFixed(1)}/100${level ? ` (${level.toLowerCase()})` : ""}.` : "",
    p.isAnomaly ? "Flagged as unusual by the anomaly model." : "Not flagged by the anomaly model.",
    p.budget != null ? `Budget ${fmtPesoCompact(p.budget)}.` : "",
  ]
    .filter(Boolean)
    .join(" ");

  return {
    title,
    description,
    alternates: { canonical: `/projects/${encodeURIComponent(p.id)}` },
    openGraph: { title, description, type: "article", url: `/projects/${encodeURIComponent(p.id)}` },
    twitter: { card: "summary_large_image", title, description },
  };
}

/**
 * Case pages depend only on their id, so each one is rendered once and then
 * served from the cache (ISR). The riskiest cases are prerendered at build;
 * the rest are rendered on first visit.
 */
export function generateStaticParams() {
  return topRisk(getDataset().projects, 20).map((p) => ({ id: p.id }));
}

export default function CaseFilePage({ params }: PageProps<"/projects/[id]">) {
  return (
    <Suspense fallback={<Loading message="Dusting the file for fingerprints…" />}>
      <CaseFile params={params} />
    </Suspense>
  );
}

async function CaseFile({ params }: { params: PageProps<"/projects/[id]">["params"] }) {
  const { id } = await params;
  const key = decodeURIComponent(id);
  if (!getDataset().byId.has(key)) notFound();
  return <CaseFileBody id={key} />;
}

/** Rendered once per case and cached; the data only changes on redeploy. */
async function CaseFileBody({ id }: { id: string }) {
  "use cache";
  cacheLife("max");
  const p = getDataset().byId.get(id)!;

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
      <BackToDrawer />

      <header className="mt-6">
        <p className="kicker mb-2">
          Case file <span className="font-mono font-medium">{p.id}</span>
        </p>
        <h1 className="font-display max-w-5xl text-4xl sm:text-[3.25rem]">{p.desc}</h1>
        <div className="mt-4 flex flex-wrap items-center gap-x-4 gap-y-2 text-muted">
          <span>
            {p.province !== p.region && `${p.province} · `}
            {p.region} · {p.status}
          </span>
          <RiskStamp score={p.risk} size="lg" />
          <AnomalyBadge flagged={p.isAnomaly} size="lg" />
        </div>
        <div className="mt-6 max-w-xl">
          <div className="flex justify-between text-sm">
            <span className="font-semibold">Progress</span>
            <span className="tabular text-muted">{fmtPct(p.progress)}</span>
          </div>
          <div
            className="mt-1.5 h-2.5 bg-(--track)"
            role="progressbar"
            aria-valuenow={p.progress ?? 0}
            aria-valuemin={0}
            aria-valuemax={100}
            aria-label="Progress"
          >
            <div className="h-full bg-(--bar)" style={{ width: `${Math.min(100, Math.max(0, p.progress ?? 0))}%` }} />
          </div>
        </div>
      </header>

      <div className="mt-10 grid grid-cols-2 gap-x-8 gap-y-8 lg:grid-cols-4">
        <StatTile label="Status" value={p.status} />
        <StatTile label="Budget" value={fmtPesoCompact(p.budget)} hint={fmtPeso(p.budget)} />
        <div className="col-span-2 min-w-0 border-t border-ink pt-2.5 lg:col-span-1">
          <Lineup
            title="Risk score"
            dist={getDistribution("risk")}
            value={p.risk}
            format={(v) => v.toFixed(1)}
            markers={[{ at: 60, label: "High risk" }]}
            higherLabel="riskier"
          />
        </div>
        <div className="col-span-2 min-w-0 border-t border-ink pt-2.5 lg:col-span-1">
          <Lineup
            title="Anomaly score"
            dist={getDistribution("anomaly")}
            value={p.anomaly}
            format={(v) => v.toFixed(3)}
            markers={[{ at: 0, label: "Flag line" }]}
            higherLabel="more unusual"
          />
        </div>
      </div>

      <div className="mt-14 grid gap-x-10 gap-y-14 lg:grid-cols-5">
        <Section tab="Exhibit A" title="Particulars" className="lg:col-span-3">
          <dl className="text-sm">
            {details.map(([k, v]) => (
              <div key={k} className="grid gap-1 border-b border-line py-2.5 sm:grid-cols-3 sm:gap-4">
                <dt className="font-semibold">{k}</dt>
                <dd className="break-words text-muted sm:col-span-2">{v}</dd>
              </div>
            ))}
          </dl>
        </Section>
        <Section tab="Exhibit B" title="Scene of the project" className="lg:col-span-2" note="Plotted from the coordinates on file.">
          <CaseMapLazy points={toPoints([p])} height={420} />
        </Section>
      </div>
    </>
  );
}
