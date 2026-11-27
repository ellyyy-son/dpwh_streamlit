import Link from "next/link";
import type { ReactNode } from "react";
import { BuildingIcon, FingerprintIcon, FolderIcon, PinIcon } from "@/components/icons";
import { GroupTable, ProjectTable, RiskMixBar, Section, StatTile } from "@/components/ui";
import { getDataset, groupBy, summarize, topAnomalies } from "@/lib/data";
import { fmtCompact, fmtInt, fmtPct, fmtPesoCompact, fmtRatio, qs } from "@/lib/format";

const DESKS: { href: string; no: string; title: string; blurb: string; icon: ReactNode }[] = [
  {
    href: "/check",
    no: "01",
    title: "Background Check",
    blurb: "Describe a project and see whether it blends in with the others or stands out.",
    icon: <FingerprintIcon width={22} height={22} />,
  },
  {
    href: "/projects",
    no: "02",
    title: "Case Files",
    blurb: "The full record on a single contract: budget, timeline, risk, anomaly score and map.",
    icon: <FolderIcon width={22} height={22} />,
  },
  {
    href: "/regions",
    no: "03",
    title: "Precinct Reports",
    blurb: "A region by province, category and contractor, and where its riskiest projects are.",
    icon: <PinIcon width={22} height={22} />,
  },
  {
    href: "/contractors",
    no: "04",
    title: "Contractor Dossiers",
    blurb: "Every project tied to a contractor, joint ventures included, with completion and risk.",
    icon: <BuildingIcon width={22} height={22} />,
  },
];

export default function Home() {
  const { projects } = getDataset();
  const s = summarize(projects);
  const regions = groupBy(projects, (p) => p.region);
  const unusual = topAnomalies(projects, 5);

  return (
    <>
      <section className="mb-12 max-w-4xl">
        <p className="card-label mb-5!">Briefing room · {fmtInt(s.count)} files open</p>
        <h1 className="font-display text-5xl leading-[1.02] sm:text-7xl">
          Every peso leaves a <em className="text-accent-ink">paper trail</em>.
        </h1>
        <p className="mt-6 max-w-2xl text-[1.05rem] leading-relaxed text-muted">
          This bureau keeps files on {fmtInt(s.count)} DPWH infrastructure projects. Each one gets a{" "}
          <strong className="font-medium text-ink">risk score</strong> (how likely the model thinks it is to go
          unfinished) and an <strong className="font-medium text-ink">anomaly check</strong> (whether its numbers look
          unusual next to everything else). Pick a desk to start digging.
        </p>
        <div className="mt-7 flex flex-wrap gap-3">
          <Link href="/projects" className="btn no-underline">
            Open the case files
          </Link>
          <Link href="/check" className="btn btn-ghost no-underline">
            Run a background check
          </Link>
        </div>
      </section>

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <StatTile label="Projects on file" value={fmtCompact(s.count)} hint={`${fmtRatio(s.completionRate)} completed`} title={fmtInt(s.count)} />
        <StatTile label="Total budget" value={fmtPesoCompact(s.budget)} hint="Across all regions" />
        <StatTile label="Flagged as unusual" value={fmtInt(s.anomalies)} hint={`${fmtRatio(s.anomalies / s.count)} of projects`} />
        <StatTile label="High risk" value={fmtInt(s.riskMix.High)} tone="High" hint={`Average risk score ${fmtPct(s.avgRisk)}`} />
      </div>

      <Section className="mt-3" tab="Risk mix, nationwide" note="Risk score bands: low under 30, medium 30–59, high 60 and up.">
        <RiskMixBar mix={s.riskMix} />
      </Section>

      <div className="mb-5 mt-16 flex items-end justify-between gap-4">
        <div>
          <p className="card-label">The desks</p>
          <h2 className="font-display text-4xl">Four ways into the files</h2>
        </div>
      </div>
      <div className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
        {DESKS.map((d) => (
          <Link
            key={d.href}
            href={d.href}
            className="card group flex flex-col p-5 no-underline transition-[border-color,transform] hover:-translate-y-0.5 hover:border-line-strong"
          >
            <div className="flex items-center justify-between">
              <span className="grid size-11 place-items-center rounded-xl border border-line bg-surface-2 text-ink transition-colors group-hover:border-accent group-hover:bg-accent group-hover:text-[#131518]">
                {d.icon}
              </span>
              <span className="label-mono">No. {d.no}</span>
            </div>
            <p className="font-display mt-6 text-2xl">{d.title}</p>
            <p className="mt-1.5 flex-1 text-sm leading-relaxed text-muted">{d.blurb}</p>
            <p className="label-mono mt-5 text-ink!">
              Open <span className="inline-block transition-transform group-hover:translate-x-1">→</span>
            </p>
          </Link>
        ))}
      </div>

      <div className="mt-16 grid gap-3 2xl:grid-cols-5">
        <Section
          tab="Most unusual files"
          className="2xl:col-span-3"
          title="What the anomaly model found strangest"
          note="Higher anomaly score means more unusual. Unusual isn't the same as wrong. These are just the first places to look."
        >
          <ProjectTable rows={unusual} columns={["region"]} />
        </Section>
        <Section tab="By precinct" className="2xl:col-span-2" title="Regions at a glance">
          <GroupTable rows={regions} label="Region" showBudget={false} hrefFor={(r) => `/regions${qs({ region: r })}`} />
        </Section>
      </div>

      <Section tab="How to read the evidence" className="mt-3">
        <dl className="grid gap-8 text-sm md:grid-cols-3">
          <div>
            <dt className="font-display text-2xl">Risk score</dt>
            <dd className="mt-2 leading-relaxed text-muted">
              The model&apos;s estimate of how likely a project is to go unfinished, on a 0–100 scale. Under 30 is low,
              30–59 medium, 60 and up high.
            </dd>
          </div>
          <div>
            <dt className="font-display text-2xl">Anomaly flag</dt>
            <dd className="mt-2 leading-relaxed text-muted">
              An Isolation Forest compares each project&apos;s budget, progress, location, duration, region and category
              against all the others. About 5% get flagged for standing out.
            </dd>
          </div>
          <div>
            <dt className="font-display text-2xl">
              A lead, <em>not a verdict</em>
            </dt>
            <dd className="mt-2 leading-relaxed text-muted">
              Plenty of flagged projects have perfectly good explanations: an unusually big bridge, a remote site, a
              late data entry. Use these flags to decide where to look, not to reach conclusions.
            </dd>
          </div>
        </dl>
      </Section>
    </>
  );
}
