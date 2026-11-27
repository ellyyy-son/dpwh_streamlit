import Link from "next/link";
import type { ReactNode } from "react";
import { DotMap } from "@/components/DotMap";
import { BuildingIcon, FingerprintIcon, FolderIcon, PinIcon } from "@/components/icons";
import { GroupTable, ProjectTable, RiskMixBar, Section, StatTile } from "@/components/ui";
import { getDataset, groupBy, summarize, topAnomalies } from "@/lib/data";
import { fmtCompact, fmtInt, fmtPesoCompact, fmtRatio, fmtRisk, qs } from "@/lib/format";

const DESKS: { href: string; title: string; blurb: string; icon: ReactNode }[] = [
  {
    href: "/check",
    title: "Background Check",
    blurb: "Describe a project and see whether it blends in with the others or stands out.",
    icon: <FingerprintIcon width={20} height={20} />,
  },
  {
    href: "/projects",
    title: "Case Files",
    blurb: "The full record on a single contract: budget, timeline, risk, anomaly score and map.",
    icon: <FolderIcon width={20} height={20} />,
  },
  {
    href: "/regions",
    title: "Precinct Reports",
    blurb: "A region by province, category and contractor, and where its riskiest projects are.",
    icon: <PinIcon width={20} height={20} />,
  },
  {
    href: "/contractors",
    title: "Contractor Dossiers",
    blurb: "Every project tied to a contractor, joint ventures included, with completion and risk.",
    icon: <BuildingIcon width={20} height={20} />,
  },
];

export default function Home() {
  const { projects } = getDataset();
  const s = summarize(projects);
  const regions = groupBy(projects, (p) => p.region);
  const unusual = topAnomalies(projects, 5);

  return (
    <>
      <section className="grid items-start gap-x-14 gap-y-12 lg:grid-cols-[minmax(0,1fr)_minmax(0,360px)]">
        <div>
          <p className="kicker mb-3">The Bureau</p>
          <h1 className="font-display text-5xl sm:text-[4.5rem]">
            {fmtInt(s.anomalies)} DPWH projects don&apos;t fit the pattern.
          </h1>
          <p className="mt-5 max-w-2xl text-lg leading-relaxed text-muted">
            We ran all {fmtInt(s.count)} infrastructure projects on file through two models. One estimates how likely
            each project is to go unfinished. The other flags projects whose numbers look unusual next to everything
            else. A flag only means a project stands out. It doesn&apos;t mean anything is{" "}
            <span className="redact" tabIndex={0} title="A flag is a lead, not a verdict">
              wrong
            </span>
            .
          </p>
          <div className="mt-7 flex flex-wrap gap-3">
            <Link href="/projects" className="btn">
              Open the case files
            </Link>
            <Link href="/check" className="btn btn-ghost">
              Run a background check
            </Link>
          </div>

          <div className="mt-12 grid grid-cols-2 gap-x-8 gap-y-8">
            <StatTile label="Projects on file" value={fmtCompact(s.count)} hint={`${fmtRatio(s.completionRate)} completed`} title={fmtInt(s.count)} />
            <StatTile label="Total budget" value={fmtPesoCompact(s.budget)} hint="Across all regions" />
            <StatTile label="Flagged as unusual" value={fmtInt(s.anomalies)} hint={`${fmtRatio(s.anomalies / s.count)} of projects`} />
            <StatTile label="High risk" value={fmtInt(s.riskMix.High)} tone="High" hint={`Average risk score ${fmtRisk(s.avgRisk)} / 100`} />
          </div>
        </div>

        <div className="mx-auto w-full max-w-[360px]">
          <p className="kicker mb-1">Where the flags are</p>
          <DotMap total={s.count} />
        </div>
      </section>

      <Section className="mt-14" tab="Risk mix, nationwide" note="Risk score bands: low under 30, medium 30–59, high 60 and up.">
        <RiskMixBar mix={s.riskMix} />
      </Section>

      <Section className="mt-14" tab="The desks" title="Four ways into the files">
        <div className="grid gap-x-8 gap-y-8 sm:grid-cols-2 lg:grid-cols-4">
          {DESKS.map((d) => (
            <Link key={d.href} href={d.href} className="group block border-t border-line-strong pt-4 no-underline">
              <span className="flex items-center gap-2 text-accent-ink">{d.icon}</span>
              <p className="font-display mt-3 text-2xl group-hover:underline group-hover:decoration-2 group-hover:underline-offset-4">
                {d.title}
              </p>
              <p className="mt-1.5 text-sm leading-relaxed text-muted">{d.blurb}</p>
            </Link>
          ))}
        </div>
      </Section>

      <div className="mt-14 grid gap-x-10 gap-y-14 2xl:grid-cols-5">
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

      <Section className="mt-14" tab="How to read the evidence">
        <dl className="grid gap-8 text-sm md:grid-cols-3">
          <div>
            <dt className="font-display text-xl">Risk score</dt>
            <dd className="mt-1.5 leading-relaxed text-muted">
              The model&apos;s estimate of how likely a project is to go unfinished, on a 0–100 scale. Under 30 is low,
              30–59 medium, 60 and up high.
            </dd>
          </div>
          <div>
            <dt className="font-display text-xl">Anomaly flag</dt>
            <dd className="mt-1.5 leading-relaxed text-muted">
              An Isolation Forest compares each project&apos;s budget, progress, location, duration, region and category
              against all the others. About 5% get flagged for standing out.
            </dd>
          </div>
          <div>
            <dt className="font-display text-xl">A lead, not a verdict</dt>
            <dd className="mt-1.5 leading-relaxed text-muted">
              Plenty of flagged projects have perfectly good explanations: an unusually big bridge, a remote site, a
              late data entry. Use these flags to decide where to look, not to reach conclusions.
            </dd>
          </div>
        </dl>
      </Section>
    </>
  );
}
