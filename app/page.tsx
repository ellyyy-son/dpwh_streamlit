import Link from "next/link";
import type { ReactNode } from "react";
import { BuildingIcon, FingerprintIcon, FolderIcon, PinIcon } from "@/components/icons";
import { GroupTable, PageHeader, ProjectTable, RiskMixBar, Section, StatTile } from "@/components/ui";
import { getDataset, groupBy, summarize, topAnomalies } from "@/lib/data";
import { fmtCompact, fmtInt, fmtPct, fmtPesoCompact, fmtRatio, qs } from "@/lib/format";

const DESKS: { href: string; title: string; blurb: string; icon: ReactNode }[] = [
  {
    href: "/check",
    title: "Background Check",
    blurb: "Describe a project and the anomaly model tells you whether it fits in with the others or sticks out.",
    icon: <FingerprintIcon width={26} height={26} />,
  },
  {
    href: "/projects",
    title: "Case Files",
    blurb: "Open the full file on a single contract: budget, timeline, risk, anomaly score and where it sits on the map.",
    icon: <FolderIcon width={26} height={26} />,
  },
  {
    href: "/regions",
    title: "Precinct Reports",
    blurb: "Look at a region by province, category and contractor, and see where its riskiest projects are.",
    icon: <PinIcon width={26} height={26} />,
  },
  {
    href: "/contractors",
    title: "Contractor Dossiers",
    blurb: "Every project tied to a contractor, including joint ventures, with completion rates and risk.",
    icon: <BuildingIcon width={26} height={26} />,
  },
];

export default function Home() {
  const { projects } = getDataset();
  const s = summarize(projects);
  const regions = groupBy(projects, (p) => p.region);
  const unusual = topAnomalies(projects, 5);

  return (
    <>
      <PageHeader kicker="Briefing room" title="Every peso leaves a paper trail.">
        <p>
          This bureau keeps files on <strong className="text-ink">{fmtInt(s.count)}</strong> DPWH infrastructure
          projects. Each one gets a <em>risk score</em> (how likely the model thinks it is to go unfinished) and an{" "}
          <em>anomaly check</em> (whether its numbers look unusual next to everything else). Pick a desk below to start
          digging.
        </p>
      </PageHeader>

      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <StatTile label="Projects on file" value={fmtCompact(s.count)} hint={`${fmtRatio(s.completionRate)} completed`} title={fmtInt(s.count)} />
        <StatTile label="Total budget" value={fmtPesoCompact(s.budget)} hint="Across all regions" />
        <StatTile label="Flagged as unusual" value={fmtInt(s.anomalies)} hint={`${fmtRatio(s.anomalies / s.count)} of projects`} />
        <StatTile label="High risk" value={fmtInt(s.riskMix.High)} tone="High" hint={`Average risk score ${fmtPct(s.avgRisk)}`} />
      </div>

      <Section className="mt-4" title="Risk mix, nationwide" note="Risk score bands: low under 30, medium 30–59, high 60 and up.">
        <RiskMixBar mix={s.riskMix} />
      </Section>

      <h2 className="font-display mb-1 mt-12 text-2xl">Pick a desk</h2>
      <p className="mb-2 text-muted">Four ways into the files.</p>
      <div className="grid gap-x-4 gap-y-2 sm:grid-cols-2">
        {DESKS.map((d) => (
          <Link key={d.href} href={d.href} className="group block text-ink no-underline">
            <div className="folder clip h-full p-5 transition-transform group-hover:-translate-y-0.5">
              <span className="folder-tab">{d.title}</span>
              <div className="flex gap-4">
                <span className="mt-0.5 shrink-0 text-stamp">{d.icon}</span>
                <div>
                  <p className="font-display text-lg">{d.title}</p>
                  <p className="mt-1 text-sm text-muted">{d.blurb}</p>
                  <p className="mt-3 text-sm font-medium text-link group-hover:underline">Open the drawer →</p>
                </div>
              </div>
            </div>
          </Link>
        ))}
      </div>

      <div className="mt-12 grid gap-6 2xl:grid-cols-5">
        <Section
          tab="Most unusual files"
          className="2xl:col-span-3"
          title="The projects the anomaly model found strangest"
          note="Anomaly score: higher means more unusual. Unusual isn't the same as wrong. These are just the first places to look."
        >
          <ProjectTable rows={unusual} columns={["region"]} />
        </Section>
        <Section tab="By precinct" className="2xl:col-span-2" title="Regions at a glance">
          <GroupTable rows={regions} label="Region" showBudget={false} hrefFor={(r) => `/regions${qs({ region: r })}`} />
        </Section>
      </div>

      <Section tab="How to read the evidence" className="mt-12">
        <dl className="grid gap-6 text-sm md:grid-cols-3">
          <div>
            <dt className="font-display text-base">Risk score (0–100)</dt>
            <dd className="mt-1 text-muted">
              The model&apos;s estimate of how likely a project is to go unfinished, times 100. Under 30 is low, 30–59
              medium, 60 and up high.
            </dd>
          </div>
          <div>
            <dt className="font-display text-base">Anomaly flag</dt>
            <dd className="mt-1 text-muted">
              An Isolation Forest compares each project&apos;s budget, progress, location, duration, region and category
              against all the others. About 5% get flagged for standing out.
            </dd>
          </div>
          <div>
            <dt className="font-display text-base">A lead, not a verdict</dt>
            <dd className="mt-1 text-muted">
              Plenty of flagged projects have perfectly good explanations: an unusually big bridge, a remote site, a
              late data entry. Use these flags to decide where to look, not to reach conclusions.
            </dd>
          </div>
        </dl>
      </Section>
    </>
  );
}
