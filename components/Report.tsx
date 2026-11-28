import type { ReactNode } from "react";
import { CaseMapLazy } from "./CaseMapLazy";
import { DownloadIcon } from "./icons";
import { Empty, GroupTable, Pagination, ProjectTable, RiskMixBar, Section, StatTile } from "./ui";
import {
  type Filters,
  type Project,
  groupBy,
  paginate,
  PAGE_SIZE,
  riskLevel,
  sortedByRisk,
  summarize,
  topAnomalies,
  topRisk,
} from "@/lib/data";
import { fmtInt, fmtPct, fmtPesoCompact, fmtRatio, fmtRisk, qs } from "@/lib/format";
import { toPoints } from "@/lib/points";

type Breakdown = "region" | "province" | "contractor" | "category";

/**
 * Shared body of the precinct (region) and contractor reports: headline figures,
 * breakdown tables, high-risk + anomalous projects with maps, and the full list.
 */
export function Report({
  projects,
  basePath,
  baseParams,
  filters,
  page,
  breakdowns,
  projectColumns,
  highRiskMin,
  exportParams,
  noun,
}: {
  projects: Project[];
  basePath: string;
  /** params that identify the report (e.g. contractor name) */
  baseParams: Record<string, string | undefined>;
  filters: Filters;
  page?: string;
  breakdowns: Breakdown[];
  projectColumns: ("region" | "province" | "contractor" | "status")[];
  /** only list projects at or above this risk score as "high risk" */
  highRiskMin?: number;
  exportParams: Record<string, string | undefined>;
  noun: string;
}) {
  if (!projects.length) {
    return (
      <div className="ruled">
        <Empty>No projects match these filters. Try widening the search.</Empty>
      </div>
    );
  }

  const s = summarize(projects);
  const level = riskLevel(s.avgRisk);
  const highRisk = topRisk(projects, 20, highRiskMin);
  const anomalies = topAnomalies(projects, 20);
  const all = paginate(sortedByRisk(projects, `${basePath}${qs({ ...baseParams, ...filters })}`), page);
  const params = { ...baseParams, ...filters };
  // sections are labelled Exhibit A, B, C… in page order
  const exhibit = (i: number) => `Exhibit ${String.fromCharCode(65 + i)}`;
  const n = breakdowns.length;

  const breakdownDefs: Record<Breakdown, { title: string; label: string; rows: () => ReturnType<typeof groupBy>; href?: (k: string) => string; note?: string }> = {
    region: {
      title: "By region",
      label: "Region",
      rows: () => groupBy(projects, (p) => p.region),
      href: (k) => `/regions${qs({ region: k })}`,
    },
    province: { title: "By province / district office", label: "Province / DEO", rows: () => groupBy(projects, (p) => p.province) },
    category: { title: "By category", label: "Category", rows: () => groupBy(projects, (p) => p.group) },
    contractor: {
      title: "Top 15 contractors",
      label: "Contractor",
      rows: () => groupBy(projects, (p) => p.contractors).slice(0, 15),
      href: (k) => `/contractors${qs({ name: k })}`,
      note: "Joint-venture projects count toward each partner.",
    },
  };

  return (
    <div className="space-y-14">
      <div className="grid grid-cols-2 gap-x-8 gap-y-8 lg:grid-cols-4">
        <StatTile label="Total projects" value={fmtInt(s.count)} />
        <StatTile label="Total budget" value={fmtPesoCompact(s.budget)} />
        <StatTile label="Average progress" value={fmtPct(s.avgProgress)} />
        <StatTile
          label="Completion rate"
          value={fmtRatio(s.completionRate)}
          tone={s.completionRate != null && s.completionRate < 0.7 ? "Medium" : "neutral"}
          hint={s.completionRate != null && s.completionRate < 0.7 ? "Below 70%" : undefined}
        />
        <StatTile label="Average risk score" value={fmtRisk(s.avgRisk)} tone={level ?? "neutral"} hint={level ? `${level} risk on average, out of 100` : undefined} />
        <StatTile label="Flagged as unusual" value={fmtInt(s.anomalies)} hint={`${fmtRatio(s.anomalies / s.count)} of ${noun}`} />
        <div className="col-span-2 min-w-0 border-t border-ink pt-2.5">
          <p className="mb-3 text-sm text-muted">Risk mix</p>
          <RiskMixBar mix={s.riskMix} />
        </div>
      </div>

      <div className="grid gap-x-10 gap-y-14 xl:grid-cols-2">
        {breakdowns.map((b, i) => {
          const d = breakdownDefs[b];
          const lastOdd = breakdowns.length % 2 === 1 && i === breakdowns.length - 1;
          return (
            <Section key={b} tab={exhibit(i)} title={d.title} note={d.note} className={lastOdd ? "xl:col-span-2" : ""}>
              <GroupTable rows={d.rows()} label={d.label} hrefFor={d.href} />
            </Section>
          );
        })}
      </div>

      <MapSection
        tab={`${exhibit(n)} · High-risk projects`}
        title={highRiskMin != null ? `Projects with a risk score of ${highRiskMin} or more` : "The 20 highest-risk projects"}
        note="Ranked by risk score, then anomaly score. Showing up to 20."
        projects={highRisk}
        columns={projectColumns}
        empty="No high-risk projects here."
      />

      <MapSection
        tab={`${exhibit(n + 1)} · Unusual projects`}
        title="Projects the anomaly model flagged"
        note="Ranked by anomaly score. Showing up to 20. Red rings on the map mark flagged projects."
        projects={anomalies}
        columns={projectColumns}
        empty="No flagged projects here."
      />

      <Section
        id="evidence"
        tab={`${exhibit(n + 2)} · Evidence locker`}
        title={`All ${fmtInt(s.count)} projects`}
        note="Sorted by risk score."
      >
        <div className="mb-4 flex justify-end">
          <a className="btn btn-ghost min-h-9! px-3! text-sm" href={`/api/export${qs(exportParams)}`} download rel="nofollow">
            <DownloadIcon width={16} height={16} /> Download CSV
          </a>
        </div>
        <ProjectTable rows={all.rows} columns={projectColumns} startIndex={(all.page - 1) * PAGE_SIZE + 1} />
        <Pagination
          page={all.page}
          pages={all.pages}
          total={s.count}
          hrefFor={(n) => `${basePath}${qs({ ...params, page: n > 1 ? n : undefined })}#evidence`}
        />
      </Section>
    </div>
  );
}

function MapSection({
  tab,
  title,
  note,
  projects,
  columns,
  empty,
}: {
  tab: string;
  title: string;
  note: ReactNode;
  projects: Project[];
  columns: ("region" | "province" | "contractor" | "status")[];
  empty: string;
}) {
  return (
    <Section tab={tab} title={title} note={note}>
      {projects.length ? (
        <div className="grid gap-6 2xl:grid-cols-5">
          <div className="2xl:col-span-3">
            <ProjectTable rows={projects} columns={columns} />
          </div>
          <div className="2xl:col-span-2">
            <CaseMapLazy points={toPoints(projects)} />
          </div>
        </div>
      ) : (
        <Empty compact title="Nothing to report.">
          {empty}
        </Empty>
      )}
    </Section>
  );
}

