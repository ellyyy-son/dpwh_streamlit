import type { Metadata } from "next";
import { cacheLife } from "next/cache";
import { Suspense } from "react";
import { FilterBar } from "@/components/FilterBar";
import { SearchBox } from "@/components/SearchBox";
import { Loading, PageHeader, ProjectTable, Section, StatTile } from "@/components/ui";
import { applyFilters, filterOptions, getDataset, param, summarize, topAnomalies, topRisk } from "@/lib/data";
import { fmtInt, fmtPesoCompact } from "@/lib/format";

export const metadata: Metadata = { title: "Case Files" };

export default function ProjectsPage({ searchParams }: PageProps<"/projects">) {
  return (
    <>
      <PageHeader kicker="Case files" title="Pull a file from the cabinet.">
        <p>
          Narrow the drawer by region, province or status, then search by contract ID or description. Open any file
          for the full record.
        </p>
      </PageHeader>
      <Suspense fallback={<Loading message="Pulling files from the cabinet…" />}>
        <Drawer searchParams={searchParams} />
      </Suspense>
    </>
  );
}

async function Drawer({ searchParams }: { searchParams: PageProps<"/projects">["searchParams"] }) {
  const sp = await searchParams;
  return <DrawerBody region={param(sp.region)} province={param(sp.province)} status={param(sp.status)} />;
}

/** Cached per filter combination; the data only changes on redeploy. */
async function DrawerBody({ region, province, status }: { region?: string; province?: string; status?: string }) {
  "use cache";
  cacheLife("max");
  const filters = { region, province, status };
  const { projects } = getDataset();
  const opts = filterOptions(projects, filters);
  const pool = applyFilters(projects, filters);
  const s = summarize(pool);

  return (
    <div className="space-y-14">
      <Section tab="Search the drawer">
        <FilterBar
          basePath="/projects"
          fields={[
            { name: "region", label: "Region", options: opts.regions, value: filters.region, allLabel: "All regions" },
            { name: "province", label: "Province / DEO", options: opts.provinces, value: filters.province, allLabel: "All provinces" },
            { name: "status", label: "Status", options: opts.statuses, value: filters.status, allLabel: "All statuses" },
          ]}
        />
        <SearchBox
          endpoint="/api/search/projects"
          params={filters}
          label={`Find a contract (${fmtInt(pool.length)} in this drawer)`}
          placeholder="Contract ID or words from the description, e.g. 23G00107 or flood control"
          showOnFocus
        />
      </Section>

      <div className="grid grid-cols-2 gap-x-8 gap-y-8 lg:grid-cols-4">
        <StatTile label="Files in drawer" value={fmtInt(s.count)} />
        <StatTile label="Combined budget" value={fmtPesoCompact(s.budget)} />
        <StatTile label="High risk" value={fmtInt(s.riskMix.High)} tone={s.riskMix.High ? "High" : "neutral"} />
        <StatTile label="Flagged as unusual" value={fmtInt(s.anomalies)} />
      </div>

      <Section
        tab="Highest-risk files"
        title="The 15 riskiest files in this drawer"
        note="Ranked by risk score, then by anomaly score."
      >
        <ProjectTable rows={topRisk(pool, 15)} columns={["province", "status"]} />
      </Section>

      <Section tab="Most unusual files" title="The 15 most unusual files in this drawer" note="Flagged by the anomaly model, ranked by anomaly score.">
        <ProjectTable rows={topAnomalies(pool, 15)} columns={["province", "status"]} />
      </Section>
    </div>
  );
}
