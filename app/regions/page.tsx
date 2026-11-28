import type { Metadata } from "next";
import { cacheLife } from "next/cache";
import { Suspense } from "react";
import { FilterBar } from "@/components/FilterBar";
import { Report } from "@/components/Report";
import { GroupTable, Loading, PageHeader, Section } from "@/components/ui";
import { applyFilters, filterOptions, getDataset, groupBy, param } from "@/lib/data";
import { qs } from "@/lib/format";

export const metadata: Metadata = { title: "Precinct Reports" };

export default function RegionsPage({ searchParams }: PageProps<"/regions">) {
  return (
    <Suspense fallback={<Loading message="Cross-referencing the ledgers…" />}>
      <Precinct searchParams={searchParams} />
    </Suspense>
  );
}

async function Precinct({ searchParams }: { searchParams: PageProps<"/regions">["searchParams"] }) {
  const sp = await searchParams;
  return (
    <PrecinctBody region={param(sp.region)} province={param(sp.province)} status={param(sp.status)} page={param(sp.page)} />
  );
}

type Args = { region?: string; province?: string; status?: string; page?: string };

/** Cached per filter combination; the data only changes on redeploy. */
async function PrecinctBody({ region: regionParam, province, status, page }: Args) {
  "use cache";
  cacheLife("max");
  const filters = { region: regionParam, province, status };
  const { projects } = getDataset();
  const opts = filterOptions(projects, filters);
  const region = filters.region && opts.regions.includes(filters.region) ? filters.region : undefined;

  return (
    <>
      <PageHeader kicker="Precinct report" title={region ?? "Pick a precinct."}>
        <p>
          {region
            ? "Everything on file for this region, broken down by province, category and contractor."
            : "Choose a region to see its projects, where risk concentrates, and which projects the anomaly model flagged."}
        </p>
      </PageHeader>

      <div className="space-y-14">
        <Section tab="Filters">
          <FilterBar
            basePath="/regions"
            fields={[
              { name: "region", label: "Region", options: opts.regions, value: region },
              ...(region
                ? [
                    { name: "province", label: "Province / DEO", options: opts.provinces, value: filters.province, allLabel: "All provinces" },
                    { name: "status", label: "Status", options: opts.statuses, value: filters.status, allLabel: "All statuses" },
                  ]
                : []),
            ]}
          />
        </Section>

        {region ? (
          <Report
            projects={applyFilters(projects, { ...filters, region })}
            basePath="/regions"
            baseParams={{}}
            filters={{ ...filters, region }}
            page={page}
            breakdowns={["category", "province", "contractor"]}
            projectColumns={["province", "contractor", "status"]}
            exportParams={{ ...filters, region }}
            noun="the region's projects"
          />
        ) : (
          <Section tab="All precincts" title="Every region at a glance" note="Select one above, or click a name.">
            <GroupTable rows={groupBy(projects, (p) => p.region)} label="Region" hrefFor={(r) => `/regions${qs({ region: r })}`} />
          </Section>
        )}
      </div>
    </>
  );
}
