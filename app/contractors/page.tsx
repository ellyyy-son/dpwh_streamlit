import type { Metadata } from "next";
import Link from "next/link";
import { cacheLife } from "next/cache";
import { Suspense } from "react";
import { FilterBar } from "@/components/FilterBar";
import { Report } from "@/components/Report";
import { SearchBox } from "@/components/SearchBox";
import { Empty, Loading, PageHeader, Section, TableWrap } from "@/components/ui";
import { applyFilters, filterOptions, getDataset, groupBy, param, riskLevel } from "@/lib/data";
import { fmtInt, fmtPesoCompact, fmtRisk, qs } from "@/lib/format";

export const metadata: Metadata = { title: "Contractor Dossiers" };

export default function ContractorsPage({ searchParams }: PageProps<"/contractors">) {
  return (
    <Suspense fallback={<Loading message="Opening the dossier…" />}>
      <Dossier searchParams={searchParams} />
    </Suspense>
  );
}

async function Dossier({ searchParams }: { searchParams: PageProps<"/contractors">["searchParams"] }) {
  const sp = await searchParams;
  return (
    <DossierBody
      name={param(sp.name)}
      region={param(sp.region)}
      province={param(sp.province)}
      status={param(sp.status)}
      page={param(sp.page)}
    />
  );
}

type Args = { name?: string; region?: string; province?: string; status?: string; page?: string };

/** Cached per contractor + filter combination; the data only changes on redeploy. */
async function DossierBody({ name, region, province, status, page }: Args) {
  "use cache";
  cacheLife("max");
  const filters = { region, province, status };
  const ds = getDataset();
  const own = name ? ds.byContractor.get(name) : undefined;

  return (
    <>
      <PageHeader kicker="Contractor dossier" title={own ? name : "Look up a contractor."}>
        <p>
          {own
            ? `${fmtInt(own.length)} project${own.length === 1 ? "" : "s"} on file, including joint ventures this contractor is part of.`
            : "Search for a contractor by name to see every project they're tied to, how those projects are doing, and which ones stand out."}
        </p>
      </PageHeader>

      <div className="space-y-14">
        <Section tab="Search">
          <div className="grid gap-4">
            <SearchBox
              endpoint="/api/search/contractors"
              label={`Contractor (${fmtInt(ds.contractors.length)} on file)`}
              placeholder="Start typing a name, e.g. construction, builders, JV…"
              showOnFocus
            />
            {own && (
              <FilterBar
                basePath="/contractors"
                keep={{ name }}
                fields={(() => {
                  const opts = filterOptions(own, filters);
                  return [
                    { name: "region", label: "Region", options: opts.regions, value: filters.region, allLabel: "All regions" },
                    { name: "province", label: "Province / DEO", options: opts.provinces, value: filters.province, allLabel: "All provinces" },
                    { name: "status", label: "Status", options: opts.statuses, value: filters.status, allLabel: "All statuses" },
                  ];
                })()}
              />
            )}
          </div>
        </Section>

        {name && !own && (
          <div className="ruled">
            <Empty title="No dossier under that name.">
              Check the spelling, or use the search box above.
            </Empty>
          </div>
        )}

        {own ? (
          <Report
            projects={applyFilters(own, filters)}
            basePath="/contractors"
            baseParams={{ name }}
            filters={filters}
            page={page}
            breakdowns={["region", "category"]}
            projectColumns={["region", "province", "status"]}
            highRiskMin={60}
            exportParams={{ contractor: name, ...filters }}
            noun="their projects"
          />
        ) : (
          !name && <BusiestContractors />
        )}
      </div>
    </>
  );
}

function BusiestContractors() {
  const { projects } = getDataset();
  const rows = groupBy(projects, (p) => p.contractors).slice(0, 25);
  return (
    <Section tab="Busiest contractors" title="The 25 contractors with the most projects" note="Click a name to open the dossier.">
      <TableWrap>
        <table className="data-table">
          <thead>
            <tr>
              <th>Contractor</th>
              <th className="num">Projects</th>
              <th className="num">Total budget</th>
              <th className="num">Avg risk</th>
              <th className="num">Flagged</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => {
              const lvl = riskLevel(r.avgRisk);
              return (
                <tr key={r.key}>
                  <td className="min-w-56">
                    <Link href={`/contractors${qs({ name: r.key })}`}>{r.key}</Link>
                  </td>
                  <td className="num">{fmtInt(r.count)}</td>
                  <td className="num">{fmtPesoCompact(r.budget)}</td>
                  <td className={`num ${lvl ? `text-${lvl.toLowerCase()}` : ""}`}>{fmtRisk(r.avgRisk)}</td>
                  <td className="num">{r.anomalies ? <span className="text-flag">{fmtInt(r.anomalies)}</span> : "0"}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </TableWrap>
    </Section>
  );
}
