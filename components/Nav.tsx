"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { Suspense } from "react";

export const NAV = [
  { href: "/", label: "The Bureau" },
  { href: "/check", label: "Background Check" },
  { href: "/projects", label: "Case Files" },
  { href: "/regions", label: "Precinct Reports" },
  { href: "/contractors", label: "Contractor Dossiers" },
];

function Tabs({ pathname }: { pathname: string | null }) {
  return (
    <nav aria-label="Sections" className="-mb-px overflow-x-auto">
      <ul className="flex min-w-max gap-1 px-4 sm:px-6">
        {NAV.map((item) => {
          const active =
            pathname != null && (item.href === "/" ? pathname === "/" : pathname.startsWith(item.href));
          return (
            <li key={item.href}>
              <Link
                href={item.href}
                aria-current={active ? "page" : undefined}
                className={`font-display block rounded-t-md border border-b-0 px-3 py-2 text-sm no-underline transition-colors sm:px-4 ${
                  active
                    ? "border-line-strong bg-paper text-ink"
                    : "border-transparent bg-folder/60 text-folder-ink hover:bg-folder"
                }`}
              >
                {item.label}
              </Link>
            </li>
          );
        })}
      </ul>
    </nav>
  );
}

function ActiveTabs() {
  return <Tabs pathname={usePathname()} />;
}

export function Nav() {
  return (
    <Suspense fallback={<Tabs pathname={null} />}>
      <ActiveTabs />
    </Suspense>
  );
}
