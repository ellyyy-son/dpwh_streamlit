"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { Suspense, useEffect, useRef } from "react";

export const NAV = [
  { href: "/", label: "The Bureau" },
  { href: "/check", label: "Background Check" },
  { href: "/projects", label: "Case Files" },
  { href: "/regions", label: "Precinct Reports" },
  { href: "/contractors", label: "Contractor Dossiers" },
];

function Tabs({ pathname }: { pathname: string | null }) {
  return (
    <nav aria-label="Sections" className="overflow-x-auto">
      <ul className="flex min-w-max gap-1 rounded-full border border-line bg-surface p-1">
        {NAV.map((item) => {
          const active =
            pathname != null && (item.href === "/" ? pathname === "/" : pathname.startsWith(item.href));
          return (
            <li key={item.href}>
              <Link
                href={item.href}
                aria-current={active ? "page" : undefined}
                className={`block rounded-full px-3.5 py-1.5 text-sm no-underline transition-colors ${
                  active ? "bg-ink font-medium text-bg" : "text-muted hover:bg-surface-2 hover:text-ink"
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
  const pathname = usePathname();
  const ref = useRef<HTMLDivElement>(null);
  // on narrow screens the nav scrolls sideways; keep the current section visible
  useEffect(() => {
    const nav = ref.current?.querySelector("nav");
    const active = ref.current?.querySelector<HTMLElement>('[aria-current="page"]');
    if (nav && active && nav.scrollWidth > nav.clientWidth) {
      nav.scrollTo({ left: active.offsetLeft - (nav.clientWidth - active.offsetWidth) / 2 });
    }
  }, [pathname]);
  return (
    <div ref={ref} className="contents">
      <Tabs pathname={pathname} />
    </div>
  );
}

export function Nav() {
  return (
    <Suspense fallback={<Tabs pathname={null} />}>
      <ActiveTabs />
    </Suspense>
  );
}
