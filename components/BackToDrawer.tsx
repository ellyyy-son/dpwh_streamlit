"use client";

import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { Suspense } from "react";

const className = "text-sm font-semibold no-underline hover:underline";

/**
 * "Back to the drawer", keeping the region / province / status filters the
 * visitor came from. Reads the query string on the client so the case page
 * itself depends only on its id and can be cached after the first render.
 */
function WithFilters() {
  const sp = useSearchParams();
  const keep = new URLSearchParams();
  for (const k of ["region", "province", "status"]) {
    const v = sp.get(k);
    if (v) keep.set(k, v);
  }
  const q = keep.toString();
  return (
    <Link href={`/projects${q ? `?${q}` : ""}`} className={className}>
      ← Back to the drawer
    </Link>
  );
}

export function BackToDrawer() {
  return (
    <Suspense
      fallback={
        <Link href="/projects" className={className}>
          ← Back to the drawer
        </Link>
      }
    >
      <WithFilters />
    </Suspense>
  );
}
