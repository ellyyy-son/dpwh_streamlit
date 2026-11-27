"use client";

import dynamic from "next/dynamic";
import type { MapPoint } from "./CaseMap";

const CaseMap = dynamic(() => import("./CaseMap"), {
  ssr: false,
  loading: () => (
    <div className="label-mono grid h-[380px] place-items-center rounded-xl border border-dashed border-line-strong">
      Unfolding the map…
    </div>
  ),
});

export function CaseMapLazy({ points, height }: { points: MapPoint[]; height?: number }) {
  if (!points.length) {
    return (
      <p className="rounded-xl border border-dashed border-line-strong p-6 text-center text-sm text-muted">
        No coordinates on file for these projects.
      </p>
    );
  }
  return <CaseMap points={points} height={height} />;
}

export type { MapPoint };
