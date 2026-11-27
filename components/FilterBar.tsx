"use client";

import { useRouter } from "next/navigation";
import { useTransition } from "react";

export type FilterField = {
  name: string;
  label: string;
  options: string[];
  value?: string;
  /** label for the "no filter" option; omit to force a choice */
  allLabel?: string;
};

/**
 * Cascading dropdown filters stored in the URL. Changing a field clears the
 * fields after it (province depends on region, etc.) and resets pagination.
 */
export function FilterBar({
  basePath,
  fields,
  keep = {},
}: {
  basePath: string;
  fields: FilterField[];
  keep?: Record<string, string | undefined>;
}) {
  const router = useRouter();
  const [pending, startTransition] = useTransition();

  function onChange(index: number, value: string) {
    const sp = new URLSearchParams();
    for (const [k, v] of Object.entries(keep)) if (v) sp.set(k, v);
    fields.forEach((f, i) => {
      const v = i === index ? value : i < index ? f.value : undefined;
      if (v) sp.set(f.name, v);
    });
    const q = sp.toString();
    startTransition(() => router.push(`${basePath}${q ? `?${q}` : ""}`, { scroll: false }));
  }

  return (
    <div className="flex flex-col gap-3">
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {fields.map((f, i) => (
          <div key={f.name}>
            <label className="label" htmlFor={`filter-${f.name}`}>
              {f.label}
            </label>
            <select
              id={`filter-${f.name}`}
              className="field"
              value={f.value ?? ""}
              onChange={(e) => onChange(i, e.target.value)}
              disabled={pending}
            >
              {f.allLabel !== undefined && <option value="">{f.allLabel}</option>}
              {f.allLabel === undefined && !f.value && <option value="">Choose…</option>}
              {f.options.map((o) => (
                <option key={o} value={o}>
                  {o}
                </option>
              ))}
            </select>
          </div>
        ))}
      </div>
      <p className="font-display h-5 text-sm text-muted" aria-live="polite">
        {pending ? "Pulling files from the cabinet…" : ""}
      </p>
    </div>
  );
}
