"use client";

import { type FormEvent, useState } from "react";
import { CheckIcon, FlagIcon, MagnifierIcon } from "@/components/icons";

type Clue = { feature: string; value: number; z: number };
type Result = {
  decision: number;
  scaled: number;
  label: -1 | 1;
  clues: Clue[];
  unknownCategories: string[];
  input: Record<string, number | string>;
};

const FEATURE_LABELS: Record<string, string> = {
  budget: "Budget",
  progress: "Progress",
  latitude: "Latitude",
  longitude: "Longitude",
  duration_days: "Duration",
  isLive: "Is live",
  hasSatelliteImage: "Has satellite image",
  is_completed: "Is completed",
};

const DEFAULTS = {
  budget: "1000000",
  progress: "50",
  latitude: "14.5995",
  longitude: "120.9842",
  duration_days: "180",
  region: "National Capital Region",
  category_grouped: "Roads",
  programName: "Regular Infra",
  isLive: "true",
  hasSatelliteImage: "false",
  is_completed: "false",
};

function describeClue(c: Clue) {
  const strength = Math.abs(c.z) >= 4 ? "much " : "";
  const dir = c.z > 0 ? "higher" : "lower";
  return `${FEATURE_LABELS[c.feature] ?? c.feature} is ${strength}${dir} than usual (${Math.abs(c.z).toFixed(1)} standard deviations from the average).`;
}

export function CheckForm({
  regions,
  categories,
  programs,
}: {
  regions: string[];
  categories: string[];
  programs: string[];
}) {
  const [values, setValues] = useState(DEFAULTS);
  const [result, setResult] = useState<Result | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  const set = (k: keyof typeof DEFAULTS) => (e: { target: { value: string } }) =>
    setValues((v) => ({ ...v, [k]: e.target.value }));

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    setLoading(true);
    setError(null);
    try {
      const res = await fetch("/api/score", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ...values,
          isLive: values.isLive === "true",
          hasSatelliteImage: values.hasSatelliteImage === "true",
          is_completed: values.is_completed === "true",
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error ?? "Something went wrong.");
      setResult(data);
    } catch (err) {
      setResult(null);
      setError(err instanceof Error ? err.message : "Something went wrong.");
    } finally {
      setLoading(false);
    }
  }

  const sortedRegions = [...regions].sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));

  return (
    <div className="grid gap-3 lg:grid-cols-5">
      <form onSubmit={onSubmit} className="card p-5 sm:p-7 lg:col-span-3">
        <p className="card-label">Intake form</p>

        <fieldset className="grid gap-4 sm:grid-cols-2">
          <legend className="font-display mb-4 text-2xl">The numbers</legend>
          <NumberField id="budget" label="Budget (₱)" value={values.budget} onChange={set("budget")} min={0} step={1000} />
          <NumberField id="progress" label="Progress (%)" value={values.progress} onChange={set("progress")} min={0} max={100} step={1} />
          <NumberField id="duration_days" label="Duration (days)" value={values.duration_days} onChange={set("duration_days")} min={0} step={1} />
          <div className="hidden sm:block" />
          <NumberField id="latitude" label="Latitude" value={values.latitude} onChange={set("latitude")} step="any" />
          <NumberField id="longitude" label="Longitude" value={values.longitude} onChange={set("longitude")} step="any" />
        </fieldset>

        <fieldset className="mt-8 grid gap-4 border-t border-line pt-6 sm:grid-cols-2">
          <legend className="font-display float-left mb-4 w-full text-2xl">The particulars</legend>
          <SelectField id="region" label="Region" value={values.region} onChange={set("region")} options={sortedRegions} />
          <SelectField id="category_grouped" label="Category" value={values.category_grouped} onChange={set("category_grouped")} options={categories} />
          <SelectField id="programName" label="Program" value={values.programName} onChange={set("programName")} options={programs} />
          <div className="hidden sm:block" />
          <SelectField id="isLive" label="Is live?" value={values.isLive} onChange={set("isLive")} options={["true", "false"]} format={yn} />
          <SelectField id="hasSatelliteImage" label="Has satellite image?" value={values.hasSatelliteImage} onChange={set("hasSatelliteImage")} options={["true", "false"]} format={yn} />
          <SelectField id="is_completed" label="Is completed?" value={values.is_completed} onChange={set("is_completed")} options={["true", "false"]} format={yn} />
        </fieldset>

        <div className="mt-8 flex flex-wrap items-center gap-3">
          <button type="submit" className="btn" disabled={loading}>
            <MagnifierIcon width={18} height={18} className={loading ? "magnify-sweep" : ""} />
            {loading ? "Investigating…" : "Run the check"}
          </button>
          <button
            type="button"
            className="btn btn-ghost"
            onClick={() => {
              setValues(DEFAULTS);
              setResult(null);
              setError(null);
            }}
          >
            Reset
          </button>
        </div>
      </form>

      <div className="lg:col-span-2" aria-live="polite">
        {error && (
          <div className="card border-high p-5 text-high" role="alert">
            <p className="font-display text-2xl">The check couldn&apos;t be completed.</p>
            <p className="mt-1 text-sm">{error}</p>
          </div>
        )}
        {!error && !result && (
          <div className="card flex h-full min-h-64 flex-col items-center justify-center border-dashed p-6 text-center text-muted">
            <span className="mb-4 grid size-14 place-items-center rounded-full border border-line bg-surface-2">
              <MagnifierIcon width={24} height={24} />
            </span>
            <p className="font-display text-2xl text-ink">Awaiting your report.</p>
            <p className="mt-1 text-sm">Fill in the intake form and run the check. The verdict shows up here.</p>
          </div>
        )}
        {result && <Verdict key={JSON.stringify(result.input)} result={result} />}
      </div>
    </div>
  );
}

const yn = (v: string) => (v === "true" ? "Yes" : "No");

function Verdict({ result }: { result: Result }) {
  const flagged = result.label === -1;
  // place the score on a strip; 0 is the model's flag line
  const span = 0.15;
  const pos = Math.min(100, Math.max(0, ((result.scaled + span) / (2 * span)) * 100));

  return (
    <div className="card p-5 sm:p-7">
      <p className="card-label">Verdict</p>
      {flagged ? (
        <span className="badge badge-lg pop-in text-flag">
          <FlagIcon width={15} height={15} /> Flagged for review
        </span>
      ) : (
        <span className="badge badge-lg pop-in text-low">
          <CheckIcon width={15} height={15} /> Nothing unusual
        </span>
      )}
      <p className="font-display mt-4 text-[2rem] leading-tight">
        {flagged ? (
          <>
            This one <em>stands out</em>.
          </>
        ) : (
          <>
            This one <em>blends in</em>.
          </>
        )}
      </p>
      <p className="mt-2 text-muted">
        {flagged
          ? "This project's profile stands out from the crowd. It's worth a closer look, though there may be a perfectly good explanation."
          : "This project blends in with the rest of the lineup. Its numbers look like ordinary DPWH projects."}
      </p>

      <div className="mt-6">
        <div className="flex items-baseline justify-between">
          <p className="label-mono">Anomaly score</p>
          <p className="tabular text-2xl font-semibold">{result.scaled.toFixed(4)}</p>
        </div>
        <div className="relative mt-3 h-2 rounded-full bg-[var(--track)]" aria-hidden>
          <div className="absolute inset-y-0 left-1/2 right-0 rounded-r-full bg-[var(--high-fill)] opacity-25" />
          <div className="absolute -top-1.5 bottom-[-6px] left-1/2 w-px bg-[var(--ink)]" />
          <div
            className="absolute top-1/2 size-4 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-[var(--surface)]"
            style={{ left: `${pos}%`, background: flagged ? "var(--high-fill)" : "var(--low-fill)" }}
          />
        </div>
        <div className="label-mono mt-2 flex justify-between text-[0.6rem]!">
          <span>Ordinary</span>
          <span>Flag line (0)</span>
          <span>Unusual</span>
        </div>
      </div>

      <div className="mt-7 border-t border-line pt-5">
        <p className="label-mono">Notable clues</p>
        {result.clues.length || result.unknownCategories.length ? (
          <ul className="mt-2 list-disc space-y-1 pl-5 text-sm">
            {result.clues.map((c) => (
              <li key={c.feature}>{describeClue(c)}</li>
            ))}
            {result.unknownCategories.map((c) => (
              <li key={c}>The model has never seen this {c} value before.</li>
            ))}
          </ul>
        ) : (
          <p className="mt-1 text-sm text-muted">
            None of the numbers is extreme on its own. Any oddness comes from the combination.
          </p>
        )}
      </div>

      <details className="mt-6 text-sm">
        <summary className="cursor-pointer text-muted">Raw model outputs</summary>
        <pre className="mt-2 overflow-x-auto rounded-md bg-surface-2 p-3 font-mono text-xs">
          {JSON.stringify(
            { anomaly_label: result.label, anomaly_score: result.decision, anomaly_score_scaled: result.scaled, input: result.input },
            null,
            2,
          )}
        </pre>
      </details>
    </div>
  );
}

function NumberField({
  id,
  label,
  value,
  onChange,
  ...rest
}: {
  id: string;
  label: string;
  value: string;
  onChange: (e: { target: { value: string } }) => void;
  min?: number;
  max?: number;
  step?: number | "any";
}) {
  return (
    <div>
      <label className="label" htmlFor={id}>
        {label}
      </label>
      <input id={id} type="number" inputMode="decimal" required className="field tabular" value={value} onChange={onChange} {...rest} />
    </div>
  );
}

function SelectField({
  id,
  label,
  value,
  onChange,
  options,
  format = (v) => v,
}: {
  id: string;
  label: string;
  value: string;
  onChange: (e: { target: { value: string } }) => void;
  options: string[];
  format?: (v: string) => string;
}) {
  return (
    <div>
      <label className="label" htmlFor={id}>
        {label}
      </label>
      <select id={id} className="field" value={value} onChange={onChange}>
        {options.map((o) => (
          <option key={o} value={o}>
            {format(o)}
          </option>
        ))}
      </select>
    </div>
  );
}
