const peso = new Intl.NumberFormat("en-PH", {
  style: "currency",
  currency: "PHP",
  maximumFractionDigits: 2,
});
const pesoCompact = new Intl.NumberFormat("en-PH", {
  style: "currency",
  currency: "PHP",
  notation: "compact",
  maximumFractionDigits: 1,
});
const intFmt = new Intl.NumberFormat("en-PH");
const compact = new Intl.NumberFormat("en-PH", { notation: "compact", maximumFractionDigits: 1 });

const NA = "—";

export const fmtPeso = (v: number | null | undefined) => (v == null ? NA : peso.format(v));
export const fmtPesoCompact = (v: number | null | undefined) =>
  v == null ? NA : pesoCompact.format(v);
export const fmtInt = (v: number | null | undefined) => (v == null ? NA : intFmt.format(v));
export const fmtCompact = (v: number | null | undefined) => (v == null ? NA : compact.format(v));
/** v is already 0–100 */
export const fmtPct = (v: number | null | undefined, digits = 1) =>
  v == null ? NA : `${v.toFixed(digits)}%`;
/** v is a 0–1 ratio */
export const fmtRatio = (v: number | null | undefined, digits = 1) =>
  v == null ? NA : `${(v * 100).toFixed(digits)}%`;
/** risk score, 0–100 */
export const fmtRisk = (v: number | null | undefined) => (v == null ? NA : v.toFixed(1));
export const fmtScore = (v: number | null | undefined, digits = 3) =>
  v == null ? NA : v.toFixed(digits);

export function fmtDate(v: string | null | undefined) {
  if (!v) return NA;
  const d = new Date(`${v}T00:00:00Z`);
  if (Number.isNaN(d.getTime())) return v;
  return d.toLocaleDateString("en-PH", { year: "numeric", month: "short", day: "numeric", timeZone: "UTC" });
}

export const yesNo = (v: boolean | null | undefined) => (v == null ? NA : v ? "Yes" : "No");

/** Build a query string from a record, dropping empty values. */
export function qs(params: Record<string, string | number | undefined | null>) {
  const sp = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null && v !== "") sp.set(k, String(v));
  }
  const s = sp.toString();
  return s ? `?${s}` : "";
}
