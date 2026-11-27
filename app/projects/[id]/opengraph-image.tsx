import { ImageResponse } from "next/og";
import { getDataset, riskLevel } from "@/lib/data";
import { fmtPesoCompact } from "@/lib/format";
import { C, loadFonts, Masthead, OG_SIZE } from "@/lib/og";

export const alt = "DPWH Case Files: project case file";
export const size = OG_SIZE;
export const contentType = "image/png";

// Cache rendered cards at the edge so crawlers get them instantly (data only changes on redeploy)
const CDN_CACHE = { "Cache-Control": "public, max-age=3600, s-maxage=604800, stale-while-revalidate=86400" };

const clip = (s: string, n: number) => (s.length > n ? `${s.slice(0, n - 1).trimEnd()}…` : s);

export default async function Image({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  const p = getDataset().byId.get(decodeURIComponent(id));
  const fonts = await loadFonts();

  if (!p) {
    return new ImageResponse(
      (
        <div style={{ width: "100%", height: "100%", display: "flex", flexDirection: "column", background: C.bg, padding: "48px 64px", fontFamily: "Public Sans" }}>
          <Masthead />
          <div style={{ fontFamily: "Archivo Narrow", fontSize: 80, marginTop: 120, color: C.ink }}>Case not found.</div>
        </div>
      ),
      { ...size, fonts, headers: CDN_CACHE },
    );
  }

  const level = riskLevel(p.risk);
  const levelColor = level === "High" ? C.high : level === "Medium" ? C.medium : C.low;
  // at most three lines: shrink the type for longer descriptions, then clip
  const title = clip(p.desc, 105);
  const titleSize = title.length <= 45 ? 76 : title.length <= 75 ? 62 : 52;
  const place = p.province !== p.region ? `${p.province} · ${p.region}` : p.region;

  return new ImageResponse(
    (
      <div style={{ width: "100%", height: "100%", display: "flex", flexDirection: "column", background: C.bg, padding: "48px 64px 44px", fontFamily: "Public Sans" }}>
        <Masthead right="dpwh.ellyson.dev" />

        <div style={{ display: "flex", flexDirection: "column", flex: 1, justifyContent: "center" }}>
          <div style={{ display: "flex", color: C.red, fontSize: 26, fontWeight: 700, marginBottom: 16 }}>{`Case file ${p.id}`}</div>
          <div
            style={{
              display: "flex",
              fontFamily: "Archivo Narrow",
              fontSize: titleSize,
              lineHeight: 1.05,
              maxHeight: titleSize * 1.05 * 3,
              overflow: "hidden",
              color: C.ink,
              letterSpacing: -0.5,
            }}
          >
            {title}
          </div>
          <div style={{ fontSize: 26, color: C.muted, marginTop: 20 }}>{`${place} · ${p.status}`}</div>
        </div>

        <div style={{ display: "flex", gap: 56, borderTop: `2px solid ${C.ink}`, paddingTop: 20 }}>
          <Figure label="Risk score" value={p.risk != null ? p.risk.toFixed(1) : "—"} color={levelColor} note={level ? `${level} risk` : ""} />
          <Figure label="Budget" value={fmtPesoCompact(p.budget)} color={C.ink} note="" />
          <Figure label="Progress" value={p.progress != null ? `${Math.round(p.progress)}%` : "—"} color={C.ink} note="" />
          <div style={{ display: "flex", flex: 1, justifyContent: "flex-end", alignItems: "center" }}>
            {p.isAnomaly ? (
              <div style={{ display: "flex", background: C.red, color: "#fff", fontSize: 30, fontWeight: 700, padding: "10px 20px" }}>Flagged</div>
            ) : (
              <div style={{ display: "flex", color: C.muted, fontSize: 26, fontWeight: 700 }}>Not flagged</div>
            )}
          </div>
        </div>
      </div>
    ),
    { ...size, fonts, headers: CDN_CACHE },
  );
}

function Figure({ label, value, color, note }: { label: string; value: string; color: string; note: string }) {
  return (
    <div style={{ display: "flex", flexDirection: "column" }}>
      <div style={{ fontSize: 20, color: C.muted }}>{label}</div>
      <div style={{ display: "flex", alignItems: "baseline", gap: 12 }}>
        <div style={{ fontFamily: "Archivo Narrow", fontSize: 56, color }}>{value}</div>
        {note && <div style={{ fontSize: 20, color, fontWeight: 700 }}>{note}</div>}
      </div>
    </div>
  );
}
