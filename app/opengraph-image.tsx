import { ImageResponse } from "next/og";
import { getDataset, summarize } from "@/lib/data";
import { fmtInt } from "@/lib/format";
import { C, dotMapDataUri, loadFonts, Masthead, OG_SIZE } from "@/lib/og";

export const alt = "DPWH Case Files: risk scores and anomaly flags for DPWH infrastructure projects";
export const size = OG_SIZE;
export const contentType = "image/png";

export default async function Image() {
  const s = summarize(getDataset().projects);
  const map = dotMapDataUri();
  const mapH = 560;

  return new ImageResponse(
    (
      <div style={{ width: "100%", height: "100%", display: "flex", background: C.bg, fontFamily: "Public Sans" }}>
        <div style={{ flex: 1, display: "flex", flexDirection: "column", padding: "48px 0 44px 64px" }}>
          <Masthead />
          <div style={{ display: "flex", flexDirection: "column", flex: 1, justifyContent: "center" }}>
            <div style={{ color: C.red, fontSize: 24, fontWeight: 700, marginBottom: 14 }}>Project risk and anomaly tracker</div>
            <div style={{ fontFamily: "Archivo Narrow", fontSize: 84, lineHeight: 1, color: C.ink, letterSpacing: -1 }}>
              {`${fmtInt(s.anomalies)} DPWH projects don't fit the pattern.`}
            </div>
            <div style={{ fontSize: 26, color: C.muted, marginTop: 24, lineHeight: 1.4, maxWidth: 620 }}>
              {`Risk scores and anomaly flags for ${fmtInt(s.count)} infrastructure projects, by region and contractor.`}
            </div>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 14, fontSize: 22, color: C.ink, fontWeight: 700 }}>
            <div style={{ width: 14, height: 14, background: C.red }} />
            dpwh.ellyson.dev
          </div>
        </div>
        <div style={{ width: 400, display: "flex", alignItems: "center", justifyContent: "center", paddingRight: 40 }}>
          {/* eslint-disable-next-line @next/next/no-img-element, jsx-a11y/alt-text */}
          <img src={map.uri} width={Math.round(mapH * map.aspect)} height={mapH} />
        </div>
      </div>
    ),
    { ...size, fonts: await loadFonts() },
  );
}
