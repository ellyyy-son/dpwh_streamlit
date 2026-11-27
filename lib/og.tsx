/**
 * Shared pieces for the link-preview images (opengraph-image.tsx files):
 * fonts, colours, the masthead and the dot map as an embeddable SVG.
 */
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { getDotMap } from "./dotmap";

export const OG_SIZE = { width: 1200, height: 630 };

export const C = {
  bg: "#faf9f6",
  ink: "#111111",
  muted: "#5e5e5e",
  line: "#c4c0b6",
  red: "#c4231c",
  low: "#1d7438",
  medium: "#935600",
  high: "#b51f18",
};

let fontsPromise: Promise<{ name: string; data: Buffer; weight: 400 | 700; style: "normal" }[]> | null = null;

export function loadFonts() {
  fontsPromise ??= (async () => {
    const dir = join(process.cwd(), "assets", "fonts");
    const [narrow, regular, bold] = await Promise.all([
      readFile(join(dir, "ArchivoNarrow-Bold.ttf")),
      readFile(join(dir, "PublicSans-Regular.ttf")),
      readFile(join(dir, "PublicSans-Bold.ttf")),
    ]);
    return [
      { name: "Archivo Narrow", data: narrow, weight: 700 as const, style: "normal" as const },
      { name: "Public Sans", data: regular, weight: 400 as const, style: "normal" as const },
      { name: "Public Sans", data: bold, weight: 700 as const, style: "normal" as const },
    ];
  })();
  return fontsPromise;
}

/** The dot map as an SVG data URI (circles, so the renderer draws every dot). */
export function dotMapDataUri() {
  const m = getDotMap();
  const dots = (paths: string[], radii: number[], fill: string, opacities: number[]) =>
    paths
      .map((d, i) =>
        [...d.matchAll(/M([\d.]+) ([\d.]+)h0/g)]
          .map(([, x, y]) => `<circle cx="${x}" cy="${y}" r="${radii[i]}"/>`)
          .join(""),
      )
      .map((circles, i) => (circles ? `<g fill="${fill}" fill-opacity="${opacities[i]}">${circles}</g>` : ""))
      .join("");

  const svg =
    `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${m.width} ${m.height}">` +
    dots(m.plain, [0.21, 0.28, 0.34, 0.4], C.ink, [0.28, 0.4, 0.55, 0.7]) +
    dots(m.flagged, [0.31, 0.39, 0.48], C.red, [1, 1, 1]) +
    `</svg>`;
  return { uri: `data:image/svg+xml;base64,${Buffer.from(svg).toString("base64")}`, aspect: m.width / m.height };
}

export function Masthead({ right }: { right?: string }) {
  return (
    <div
      style={{
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between",
        borderBottom: `2px solid ${C.ink}`,
        paddingBottom: 18,
      }}
    >
      <div style={{ display: "flex", alignItems: "center", gap: 16 }}>
        <div
          style={{
            width: 48,
            height: 48,
            background: C.ink,
            borderRadius: 5,
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            position: "relative",
          }}
        >
          <div style={{ width: 26, height: 26, borderRadius: 13, border: `5px solid ${C.bg}`, display: "flex", alignItems: "center", justifyContent: "center", marginLeft: -6, marginTop: -6 }}>
            <div style={{ width: 8, height: 8, borderRadius: 4, background: "#e0281f" }} />
          </div>
          <div style={{ position: "absolute", width: 7, height: 15, background: C.bg, right: 9, bottom: 6, transform: "rotate(-45deg)" }} />
        </div>
        <div style={{ fontFamily: "Archivo Narrow", fontSize: 38, letterSpacing: -0.5, color: C.ink }}>DPWH CASE FILES</div>
      </div>
      {right && <div style={{ fontFamily: "Public Sans", fontSize: 22, color: C.muted }}>{right}</div>}
    </div>
  );
}
