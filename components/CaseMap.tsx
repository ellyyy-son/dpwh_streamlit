"use client";

import "leaflet/dist/leaflet.css";
import { latLngBounds } from "leaflet";
import { useSyncExternalStore } from "react";
import { CircleMarker, MapContainer, Popup, TileLayer, Tooltip } from "react-leaflet";

export type MapPoint = {
  id: string;
  lat: number;
  lon: number;
  title: string;
  subtitle?: string;
  level?: "Low" | "Medium" | "High" | null;
  flagged?: boolean;
};

// Leaflet writes colours as SVG attributes, where CSS variables do not resolve,
// so read the theme tokens in JS and re-read them when the theme changes.
const TOKENS = ["--low-fill", "--medium-fill", "--high-fill", "--flag", "--surface", "--bar"] as const;

function subscribeTheme(cb: () => void) {
  const mo = new MutationObserver(cb);
  mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
  const mq = window.matchMedia("(prefers-color-scheme: dark)");
  mq.addEventListener("change", cb);
  return () => {
    mo.disconnect();
    mq.removeEventListener("change", cb);
  };
}

function readTokens() {
  const cs = getComputedStyle(document.documentElement);
  return TOKENS.map((t) => cs.getPropertyValue(t).trim()).join("|");
}

export default function CaseMap({ points, height = 380 }: { points: MapPoint[]; height?: number }) {
  const [low, medium, high, stamp, paper, bar] = useSyncExternalStore(subscribeTheme, readTokens, () => "").split("|");
  const fill = { Low: low, Medium: medium, High: high };
  const bounds = latLngBounds(points.map((p) => [p.lat, p.lon] as [number, number]));
  const single = points.length === 1;

  return (
    <div className="case-map overflow-hidden rounded-xl border border-line" style={{ height }}>
      <MapContainer
        {...(single ? { center: [points[0].lat, points[0].lon], zoom: 13 } : { bounds: bounds.pad(0.15) })}
        scrollWheelZoom={false}
        style={{ height: "100%", width: "100%" }}
      >
        <TileLayer
          attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
          url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"
          maxZoom={19}
        />
        {points.map((p) => (
          <CircleMarker
            key={p.id}
            center={[p.lat, p.lon]}
            radius={single ? 10 : 7}
            pathOptions={{
              color: p.flagged ? stamp : paper,
              weight: p.flagged ? 3 : 2,
              fillColor: p.level ? fill[p.level] : bar,
              fillOpacity: 0.9,
            }}
          >
            <Tooltip direction="top" offset={[0, -6]}>
              <span className="font-mono text-xs">{p.id}</span>
              {p.level ? ` · ${p.level} risk` : ""}
              {p.flagged ? " · flagged" : ""}
            </Tooltip>
            <Popup>
              <a href={`/projects/${encodeURIComponent(p.id)}`} className="font-mono text-xs font-semibold">
                {p.id}
              </a>
              <p className="my-1! text-xs">{p.title}</p>
              {p.subtitle && <p className="m-0! text-xs opacity-70">{p.subtitle}</p>}
            </Popup>
          </CircleMarker>
        ))}
      </MapContainer>
    </div>
  );
}
