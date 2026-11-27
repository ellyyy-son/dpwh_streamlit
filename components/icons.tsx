import type { SVGProps } from "react";

type P = SVGProps<SVGSVGElement>;
const base = {
  width: 20,
  height: 20,
  viewBox: "0 0 24 24",
  fill: "none",
  stroke: "currentColor",
  strokeWidth: 1.8,
  strokeLinecap: "round" as const,
  strokeLinejoin: "round" as const,
  "aria-hidden": true,
};

/** Brand mark — same artwork as app/icon.svg */
export const LogoMark = (p: P) => (
  <svg viewBox="0 0 64 64" aria-hidden {...p}>
    <rect width="64" height="64" rx="14" fill="#101216" />
    <path d="M0 50 L14 64 H6 L0 58 Z M0 34 L30 64 H22 L0 42 Z" fill="#facc15" opacity=".9" />
    <circle cx="28" cy="27" r="14" fill="none" stroke="#f3f1eb" strokeWidth="5.5" />
    <path d="M20.5 24.5a8.5 8.5 0 0 1 6-6" fill="none" stroke="#f3f1eb" strokeWidth="3" strokeLinecap="round" opacity=".55" />
    <path d="M38.5 37.5 L50 49" stroke="#facc15" strokeWidth="8" strokeLinecap="round" />
  </svg>
);

export const MagnifierIcon = (p: P) => (
  <svg {...base} {...p}>
    <circle cx="10" cy="10" r="6.5" />
    <path d="M15 15l5.5 5.5" strokeWidth={2.6} />
    <path d="M7.2 8.2a3.2 3.2 0 0 1 2.6-1.6" opacity={0.6} />
  </svg>
);

export const FolderIcon = (p: P) => (
  <svg {...base} {...p}>
    <path d="M3 7.5V18a1.5 1.5 0 0 0 1.5 1.5h15A1.5 1.5 0 0 0 21 18V9a1.5 1.5 0 0 0-1.5-1.5H12L10 5H4.5A1.5 1.5 0 0 0 3 6.5z" />
  </svg>
);

export const PinIcon = (p: P) => (
  <svg {...base} {...p}>
    <path d="M12 21s-6.5-6.2-6.5-11a6.5 6.5 0 0 1 13 0c0 4.8-6.5 11-6.5 11z" />
    <circle cx="12" cy="10" r="2.3" />
  </svg>
);

export const BadgeIcon = (p: P) => (
  <svg {...base} {...p}>
    <path d="M12 2.8l2.4 2 3.1-.3.6 3 2.6 1.8-1.3 2.8 1.3 2.8-2.6 1.8-.6 3-3.1-.3-2.4 2-2.4-2-3.1.3-.6-3L3.3 15l1.3-2.8L3.3 9.3 5.9 7.5l.6-3 3.1.3z" />
    <path d="M9 12l2 2 4-4" />
  </svg>
);

export const FingerprintIcon = (p: P) => (
  <svg {...base} {...p}>
    <path d="M6.5 18.5c1-2 1.5-4.2 1.5-6.5a4 4 0 0 1 8 0c0 1.2-.1 2.4-.3 3.5" />
    <path d="M12 12c0 3.3-.8 6.2-2.4 8.6" />
    <path d="M4.5 15.5c.3-1.1.5-2.3.5-3.5a7 7 0 0 1 12.4-4.5" />
    <path d="M19 10.5c.3 2.6 0 5.4-.9 8" />
    <path d="M14.8 16.8c-.4 1.4-1 2.8-1.8 4" />
  </svg>
);

export const BuildingIcon = (p: P) => (
  <svg {...base} {...p}>
    <path d="M4 21V5.5L12 3l8 2.5V21" />
    <path d="M2.5 21h19M8 8h1M8 12h1M8 16h1M15 8h1M15 12h1M15 16h1M11 21v-3h2v3" />
  </svg>
);

export const LampIcon = (p: P) => (
  <svg {...base} {...p}>
    <path d="M7 3h10l3 7H4z" />
    <path d="M12 10v8M8 21h8" />
  </svg>
);

export const FlagIcon = (p: P) => (
  <svg {...base} {...p}>
    <path d="M5 21V4M5 4h11l-2 4 2 4H5" />
  </svg>
);

export const CheckIcon = (p: P) => (
  <svg {...base} {...p}>
    <path d="M5 12.5l4.5 4.5L19 7.5" />
  </svg>
);

export const DownloadIcon = (p: P) => (
  <svg {...base} {...p}>
    <path d="M12 4v11M7 10.5l5 5 5-5M5 20h14" />
  </svg>
);
