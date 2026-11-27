"use client";

import { useSyncExternalStore } from "react";
import { LampIcon } from "./icons";

type Theme = "light" | "dark";

function currentTheme(): Theme {
  const set = document.documentElement.dataset.theme;
  if (set === "light" || set === "dark") return set;
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

const listeners = new Set<() => void>();
function subscribe(cb: () => void) {
  listeners.add(cb);
  const mq = window.matchMedia("(prefers-color-scheme: dark)");
  mq.addEventListener("change", cb);
  return () => {
    listeners.delete(cb);
    mq.removeEventListener("change", cb);
  };
}

/** Inline script for <head>: applies a saved theme before first paint. */
export const themeInitScript = `try{var t=localStorage.getItem("theme");if(t==="light"||t==="dark")document.documentElement.dataset.theme=t}catch(e){}`;

export function ThemeToggle() {
  const theme = useSyncExternalStore<Theme | null>(subscribe, currentTheme, () => null);

  function toggle() {
    const next: Theme = currentTheme() === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try {
      localStorage.setItem("theme", next);
    } catch {}
    listeners.forEach((l) => l());
  }

  const label = theme === "dark" ? "Switch on the desk lamp (light mode)" : "Night shift (dark mode)";
  return (
    <button
      type="button"
      onClick={toggle}
      className="inline-flex shrink-0 cursor-pointer items-center gap-1.5 whitespace-nowrap border border-line-strong px-2.5 py-1.5 text-xs font-semibold text-ink hover:border-ink"
      aria-label={label}
      title={label}
    >
      <LampIcon width={15} height={15} />
      <span className="hidden sm:inline">{theme === "dark" ? "Lights on" : "Night shift"}</span>
    </button>
  );
}
