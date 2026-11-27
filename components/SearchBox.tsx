"use client";

import { useRouter } from "next/navigation";
import { useEffect, useId, useRef, useState, useTransition } from "react";
import { MagnifierIcon } from "./icons";

export type SearchItem = { key: string; label: string; sublabel?: string; href: string };

/**
 * Accessible combobox that queries a JSON endpoint as you type and navigates
 * to the chosen item's href.
 */
export function SearchBox({
  endpoint,
  params = {},
  label,
  placeholder,
  showOnFocus = false,
}: {
  endpoint: string;
  params?: Record<string, string | undefined>;
  label: string;
  placeholder: string;
  /** fetch suggestions with an empty query when focused */
  showOnFocus?: boolean;
}) {
  const router = useRouter();
  const id = useId();
  const [q, setQ] = useState("");
  const [items, setItems] = useState<SearchItem[]>([]);
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(-1);
  const [loading, setLoading] = useState(false);
  const [navigating, startTransition] = useTransition();
  const [touched, setTouched] = useState(false);
  const paramKey = JSON.stringify(params);
  const reqId = useRef(0);

  useEffect(() => {
    if (!touched || (!q.trim() && !showOnFocus)) return;
    const my = ++reqId.current;
    const t = setTimeout(async () => {
      setLoading(true);
      try {
        const sp = new URLSearchParams({ q });
        for (const [k, v] of Object.entries(JSON.parse(paramKey) as Record<string, string>)) if (v) sp.set(k, v);
        const res = await fetch(`${endpoint}?${sp}`);
        const data: SearchItem[] = res.ok ? await res.json() : [];
        if (my === reqId.current) {
          setItems(data);
          setActive(data.length ? 0 : -1);
        }
      } catch {
        if (my === reqId.current) setItems([]);
      } finally {
        if (my === reqId.current) setLoading(false);
      }
    }, 180);
    return () => clearTimeout(t);
  }, [q, endpoint, paramKey, showOnFocus, touched]);

  function choose(item: SearchItem) {
    setOpen(false);
    setQ(item.label);
    startTransition(() => router.push(item.href));
  }

  const listId = `${id}-list`;
  const showList = open && (q.trim() || showOnFocus);

  return (
    <div className="relative">
      <label className="label" htmlFor={`${id}-input`}>
        {label}
      </label>
      <div className="relative">
        <MagnifierIcon
          width={18}
          height={18}
          className={`pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-muted ${loading || navigating ? "magnify-sweep" : ""}`}
        />
        <input
          id={`${id}-input`}
          className="field pl-10!"
          role="combobox"
          aria-expanded={!!showList}
          aria-controls={listId}
          aria-autocomplete="list"
          aria-activedescendant={active >= 0 ? `${id}-opt-${active}` : undefined}
          autoComplete="off"
          placeholder={placeholder}
          value={q}
          onChange={(e) => {
            setQ(e.target.value);
            setTouched(true);
            setOpen(true);
            if (!e.target.value.trim() && !showOnFocus) setItems([]);
          }}
          onFocus={() => {
            setTouched(true);
            setOpen(true);
          }}
          onBlur={() => setTimeout(() => setOpen(false), 150)}
          onKeyDown={(e) => {
            if (e.key === "ArrowDown") {
              e.preventDefault();
              setOpen(true);
              setActive((a) => Math.min(items.length - 1, a + 1));
            } else if (e.key === "ArrowUp") {
              e.preventDefault();
              setActive((a) => Math.max(0, a - 1));
            } else if (e.key === "Enter" && active >= 0 && items[active]) {
              e.preventDefault();
              choose(items[active]);
            } else if (e.key === "Escape") {
              setOpen(false);
            }
          }}
        />
      </div>
      {showList && (
        <ul
          id={listId}
          role="listbox"
          className="panel absolute z-[1000] mt-1 max-h-80 w-full overflow-auto"
        >
          {items.length === 0 ? (
            <li className="px-3 py-2 text-sm text-muted">{loading ? "Searching the archives…" : "No leads match that."}</li>
          ) : (
            items.map((item, i) => (
              <li
                key={item.key}
                id={`${id}-opt-${i}`}
                role="option"
                aria-selected={i === active}
                className={`cursor-pointer border-b border-line px-3 py-2 text-sm last:border-b-0 ${i === active ? "bg-surface-2" : ""}`}
                onMouseEnter={() => setActive(i)}
                onMouseDown={(e) => {
                  e.preventDefault();
                  choose(item);
                }}
              >
                <span className="block font-medium">{item.label}</span>
                {item.sublabel && <span className="line-clamp-1 block text-xs text-muted">{item.sublabel}</span>}
              </li>
            ))
          )}
        </ul>
      )}
    </div>
  );
}
