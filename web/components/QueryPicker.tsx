"use client";

import { useEffect, useRef, useState } from "react";

import type { QueryEntry } from "@/lib/data";
import { REPO, signed } from "@/lib/site";

const GROUPS: Record<string, { name: string; test: (q: QueryEntry) => boolean }> = {
  all: { name: "All saved queries", test: () => true },
  failures: { name: "Written-up failures", test: (q) => q.failure !== null },
  exclusions: { name: "Exclusions (“without”, “not”)", test: (q) => q.source === "negations" },
  nomatch: { name: "No product has every word", test: (q) => q.fullMatches === "0" },
  broad: { name: "1,000+ products have every word", test: (q) => q.fullMatches === "1000+" },
};

/**
 * A search box over the saved queries. With `onSearch` (the local API), Enter searches for whatever
 * was typed, and the saved queries are still one arrow key away.
 */
export function QueryPicker({
  entries,
  current,
  onPick,
  onSearch,
  busy,
}: {
  entries: QueryEntry[];
  current: string;
  onPick: (e: QueryEntry) => void;
  onSearch?: (q: string) => void;
  busy: boolean;
}) {
  const [typed, setTyped] = useState<string | null>(null); // null: the box shows the current query
  const [open, setOpen] = useState(false);
  const [at, setAt] = useState(-1);
  const [group, setGroup] = useState("all");
  const list = useRef<HTMLUListElement>(null);

  const inGroup = entries.filter(GROUPS[group].test);
  const words = (typed ?? "").toLowerCase().split(/\s+/).filter(Boolean);
  const listed = inGroup.filter((e) => words.every((w) => e.query.toLowerCase().includes(w)));

  useEffect(() => {
    list.current?.children[at]?.scrollIntoView({ block: "nearest" });
  }, [at]);

  const close = () => {
    setOpen(false);
    setTyped(null);
    setAt(-1);
  };
  const pick = (e: QueryEntry) => {
    close();
    onPick(e);
  };
  const submit = () => {
    const text = (typed ?? current).trim();
    if (at >= 0 && listed[at]) return pick(listed[at]);
    if (onSearch) {
      if (!text) return;
      close();
      return onSearch(text);
    }
    if (typed !== null && listed.length) pick(listed[0]);
  };
  return (
    <form
      role="search"
      onSubmit={(e) => {
        e.preventDefault();
        submit();
      }}
    >
      <label htmlFor="query" className="block text-sm text-ink-2">
        {onSearch ? "Search the demo catalog, or pick a saved query" : `Search ${entries.length} saved queries`}
      </label>
      <div
        className="mt-1.5 flex gap-2"
        onBlur={(e) => {
          if (!e.currentTarget.contains(e.relatedTarget)) close(); // forgets the typed text
        }}
      >
        <div className="relative min-w-0 flex-1">
          <input
            id="query"
            name="q"
            role="combobox"
            aria-expanded={open}
            aria-controls="saved-queries"
            aria-autocomplete="list"
            aria-activedescendant={open && at >= 0 ? `saved-${listed[at]?.id}` : undefined}
            autoComplete="off"
            spellCheck={false}
            maxLength={300}
            value={typed ?? current}
            onFocus={(e) => {
              e.currentTarget.select();
              setOpen(true);
            }}
            onClick={() => setOpen(true)}
            onChange={(e) => {
              setTyped(e.target.value);
              setAt(-1);
              setOpen(true);
            }}
            onKeyDown={(e) => {
              if (e.key === "Escape") close();
              if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
              e.preventDefault();
              setOpen(true);
              const step = e.key === "ArrowDown" ? 1 : -1;
              setAt((i) => Math.max(-1, Math.min(listed.length - 1, i + step)));
            }}
            className="h-12 w-full rounded-lg border border-axis bg-plane px-4 text-base"
          />
          {open && (
            <div className="absolute inset-x-0 top-full z-20 mt-1.5 overflow-hidden rounded-lg border border-hairline bg-plane text-sm shadow-xl">
              <p className="border-b border-hairline px-4 py-2 text-ink-2">
                {listed.length
                  ? `${listed.length} saved. The number is the change in NDCG@10 from keyword search to the full funnel.`
                  : "No saved query has these words."}
                {!onSearch && (
                  <>
                    {" "}
                    <a href={`${REPO}#run-it-locally`} className="link">
                      Run it on your computer
                    </a>{" "}
                    to search with your own.
                  </>
                )}
              </p>
              <ul ref={list} id="saved-queries" role="listbox" aria-label="Saved queries" className="max-h-72 overflow-y-auto">
                {listed.map((e, i) => (
                  <li
                    key={e.id}
                    id={`saved-${e.id}`}
                    role="option"
                    aria-selected={i === at}
                    onMouseDown={(ev) => ev.preventDefault()} // keep the focus in the box
                    onPointerMove={() => setAt(i)}
                    onClick={() => pick(e)}
                    className="flex cursor-pointer items-baseline gap-3 px-4 py-2 aria-selected:bg-tint"
                  >
                    <span className="min-w-0 flex-1 break-words">{e.query}</span>
                    <span className="text-ink-2 tabular-nums">{signed(e.ndcg.l2 - e.ndcg.bm25, 2)}</span>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
        <button
          type="submit"
          disabled={busy}
          onMouseDown={(e) => e.preventDefault()} // Safari doesn't focus a clicked button, so the box would lose its text
          className="h-12 cursor-pointer rounded-lg bg-accent px-6 text-base font-semibold text-plane disabled:opacity-60"
        >
          Search
        </button>
      </div>
      <div className="mt-2.5 flex flex-wrap items-center gap-x-6 gap-y-1 text-sm">
        <select
          id="group"
          aria-label="Which saved queries to list"
          value={group}
          onChange={(e) => {
            setGroup(e.target.value);
            setAt(-1);
          }}
          className="-ml-1 cursor-pointer bg-transparent py-1 text-ink-2"
        >
          {Object.entries(GROUPS).map(([key, g]) => (
            <option key={key} value={key}>
              {g.name} ({entries.filter(g.test).length})
            </option>
          ))}
        </select>
        <button
          type="button"
          onClick={() => {
            const others = inGroup.filter((e) => e.query !== current);
            pick(others[Math.floor(Math.random() * others.length)]);
          }}
          className="link cursor-pointer py-1"
        >
          Pick one at random
        </button>
      </div>
    </form>
  );
}
