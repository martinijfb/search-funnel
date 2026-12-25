"use client";

import { useSearchParams } from "next/navigation";
import { type ReactNode, useEffect, useState } from "react";

import { Flow } from "@/components/Flow";
import { QueryPicker } from "@/components/QueryPicker";
import { StageDetails } from "@/components/StageDetails";
import type { QueryEntry } from "@/lib/data";
import type { SearchResponse } from "@/lib/schema";
import { API } from "@/lib/site";

type Props = { entries: QueryEntry[]; initial: SearchResponse; children: ReactNode };

/** Reads the query from the URL (`/?q=<query id>`), so every result can be linked to. */
export function ExplorerFromUrl(props: Props) {
  return <Explorer {...props} id={useSearchParams().get("q") ?? undefined} />;
}

/** The first screen (`children` is its title) and, under it, the numbers of the same query. */
export function Explorer({ entries, initial, children, id }: Props & { id?: string }) {
  const entry = entries.find((e) => e.id === id) ?? entries.find((e) => e.id === initial.query_id)!;
  const [saved, setSaved] = useState<Record<string, SearchResponse>>({ [String(initial.query_id)]: initial });
  const [failed, setFailed] = useState<string | null>(null);
  const [live, setLive] = useState<SearchResponse | null>(null);
  const [state, setState] = useState<"idle" | "busy" | "failed">("idle");
  const [active, setActive] = useState<string | null>(null);

  const cached: SearchResponse | undefined = saved[entry.id];
  useEffect(() => {
    if (cached) return;
    const abort = new AbortController();
    fetch(`/data/queries/${entry.id}.json`, { signal: abort.signal })
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(String(r.status)))))
      .then((res: SearchResponse) => setSaved((s) => ({ ...s, [entry.id]: res })))
      .catch(() => abort.signal.aborted || setFailed(entry.id));
    return () => abort.abort();
  }, [entry.id, cached]);

  const pick = (e: QueryEntry) => {
    setLive(null);
    setFailed(null);
    setState("idle");
    window.history.replaceState(null, "", `?q=${e.id}`);
  };
  const search = async (q: string) => {
    setState("busy");
    try {
      const r = await fetch(`${API}/search?${new URLSearchParams({ q })}`);
      if (!r.ok) throw new Error(String(r.status));
      setLive(await r.json());
      setState("idle");
    } catch {
      setState("failed");
    }
  };
  const res = live ?? cached;
  const key = live ? `live:${live.query}` : entry.id;

  return (
    <>
      <header>
        <div className="wrap pt-10 lg:pt-14">
          <div className="grid items-end gap-x-16 gap-y-7 lg:grid-cols-[minmax(0,1fr)_31rem]">
            <div>{children}</div>
            <div>
              <QueryPicker
                entries={entries}
                current={live ? live.query : entry.query}
                onPick={pick}
                onSearch={API ? search : undefined}
                busy={state === "busy"}
              />
            </div>
          </div>
          <div className="mt-12 min-h-[32rem]" id="explore">
            <p className="sr-only" aria-live="polite">
              {res ? `Results for ${res.query}` : "Loading"}
            </p>
            {state === "failed" && (
              <p className="mb-4 font-semibold">
                The search API at {API} didn&rsquo;t answer. Is <code>make demo</code> still running?
              </p>
            )}
            {!live && entry.failure && (
              <p className="mb-5">
                This is a written-up failure:{" "}
                <a href={`/failures#q${entry.id}`} className="link">
                  {entry.failure}
                </a>
              </p>
            )}
            {res ? (
              <Flow key={key} res={res} active={active} onActive={setActive} />
            ) : failed === entry.id ? (
              <p>The saved result didn&rsquo;t load. Reload the page to try again.</p>
            ) : (
              <p>Loading…</p>
            )}
          </div>
        </div>
      </header>
      {res && <StageDetails key={key} res={res} active={active} onActive={setActive} />}
    </>
  );
}
