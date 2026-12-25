"use client";

import { useSearchParams } from "next/navigation";
import { useEffect, useState } from "react";

import { FunnelView } from "@/components/FunnelView";
import type { QueryEntry } from "@/lib/data";
import type { SearchResponse } from "@/lib/schema";
import { API, signed } from "@/lib/site";

const GROUPS: Record<string, { name: string; test: (q: QueryEntry) => boolean }> = {
  all: { name: "All queries", test: () => true },
  failures: { name: "Written-up failures", test: (q) => q.failure !== null },
  exclusions: { name: "Exclusions (“without”, “not”)", test: (q) => q.source === "negations" },
  nomatch: { name: "No product has every word", test: (q) => q.fullMatches === "0" },
  broad: { name: "1,000+ products have every word", test: (q) => q.fullMatches === "1000+" },
};

type Props = { entries: QueryEntry[]; initial: SearchResponse };

/** Reads the query from the URL (`/?q=<query id>`), so every result can be linked to. */
export function ExplorerFromUrl(props: Props) {
  return <Explorer {...props} id={useSearchParams().get("q") ?? undefined} ready />;
}

/** `ready` is false in the prerendered HTML, where submitting the form would reload the page. */
export function Explorer({ entries, initial, id, ready }: Props & { id?: string; ready?: boolean }) {
  const entry = entries.find((e) => e.id === id) ?? entries.find((e) => e.id === initial.query_id)!;
  const [saved, setSaved] = useState<Record<string, SearchResponse>>({
    [String(initial.query_id)]: initial,
  });
  const [failed, setFailed] = useState<string | null>(null);
  const [live, setLive] = useState<SearchResponse | null>(null);
  const [group, setGroup] = useState("all");
  const [filter, setFilter] = useState("");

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

  const listed = entries.filter(
    (e) => GROUPS[group].test(e) && e.query.toLowerCase().includes(filter.trim().toLowerCase()),
  );
  const pick = (e: QueryEntry) => {
    setLive(null);
    setFailed(null);
    window.history.replaceState(null, "", `?q=${e.id}`);
  };
  const res = live ?? cached;

  return (
    <div>
      {API && <LiveSearch onResult={setLive} ready={ready ?? false} />}
      <div className="grid gap-6 lg:grid-cols-[17rem_minmax(0,1fr)]">
        <aside className="text-sm">
          <label className="block text-ink-2" htmlFor="group">
            {entries.length} saved test queries
          </label>
          <select
            id="group"
            value={group}
            onChange={(e) => setGroup(e.target.value)}
            className="mt-1 w-full rounded-lg border border-hairline bg-surface px-3 py-2"
          >
            {Object.entries(GROUPS).map(([key, g]) => (
              <option key={key} value={key}>
                {g.name} ({entries.filter(g.test).length})
              </option>
            ))}
          </select>
          <input
            type="search"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            placeholder="Filter the list"
            aria-label="Filter the list"
            className="mt-2 w-full rounded-lg border border-hairline bg-surface px-3 py-2 placeholder:text-ink-2"
          />
          <ul className="mt-2 h-56 overflow-y-auto rounded-lg border border-hairline bg-surface lg:h-[36rem]">
            {listed.map((e) => (
              <li key={e.id}>
                <button
                  type="button"
                  onClick={() => pick(e)}
                  aria-current={!live && e.id === entry.id ? "true" : undefined}
                  className="flex w-full cursor-pointer items-baseline gap-2 px-3 py-1.5 text-left hover:bg-wash aria-[current=true]:bg-wash aria-[current=true]:font-medium"
                >
                  <span className="min-w-0 flex-1 break-words">{e.query}</span>
                  <span className="text-xs text-ink-2 tabular-nums">
                    {signed(e.ndcg.l2 - e.ndcg.bm25, 2)}
                  </span>
                </button>
              </li>
            ))}
            {listed.length === 0 && <li className="px-3 py-2 text-ink-2">No query matches.</li>}
          </ul>
          <p className="mt-2 text-xs text-ink-2">
            The number is the change in NDCG@10 from BM25F to the full funnel.
          </p>
        </aside>
        <div className="min-w-0" aria-live="polite">
          <h3 className="text-2xl font-semibold tracking-tight">{live ? live.query : entry.query}</h3>
          {!live && entry.failure && (
            <p className="mt-1 text-sm">
              <a href={`/failures#q${entry.id}`} className="text-accent-ink underline underline-offset-2">
                Failure case: {entry.failure}
              </a>
            </p>
          )}
          <div className="mt-4">
            {res ? (
              <FunnelView key={live ? `live:${live.query}` : entry.id} res={res} />
            ) : failed === entry.id ? (
              <p className="text-sm">The saved result didn&rsquo;t load. Reload the page to try again.</p>
            ) : (
              <p className="text-sm text-ink-2">Loading…</p>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

function LiveSearch({
  onResult,
  ready,
}: {
  onResult: (res: SearchResponse) => void;
  ready: boolean;
}) {
  const [state, setState] = useState<"idle" | "busy" | "failed">("idle");
  async function search(form: FormData) {
    const q = String(form.get("q")).trim();
    if (!q) return;
    setState("busy");
    try {
      const r = await fetch(`${API}/search?${new URLSearchParams({ q })}`);
      if (!r.ok) throw new Error(String(r.status));
      onResult(await r.json());
      setState("idle");
    } catch {
      setState("failed");
    }
  }
  return (
    <form
      className="mb-6"
      onSubmit={(e) => {
        e.preventDefault();
        search(new FormData(e.currentTarget));
      }}
    >
      <div className="flex gap-2">
        <input
          name="q"
          type="search"
          required
          maxLength={300}
          placeholder="Search the demo catalog, for example “usb c hub”"
          aria-label="Live search"
          className="min-w-0 flex-1 rounded-lg border border-hairline bg-surface px-4 py-2.5 placeholder:text-ink-2"
        />
        <button
          type="submit"
          disabled={!ready || state === "busy"}
          className="cursor-pointer rounded-lg bg-accent-ink px-5 py-2.5 font-medium text-surface disabled:opacity-60"
        >
          Search
        </button>
      </div>
      {state === "failed" && (
        <p className="mt-2 text-sm">
          The search API at {API} didn&rsquo;t answer. Is <code>make demo</code> still running?
        </p>
      )}
    </form>
  );
}
