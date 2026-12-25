"use client";

import { useState } from "react";

import { Movement } from "@/components/Movement";
import { Badge } from "@/components/ui";
import type { DocTrace, SearchResponse } from "@/lib/schema";
import { f3, int, STAGE_NAMES, STAGE_SHORT } from "@/lib/site";

const L1_KEEP = 50;
const rank = (d: DocTrace, stage: string) => d.stages[stage]?.rank ?? null;

const TABS = {
  top: "Final top 10",
  rest: "Cut at the last step",
  lost: "Relevant, but lost earlier",
} as const;
type Tab = keyof typeof TABS;

function tabOf(d: DocTrace): Tab {
  const [l1, l2] = [rank(d, "l1"), rank(d, "l2")];
  if (l2 !== null && l2 <= 10) return "top";
  return l1 !== null && l1 <= L1_KEEP ? "rest" : "lost";
}

function whereLost(d: DocTrace): string {
  const l1 = rank(d, "l1");
  if (l1 !== null) return `L1 ranked it ${l1}, it keeps ${L1_KEEP}`;
  if (rank(d, "bm25") !== null || rank(d, "dense") !== null)
    return "Found by a retriever, but not in the fused top 500";
  return "Neither retriever found it";
}

export function FunnelView({ res }: { res: SearchResponse }) {
  const [tab, setTab] = useState<Tab>("top");
  const [active, setActive] = useState<string | null>(null);
  const judged = res.relevant_count != null;
  const groups: Record<Tab, DocTrace[]> = { top: [], rest: [], lost: [] };
  for (const d of res.docs) groups[tabOf(d)].push(d);
  const docs = groups[tab];
  const tabs = (Object.keys(TABS) as Tab[]).filter((t) => t !== "lost" || judged);

  return (
    <div>
      <ol className="grid grid-cols-2 gap-2 sm:grid-cols-3 xl:grid-cols-5">
        {res.stages.map((s) => (
          <li key={s.name} className="rounded-lg border border-hairline bg-surface p-3 text-sm">
            <div className="font-medium">{s.label}</div>
            <div className="mt-1 tabular-nums">
              {int(s.input_count)} → {int(s.output_count)}
            </div>
            <dl className="mt-2 grid grid-cols-[1fr_auto] gap-x-2 text-xs text-ink-2 tabular-nums">
              <dt>Time</dt>
              <dd className="text-right">{s.latency_ms.toFixed(s.latency_ms < 10 ? 1 : 0)} ms</dd>
              {s.metrics?.["ndcg@10"] !== undefined && (
                <>
                  <dt>NDCG@10</dt>
                  <dd className="text-right">{f3(s.metrics["ndcg@10"])}</dd>
                </>
              )}
              {s.metrics?.relevant_kept !== undefined && res.relevant_count != null && (
                <>
                  <dt>Relevant kept</dt>
                  <dd className="text-right">
                    {Math.round(s.metrics.relevant_kept * res.relevant_count)} of {res.relevant_count}
                  </dd>
                </>
              )}
            </dl>
          </li>
        ))}
      </ol>
      <p className="mt-2 text-sm text-ink-2">
        {Math.round(res.total_latency_ms)} ms in total on {judged ? "an M4 Pro CPU" : "this machine"}.{" "}
        {judged
          ? "Relevant means judged Exact or Substitute for this query."
          : "No human judgements for a live query, so there are no quality numbers."}
      </p>

      <div className="mt-6 flex flex-wrap gap-2 text-sm" role="tablist" aria-label="Products to show">
        {tabs.map((t) => (
          <button
            key={t}
            type="button"
            role="tab"
            aria-selected={tab === t}
            onClick={() => setTab(t)}
            className="cursor-pointer rounded-full border border-hairline bg-surface px-3 py-1 text-ink-2 hover:text-ink aria-selected:border-accent aria-selected:bg-wash aria-selected:text-ink"
          >
            {TABS[t]} ({groups[t].length})
          </button>
        ))}
      </div>

      {docs.length === 0 ? (
        <p className="mt-6 text-sm text-ink-2">
          {tab === "lost" ? "None: L1 kept every relevant product." : "No products here."}
        </p>
      ) : (
        <>
          <Movement docs={docs} judged={judged} active={active} onActive={setActive} />
          <ul className="mt-4 text-sm sm:hidden">
            {docs.map((d) => (
              <li key={d.product_id} className="border-t border-hairline py-2">
                <span className="line-clamp-2">{d.title || "(no title)"}</span>
                {tab === "lost" && <span className="text-xs text-ink-2">{whereLost(d)}</span>}
                <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-ink-2 tabular-nums">
                  {judged && <Badge label={d.label} />}
                  {STAGE_NAMES.map((s) => (
                    <span key={s}>
                      {STAGE_SHORT[s]} <span className="text-ink">{rank(d, s) ?? "–"}</span>
                    </span>
                  ))}
                </div>
              </li>
            ))}
          </ul>
          <div className="mt-4 hidden sm:block">
            <table className="w-full text-sm">
              <thead className="text-ink-2">
                <tr>
                  <th scope="col" className="py-2 pr-4 text-left font-normal">Product</th>
                  {judged && <th scope="col" className="py-2 pr-4 text-left font-normal">Judgement</th>}
                  {STAGE_NAMES.map((s) => (
                    <th key={s} scope="col" className="py-2 pr-3 text-right font-normal last:pr-0">
                      {STAGE_SHORT[s]}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {docs.map((d) => (
                  <tr
                    key={d.product_id}
                    onPointerEnter={() => setActive(d.product_id)}
                    onPointerLeave={() => setActive(null)}
                    className={`border-t border-hairline align-top ${active === d.product_id ? "bg-wash" : ""}`}
                  >
                    <td className="py-2 pr-4">
                      <span className="line-clamp-2">{d.title || "(no title)"}</span>
                      {tab === "lost" && <span className="text-xs text-ink-2">{whereLost(d)}</span>}
                    </td>
                    {judged && (
                      <td className="py-2 pr-4">
                        <Badge label={d.label} />
                      </td>
                    )}
                    {STAGE_NAMES.map((s) => (
                      <td
                        key={s}
                        className="py-2 pr-3 text-right tabular-nums last:pr-0"
                        title={d.stages[s]?.score != null ? `score ${d.stages[s].score}` : undefined}
                      >
                        {rank(d, s) ?? <span className="text-ink-2">–</span>}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="mt-2 text-xs text-ink-2">
            Numbers are ranks at each stage; a dash means the product was not in that list.
            <span className="hidden sm:inline"> Hover a rank for its score.</span>
          </p>
        </>
      )}
    </div>
  );
}
