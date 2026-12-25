"use client";

import { useState } from "react";

import { kept, rankOf } from "@/components/Flow";
import { Badge, DataTable, Section } from "@/components/ui";
import type { DocTrace, SearchResponse } from "@/lib/schema";
import { f3, int, STAGE_NAMES, STAGE_SHORT } from "@/lib/site";

const TABS = {
  top: "Final top 10",
  rest: "Cut at the last step",
  lost: "Relevant, but lost earlier",
} as const;
type Tab = keyof typeof TABS;

type Props = { res: SearchResponse; active: string | null; onActive: (id: string | null) => void };

/** The numbers behind the drawing: what each stage did, and every product's rank at every stage. */
export function StageDetails({ res, active, onActive }: Props) {
  const judged = res.relevant_count != null;
  return (
    <>
      <Section
        title="What each stage did with this query"
        intro={
          <p>
            {Math.round(res.total_latency_ms)} ms in total on {judged ? "an M4 Pro CPU" : "this machine"}.{" "}
            {judged
              ? `People judged ${res.relevant_count} products in the catalog relevant to it, as an Exact match or a Substitute.`
              : "There are no human judgements for a live query, so there are no quality numbers."}
          </p>
        }
      >
        <DataTable
          caption="Every stage for this query"
          columns={[
            { head: "Stage" },
            { head: "Products in", align: "right" },
            { head: "Products out", align: "right" },
            { head: "Time", align: "right" },
            ...(judged
              ? [
                  { head: "Relevant kept", align: "right" as const },
                  { head: "NDCG@10", align: "right" as const },
                ]
              : []),
          ]}
          rows={res.stages.map((s) => [
            <span key="n" className="font-semibold">{s.label}</span>,
            int(s.input_count),
            int(s.output_count),
            `${s.latency_ms.toFixed(s.latency_ms < 10 ? 1 : 0)} ms`,
            ...(judged
              ? [
                  s.metrics?.relevant_kept === undefined
                    ? "–"
                    : `${Math.round(s.metrics.relevant_kept * res.relevant_count!)} of ${res.relevant_count}`,
                  s.metrics?.["ndcg@10"] === undefined ? "–" : f3(s.metrics["ndcg@10"]),
                ]
              : []),
          ])}
        />
      </Section>
      <Ranks res={res} active={active} onActive={onActive} />
    </>
  );
}

function Ranks({ res, active, onActive }: Props) {
  const [tab, setTab] = useState<Tab>("top");
  const judged = res.relevant_count != null;
  const l1Keeps = kept(res, "l1");

  const tabOf = (d: DocTrace): Tab => {
    const [l1, l2] = [rankOf(d, "l1"), rankOf(d, "l2")];
    if (l2 !== null && l2 <= 10) return "top";
    return l1 !== null && l1 <= l1Keeps ? "rest" : "lost";
  };
  const whereLost = (d: DocTrace) => {
    const l1 = rankOf(d, "l1");
    if (l1 !== null) return `L1 ranked it ${l1}, it keeps ${l1Keeps}`;
    if (rankOf(d, "bm25") !== null || rankOf(d, "dense") !== null)
      return `Found by a retriever, but not in the fused top ${kept(res, "hybrid")}`;
    return "Neither retriever found it";
  };

  const groups: Record<Tab, DocTrace[]> = { top: [], rest: [], lost: [] };
  for (const d of res.docs) groups[tabOf(d)].push(d);
  const docs = groups[tab];
  const tabs = (Object.keys(TABS) as Tab[]).filter((t) => t !== "lost" || judged);

  return (
    <Section wide title="Where each product ranked">
      <div className="flex flex-wrap gap-x-7 gap-y-1" role="tablist" aria-label="Products to show">
        {tabs.map((t) => (
          <button
            key={t}
            type="button"
            role="tab"
            aria-selected={tab === t}
            onClick={() => setTab(t)}
            className="cursor-pointer border-b-2 border-transparent py-1.5 text-sm text-ink-2 hover:text-ink aria-selected:border-accent aria-selected:font-semibold aria-selected:text-ink"
          >
            {TABS[t]} ({groups[t].length})
          </button>
        ))}
      </div>

      {docs.length === 0 ? (
        <p className="mt-6">{tab === "lost" ? "None: L1 kept every relevant product." : "No products here."}</p>
      ) : (
        <>
          <ul className="mt-4 text-sm sm:hidden">
            {docs.map((d) => (
              <li key={d.product_id} className="border-t border-hairline py-3">
                <span className="line-clamp-2">{d.title || "(no title)"}</span>
                {tab === "lost" && <span className="text-ink-2">{whereLost(d)}</span>}
                <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-ink-2 tabular-nums">
                  {judged && <Badge label={d.label} />}
                  {STAGE_NAMES.map((s) => (
                    <span key={s}>
                      {STAGE_SHORT[s]} <span className="font-semibold text-ink">{rankOf(d, s) ?? "–"}</span>
                    </span>
                  ))}
                </div>
              </li>
            ))}
          </ul>
          <table className="mt-4 hidden w-full text-sm sm:table">
            <thead className="text-ink-2">
              <tr className="border-b border-axis">
                <th scope="col" className="px-3 py-2 text-left font-normal">Product</th>
                {judged && <th scope="col" className="px-3 py-2 text-left font-normal">Judgement</th>}
                {STAGE_NAMES.map((s) => (
                  <th key={s} scope="col" className="w-20 px-3 py-2 text-right font-normal">
                    {STAGE_SHORT[s]}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {docs.map((d) => (
                <tr
                  key={d.product_id}
                  onPointerEnter={() => onActive(d.product_id)}
                  onPointerLeave={() => onActive(null)}
                  className={`border-b border-hairline align-top ${active === d.product_id ? "bg-tint" : ""}`}
                >
                  <td className="px-3 py-2.5">
                    <span className="line-clamp-2">{d.title || "(no title)"}</span>
                    {tab === "lost" && <span className="text-ink-2">{whereLost(d)}</span>}
                  </td>
                  {judged && (
                    <td className="px-3 py-2.5">
                      <Badge label={d.label} />
                    </td>
                  )}
                  {STAGE_NAMES.map((s) => (
                    <td
                      key={s}
                      className={`px-3 py-2.5 text-right tabular-nums ${s === "l2" ? "font-semibold" : ""}`}
                      title={d.stages[s]?.score != null ? `score ${d.stages[s].score}` : undefined}
                    >
                      {rankOf(d, s) ?? <span className="text-ink-2">–</span>}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
          <p className="mt-3 text-sm text-ink-2">
            Numbers are ranks at each stage. A dash means the product was not in that list.
            <span className="hidden sm:inline"> Hover over a rank for its score.</span>
          </p>
        </>
      )}
    </Section>
  );
}
