import type { Metadata } from "next";
import Link from "next/link";

import { Compare } from "@/components/charts";
import { Badge, PageTitle, Section } from "@/components/ui";
import { loadQuery, results } from "@/lib/data";

export const metadata: Metadata = { title: "Failure cases" };

const GROUPS: Record<string, { title: string; text: string }> = {
  retrieval: { title: "Lost in retrieval", text: "These lose a lot because relevant products never became candidates." },
  l1_cut: { title: "Lost at L1’s cut", text: "These lose a lot because L1 did not keep relevant candidates in its 50." },
  l2_order: { title: "Wrong final order", text: "These lose a lot because the last 50 are in the wrong order." },
  regression: { title: "Worse than BM25F", text: "Keyword search alone scores much higher on these." },
  unjudged: { title: "Missing judgements", text: "These lose a lot because nobody judged products in the top 10, and those count as irrelevant." },
};
const CAUSES: Record<string, string> = {
  system: "The ranking is at fault",
  labels: "The labels are at fault",
  both: "Ranking and labels are both at fault",
};

export default async function Failures() {
  const cases = await Promise.all(
    results.failures.map(async (c) => {
      const res = await loadQuery(c.query_id);
      return { ...c, top: res.docs.filter((d) => (d.stages.l2?.rank ?? 99) <= 10) };
    }),
  );
  const count = (cause: string) => cases.filter((c) => c.cause === cause).length;
  return (
    <>
      <PageTitle title="Failure cases">
        <p>
          {cases.length} test queries, drawn at random from the ones that lose the most, not picked by
          hand. The ranking is at fault in {count("system")}, the labels in {count("labels")}, and both
          in {count("both")}. The most common mistake of the system is ignoring an exclusion:
          it treats &ldquo;without melatonin&rdquo; as a request for melatonin.
        </p>
        <p>
          The explanations were written by Claude, an AI model, from the result lists. They are
          readings, not measurements.
        </p>
      </PageTitle>
      {Object.entries(GROUPS).map(([group, g]) => (
        <Section key={group} title={g.title} intro={<p>{g.text}</p>}>
          <ol className="border-t border-axis">
            {cases
              .filter((c) => c.group === group)
              .map((c) => (
                <li
                  key={c.query_id}
                  id={`q${c.query_id}`}
                  className="grid scroll-mt-6 gap-x-12 gap-y-4 border-b border-hairline py-7 target:-mx-4 target:bg-tint target:px-4 xl:grid-cols-[minmax(0,1fr)_17rem]"
                >
                  <div>
                    <h3 className="text-xl leading-tight">{c.query}</h3>
                    <p className="mt-1 text-sm text-ink-2">{CAUSES[c.cause]}</p>
                    <p className="mt-3 max-w-2xl">
                      <strong className="font-semibold">{c.reason}.</strong> {c.explanation}
                    </p>
                    <p className="mt-3">
                      <Link href={`/?q=${c.query_id}`} className="link">
                        Follow it through the funnel
                      </Link>
                    </p>
                  </div>
                  <Compare metric="NDCG@10" rows={[["BM25F", c["ndcg@10_bm25"]], ["Funnel", c["ndcg@10_final"]]]} />
                  <details className="text-sm xl:col-span-2">
                    <summary className="w-fit cursor-pointer text-ink-2 hover:text-ink">Show the final top 10</summary>
                    <ol className="mt-3 max-w-3xl">
                      {c.top.map((d, i) => (
                        <li key={d.product_id} className="flex gap-3 border-t border-hairline py-2">
                          <span className="w-5 shrink-0 text-right text-ink-2 tabular-nums">{i + 1}</span>
                          <span className="min-w-0 flex-1">{d.title}</span>
                          <Badge label={d.label} />
                        </li>
                      ))}
                    </ol>
                  </details>
                </li>
              ))}
          </ol>
        </Section>
      ))}
    </>
  );
}
