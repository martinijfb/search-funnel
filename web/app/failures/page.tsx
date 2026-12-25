import type { Metadata } from "next";
import Link from "next/link";

import { Badge, Card, PageTitle } from "@/components/ui";
import { loadQuery, results } from "@/lib/data";

export const metadata: Metadata = { title: "Failure cases" };

const GROUPS: Record<string, string> = {
  retrieval: "Lost in retrieval",
  l1_cut: "Lost at L1's cut",
  l2_order: "Wrong final order",
  regression: "Worse than BM25F",
  unjudged: "Missing judgements",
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
        <p className="mt-2 text-sm">
          The explanations were written by Claude, an AI model, from the result lists. They are
          readings, not measurements.
        </p>
      </PageTitle>
      <ol className="mt-10 space-y-4">
        {cases.map((c) => (
          <li key={c.query_id} id={`q${c.query_id}`} className="scroll-mt-6">
            <Card>
              <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1">
                <h2 className="text-lg font-semibold">{c.query}</h2>
                <span className="text-sm text-ink-2 tabular-nums">
                  NDCG@10: BM25F {c["ndcg@10_bm25"].toFixed(2)}, funnel {c["ndcg@10_final"].toFixed(2)}
                </span>
              </div>
              <p className="mt-1 text-sm text-ink-2">
                {GROUPS[c.group]}. {CAUSES[c.cause]}.
              </p>
              <p className="mt-3 max-w-3xl">
                <strong className="font-medium">{c.reason}.</strong> {c.explanation}
              </p>
              <details className="mt-3 text-sm">
                <summary className="cursor-pointer text-ink-2 hover:text-ink">Show the final top 10</summary>
                <ol className="mt-2 list-decimal space-y-1 pl-8">
                  {c.top.map((d) => (
                    <li key={d.product_id}>
                      {d.title} <Badge label={d.label} />
                    </li>
                  ))}
                </ol>
              </details>
              <p className="mt-3 text-sm">
                <Link href={`/?q=${c.query_id}#explore`} className="text-accent-ink underline underline-offset-2">
                  Follow it through the funnel
                </Link>
              </p>
            </Card>
          </li>
        ))}
      </ol>
    </>
  );
}
