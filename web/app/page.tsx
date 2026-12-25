import Link from "next/link";
import { Suspense } from "react";

import { Explorer, ExplorerFromUrl } from "@/components/Explorer";
import { Section } from "@/components/ui";
import { loadQuery, queries, results } from "@/lib/data";
import { f3, int } from "@/lib/site";

const FIRST = "3522"; // "3/16 allen wrench": chosen because its products move a lot

const { systems } = results.test;
const STEPS = [
  ["Retrieve", int(results.catalog), "BM25F and a fine-tuned bi-encoder search the whole catalog. Their lists are fused into 500 candidates."],
  ["Rank (L1)", "500", "LightGBM scores every candidate on 30 features and keeps 50."],
  ["Re-rank (L2)", "50", "A fine-tuned cross-encoder reads each query and product together. Its score joins the features of a second LightGBM model."],
  ["Show", "10", "The ranked list is the product. No text is generated."],
];

export default async function Home() {
  const initial = await loadQuery(FIRST);
  const tiles = [
    {
      name: "Relevant products found (Recall@500)",
      from: systems.bm25["recall@500"].mean,
      to: systems.final["recall@500"].mean,
    },
    { name: "Quality of the top 10 (NDCG@10)", from: systems.bm25["ndcg@10"].mean, to: systems.final["ndcg@10"].mean },
    { name: "First Exact match (MRR@10)", from: systems.bm25["mrr@10_exact"].mean, to: systems.final["mrr@10_exact"].mean },
  ];
  return (
    <>
      <h1 className="max-w-3xl text-3xl font-semibold tracking-tight sm:text-4xl">
        Product search in stages, from {(results.catalog / 1e6).toFixed(1)} million products to ten
      </h1>
      <p className="mt-4 max-w-3xl text-ink-2">
        Each stage costs less per product than the next and only has to hand over a good list. I trained and
        measured every one on its own, on Amazon&rsquo;s public Shopping Queries Dataset (ESCI).
      </p>

      <ol className="mt-8 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {STEPS.map(([name, size, text]) => (
          <li key={name} className="rounded-xl border border-hairline bg-surface p-4">
            <div className="text-sm text-ink-2">{name}</div>
            <div className="mt-1 text-2xl font-semibold">{size}</div>
            <p className="mt-2 text-sm text-ink-2">{text}</p>
          </li>
        ))}
      </ol>

      <Section
        title="What the funnel adds over keyword search"
        intro={
          <>
            BM25F alone, then the full funnel, on the {int(results.queries.test)} test queries.{" "}
            <Link href="/results" className="text-accent-ink underline underline-offset-2">
              All results
            </Link>
          </>
        }
      >
        <dl className="grid gap-3 sm:grid-cols-3">
          {tiles.map((t) => (
            <div key={t.name} className="rounded-xl border border-hairline bg-surface p-4">
              <dt className="text-sm text-ink-2">{t.name}</dt>
              <dd className="mt-1 text-2xl font-semibold">
                {f3(t.from)} → {f3(t.to)}
              </dd>
            </div>
          ))}
        </dl>
      </Section>

      <Section
        id="explore"
        title="Follow a query through the funnel"
        intro={
          <>
            Real results on the full catalog, saved with every product&rsquo;s rank at every stage.
            The queries are the 15 written-up failure cases and a random sample, spread over rare and
            common words, with extra &ldquo;without&rdquo; and &ldquo;not&rdquo; queries. None was
            picked by its score. The one shown first was chosen because its products move a lot between
            stages. Queries about adult, drug, weapon or medical products, or with explicit product
            titles, are left out.
          </>
        }
      >
        <Suspense fallback={<Explorer entries={queries} initial={initial} />}>
          <ExplorerFromUrl entries={queries} initial={initial} />
        </Suspense>
      </Section>
    </>
  );
}
