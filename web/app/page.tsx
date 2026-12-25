import Link from "next/link";
import { Suspense } from "react";

import { Compare } from "@/components/charts";
import { Explorer, ExplorerFromUrl } from "@/components/Explorer";
import { Section } from "@/components/ui";
import { loadQuery, queries, results } from "@/lib/data";
import { int } from "@/lib/site";

const FIRST = "3522"; // "3/16 allen wrench": chosen because its products move a lot

const { systems } = results.test;
const recall = (s: "bm25" | "hybrid") => systems[s]["recall@500"].mean;
const ndcg = (s: "bm25" | "hybrid" | "lambdamart" | "final") => systems[s]["ndcg@10"].mean;

const FOUND = "Relevant products found (Recall@500)";
const TOP = "Quality of the top 10 (NDCG@10)";
const STAGES = [
  {
    size: int(results.catalog),
    name: "Two searches over everything",
    text: "BM25F matches the query’s words in every product field. A bge-small encoder, fine-tuned on shopping queries, matches its meaning. The two rankings are fused into 500 candidates.",
    gain: <Compare metric={FOUND} rows={[["Words only", recall("bm25")], ["Both", recall("hybrid")]]} />,
  },
  {
    size: "500",
    name: "First ranker, L1",
    text: "A LightGBM LambdaMART model scores every candidate on 30 features and keeps 50.",
    gain: <Compare metric={TOP} rows={[["Before", ndcg("hybrid")], ["After", ndcg("lambdamart")]]} />,
  },
  {
    size: "50",
    name: "Second ranker, L2",
    text: "A fine-tuned cross-encoder reads the query and each product together. A second LightGBM model combines its score with the 30 features.",
    gain: <Compare metric={TOP} rows={[["Before", ndcg("lambdamart")], ["After", ndcg("final")]]} />,
  },
  {
    size: "10",
    name: "The results",
    text: "The ranked list is the product. No text is generated.",
    gain: <Compare metric={TOP} rows={[["Words only", ndcg("bm25")], ["Whole funnel", ndcg("final")]]} />,
  },
];

export default async function Home() {
  const initial = await loadQuery(FIRST);
  const title = (
    <>
      <h1 className="text-4xl leading-[1.1] tracking-[-0.025em] lg:text-5xl">
        <span className="lg:block">{(results.catalog / 1e6).toFixed(1)} million products in,</span> ten results out
      </h1>
      <p className="mt-4 max-w-xl text-ink-2">
        A product search engine built in stages. Each one looks harder at fewer products, and each was
        trained or tuned and measured on its own.
      </p>
    </>
  );
  return (
    <>
      <Suspense
        fallback={
          <Explorer entries={queries} initial={initial}>
            {title}
          </Explorer>
        }
      >
        <ExplorerFromUrl entries={queries} initial={initial}>
          {title}
        </ExplorerFromUrl>
      </Suspense>

      <Section
        wide
        title="What each stage adds"
        intro={
          <p>
            Averages over the {int(results.queries.test)} test queries of Amazon&rsquo;s public Shopping
            Queries Dataset. The{" "}
            <Link href="/results" className="link">
              results page
            </Link>{" "}
            has every metric, interval and timing.
          </p>
        }
      >
        <ol className="border-t border-axis">
          {STAGES.map((s) => (
            <li
              key={s.name}
              className="grid gap-x-14 gap-y-4 border-b border-hairline py-7 lg:grid-cols-[11rem_minmax(0,1fr)_24rem]"
            >
              <div className="text-3xl leading-none font-semibold tracking-tight">{s.size}</div>
              <div>
                <h3 className="text-lg leading-tight">{s.name}</h3>
                <p className="mt-1.5 max-w-lg text-ink-2">{s.text}</p>
              </div>
              {s.gain}
            </li>
          ))}
        </ol>
      </Section>

      <Section title="Which queries are here">
        <div className="max-w-2xl space-y-2">
          <p>
            {queries.length} real test queries, searched on the full catalog: the {results.failures.length}{" "}
            written-up failures and a random sample, spread over rare and common words, with extra
            &ldquo;without&rdquo; and &ldquo;not&rdquo; queries. None was picked by its score.
          </p>
          <p>
            The one shown first was chosen because its products move a lot between stages. Queries about
            adult, drug, weapon or medical products, or with explicit product titles, are left out.
          </p>
        </div>
      </Section>
    </>
  );
}
