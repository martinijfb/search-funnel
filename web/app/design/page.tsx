import type { Metadata } from "next";
import Link from "next/link";
import type { ReactNode } from "react";

import { Compare } from "@/components/charts";
import { PageTitle, Section } from "@/components/ui";
import { results } from "@/lib/data";
import { f3, pct, REPO, signed } from "@/lib/site";

export const metadata: Metadata = { title: "Design decisions" };

const { crossEncoders, l1Training, leakage, openai, recall500, test, unjudgedCheck } = results;

/** One decision, with its numbers next to it when they compare a few systems. */
function Point({ title, figure, children }: { title: string; figure?: ReactNode; children: ReactNode }) {
  return (
    <div className="grid gap-x-12 gap-y-4 border-b border-hairline py-7 xl:grid-cols-[minmax(0,1fr)_19rem]">
      <div>
        <h3 className="text-lg leading-tight">{title}</h3>
        <div className="mt-2 max-w-2xl space-y-2">{children}</div>
      </div>
      {figure && <div className="xl:mt-1">{figure}</div>}
    </div>
  );
}

/** Recall@500 gained by fine-tuning, on one set of queries. */
function gain(model: string, set: string) {
  const row = leakage.find((r) => r.model === model && r["query set"] === set);
  if (!row) throw new Error(`no leakage row for ${model} on ${set}`);
  return signed(row.gain);
}

export default function Design() {
  const judgedOnly = l1Training.lambdamart_judged["ndcg@10"].mean;
  const withZeros = l1Training.lambdamart_zero["ndcg@10"].mean;
  const pulledIn = unjudgedCheck["pulled into top 10"];
  const pushedOut = unjudgedCheck["pushed out of top 10"];
  const l1 = crossEncoders.l1["ndcg@10"].mean;
  const [theirs, mine] = [openai.systems["openai-3-small"], openai.systems["bge-small-ft60"]];
  return (
    <>
      <PageTitle title="Design decisions">
        <p>
          Why the funnel looks the way it does, what I tried that didn&rsquo;t work, and what it still
          can&rsquo;t do. Numbers here are on validation queries unless they say test, because that is
          where the decisions were made.
        </p>
      </PageTitle>

      <Section title="Decisions">
        <div className="border-t border-axis">
          <Point
            title="Two retrievers, combined by rank"
            figure={
              <Compare
                metric="Recall@500, test"
                rows={[
                  ["Keywords", test.systems.bm25["recall@500"].mean],
                  ["Embeddings", test.systems.dense["recall@500"].mean],
                  ["Both", test.systems.hybrid["recall@500"].mean],
                ]}
              />
            }
          >
            <p>
              Keyword search and embeddings miss different products. BM25 over all product fields
              already beats titles alone ({f3(recall500.titleOnly)} to {f3(recall500.bm25f)}{" "}
              Recall@500). On test, adding the bi-encoder takes it from{" "}
              {f3(test.systems.bm25["recall@500"].mean)} to {f3(test.systems.hybrid["recall@500"].mean)}.
              Fusing ranks instead of scores avoids having to put two unrelated scales on one axis.
            </p>
          </Point>
          <Point
            title="My own embedding model, although OpenAI’s finds more"
            figure={
              <Compare
                metric="Recall@500, test, exact search"
                rows={[
                  ["OpenAI", theirs["recall@500"]],
                  ["Before training", openai.systems["bge-small"]["recall@500"]],
                  ["Mine", mine["recall@500"]],
                ]}
              />
            }
          >
            <p>
              I wanted my fine-tuned bge-small to beat OpenAI&rsquo;s text-embedding-3-small, and it
              doesn&rsquo;t. On test, training closed about half of the gap in Recall@500. With keyword
              search added, OpenAI still leads, {f3(openai.systems["hybrid_openai-3-small"]["recall@500"])} to{" "}
              {f3(openai.systems["hybrid_bge-small-ft60"]["recall@500"])}. NDCG@10 shows no clear
              difference, and on judged products only OpenAI is slightly ahead (
              {f3(theirs["ndcg@10_judged"])} to {f3(mine["ndcg@10_judged"])}).
            </p>
            <p>
              I kept mine because it is free and runs on a laptop, with vectors a quarter of the size.
              OpenAI&rsquo;s took {Math.round(openai.openai.encode_p50)} ms per query over the internet.
              Its model never saw this data and mine trained on it, and both read the same shortened
              product text.
            </p>
          </Point>
          <Point title="The encoders and the rankers train on different queries">
            <p>
              LightGBM uses the bi-encoder&rsquo;s similarity as a feature. If both train on the same
              queries, that feature looks better in training than it will be in use. Fine-tuning on every
              training query improved Recall@500 by {gain("bge-small-ft", "ltr")} on queries the
              model had seen and {gain("bge-small-ft", "val")} on new ones.
            </p>
            <p>
              So 60% of the training queries go to the encoders and 40% to the rankers. The price is a
              slightly weaker retriever: {f3(recall500.hybridEncoderPart)} hybrid Recall@500 instead of{" "}
              {f3(recall500.hybridAllTrain)}.
            </p>
          </Point>
          <Point
            title="The rankers train on what retrieval really returns"
            figure={
              <Compare
                metric="NDCG@10 of L1, by training data"
                rows={[
                  ["Judged only", judgedOnly],
                  ["All candidates", withZeros],
                ]}
              />
            }
          >
            <p>
              Only about 3% of the 500 candidates per query have a human judgement. Training on those
              alone gives an L1 with NDCG@10 of {f3(judgedOnly)}, no real gain over the hybrid&rsquo;s{" "}
              {f3(l1Training.hybrid["ndcg@10"].mean)}. Adding the unjudged candidates as irrelevant
              gives {f3(withZeros)}: L1&rsquo;s job is to separate plausible products from junk, and
              most judged products are relevant.
            </p>
          </Point>
          <Point
            title="The cross-encoder is a feature, not the last word"
            figure={
              <Compare
                metric="NDCG@10, test"
                rows={[
                  ["L1 alone", test.systems.lambdamart["ndcg@10"].mean],
                  ["Sorted by it", test.systems.ce_only["ndcg@10"].mean],
                  ["As a feature", test.systems.final["ndcg@10"].mean],
                ]}
              />
            }
          >
            <p>
              Sorting by the cross-encoder&rsquo;s score gives the best order of judged products but
              lowers NDCG@10 on test from {f3(test.systems.lambdamart["ndcg@10"].mean)} to{" "}
              {f3(test.systems.ce_only["ndcg@10"].mean)}. Giving that score to a second LightGBM
              model, next to the other 30 features, raises it to {f3(test.systems.final["ndcg@10"].mean)}.
            </p>
          </Point>
          <Point title="Two versions of NDCG, always">
            <p>
              ESCI judges about 20 products per query out of 1.2 million. Counting the rest as
              irrelevant punishes a system for finding good products nobody looked at, and ignoring
              them hides junk. I report both, and the share of unjudged products next to them.
            </p>
            <p>
              A small blind check suggests the penalty is partly unfair. Of {pulledIn.n} unjudged
              products that a cross-encoder pulled into the top 10, {pct(pulledIn.relevant)} looked
              relevant, and so did {pct(pushedOut.relevant)} of the {pushedOut.n} it pushed out. An AI
              model gave those labels, and the sample is too small to rule out a real difference.
            </p>
          </Point>
          <Point title="Live search runs without PyTorch or LightGBM">
            <p>
              On macOS, FAISS crashed or hung whenever it shared a process with either of them, because
              each brings its own copy of the OpenMP threading library. The API runs FAISS next to ONNX
              Runtime, with every model converted. A test checks that it ranks products the way the
              offline runs behind the results tables did.
            </p>
          </Point>
        </div>
      </Section>

      <Section title="What didn’t work">
        <div className="border-t border-axis">
          <Point
            title="Rerankers off the shelf"
            figure={
              <Compare
                metric="NDCG@10"
                rows={[
                  ["bge-reranker-base", crossEncoders["ce-bge-base"]["ndcg@10"].mean],
                  ["MiniLM", crossEncoders["ce-minilm"]["ndcg@10"].mean],
                  ["L1", l1],
                ]}
              />
            }
          >
            <p>
              Trained on web passages, neither one beat L1&rsquo;s NDCG@10 of {f3(l1)}: MiniLM scored{" "}
              {f3(crossEncoders["ce-minilm"]["ndcg@10"].mean)} and the much larger bge-reranker-base{" "}
              {f3(crossEncoders["ce-bge-base"]["ndcg@10"].mean)}, at about six times the running time. So I
              fine-tuned the small one.
            </p>
          </Point>
          <Point
            title="Negatives from a different place than the positives"
            figure={
              <Compare
                metric="NDCG@10 of the cross-encoder"
                rows={[
                  ["Mixed sources", crossEncoders["ce-minilm-bce-mixed"]["ndcg@10"].mean],
                  ["Same top 50", crossEncoders["ce-minilm-bce-top50"]["ndcg@10"].mean],
                ]}
              />
            }
          >
            <p>
              One cross-encoder trained on every judged product, plus unjudged ones from L1&rsquo;s top
              50 as irrelevant. In that data, being a strong match predicted &ldquo;irrelevant&rdquo;,
              and the model learned it: NDCG@10 of{" "}
              {f3(crossEncoders["ce-minilm-bce-mixed"]["ndcg@10"].mean)}. Taking both from the same top 50
              brought it back to {f3(crossEncoders["ce-minilm-bce-top50"]["ndcg@10"].mean)}.
            </p>
          </Point>
          <Point title="Smaller int8 models for the live demo">
            <p>
              They changed the ranking and were no faster on an M4 Pro. Splitting the
              cross-encoder&rsquo;s work into many small batches of similar length helped instead.
            </p>
          </Point>
        </div>
      </Section>

      <Section title="What it can’t do yet">
        <ul className="max-w-2xl list-disc space-y-3 pl-5">
          <li>
            Exclusions. &ldquo;Without&rdquo; and &ldquo;not&rdquo; are ignored, or even read as a
            request. See the{" "}
            <Link href="/failures" className="link">
              failure cases
            </Link>
            .
          </li>
          <li>Other languages. Both encoders are English models, and some ESCI queries are in Spanish.</li>
          <li>
            Prices, popularity or clicks. The dataset has none, so &ldquo;$5 or less&rdquo; can&rsquo;t be
            answered.
          </li>
          <li>Spelling correction. Embeddings cover some typos, but nothing handles them on purpose.</li>
        </ul>
        <p className="mt-6 max-w-2xl">
          The{" "}
          <a href={`${REPO}/tree/main/reports`} className="link">
            reports in the repo
          </a>{" "}
          have the full tables for every phase.
        </p>
      </Section>
    </>
  );
}
