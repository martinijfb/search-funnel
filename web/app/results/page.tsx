import type { Metadata } from "next";

import { Bars, Effects, SegmentedBar } from "@/components/charts";
import { LineChart, type Series } from "@/components/LineChart";
import { Card, DataTable, PageTitle, Section, TableView } from "@/components/ui";
import { comparison, results } from "@/lib/data";
import { f3, int, pct, pValue, signed } from "@/lib/site";

export const metadata: Metadata = { title: "Results" };

const { test, val, latency, depth, ablation, task1 } = results;

const LADDER = [
  { key: "bm25", name: "BM25F", ms: "bm25" },
  { key: "dense", name: "Dense (fine-tuned bge-small)", ms: "dense", metric: "recall@500", before: "bm25" },
  { key: "hybrid", name: "Hybrid (both, fused)", ms: "hybrid", metric: "recall@500", before: "dense" },
  { key: "pointwise", name: "+ LightGBM, pointwise", ms: "pointwise", metric: "ndcg@10", before: "hybrid" },
  { key: "lambdamart", name: "+ LightGBM, LambdaMART (L1)", ms: "lambdamart", metric: "ndcg@10", before: "pointwise" },
  { key: "final", name: "+ cross-encoder score (L2)", ms: "final", metric: "ndcg@10", before: "lambdamart" },
] as const;

const METRICS = [
  { key: "recall@500", name: "Recall@500" },
  { key: "ndcg@10", name: "NDCG@10" },
  { key: "ndcg@10_judged", name: "NDCG@10, judged only" },
  { key: "mrr@10_exact", name: "MRR@10, Exact" },
] as const;

const METRIC_NAME: Record<string, string> = Object.fromEntries(METRICS.map((m) => [m.key, m.name]));
const interval = (t: { ci_low: number; ci_high: number }) =>
  `[${signed(t.ci_low)}, ${signed(t.ci_high)}]`;

/** A number with a thin bar, so a column can be read as a chart. */
function Meter({ value, max }: { value: number; max: number }) {
  return (
    <span className="inline-block w-24 text-left">
      <span className="tabular-nums">{f3(value)}</span>
      <span className="mt-1 block h-1 rounded-r bg-accent" style={{ width: `${(100 * value) / max}%` }} />
    </span>
  );
}

function Ladder() {
  const max = Object.fromEntries(
    METRICS.map((m) => [m.key, Math.max(...LADDER.map((s) => test.systems[s.key][m.key].mean))]),
  );
  return (
    <Card>
      <DataTable
        caption="Every system on the test split"
        columns={[
          { head: "System" },
          ...METRICS.map((m) => ({ head: m.name })),
          { head: "p95 ms, CPU", align: "right" },
          { head: "Step over the row above" },
        ]}
        rows={LADDER.map((s) => {
          const step = "before" in s ? comparison(s.before, s.key, s.metric) : null;
          return [
            <span key="n" className="font-medium">{s.name}</span>,
            ...METRICS.map((m) => (
              <Meter key={m.key} value={test.systems[s.key][m.key].mean} max={max[m.key]} />
            )),
            Math.round(latency.systems.cpu[s.ms].p95),
            step ? (
              <span key="s">
                {METRIC_NAME[step.metric]} {signed(step.delta)}
                <span className="block text-xs whitespace-nowrap text-ink-2">
                  {interval(step)}, {pValue(step.p_value)}
                </span>
              </span>
            ) : (
              "–"
            ),
          ];
        })}
      />
    </Card>
  );
}

function Lost() {
  const lost = test["ndcg@10_lost"];
  const gap = lost.retrieval + lost.l1_cut + lost.l2_order + lost.unjudged;
  const rows = [
    ["Reached", test.systems.final["ndcg@10"].mean, "What the funnel scores", "var(--accent)", "#ffffff"],
    ["Retrieval", lost.retrieval, "Relevant products that are not among the 500 candidates", "var(--series-2)", "#ffffff"],
    ["L1's cut", lost.l1_cut, "Candidates that L1 did not keep in its 50", "var(--series-3)", "#ffffff"],
    ["Final order", lost.l2_order, "Judged products of the 50, in the wrong order", "var(--series-4)", "#0b0b0b"],
    ["Unjudged", lost.unjudged, "Top-10 products nobody judged, counted as irrelevant", "var(--series-5)", "#ffffff"],
  ] as const;
  return (
    <Card>
      <SegmentedBar
        label="NDCG@10 reached and lost, out of 1"
        parts={rows.map(([name, value, text, color, onColor]) => ({
          name,
          value,
          color,
          onColor,
          tip: (
            <>
              <strong className="text-ink">{f3(value)}</strong> {name}
              <br />
              {text}
            </>
          ),
        }))}
      />
      <TableView>
        <DataTable
          columns={[{ head: "Part" }, { head: "What it is" }, { head: "NDCG@10", align: "right" }, { head: "Share of the loss", align: "right" }]}
          rows={rows.map(([name, value, text], i) => [name, text, f3(value), i ? pct(value / gap) : "–"])}
        />
      </TableView>
    </Card>
  );
}

type Depths = Record<string, { "ndcg@10": { mean: number }; "ndcg@10_judged": { mean: number } }>;

function Depth() {
  const systems: { name: string; color: string; depths: Depths }[] = [
    { name: "LightGBM + cross-encoder", color: "var(--accent)", depths: depth.final },
    { name: "Cross-encoder alone", color: "var(--series-2)", depths: depth.cross_encoder },
  ];
  const lines = (metric: "ndcg@10" | "ndcg@10_judged"): Series[] =>
    systems.map((s) => ({
      name: s.name,
      color: s.color,
      points: Object.entries(s.depths)
        .map(([k, m]) => ({ x: Number(k), y: m[metric].mean }))
        .sort((a, b) => a.x - b.x),
    }));
  const ks = Object.keys(depth.cross_encoder);
  return (
    <Card>
      <div className="mb-4 flex flex-wrap gap-x-5 gap-y-1 text-sm text-ink-2">
        {systems.map((s) => (
          <span key={s.name} className="flex items-center gap-1.5">
            <span className="h-0.5 w-4" style={{ background: s.color }} />
            {s.name}
          </span>
        ))}
      </div>
      <div className="grid gap-6 md:grid-cols-2">
        <div>
          <h3 className="text-sm font-medium">NDCG@10, unjudged = irrelevant</h3>
          <LineChart series={lines("ndcg@10")} xLabel="Products re-ranked (K)" yTicks={[0.33, 0.34, 0.35, 0.36, 0.37, 0.38]} />
        </div>
        <div>
          <h3 className="text-sm font-medium">NDCG@10, judged products only</h3>
          <LineChart series={lines("ndcg@10_judged")} xLabel="Products re-ranked (K)" yTicks={[0.72, 0.73, 0.74, 0.75]} />
        </div>
      </div>
      <TableView>
        <DataTable
          columns={[
            { head: "K" },
            ...systems.flatMap((s) => [
              { head: `${s.name}, NDCG@10`, align: "right" as const },
              { head: "judged only", align: "right" as const },
            ]),
          ]}
          rows={ks.map((k) => [
            k,
            ...systems.flatMap((s) =>
              s.depths[k] ? [f3(s.depths[k]["ndcg@10"].mean), f3(s.depths[k]["ndcg@10_judged"].mean)] : ["–", "–"],
            ),
          ])}
        />
      </TableView>
    </Card>
  );
}

const TIMED = [
  ["bm25", "BM25F, top 1,000"],
  ["encode_cpu", "Encode the query"],
  ["ann", "HNSW search, top 1,000"],
  ["fuse", "Fuse, keep 500"],
  ["features", "30 features × 500"],
  ["l1", "LambdaMART on 500"],
  ["ce50_cpu", "Cross-encoder on 50"],
  ["l2", "Final LightGBM on 50"],
] as const;

function Latency() {
  const { stages, systems } = latency;
  return (
    <Card>
      <Bars
        bars={TIMED.map(([key, label]) => ({
          label,
          value: stages[key].p50,
          text: `${stages[key].p50.toFixed(1)} ms`,
          tip: (
            <>
              <strong className="text-ink">{stages[key].p50.toFixed(1)} ms</strong> median
              <br />
              <strong className="text-ink">{stages[key].p95.toFixed(1)} ms</strong> 95th percentile
            </>
          ),
        }))}
      />
      <TableView>
        <DataTable
          columns={[{ head: "Stage" }, { head: "p50 ms", align: "right" }, { head: "p95 ms", align: "right" }]}
          rows={[
            ...TIMED.map(([key, label]) => [label, stages[key].p50.toFixed(1), stages[key].p95.toFixed(1)]),
            ["Whole funnel", Math.round(systems.cpu.final.p50), Math.round(systems.cpu.final.p95)],
            ["Whole funnel, 25 re-ranked", Math.round(systems.cpu["final@25"].p50), Math.round(systems.cpu["final@25"].p95)],
            ["Whole funnel, models on the GPU", Math.round(systems.mps.final.p50), Math.round(systems.mps.final.p95)],
          ]}
        />
      </TableView>
    </Card>
  );
}

const GROUP_NAMES: Record<string, string> = {
  bm25: "Per-field BM25",
  dense: "Cosine similarity",
  ranks: "Retriever ranks",
  coverage: "Query word coverage",
  phrase: "Phrase match",
  brand_color: "Brand and color",
  numbers: "Numbers",
  query: "Query statistics",
  doc: "Document length",
};

function Ablation() {
  const drops = ablation.drop
    .filter((d) => d.metric === "ndcg@10")
    .sort((a, b) => a.delta - b.delta);
  return (
    <Card>
      <Effects
        domain={[-0.011, 0.007]}
        effects={drops.map((d) => ({
          label: GROUP_NAMES[d.dropped],
          delta: d.delta,
          low: d.ci_low,
          high: d.ci_high,
          tip: (
            <>
              <strong className="text-ink">{signed(d.delta, 4)}</strong> NDCG@10 without it
              <br />
              95% interval {signed(d.ci_low, 4)} to {signed(d.ci_high, 4)}, {pValue(d.p_value)}
            </>
          ),
        }))}
      />
      <TableView>
        <DataTable
          columns={[{ head: "Feature group removed" }, { head: "Change in NDCG@10", align: "right" }, { head: "95% interval", align: "right" }, { head: "p", align: "right" }]}
          rows={drops.map((d) => [GROUP_NAMES[d.dropped], signed(d.delta, 4), `${signed(d.ci_low, 4)} to ${signed(d.ci_high, 4)}`, pValue(d.p_value)])}
        />
      </TableView>
    </Card>
  );
}

const QUERY_GROUPS: Record<string, { title: string; value: (v: string) => string }> = {
  words: { title: "Words in the query", value: (v) => `${v} words` },
  full_matches: { title: "Products containing every query word", value: (v) => (v === "0" ? "None" : v) },
  source: {
    title: "How ESCI sampled the query",
    value: (v) =>
      ({ negations: "Negations", parse_pattern: "Parse pattern", behavioral: "Behavioral", nlqec: "Natural language", other: "Other" })[v] ?? v,
  },
};

function QueryGroups() {
  return (
    <Card>
      <div className="grid gap-8 lg:grid-cols-3">
        {Object.entries(QUERY_GROUPS).map(([group, g]) => (
          <div key={group}>
            <h3 className="mb-2 text-sm font-medium">{g.title}</h3>
            <Effects
              domain={[-0.02, 0.085]}
              effects={test.breakdowns
                .filter((b) => b.group === group)
                .map((b) => {
                  const t = b["final vs bm25"];
                  return {
                    label: g.value(b.value),
                    delta: t.delta,
                    low: t.ci_low,
                    high: t.ci_high,
                    tip: (
                      <>
                        <strong className="text-ink">{signed(t.delta)}</strong> {interval(t)}
                        <br />
                        {f3(b["ndcg@10 bm25"])} → {f3(b["ndcg@10 final"])}, {int(b.n)} queries
                      </>
                    ),
                  };
                })}
            />
          </div>
        ))}
      </div>
      <TableView>
        <DataTable
          columns={[
            { head: "Queries" },
            { head: "Count", align: "right" },
            { head: "BM25F", align: "right" },
            { head: "Funnel", align: "right" },
            { head: "Gain and 95% interval", align: "right" },
            { head: "BM25F, judged only", align: "right" },
            { head: "Funnel, judged only", align: "right" },
            { head: "Unjudged in the top 10", align: "right" },
          ]}
          rows={test.breakdowns.map((b) => [
            `${QUERY_GROUPS[b.group].title}: ${QUERY_GROUPS[b.group].value(b.value).toLowerCase()}`,
            int(b.n),
            f3(b["ndcg@10 bm25"]),
            f3(b["ndcg@10 final"]),
            `${signed(b["final vs bm25"].delta)} ${interval(b["final vs bm25"])}`,
            f3(b["judged bm25"]),
            f3(b["judged final"]),
            pct(b["unjudged@10"]),
          ])}
        />
      </TableView>
    </Card>
  );
}

export default function Results() {
  const steps = LADDER.flatMap((s) => ("before" in s ? [s] : []));
  const encoder = comparison("dense_base", "dense", "recall@500");
  const ceJudged = comparison("ce_base", "ce_only", "ndcg@10_judged");
  const ceAll = comparison("ce_base", "ce_only", "ndcg@10");
  const lost = test["ndcg@10_lost"];
  const gap = lost.retrieval + lost.l1_cut + lost.l2_order + lost.unjudged;
  const k25 = depth.final["25"]["ndcg@10"].mean;
  const k50 = depth.final["50"]["ndcg@10"].mean;
  return (
    <>
      <PageTitle title="Results">
        <p>
          Measured on ESCI&rsquo;s official test split: {int(results.queries.test)} queries against
          all {int(results.catalog)} products. The test split was used once, after every model and
          setting was fixed on validation. Gains are 3, 2, 1 and 0 for Exact, Substitute, Complement
          and Irrelevant. Intervals are 95%, from a paired bootstrap over queries.
        </p>
      </PageTitle>

      <Section
        title="Every stage improves the metric it is responsible for"
        intro={
          <p>
            Retrieval is judged on how many relevant products it finds, the rankers on the order of
            the top 10. {pct(test.systems.final["unjudged@10"].mean)} of the final top 10 was never
            judged by a human. NDCG@10 counts those products as irrelevant; the judged-only version
            drops them first.
          </p>
        }
      >
        <Ladder />
        <p className="mt-3 max-w-3xl text-sm text-ink-2">
          Compared query by query with BM25F, the funnel is better on{" "}
          {pct(test.final_vs_bm25.better)} and worse on {pct(test.final_vs_bm25.worse)}. Dense
          retrieval alone finds more relevant products than BM25F but has a lower NDCG@10, partly
          because more of what it returns was never judged.
        </p>
      </Section>

      <Section
        title="Most of what is lost is lost before the final ranker"
        intro={
          <p>
            A perfect ranking scores 1. {pct((lost.retrieval + lost.l1_cut) / gap)} of the gap comes
            from retrieval and L1&rsquo;s cut, and {pct(lost.unjudged / gap)} from products without a
            judgement. A better final order could win back at most {f3(lost.l2_order)}.
          </p>
        }
      >
        <Lost />
      </Section>

      <Section
        title="Re-ranking 25 products is nearly as good as 50"
        intro={
          <p>
            With 25 instead of 50, NDCG@10 goes from {k50.toFixed(4)} to {k25.toFixed(4)} and the p95
            on a CPU from {Math.round(latency.systems.cpu.final.p95)} to{" "}
            {Math.round(latency.systems.cpu["final@25"].p95)} ms. The two metrics disagree about the
            cross-encoder on its own: it orders judged products best, but it also pulls up products
            nobody judged. Validation queries.
          </p>
        }
      >
        <Depth />
      </Section>

      <Section
        title="The cross-encoder takes most of the time"
        intro={
          <p>
            Median time for one query on an M4 Pro CPU, over 200 validation queries. The whole funnel
            takes {Math.round(latency.systems.cpu.final.p50)} ms, or{" "}
            {Math.round(latency.systems.cpu.final.p95)} ms at the 95th percentile. Stages were timed
            separately and added up, with the models in PyTorch. The live API runs them in ONNX
            Runtime.
          </p>
        }
      >
        <Latency />
      </Section>

      <Section
        title="What L1 relies on"
        intro={
          <p>
            L1 trained again with one feature group removed. Only query word coverage and cosine
            similarity cost a clear amount of NDCG@10 when they go. The other groups are probably
            redundant: the model finds the same information elsewhere. Validation queries.
          </p>
        }
      >
        <Ablation />
      </Section>

      <Section
        title="The gain over BM25F is spread evenly"
        intro={
          <p>
            Change in NDCG@10 from BM25F to the full funnel. Compare the gains and not the levels:
            some groups have twice as many judged products per query. There are only 30
            natural-language queries, too few to say much.
          </p>
        }
      >
        <QueryGroups />
      </Section>

      <Section title="What fine-tuning bought">
        <ul className="max-w-3xl list-disc space-y-2 pl-5">
          <li>
            Bi-encoder: {signed(encoder.delta)} Recall@500 {interval(encoder)}.
          </li>
          <li>
            Cross-encoder: {signed(ceJudged.delta)} NDCG@10 on judged products, but{" "}
            {signed(ceAll.delta)} when unjudged products count as irrelevant.
          </li>
          <li>
            ESCI&rsquo;s own ranking task (order only the judged products): NDCG{" "}
            {f3(task1.systems["ce-minilm"].task1_ndcg.mean)} off the shelf and{" "}
            {f3(task1.systems["ce-minilm-lambda"].task1_ndcg.mean)} fine-tuned. The ESCI paper reports
            0.857 for its US model, on a different part of the test data, so this is a reference point
            and not a ranking.
          </li>
        </ul>
      </Section>

      <Section
        title="Did validation predict test?"
        intro={<p>Yes. Every step keeps its sign and roughly its size.</p>}
      >
        <Card>
          <DataTable
            columns={[{ head: "Step" }, { head: "Metric" }, { head: "Validation", align: "right" }, { head: "Test", align: "right" }]}
            rows={steps.map((s) => {
              const v = comparison(s.before, s.key, s.metric, "val");
              const t = comparison(s.before, s.key, s.metric);
              return [s.name, METRIC_NAME[s.metric], `${signed(v.delta)} ${interval(v)}`, `${signed(t.delta)} ${interval(t)}`];
            })}
          />
        </Card>
        <p className="mt-3 text-sm text-ink-2">
          Validation has {int(val.systems.bm25["ndcg@10"].n)} queries, test has{" "}
          {int(test.systems.bm25["ndcg@10"].n)}.
        </p>
      </Section>
    </>
  );
}
