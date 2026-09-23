import { readFile } from "node:fs/promises";
import path from "node:path";

import type { SearchResponse } from "@/lib/schema";

const LABELS = {
  E: { text: "Exact", className: "bg-emerald-600 text-white" },
  S: { text: "Substitute", className: "bg-sky-600 text-white" },
  C: { text: "Complement", className: "bg-amber-500 text-black" },
  I: { text: "Irrelevant", className: "bg-rose-600 text-white" },
} as const;

// Runs at build time (static export): read the pipeline's JSON output from public/.
async function loadQuery(name: string): Promise<SearchResponse> {
  const file = path.join(process.cwd(), "public", "data", "queries", `${name}.json`);
  return JSON.parse(await readFile(file, "utf8"));
}

export default async function Home() {
  const res = await loadQuery("mock");
  const finalStage = res.stages[res.stages.length - 1].name;
  const docs = [...res.docs].sort(
    (a, b) => (a.stages[finalStage]?.rank ?? Infinity) - (b.stages[finalStage]?.rank ?? Infinity),
  );

  return (
    <main className="mx-auto w-full max-w-5xl px-4 py-10">
      <h1 className="text-3xl font-semibold tracking-tight">Search Funnel</h1>
      <p className="mt-2 max-w-2xl opacity-70">
        Multi-stage product search on Amazon ESCI: 1.2M products narrowed to a top 10 by
        retrieval, a LightGBM ranker and a cross-encoder. Placeholder data until the
        pipeline is built.
      </p>

      <section className="mt-8">
        <p className="text-sm uppercase tracking-wide opacity-60">Query</p>
        <p className="text-xl font-medium">&ldquo;{res.query}&rdquo;</p>
        <ol className="mt-4 flex flex-wrap items-stretch gap-2 text-sm">
          {res.stages.map((s) => (
            <li key={s.name} className="rounded-lg border border-current/15 px-3 py-2">
              <div className="font-medium">{s.label}</div>
              <div className="font-mono opacity-70">
                {s.input_count.toLocaleString()} → {s.output_count.toLocaleString()} ·{" "}
                {s.latency_ms} ms
              </div>
            </li>
          ))}
        </ol>
      </section>

      <div className="mt-8 overflow-x-auto">
        <table className="w-full min-w-[640px] text-left text-sm">
          <thead className="opacity-60">
            <tr>
              {res.stages.map((s) => (
                <th key={s.name} className="py-2 pr-3 font-mono font-normal">
                  {s.name}
                </th>
              ))}
              <th className="py-2 pr-3 font-normal">Label</th>
              <th className="py-2 font-normal">Product</th>
            </tr>
          </thead>
          <tbody>
            {docs.map((d) => (
              <tr key={d.product_id} className="border-t border-current/10">
                {res.stages.map((s) => (
                  <td key={s.name} className="py-2 pr-3 font-mono tabular-nums">
                    {d.stages[s.name]?.rank ?? "–"}
                  </td>
                ))}
                <td className="py-2 pr-3">
                  {d.label ? (
                    <span className={`rounded px-1.5 py-0.5 text-xs ${LABELS[d.label].className}`}>
                      {LABELS[d.label].text}
                    </span>
                  ) : (
                    <span className="text-xs opacity-60">unjudged</span>
                  )}
                </td>
                <td className="py-2">{d.title}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </main>
  );
}
