"use client";

import { Badge } from "@/components/ui";
import { useWidth } from "@/components/useWidth";
import type { DocTrace, SearchResponse } from "@/lib/schema";
import { int, RELEVANCE, type StageName } from "@/lib/site";

const ROW = 42; // height of one result in the list next to the chart
const TOP = 64; // room for the column headings
const CHART = 10 * ROW;
const HEIGHT = TOP + CHART;
const FAN = 88; // where the ten survivors spread out towards the list
const PAD = { left: 10, right: 0 }; // the rank labels hang outside, on the left
const COLUMNS = ["hybrid", "l1", "l2"] as const;

export const rankOf = (d: DocTrace, stage: StageName) => d.stages[stage]?.rank ?? null;
export const kept = (res: SearchResponse, stage: StageName) =>
  res.stages.find((s) => s.name === stage)!.output_count;

/** The final top 10, best first. */
export const topTen = (res: SearchResponse) =>
  res.docs
    .filter((d) => (rankOf(d, "l2") ?? 99) <= 10)
    .sort((a, b) => rankOf(a, "l2")! - rankOf(b, "l2")!);

type Point = { x: number; y: number; rank: number; column: number };

/** Between two columns a line leaves and arrives level, so all lines and the funnel's edge keep their order. */
const curve = (points: { x: number; y: number }[]) =>
  points
    .map((p, i) => {
      if (i === 0) return `M${p.x} ${p.y}`;
      const middle = (points[i - 1].x + p.x) / 2;
      return `C${middle} ${points[i - 1].y} ${middle} ${p.y} ${p.x} ${p.y}`;
    })
    .join("");

function Mark({ point, label, animate }: { point: Point; label: DocTrace["label"]; animate?: boolean }) {
  return (
    <circle
      className={animate ? "appear" : undefined}
      style={animate ? { animationDelay: `${point.column * 0.4}s` } : undefined}
      cx={point.x}
      cy={point.y}
      r={4.5}
      fill={label ? RELEVANCE[label].color : "var(--plane)"}
      stroke={label ? "var(--plane)" : "var(--axis)"}
      strokeWidth={1.5}
    />
  );
}

/**
 * The funnel, drawn to scale on a log axis of ranks. The shaded shape holds the products still in the
 * running: 500 candidates, what L1 passes on, then 10. Each line is a product, and one that is cut leaves
 * the shape. The survivors end at their row in the list of results.
 */
export function Flow({
  res,
  active,
  onActive,
}: {
  res: SearchResponse;
  active: string | null;
  onActive: (id: string | null) => void;
}) {
  const [ref, width] = useWidth<HTMLDivElement>(720);
  const judged = res.relevant_count != null;
  // What L2 reads: all 50 that L1 keeps, or 25 of them in live search.
  const reranked = res.stages.find((s) => s.name === "l2")!.input_count;
  const sizes = [kept(res, "hybrid"), reranked, kept(res, "l2")];
  const candidates = sizes[0];
  const x = (i: number) => Math.round(PAD.left + (i * (width - PAD.left - PAD.right)) / 2);
  // Rounded, because Math.log differs in the last digit between Node (prerendering) and browsers.
  const y = (rank: number) =>
    Math.round(10 * (TOP + 12 + (Math.log(rank) / Math.log(candidates)) * (CHART - 24))) / 10;
  const edge = sizes.map((n) => y(n + 0.5));
  const top = topTen(res);
  const isTop = (d: DocTrace) => top.includes(d);

  const lines = res.docs
    .map((doc): { doc: DocTrace; points: Point[] } => ({
      doc,
      points: COLUMNS.flatMap((s, i) => {
        const r = rankOf(doc, s);
        return r ? [{ x: x(i), y: y(r), rank: r, column: i }] : [];
      }),
    }))
    .filter((l) => l.points.length > 1);
  lines.sort((a, b) => Number(isTop(a.doc)) - Number(isTop(b.doc))); // the top 10 over the rest
  const shown = lines.find((l) => l.doc.product_id === active);

  const heads = [
    { n: int(candidates), text: width < 560 ? "candidates" : `candidates from ${int(res.stages[0].input_count)} products` },
    { n: int(sizes[1]), text: width < 560 ? "after L1" : "passed on by the first ranker, L1" },
    { n: int(sizes[2]), text: width < 560 ? "shown" : "shown after the second, L2" },
  ];

  return (
    <figure>
      <div className="lg:grid lg:grid-cols-[minmax(0,1fr)_88px_24rem]">
        <div ref={ref} className="relative min-w-0 max-lg:ml-6">
          <svg
            width="100%"
            height={HEIGHT}
            className="overflow-visible"
            role="img"
            aria-label="The rank of each product among the candidates, after L1 and after L2. The tables below have the same numbers."
          >
            <path
              d={`${curve([0, 1, 2].map((i) => ({ x: x(i), y: edge[i] })))}V${TOP}H${x(0) - PAD.left}V${edge[0]}Z`}
              fill="var(--funnel)"
            />
            {heads.map((h, i) => {
              const at = i === 0 ? x(0) - PAD.left : x(i);
              return (
                <g key={i} textAnchor={i === 0 ? "start" : i === 1 ? "middle" : "end"}>
                  <text x={at} y={26} className="text-2xl font-semibold" fill="var(--ink)">
                    {h.n}
                  </text>
                  <text x={at} y={48} className="text-sm" fill="var(--ink-2)">
                    {h.text}
                  </text>
                </g>
              );
            })}
            {[1, 10, sizes[1], candidates].map((t) => (
              <text key={t} x={x(0) - PAD.left - 8} y={y(t) + 4} textAnchor="end" className="text-xs tabular-nums" fill="var(--ink-2)">
                {t}
              </text>
            ))}
            {lines.map(({ doc, points }) => {
              const strong = isTop(doc);
              return (
                <g
                  key={doc.product_id}
                  onPointerEnter={() => onActive(doc.product_id)}
                  onPointerLeave={() => onActive(null)}
                  opacity={active ? 0.25 : 1}
                  fill="none"
                >
                  <path d={curve(points)} stroke="transparent" strokeWidth={12} />
                  <path
                    className="run"
                    pathLength={1}
                    d={curve(points)}
                    stroke={strong ? "var(--accent)" : "var(--mute)"}
                    strokeWidth={strong ? 1.75 : 1}
                  />
                  {strong && points.map((p) => <Mark key={p.column} point={p} label={doc.label} animate />)}
                </g>
              );
            })}
            {/* A copy on top: moving the line itself would replay its animation. */}
            {shown && (
              <g pointerEvents="none">
                <path d={curve(shown.points)} fill="none" stroke={isTop(shown.doc) ? "var(--accent)" : "var(--ink-2)"} strokeWidth={2.5} />
                {shown.points.map((p) => (
                  <Mark key={p.column} point={p} label={shown.doc.label} />
                ))}
              </g>
            )}
          </svg>
          {shown && (
            <div className="pointer-events-none absolute right-4 bottom-0 max-w-[min(24rem,70%)] rounded-lg border border-hairline bg-plane px-3.5 py-2.5 text-sm shadow-lg">
              <span className="font-semibold tabular-nums">
                Rank {shown.points.map((p) => p.rank).join(", then ")}
              </span>
              <span className="mt-0.5 line-clamp-2 text-ink-2">{shown.doc.title || "(no title)"}</span>
            </div>
          )}
        </div>

        <svg width={FAN} height={HEIGHT} aria-hidden="true" className="hidden lg:block">
          {top.map((d, i) => {
            const [from, to] = [y(i + 1), TOP + (i + 0.5) * ROW];
            const on = d.product_id === active;
            return (
              <path
                key={d.product_id}
                className="appear"
                style={{ animationDelay: "0.9s" }}
                d={curve([{ x: 0, y: from }, { x: FAN, y: to }])}
                fill="none"
                stroke="var(--accent)"
                strokeWidth={on ? 2.5 : 1.75}
                opacity={active && !on ? 0.25 : 1}
              />
            );
          })}
        </svg>

        <div className="max-lg:mt-8">
          <h2 className="flex items-end text-base leading-none lg:h-16 lg:pb-3.5 lg:pl-3">The final top 10</h2>
          <ol className="max-lg:mt-3">
            {top.map((d, i) => (
              <li
                key={d.product_id}
                onPointerEnter={() => onActive(d.product_id)}
                onPointerLeave={() => onActive(null)}
                className={`flex items-center gap-3 px-3 lg:rounded-md max-lg:border-t max-lg:border-hairline max-lg:py-2 lg:h-[42px] ${d.product_id === active ? "bg-tint" : ""}`}
              >
                <span className="w-5 shrink-0 text-right text-sm text-ink-2 tabular-nums">{i + 1}</span>
                <span className="line-clamp-2 min-w-0 flex-1 text-sm leading-[1.25]" title={d.title}>
                  {d.title || "(no title)"}
                </span>
                {judged && <Badge label={d.label} />}
              </li>
            ))}
          </ol>
        </div>
      </div>
      <figcaption className="mt-4 text-sm text-ink-2">
        Each line is a product, and its height is its rank on a log scale. Lines that leave the shaded
        funnel were cut. Blue ones reached the top 10
        {judged ? ", and their dots show the human judgement." : ". A live query has no human judgements."}
      </figcaption>
    </figure>
  );
}
