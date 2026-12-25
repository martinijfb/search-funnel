"use client";

import { useWidth } from "@/components/useWidth";
import type { DocTrace } from "@/lib/schema";
import { RELEVANCE, STAGE_SHORT } from "@/lib/site";

const COLUMNS = ["hybrid", "l1", "l2"] as const;
const NAMES = { hybrid: "Hybrid, 500 candidates", l1: `${STAGE_SHORT.l1}, keeps 50`, l2: "L2, final order" };
const HEIGHT = 300;
const PAD = { top: 30, right: 28, bottom: 14, left: 44 };
const TICKS = [1, 3, 10, 30, 100, 500]; // the axis ends at the first one that fits every rank

/** How each product's rank changes from the candidate list to the final order (log scale). */
export function Movement({
  docs,
  judged,
  active,
  onActive,
}: {
  docs: DocTrace[];
  judged: boolean;
  active: string | null;
  onActive: (id: string | null) => void;
}) {
  const [ref, width] = useWidth<HTMLDivElement>(760);
  const x = (i: number) => PAD.left + (i * (width - PAD.left - PAD.right)) / (COLUMNS.length - 1);
  const worst = Math.max(...docs.flatMap((d) => COLUMNS.map((s) => d.stages[s]?.rank ?? 1)));
  const end = TICKS.find((t) => t >= worst && t >= 10) ?? worst;
  const y = (rank: number) =>
    PAD.top + (Math.log(rank) / Math.log(end)) * (HEIGHT - PAD.top - PAD.bottom);
  const lines = docs
    .map((d) => ({
      doc: d,
      points: COLUMNS.flatMap((s, i) => {
        const r = d.stages[s]?.rank;
        return r ? [{ x: x(i), y: y(r), rank: r, stage: s }] : [];
      }),
    }))
    .filter((l) => l.points.length > 0);
  if (lines.length === 0) return null;
  const shown = lines.find((l) => l.doc.product_id === active);
  const drawn = shown ? [...lines.filter((l) => l !== shown), shown] : lines; // highlighted on top

  return (
    <figure ref={ref} className="relative mt-4 rounded-xl border border-hairline bg-surface">
      <svg width="100%" height={HEIGHT} role="img" aria-label="Rank of each product at the hybrid, L1 and L2 stages. The table below has the same numbers.">
        {TICKS.filter((t) => t <= end).map((t) => (
          <g key={t}>
            <line x1={PAD.left} x2={width - PAD.right} y1={y(t)} y2={y(t)} stroke="var(--hairline)" />
            <text x={PAD.left - 12} y={y(t) + 4} textAnchor="end" fontSize={12} fill="var(--ink-2)">
              {t}
            </text>
          </g>
        ))}
        {COLUMNS.map((s, i) => (
          <text
            key={s}
            x={x(i)}
            y={14}
            textAnchor={i === 0 ? "start" : i === COLUMNS.length - 1 ? "end" : "middle"}
            fontSize={12}
            fill="var(--ink-2)"
          >
            {width < 520 ? STAGE_SHORT[s] : NAMES[s]}
          </text>
        ))}
        {drawn.map(({ doc, points }) => {
          const on = doc.product_id === active;
          const path = points.map((p) => `${p.x},${p.y}`).join(" ");
          return (
            <g
              key={doc.product_id}
              onPointerEnter={() => onActive(doc.product_id)}
              onPointerLeave={() => onActive(null)}
              opacity={active && !on ? 0.35 : 1}
            >
              <polyline points={path} fill="none" stroke="transparent" strokeWidth={14} />
              <polyline
                points={path}
                fill="none"
                stroke={on ? "var(--accent)" : "var(--axis)"}
                strokeWidth={2}
                strokeLinejoin="round"
              />
              {points.map((p) => (
                <circle
                  key={p.stage}
                  cx={p.x}
                  cy={p.y}
                  r={5}
                  fill={doc.label ? RELEVANCE[doc.label].color : "var(--surface)"}
                  stroke={doc.label ? "var(--surface)" : "var(--ink-2)"}
                  strokeWidth={doc.label ? 2 : 1.5}
                />
              ))}
            </g>
          );
        })}
      </svg>
      {shown && (
        <div
          className="pointer-events-none absolute right-10 bottom-14 max-w-[min(24rem,80%)] rounded-md border border-hairline bg-surface px-2.5 py-1.5 text-xs shadow-md"
        >
          <strong className="tabular-nums">{shown.points.map((p) => p.rank).join(" → ")}</strong>
          <div className="line-clamp-2 text-ink-2">{shown.doc.title}</div>
        </div>
      )}
      <figcaption className="flex flex-wrap gap-x-4 gap-y-1 border-t border-hairline px-4 py-2 text-xs text-ink-2">
        <span>Rank, log scale. Each line is one product.</span>
        {judged && (
          <>
            {Object.values(RELEVANCE).map((r) => (
              <span key={r.name} className="flex items-center gap-1.5">
                <span className="size-2.5 rounded-full" style={{ background: r.color }} />
                {r.name}
              </span>
            ))}
            <span className="flex items-center gap-1.5">
              <span className="size-2.5 rounded-full border-[1.5px] border-ink-2" />
              Unjudged
            </span>
          </>
        )}
      </figcaption>
    </figure>
  );
}
