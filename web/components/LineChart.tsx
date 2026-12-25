"use client";

import { useState } from "react";

import { useWidth } from "@/components/useWidth";

export type Series = { name: string; color: string; points: { x: number; y: number }[] };

const HEIGHT = 230;
const PAD = { top: 12, right: 16, bottom: 40, left: 46 };

/** Lines over a shared x. A crosshair snaps to the nearest x and lists every series. */
export function LineChart({
  series,
  xLabel,
  yTicks,
  digits = 3,
}: {
  series: Series[];
  xLabel: string;
  yTicks: number[];
  digits?: number;
}) {
  const [ref, width] = useWidth<HTMLDivElement>(420);
  const [at, setAt] = useState<number | null>(null);
  const xs = [...new Set(series.flatMap((s) => s.points.map((p) => p.x)))].sort((a, b) => a - b);
  const [x0, x1] = [xs[0], xs[xs.length - 1]];
  const [y0, y1] = [yTicks[0], yTicks[yTicks.length - 1]];
  const px = (x: number) => PAD.left + ((x - x0) / (x1 - x0)) * (width - PAD.left - PAD.right);
  const py = (y: number) =>
    HEIGHT - PAD.bottom - ((y - y0) / (y1 - y0)) * (HEIGHT - PAD.top - PAD.bottom);
  const nearest = (clientX: number, left: number) =>
    xs.reduce((a, b) => (Math.abs(px(b) - clientX + left) < Math.abs(px(a) - clientX + left) ? b : a));
  const step = (by: number) =>
    setAt(xs[Math.min(xs.length - 1, Math.max(0, (at === null ? -1 : xs.indexOf(at)) + by))]);

  return (
    <div ref={ref} className="relative">
      <svg
        width="100%"
        height={HEIGHT}
        role="img"
        aria-label={`${series.map((s) => s.name).join(" and ")} by ${xLabel}`}
        tabIndex={0}
        onPointerMove={(e) =>
          setAt(nearest(e.clientX, e.currentTarget.getBoundingClientRect().left))
        }
        onPointerLeave={() => setAt(null)}
        onBlur={() => setAt(null)}
        onKeyDown={(e) => {
          if (e.key === "ArrowRight") step(1);
          if (e.key === "ArrowLeft") step(-1);
        }}
      >
        {yTicks.map((t) => (
          <g key={t}>
            <line x1={PAD.left} x2={width - PAD.right} y1={py(t)} y2={py(t)} stroke="var(--hairline)" />
            <text x={PAD.left - 8} y={py(t) + 4} textAnchor="end" fontSize={12} fill="var(--ink-2)">
              {t.toFixed(2)}
            </text>
          </g>
        ))}
        {xs.map((x) => (
          <text key={x} x={px(x)} y={HEIGHT - 22} textAnchor="middle" fontSize={12} fill="var(--ink-2)">
            {x}
          </text>
        ))}
        <text x={(PAD.left + width - PAD.right) / 2} y={HEIGHT - 4} textAnchor="middle" fontSize={12} fill="var(--ink-2)">
          {xLabel}
        </text>
        {at !== null && (
          <line x1={px(at)} x2={px(at)} y1={PAD.top} y2={HEIGHT - PAD.bottom} stroke="var(--axis)" />
        )}
        {series.map((s) => (
          <g key={s.name}>
            <polyline
              points={s.points.map((p) => `${px(p.x)},${py(p.y)}`).join(" ")}
              fill="none"
              stroke={s.color}
              strokeWidth={2}
              strokeLinejoin="round"
              strokeLinecap="round"
            />
            {s.points.map((p) => (
              <circle key={p.x} cx={px(p.x)} cy={py(p.y)} r={4} fill={s.color} stroke="var(--surface)" strokeWidth={2} />
            ))}
          </g>
        ))}
      </svg>
      {at !== null && (
        <div
          className="pointer-events-none absolute top-0 z-10 rounded-md border border-hairline bg-surface px-2.5 py-1.5 text-xs shadow-md"
          style={px(at) > width / 2 ? { right: width - px(at) + 10 } : { left: px(at) + 10 }}
        >
          <div className="text-ink-2">
            {xLabel}: {at}
          </div>
          {series.map((s) => {
            const p = s.points.find((q) => q.x === at);
            return (
              <div key={s.name} className="mt-0.5 flex items-center gap-1.5">
                <span className="h-0.5 w-3" style={{ background: s.color }} />
                <strong className="tabular-nums">{p ? p.y.toFixed(digits) : "–"}</strong>
                <span className="text-ink-2">{s.name}</span>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
