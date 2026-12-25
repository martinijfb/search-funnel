/** Charts made of plain HTML, rendered at build time. Marks get their detail from <Tip>. */
import type { ReactNode } from "react";

import { Tip } from "@/components/ui";
import { signed } from "@/lib/site";

export type Bar = { label: string; value: number; text: string; tip?: ReactNode };

/** Horizontal bars of one series, in the order given. */
export function Bars({ bars, max }: { bars: Bar[]; max?: number }) {
  const top = max ?? Math.max(...bars.map((b) => b.value));
  return (
    <ul className="grid grid-cols-[minmax(7rem,auto)_1fr] items-center gap-x-3 gap-y-1 text-sm">
      {bars.map((b) => (
        <li key={b.label} className="contents">
          <span className="text-ink-2">{b.label}</span>
          <span className="flex items-center gap-2 pr-14">
            <span
              className="group relative flex h-7 items-center"
              style={{ width: `${(100 * b.value) / top}%`, minWidth: 3 }}
              tabIndex={b.tip ? 0 : undefined}
            >
              <span className="h-4 w-full rounded-r bg-accent group-hover:brightness-110" />
              <span className="absolute left-full ml-2 whitespace-nowrap tabular-nums">{b.text}</span>
              {b.tip && <Tip>{b.tip}</Tip>}
            </span>
          </span>
        </li>
      ))}
    </ul>
  );
}

export type Part = { name: string; value: number; color: string; onColor: string; tip: ReactNode };

/** One whole split into parts; the values must add up to 1. */
export function SegmentedBar({ parts, label }: { parts: Part[]; label: string }) {
  return (
    <figure aria-label={label}>
      <div className="flex h-7 w-full gap-0.5">
        {parts.map((p) => (
          <div
            key={p.name}
            tabIndex={0}
            aria-label={`${p.name}: ${p.value.toFixed(3)}`}
            className="group relative flex items-center rounded px-2 text-xs font-medium hover:brightness-110"
            style={{ width: `${100 * p.value}%`, background: p.color, color: p.onColor }}
          >
            {p.value > 0.1 && p.value.toFixed(2)}
            <Tip>{p.tip}</Tip>
          </div>
        ))}
      </div>
      <figcaption className="mt-3 flex flex-wrap gap-x-5 gap-y-1 text-sm text-ink-2">
        {parts.map((p) => (
          <span key={p.name} className="flex items-center gap-1.5">
            <span className="size-2.5 rounded-xs" style={{ background: p.color }} />
            {p.name}
          </span>
        ))}
      </figcaption>
    </figure>
  );
}

export type Effect = { label: string; delta: number; low: number; high: number; tip: ReactNode };

/** Differences with their 95% intervals around a zero line. */
export function Effects({ effects, domain }: { effects: Effect[]; domain: [number, number] }) {
  const x = (v: number) => (100 * (v - domain[0])) / (domain[1] - domain[0]);
  return (
    <ul className="grid grid-cols-[minmax(7rem,auto)_1fr_auto] items-center gap-x-3 text-sm">
      {effects.map((e) => (
        <li key={e.label} className="contents">
          <span className="text-ink-2">{e.label}</span>
          <span className="group relative block h-7" tabIndex={0}>
            <span className="absolute inset-y-0 w-px bg-axis" style={{ left: `${x(0)}%` }} />
            <span
              className="absolute top-1/2 h-0.5 -translate-y-1/2 rounded bg-accent opacity-50"
              style={{ left: `${x(e.low)}%`, width: `${x(e.high) - x(e.low)}%` }}
            />
            <span
              className="absolute top-1/2 size-2.5 -translate-1/2 rounded-full bg-accent ring-2 ring-surface"
              style={{ left: `${x(e.delta)}%` }}
            />
            <Tip>{e.tip}</Tip>
          </span>
          <span className="text-right tabular-nums">{signed(e.delta)}</span>
        </li>
      ))}
    </ul>
  );
}
