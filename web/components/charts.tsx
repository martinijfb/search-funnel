/** Charts made of plain HTML, rendered at build time. Marks get their detail from <Tip>. */
import type { ReactNode } from "react";

import { Tip } from "@/components/ui";
import { f3, signed } from "@/lib/site";

export type Bar = { label: string; value: number; text: string; tip?: ReactNode };

/** Horizontal bars of one series, in the order given. `mark` is the label of the bar to point out. */
export function Bars({ bars, mark }: { bars: Bar[]; mark?: string }) {
  const top = Math.max(...bars.map((b) => b.value));
  return (
    <ul className="grid grid-cols-[minmax(7rem,auto)_1fr] items-center gap-x-5 text-sm">
      {bars.map((b) => {
        const on = b.label === mark;
        return (
          <li key={b.label} className="contents">
            <span className={on ? "font-semibold" : "text-ink-2"}>{b.label}</span>
            <span className="flex items-center pr-16">
              <span
                className="group relative flex h-8 items-center"
                style={{ width: `${(100 * b.value) / top}%`, minWidth: 3 }}
                tabIndex={b.tip ? 0 : undefined}
              >
                <span className={`h-3 w-full rounded-r-[3px] ${on ? "bg-accent" : "bg-mute"}`} />
                <span className={`absolute left-full ml-2.5 whitespace-nowrap tabular-nums ${on ? "font-semibold" : ""}`}>
                  {b.text}
                </span>
                {b.tip && <Tip>{b.tip}</Tip>}
              </span>
            </span>
          </li>
        );
      })}
    </ul>
  );
}

/** One metric for a few systems, on a scale from 0 to 1. The last row is the one that matters. */
export function Compare({ metric, rows }: { metric: string; rows: [string, number][] }) {
  return (
    <div className="text-sm">
      <div className="text-ink-2">{metric}</div>
      <dl className="mt-2 grid grid-cols-[minmax(5.75rem,auto)_1fr_auto] items-center gap-x-4 gap-y-1.5">
        {rows.map(([name, value], i) => {
          const last = i === rows.length - 1;
          return (
            <div key={name} className="contents">
              <dt className={last ? "font-semibold" : "text-ink-2"}>{name}</dt>
              <dd aria-hidden="true">
                <span
                  className={`block h-2 rounded-r-[3px] ${last ? "bg-accent" : "bg-mute"}`}
                  style={{ width: `${100 * value}%`, minWidth: 2 }}
                />
              </dd>
              <dd className={`tabular-nums ${last ? "font-semibold" : "text-ink-2"}`}>{f3(value)}</dd>
            </div>
          );
        })}
      </dl>
    </div>
  );
}

export type Step = { name: string; value: number; text: string; kind: "reached" | "lost" | "unknown" };

/** How a whole of 1 is used up: each bar starts where the one above it ended. */
export function Waterfall({ steps, label }: { steps: Step[]; label: string }) {
  const start = (i: number) => steps.slice(0, i).reduce((sum, s) => sum + s.value, 0);
  const look = {
    reached: "bg-accent",
    lost: "bg-axis",
    unknown: "border border-dashed border-axis",
  };
  return (
    <ol aria-label={label} className="text-sm">
      {steps.map((s, i) => (
        <li key={s.name} className="grid items-center gap-x-8 gap-y-2 py-2.5 sm:grid-cols-[17rem_1fr_3rem]">
          <div>
            <span className="font-semibold">{s.name}</span>
            <span className="float-right font-semibold tabular-nums sm:hidden">{f3(s.value)}</span>
            <span className="block text-ink-2">{s.text}</span>
          </div>
          <div aria-hidden="true" className="h-3.5">
            <div
              className={`h-full rounded-[3px] ${look[s.kind]}`}
              style={{ marginLeft: `${100 * start(i)}%`, width: `calc(${100 * s.value}% - 2px)` }}
            />
          </div>
          <span className="text-right font-semibold tabular-nums max-sm:hidden">{f3(s.value)}</span>
        </li>
      ))}
    </ol>
  );
}

export type Effect = { label: string; delta: number; low: number; high: number; tip: ReactNode };

/** Differences with their 95% intervals around a zero line. Blue: the interval doesn't include zero. */
export function Effects({ effects, domain }: { effects: Effect[]; domain: [number, number] }) {
  const x = (v: number) => (100 * (v - domain[0])) / (domain[1] - domain[0]);
  return (
    <ul className="grid grid-cols-[minmax(6.5rem,auto)_1fr_auto] items-center gap-x-4 text-sm">
      {effects.map((e) => {
        const color = e.low > 0 || e.high < 0 ? "bg-accent" : "bg-axis";
        return (
          <li key={e.label} className="contents">
            <span className="text-ink-2">{e.label}</span>
            <span className="group relative block h-8" tabIndex={0}>
              <span className="absolute inset-y-0 w-px bg-hairline" style={{ left: `${x(0)}%` }} />
              <span
                className={`absolute top-1/2 h-1 -translate-y-1/2 rounded-full opacity-35 ${color}`}
                style={{ left: `${x(e.low)}%`, width: `${x(e.high) - x(e.low)}%` }}
              />
              <span
                className={`absolute top-1/2 size-2.5 -translate-1/2 rounded-full ring-2 ring-plane ${color}`}
                style={{ left: `${x(e.delta)}%` }}
              />
              <Tip>{e.tip}</Tip>
            </span>
            <span className="text-right tabular-nums">{signed(e.delta)}</span>
          </li>
        );
      })}
    </ul>
  );
}
