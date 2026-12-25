import type { ReactNode } from "react";

import { RELEVANCE, type Relevance } from "@/lib/site";

export function Card({ children, className = "" }: { children: ReactNode; className?: string }) {
  return (
    <div className={`rounded-xl border border-hairline bg-surface p-4 sm:p-5 ${className}`}>
      {children}
    </div>
  );
}

export function Section({
  id,
  title,
  intro,
  children,
}: {
  id?: string;
  title: string;
  intro?: ReactNode;
  children: ReactNode;
}) {
  return (
    <section id={id} className="mt-14 scroll-mt-6">
      <h2 className="text-xl font-semibold tracking-tight">{title}</h2>
      {intro && <div className="mt-2 max-w-3xl text-ink-2">{intro}</div>}
      <div className="mt-5">{children}</div>
    </section>
  );
}

export function PageTitle({ title, children }: { title: string; children: ReactNode }) {
  return (
    <header>
      <h1 className="text-3xl font-semibold tracking-tight">{title}</h1>
      <div className="mt-3 max-w-3xl text-ink-2">{children}</div>
    </header>
  );
}

/** A human judgement. The letter and the tooltip carry the meaning, not only the colour. */
export function Badge({ label }: { label: Relevance | null | undefined }) {
  if (!label)
    return (
      <span
        className="inline-block rounded border border-dashed border-axis px-1.5 text-xs text-ink-2"
        title="Nobody judged this product for this query"
      >
        unjudged
      </span>
    );
  const { name, color, onColor } = RELEVANCE[label];
  return (
    <span
      className="inline-block rounded px-1.5 text-xs font-medium"
      style={{ background: color, color: onColor }}
    >
      {name}
    </span>
  );
}

export type Column = { head: ReactNode; align?: "left" | "right" };

/** A plain table: the text twin of a chart, or a table in its own right. */
export function DataTable({
  columns,
  rows,
  caption,
}: {
  columns: Column[];
  rows: ReactNode[][];
  caption?: string;
}) {
  const align = (i: number) => (columns[i].align === "right" ? "text-right tabular-nums" : "text-left");
  return (
    <div className="scroll-x">
      <table className="w-full text-sm">
        {caption && <caption className="sr-only">{caption}</caption>}
        <thead className="text-ink-2">
          <tr>
            {columns.map((c, i) => (
              <th key={i} scope="col" className={`py-2 pr-4 font-normal last:pr-0 ${align(i)}`}>
                {c.head}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, r) => (
            <tr key={r} className="border-t border-hairline align-top">
              {row.map((cell, i) => (
                <td key={i} className={`py-2 pr-4 last:pr-0 ${align(i)}`}>
                  {cell}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function TableView({ children }: { children: ReactNode }) {
  return (
    <details className="mt-4 text-sm">
      <summary className="cursor-pointer text-ink-2 hover:text-ink">Show as a table</summary>
      <div className="mt-2">{children}</div>
    </details>
  );
}

/** Extra detail for one mark, shown on hover and on keyboard focus. The parent needs `group relative`. */
export function Tip({ children }: { children: ReactNode }) {
  return (
    <span
      role="tooltip"
      className="pointer-events-none absolute bottom-full left-1/2 z-10 mb-1 hidden w-max max-w-64 -translate-x-1/2 rounded-md border border-hairline bg-surface px-2.5 py-1.5 text-left text-xs text-ink-2 shadow-md group-hover:block group-focus-visible:block"
    >
      {children}
    </span>
  );
}
