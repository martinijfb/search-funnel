import type { ReactNode } from "react";

import { RELEVANCE, type Relevance } from "@/lib/site";

/** `wide` puts the intro above the content, for tables that need the whole width. */
export function Section({
  id,
  title,
  intro,
  wide,
  children,
}: {
  id?: string;
  title: string;
  intro?: ReactNode;
  wide?: boolean;
  children: ReactNode;
}) {
  return (
    <section id={id} className={`wrap mt-16 scroll-mt-6 lg:mt-24 ${wide ? "" : "split"}`}>
      <div>
        <h2 className="text-2xl leading-tight">{title}</h2>
        {intro && <div className="mt-3 max-w-2xl space-y-2 text-ink-2">{intro}</div>}
      </div>
      <div className={`mt-7 min-w-0 ${wide ? "" : "lg:mt-1"}`}>{children}</div>
    </section>
  );
}

export function PageTitle({ title, children }: { title: string; children: ReactNode }) {
  return (
    <header className="wrap split pt-12 lg:pt-16">
      <h1 className="text-4xl leading-tight">{title}</h1>
      <div className="mt-4 max-w-2xl space-y-2 lg:mt-2">{children}</div>
    </header>
  );
}

/** The dot of a human judgement. Unjudged is hollow, here and in every chart. */
export function Dot({ label }: { label: Relevance | null | undefined }) {
  return (
    <span
      aria-hidden="true"
      className={`inline-block size-[0.6em] shrink-0 rounded-full ${label ? "" : "border-[1.5px] border-axis"}`}
      style={label ? { background: RELEVANCE[label].color } : undefined}
    />
  );
}

/** A human judgement. The word carries the meaning, not only the colour. */
export function Badge({ label }: { label: Relevance | null | undefined }) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 text-sm whitespace-nowrap ${label ? "text-ink" : "text-ink-2"}`}
      title={label ? undefined : "Nobody judged this product for this query"}
    >
      <Dot label={label} />
      {label ? RELEVANCE[label].name : "Unjudged"}
    </span>
  );
}

export type Column = { head: ReactNode; align?: "left" | "right" };

/** A plain table: the text twin of a chart, or a table in its own right. `mark` highlights a row. */
export function DataTable({
  columns,
  rows,
  caption,
  mark,
}: {
  columns: Column[];
  rows: ReactNode[][];
  caption?: string;
  mark?: number;
}) {
  const align = (i: number) => (columns[i].align === "right" ? "text-right tabular-nums" : "text-left");
  return (
    <div className="scroll-x">
      <table className="w-full text-sm">
        {caption && <caption className="sr-only">{caption}</caption>}
        <thead className="text-ink-2">
          <tr className="border-b border-axis align-bottom">
            {columns.map((c, i) => (
              <th key={i} scope="col" className={`px-3 pb-2 font-normal ${align(i)}`}>
                {c.head}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, r) => (
            <tr key={r} className={`align-top border-b border-hairline ${r === mark ? "bg-tint" : ""}`}>
              {row.map((cell, i) => (
                <td key={i} className={`px-3 py-2.5 ${align(i)} ${columns[i].align === "right" ? "whitespace-nowrap" : ""}`}>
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
    <details className="mt-5 text-sm">
      <summary className="w-fit cursor-pointer text-ink-2 hover:text-ink">Show as a table</summary>
      <div className="mt-3">{children}</div>
    </details>
  );
}

/** Extra detail for one mark, shown on hover and on keyboard focus. The parent needs `group relative`. */
export function Tip({ children }: { children: ReactNode }) {
  return (
    <span
      role="tooltip"
      className="pointer-events-none absolute bottom-full left-1/2 z-10 mb-1 hidden w-max max-w-64 -translate-x-1/2 rounded-md bg-ink px-2.5 py-1.5 text-left text-xs text-plane group-hover:block group-focus-visible:block"
    >
      {children}
    </span>
  );
}
