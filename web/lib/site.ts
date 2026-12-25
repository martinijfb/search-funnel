export const REPO = "https://github.com/martinijfb/search-funnel";

/** Set only when the site runs next to the local API (`make demo`). */
export const API = process.env.NEXT_PUBLIC_SEARCH_API_URL;

export const STAGE_NAMES = ["bm25", "dense", "hybrid", "l1", "l2"] as const;
export type StageName = (typeof STAGE_NAMES)[number];

export const STAGE_SHORT: Record<StageName, string> = {
  bm25: "BM25F",
  dense: "Dense",
  hybrid: "Hybrid",
  l1: "L1",
  l2: "L2",
};

export type Relevance = "E" | "S" | "C" | "I";

export const RELEVANCE: Record<Relevance, { name: string; color: string; onColor: string }> = {
  E: { name: "Exact", color: "var(--rel-e)", onColor: "#ffffff" },
  S: { name: "Substitute", color: "var(--rel-s)", onColor: "#0b0b0b" },
  C: { name: "Complement", color: "var(--rel-c)", onColor: "#0b0b0b" },
  I: { name: "Irrelevant", color: "var(--rel-i)", onColor: "#ffffff" },
};

export const f3 = (x: number) => x.toFixed(3);
export const signed = (x: number, digits = 3) =>
  `${x < 0 ? "−" : "+"}${Math.abs(x).toFixed(digits)}`;
export const pct = (x: number) => `${Math.round(x * 100)}%`;
export const int = (x: number) => x.toLocaleString("en-US");
/** With 10,000 resamples the bootstrap can't show a p-value below 0.0001. */
export const pValue = (p: number) => (p < 0.001 ? "p < 0.001" : `p = ${p.toFixed(p < 0.1 ? 3 : 2)}`);
