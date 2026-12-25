/* Generated from src/searchfunnel/serve/schema.py by pnpm gen:types. Do not edit. */

export type Query = string;
/**
 * ESCI query id when the query is judged
 */
export type QueryId = string | null;
export type Source = "static" | "live";
export type Name = "bm25" | "dense" | "hybrid" | "l1" | "l2";
/**
 * Human-readable name, e.g. 'LightGBM (LambdaMART)'
 */
export type Label = string;
export type InputCount = number;
export type OutputCount = number;
export type LatencyMs = number;
/**
 * Quality of this stage's list when the query is judged: ndcg@10 (unjudged = irrelevant), ndcg@10_judged, and relevant_kept, the share of relevant products (E or S) still in the output
 */
export type Metrics = {
  [k: string]: number;
} | null;
export type Stages = Stage[];
export type ProductId = string;
export type Title = string;
export type Brand = string | null;
export type Color = string | null;
/**
 * Human judgement; null = unjudged
 */
export type Label1 = ("E" | "S" | "C" | "I") | null;
/**
 * 1-based rank at this stage; null if the doc was cut before it
 */
export type Rank = number | null;
export type Score = number | null;
/**
 * Every doc L1 kept, in final order, then the relevant products that were lost
 */
export type Docs = DocTrace[];
export type TotalLatencyMs = number;
/**
 * Judged relevant products (E or S) in the catalog
 */
export type RelevantCount = number | null;

export interface SearchResponse {
  query: Query;
  query_id?: QueryId;
  source: Source;
  stages: Stages;
  docs: Docs;
  total_latency_ms: TotalLatencyMs;
  relevant_count?: RelevantCount;
}
export interface Stage {
  name: Name;
  label: Label;
  input_count: InputCount;
  output_count: OutputCount;
  latency_ms: LatencyMs;
  metrics?: Metrics;
}
export interface DocTrace {
  product_id: ProductId;
  title: Title;
  brand?: Brand;
  color?: Color;
  label?: Label1;
  stages: Stages1;
}
export interface Stages1 {
  [k: string]: StagePosition;
}
export interface StagePosition {
  rank: Rank;
  score: Score;
}
