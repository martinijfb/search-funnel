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
 * Every doc that reached at least the L1 stage
 */
export type Docs = DocTrace[];
export type TotalLatencyMs = number;
/**
 * Per-query metrics (e.g. ndcg@10) when judgements exist
 */
export type Metrics = {
  [k: string]: number;
} | null;

export interface SearchResponse {
  query: Query;
  query_id?: QueryId;
  source: Source;
  stages: Stages;
  docs: Docs;
  total_latency_ms: TotalLatencyMs;
  metrics?: Metrics;
}
export interface Stage {
  name: Name;
  label: Label;
  input_count: InputCount;
  output_count: OutputCount;
  latency_ms: LatencyMs;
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
