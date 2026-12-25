/** Data for server components, read at build time. Built by `searchfunnel.export.site_data`. */
import { readFile } from "node:fs/promises";
import path from "node:path";

import queryIndex from "@/data/queries.json";
import results from "@/data/results.json";
import type { SearchResponse } from "@/lib/schema";
import type { StageName } from "@/lib/site";

export { results };

export type QueryEntry = {
  id: string;
  query: string;
  words: string;
  fullMatches: string;
  source: string;
  ndcg: Record<StageName, number>;
  failure: string | null;
};
export const queries = queryIndex as QueryEntry[];

export async function loadQuery(id: string): Promise<SearchResponse> {
  const file = path.join(process.cwd(), "public", "data", "queries", `${id}.json`);
  return JSON.parse(await readFile(file, "utf8"));
}

type Test = (typeof results.test.tests)[number];

/** The paired bootstrap of b against a. */
export function comparison(a: string, b: string, metric: string, split: "test" | "val" = "test"): Test {
  const found = results[split].tests.find((t) => t.a === a && t.b === b && t.metric === metric);
  if (!found) throw new Error(`no ${split} comparison of ${b} vs ${a} on ${metric}`);
  return found;
}
