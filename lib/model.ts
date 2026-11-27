import params from "@/model/isolation_forest.json";
import { createScorer, type ForestParams } from "./iforest";

export const scorer = createScorer(params as ForestParams);

export const REGIONS = params.categorical.categories[0];
export const CATEGORY_GROUPS = params.categorical.categories[1];
export const PROGRAMS = params.categorical.categories[2];

