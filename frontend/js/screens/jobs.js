// What somebody wants to do, and the screens for it: those of the own model first, then the ones with an example of their own.
// A screen that is missing here stands under the group it names itself.
export const JOBS = {
  "Model": ["features", "maths", "training", "loss", "basins"],
  "Validation": ["predictions", "checks", "compare", "ready", "twice"],
  "Data": ["table", "data", "draw"],
  "Regression": ["finder", "curves", "formula"],
  "Classification": ["borders", "digits", "asking", "ties"],
  "Clustering": ["groups", "clusters", "nearness"],
  "Outlier detection": ["odd", "unusual"],
  "Dimensionality reduction": ["dimensions", "alike", "meaning", "tables"],
  "Time series": ["forecast", "tracking", "chaos", "memory"],
  "Differential equations": ["equation", "physics", "astray", "family", "doubt", "operator", "law", "energy"],
  "Optimization": ["index", "race", "side", "front", "ants", "swarms", "offspring", "genes", "zoo"],
  "Generation and sampling": ["diffusion", "gan", "making", "sampling"],
  "Neural networks": ["network", "attention", "flow", "patterns", "quick", "teacher", "forgetting", "fooled", "pruning"],
  "Reinforcement learning": ["maze", "world", "balance", "bandits"],
  "Evolution and swarms": ["growing", "newness", "arms", "rules", "together"],
};
/** These are open at the beginning. */
export const FIRST = ["Model", "Validation", "Data"];

/** All screens by what they are for: [[the job, its screens], ...] */
export function byJob(screens) {
  const jobOf = new Map(Object.entries(JOBS).flatMap(([job, names]) => names.map((name) => [name, job]))), found = new Map(Object.keys(JOBS).map((job) => [job, []]));
  for (const kind of screens.filter(({ uses }) => uses !== "nothing")) { const job = jobOf.get(kind.name) ?? kind.group; found.set(job, [...(found.get(job) ?? []), kind]); }
  for (const [job, kinds] of found) kinds.sort((a, b) => (JOBS[job]?.indexOf(a.name) ?? 0) - (JOBS[job]?.indexOf(b.name) ?? 0));
  return [...found].filter(([, kinds]) => kinds.length);
}
