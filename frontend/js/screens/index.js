// All screens of the lab. A new one is one file and one line here. A page that has no use for the data of the desk, such as a maze,
// stays a page of its own.
import { basins } from "./basins.js";
import { checks } from "./checks.js";
import { compare } from "./compare.js";
import { data } from "./data.js";
import { drawing } from "./draw.js";
import { equation } from "./equation.js";
import { experiments } from "./experiments.js";
import { features } from "./features.js";
import { finder } from "./finder.js";
import { groups } from "./groups.js";
import { interval } from "./interval.js";
import { loss } from "./loss.js";
import { maths } from "./maths.js";
import { odd } from "./odd.js";
import { pages } from "./page.js";
import { predictions } from "./predictions.js";
import { ready } from "./ready.js";
import { search } from "./search.js";
import { sensitivity } from "./sensitivity.js";
import { table } from "./table.js";
import { training } from "./training.js";

export const SCREENS = [features, training, basins, loss, equation, maths, predictions, data, table, drawing, groups, compare, search, interval, sensitivity, checks, experiments, ready, finder, odd, ...pages.filter(({ uses }) => uses !== "nothing")];

/** What an equation begins with. It has no rows to look at. */
export const SOLVING = { row: ["features", { column: ["equation", "maths"] }], sizes: [3, 2] };
/** What the minimum of a function begins with. It has no rows either. */
export const LOWEST = { row: ["training", "maths"], sizes: [3, 2] };
// The first one is there at the beginning.
export const LAYOUTS = {
  "Start": { row: ["features", { column: ["maths", "training"] }], sizes: [3, 2] },
  "Overview": { row: [{ column: ["features", { row: ["data", "predictions"] }], sizes: [3, 2] }, { column: ["maths", "training"], sizes: [3, 2] }], sizes: [5, 3] },
  "Own data": { row: [{ column: ["table", "data"], sizes: [3, 2] }, { column: ["features", "maths"], sizes: [3, 2] }] },
  "Validation": { row: ["checks", { column: ["predictions", "compare"] }] },
  "Loss": { row: [{ column: ["loss", "training"] }, { column: ["maths", "features"] }] },
  "PINN": { row: ["features", { column: ["equation", "loss"] }, { column: ["maths", "training"] }], sizes: [3, 2, 2] },
  "Clusters and outliers": { row: [{ column: [["data", { map: "umap" }], "odd"] }, { column: ["groups", "maths"] }] },
  "Baselines": { row: [{ column: ["ready", "finder"] }, { column: ["groups", "maths"] }] },
};
