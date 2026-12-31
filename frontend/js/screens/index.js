// All screens of the lab. A new one is one file and one line here.
import { basins } from "./basins.js";
import { checks } from "./checks.js";
import { compare } from "./compare.js";
import { data } from "./data.js";
import { drawing } from "./draw.js";
import { equation } from "./equation.js";
import { features } from "./features.js";
import { finder } from "./finder.js";
import { groups } from "./groups.js";
import { loss } from "./loss.js";
import { maths } from "./maths.js";
import { odd } from "./odd.js";
import { pages } from "./page.js";
import { predictions } from "./predictions.js";
import { ready } from "./ready.js";
import { table } from "./table.js";
import { training } from "./training.js";

export const SCREENS = [features, training, basins, loss, equation, maths, predictions, data, table, drawing, groups, compare, checks, ready, finder, odd, ...pages];

/** What an equation begins with. It has no rows to look at. */
export const SOLVING = { row: ["features", { column: ["equation", "loss"] }, { column: ["maths", "training"] }], sizes: [3, 2, 2] };
// The first one is there at the beginning.
export const LAYOUTS = {
  "Everything": { row: [{ column: ["features", { row: ["data", "predictions"] }], sizes: [3, 2] }, { column: ["maths", "training"], sizes: [3, 2] }], sizes: [5, 3] },
  "What the model does": { row: ["features", "maths"], sizes: [2, 1] },
  "Can I trust it": { row: ["checks", { column: ["predictions", "compare"] }] },
  "The cost": { row: [{ column: ["loss", "training"] }, { column: ["maths", "features"] }] },
  "The rows": { row: [{ column: [["data", { map: "umap" }], "odd"] }, { column: ["groups", "maths"] }] },
  "Other methods": { row: [{ column: ["ready", "finder"] }, { column: ["groups", "maths"] }] },
};
