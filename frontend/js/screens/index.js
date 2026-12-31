// All screens of the lab. A new one is one file and one line here.
import { basins } from "./basins.js";
import { checks } from "./checks.js";
import { compare } from "./compare.js";
import { data } from "./data.js";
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
import { training } from "./training.js";

export const SCREENS = [features, training, basins, loss, equation, maths, predictions, data, groups, compare, checks, ready, finder, odd, ...pages];

/** What an equation begins with. It has no rows to look at. */
export const SOLVING = [["features", 4, 1], ["maths", 2, 1], ["equation", 2, 1], ["loss", 2, 1], ["training", 2, 1]];
// The first one is there at the beginning.
export const LAYOUTS = {
  "Everything": [["features", 4, 1], ["maths", 2, 1], ["training", 2, 1], ["data", 2, 1], ["predictions", 2, 1]],
  "What the model does": [["features", 4, 2], ["maths", 2, 2]],
  "Can I trust it": [["checks", 3, 2], ["predictions", 3, 1], ["compare", 3, 1]],
  "The cost": [["loss", 3, 1], ["maths", 3, 1], ["training", 3, 1], ["features", 3, 1]],
  "The rows": [["data", 3, 1, { map: "umap" }], ["groups", 3, 1], ["odd", 3, 1], ["maths", 3, 1]],
  "Other methods": [["ready", 3, 1], ["finder", 3, 1], ["groups", 3, 1], ["maths", 3, 1]],
};
