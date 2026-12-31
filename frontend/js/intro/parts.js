// What every part of the introduction shows. Both ways through it, the wide one and the one on a phone, read it here.
import { drawing } from "../core/format.js";
import { PAGES } from "../core/pages.js";
import { isLight } from "../core/theme.js";
import { POINTS, RULES, walk } from "./learn.js";

export const START = [-1.6, 3], STEPS = 40;
const way = (k, name, rule) => ({ color: `--way-${k}`, name, ...walk(rule, START, STEPS) });
// From 0.337 on, twice one over the strongest bend of this surface, every step lands higher than the one before.
export const ONE = [way(2, "", RULES.descent(0.1))];
const RATES = [way(1, "η = 0.004, too small", RULES.descent(0.004)), way(2, "η = 0.1", RULES.descent(0.1)), way(4, "η = 0.34, too large", RULES.descent(0.34))];
const THREE = [way(1, "Gradient descent", RULES.descent(0.03)), way(2, "Momentum", RULES.momentum(0.03)), way(3, "Adam", RULES.adam(0.25))];

const SURFACE = "Cost surface of the linear model, logarithmic height.", FIT = "Training data, 30 points, and the model with its initial parameters.";
// What each part of the page shows, and its caption. walk: the part of the way through it moves the balls.
export const PARTS = [
  { big: "surface", runs: ONE, from: [2.7, 2.5, 3.6], end: true, caption: `${SURFACE} The line is the trajectory of 40 steps with η = 0.1.` },
  { big: "fit", caption: FIT }, { big: "fit", mistakes: true, caption: `${FIT} The thin lines are the residuals.` },
  { big: "surface", runs: ONE, fit: true, caption: `${SURFACE} The marker shows the initial parameters.` },
  { big: "surface", runs: ONE, fit: true, walk: true, caption: "Trajectory of gradient descent, η = 0.1, and the model at the current step." },
  { big: "surface", runs: RATES, walk: true, names: true, caption: "Gradient descent with three learning rates, 40 steps each." },
  { big: "surface", runs: THREE, walk: true, names: true, from: [-1.9, 3.9, 3.2], caption: "Three optimizers from the same initial parameters. η = 0.03 for gradient descent and momentum (β = 0.9), 0.25 for Adam." },
  { big: "surface", runs: THREE, end: true, from: [3.7, 2.0, 2.9], caption: `${SURFACE} Two parameters are the most that can be drawn in full.` },
  { big: "shelf", topics: true }, { big: "shelf", labs: true },
  { big: "surface", runs: THREE, end: true, from: [2.7, 2.5, 3.6], caption: `${SURFACE} Trajectories of gradient descent, momentum and Adam.` },
];

/** The two weights at a time, which may lie between two steps. */
export function weightsAt(run, time) {
  const step = Math.floor(time), rest = time - step;
  return [run.w0, run.w1].map((list) => list[step] + rest * ((list[step + 1] ?? list[step]) - list[step]));
}

// ---- The line on the data

const size = { x: [-0.1, 3.1], y: [-2, 8] }, wide = 400, high = 300;
const at = (x, y) => [((x - size.x[0]) / (size.x[1] - size.x[0])) * wide, high - ((y - size.y[0]) / (size.y[1] - size.y[0])) * high];
const set = (one, [x1, y1], [x2, y2]) => { for (const [name, value] of Object.entries({ x1, y1, x2, y2 })) one.setAttribute(name, value.toFixed(2)); };
/** Puts the data into an empty svg, and gives back what draws a line with two weights through it. */
export function fitOf(svg) {
  const line = drawing("line", { class: "model" }), mistakes = POINTS.map(() => drawing("line", { class: "mistake" }));
  svg.setAttribute("viewBox", `0 0 ${wide} ${high}`);
  svg.append(...mistakes, line, ...POINTS.map(([x, y]) => { const [cx, cy] = at(x, y); return drawing("circle", { cx, cy, r: 3.4 }); }));
  return ([w0, w1]) => {
    const say = (x) => w0 + w1 * x;
    set(line, at(size.x[0], say(size.x[0])), at(size.x[1], say(size.x[1])));
    mistakes.forEach((one, k) => { const [x, y] = POINTS[k]; set(one, at(x, y), at(x, say(x))); });
  };
}

// ---- All simulations. The list is that of the menu, so it is never out of date.

export const topics = Object.entries(PAGES);
export const all = topics.flatMap(([name, pages]) => pages.map(([href, title, picture]) => ({ name, href, title, picture, lab: href.startsWith("lab.html") })));
export const pictureOf = ({ picture }) => `assets/gallery/${picture}${isLight() ? "-light" : ""}.webp`;
