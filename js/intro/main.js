// The first page: whoever scrolls sees a line learn. How far the page is scrolled decides what is shown, so it also goes backwards.
import { drawing, element, short } from "../core/format.js";
import { calm } from "../core/page.js";
import { PAGES } from "../core/pages.js";
import { isLight, onTheme } from "../core/theme.js";
import { Scene } from "../surface/scene.js";
import { BEST, POINTS, RULES, costOf, gridOf, walk } from "./learn.js";

try { localStorage.setItem("intro", "seen"); } catch { /* Then it comes again next time. */ }

const $ = (id) => document.getElementById(id), START = [-1.6, 3], STEPS = 40;
const way = (k, name, rule) => ({ color: `--way-${k}`, name, ...walk(rule, START, STEPS) });
// From 0.337 on, twice one over the strongest bend of this surface, every step lands higher than the one before.
const ONE = [way(2, "", RULES.descent(0.1))];
const RATES = [way(1, "η = 0.004, too small", RULES.descent(0.004)), way(2, "η = 0.1", RULES.descent(0.1)), way(4, "η = 0.34, too large", RULES.descent(0.34))];
const THREE = [way(1, "Gradient descent", RULES.descent(0.03)), way(2, "Momentum", RULES.momentum(0.03)), way(3, "Adam", RULES.adam(0.25))];

const SURFACE = "Cost surface of the linear model, logarithmic height.", FIT = "Training data, 30 points, and the model with its initial parameters.";
// What each part of the page shows, and its caption. walk: the part of the way through it moves the balls.
const PARTS = [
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

const SHELF = PARTS.findIndex(({ big }) => big === "shelf");

const scene = new Scene($("surface"), $("labels"), { bold: 1.3 });
scene.setSurface(gridOf([-3, 4], [-2.2, 4]), { places: [BEST], cost: costOf(BEST) }, null, true);

// ---- The line on the data

const size = { x: [-0.1, 3.1], y: [-2, 8] }, wide = 400, high = 300;
const at = (x, y) => [((x - size.x[0]) / (size.x[1] - size.x[0])) * wide, high - ((y - size.y[0]) / (size.y[1] - size.y[0])) * high];
const line = drawing("line", { class: "model" }), mistakes = POINTS.map(() => drawing("line", { class: "mistake" }));
$("fit").setAttribute("viewBox", `0 0 ${wide} ${high}`);
$("fit").append(...mistakes, line, ...POINTS.map(([x, y]) => { const [cx, cy] = at(x, y); return drawing("circle", { cx, cy, r: 3.4 }); }));
const set = (one, [x1, y1], [x2, y2]) => { for (const [name, value] of Object.entries({ x1, y1, x2, y2 })) one.setAttribute(name, value.toFixed(2)); };
function drawFit([w0, w1]) {
  const say = (x) => w0 + w1 * x;
  set(line, at(size.x[0], say(size.x[0])), at(size.x[1], say(size.x[1])));
  mistakes.forEach((one, k) => { const [x, y] = POINTS[k]; set(one, at(x, y), at(x, say(x))); });
}

// ---- All simulations. The list is that of the menu, so it is never out of date.

const topics = Object.entries(PAGES), all = topics.flatMap(([name, pages]) => pages.map(([href, , picture]) => ({ name, picture, lab: href.startsWith("lab.html") })));
const pictures = all.map(() => element("img", { alt: "", width: 640, height: 400 }));
$("shelf").append(...pictures);
/** The pictures are fetched when somebody comes near them. */
function hang() { pictures.forEach((one, k) => { one.src = `assets/gallery/${all[k].picture}${isLight() ? "-light" : ""}.webp`; }); }
const light = (lit) => pictures.forEach((one, k) => one.classList.toggle("on", lit(all[k])));
let topic = null;
function speakOf(k) {
  if (k === topic) return;
  topic = k;
  const [name, pages] = topics[k];
  $("topic").textContent = name;
  $("titles").replaceChildren(...pages.flatMap(([href, title], n) => [n ? ", " : "", element("a", { href }, title)]));
  light((one) => one.name === name);
  const columns = pages.length > 4 ? 3 : 2;
  for (const [side, count] of [["--columns", columns], ["--rows", Math.ceil(pages.length / columns)]]) $("shelf").style.setProperty(side, count);
}
speakOf(0);

// ---- From the place on the page to the picture

const sections = [...document.querySelectorAll("article section")], ruler = $("ruler");
ruler.append(...sections.map((section, k) => element("button", { type: "button", title: section.querySelector("h1, h2").textContent, "aria-label": section.querySelector("h1, h2").textContent, onclick: () => section.scrollIntoView({ behavior: calm() ? "auto" : "smooth" }) }, element("i"), `${k + 1}`)));

let shown = -1, runs = null;
function show() {
  const middle = innerHeight / 2, k = Math.max(sections.findLastIndex((one) => one.getBoundingClientRect().top <= middle), 0), part = PARTS[k];
  if (k !== shown) {
    shown = k;
    document.body.dataset.part = k + 1;
    $("caption").replaceChildren(...(part.caption ? [element("b", {}, `Figure ${k + 1}. `), part.caption] : []));
    $("picture").classList.toggle("on-data", part.big === "fit");
    $("picture").classList.toggle("on-shelf", part.big === "shelf");
    $("shelf").classList.toggle("few", !!part.topics);
    if (k >= SHELF - 1 && !pictures[0].src) hang();
    if (part.labs) {
      light(({ lab }) => lab);
      $("shelf").removeAttribute("style");
    }
    topic = part.topics ? null : topic;
    $("fit").classList.toggle("with-mistakes", !!part.mistakes);
    $("fit").toggleAttribute("hidden", part.big !== "fit" && !part.fit);
    if (part.runs && part.runs !== runs) scene.setRuns(runs = part.runs);
    if (part.big === "surface") scene.cameras.visit(part.from ? { from: part.from, to: [0, 0.3, 0] } : { from: [2.1, 3.9, 3.4], to: [0, 0.3, 0] });
    $("who").replaceChildren(...(part.names ? part.runs.map(({ color, name }) => element("li", { style: `--run:var(${color})` }, element("i"), name)) : []));
    [...ruler.children].forEach((one, n) => one.setAttribute("aria-current", n === k));
  }
  const { top, height } = sections[k].getBoundingClientRect(), room = height - innerHeight;
  if (part.topics) speakOf(Math.min(Math.max(Math.floor((-top / room) * topics.length), 0), topics.length - 1));
  // The walk begins when the words stand still, and ends a little before they go.
  const way = part.walk ? Math.min(Math.max(-top / (room * 0.9), 0), 1) : part.end ? 1 : 0, time = way * STEPS;
  scene.setTime(time);
  const run = (part.runs ?? ONE)[0], step = Math.floor(time), rest = time - step, now = (list) => list[step] + rest * ((list[step + 1] ?? list[step]) - list[step]);
  drawFit([now(run.w0), now(run.w1)]);
  if (part.walk && part.fit) {
    $("walked").textContent = short(run.cost[step], 3);
    $("steps").textContent = `${step} ${step === 1 ? "step" : "steps"}`;
  }
}
$("cost").textContent = short(costOf(START), 3);
$("walked").textContent = short(costOf(START), 3);
$("steps").textContent = "0 steps";

let waiting = 0;
const later = () => { waiting ||= requestAnimationFrame(() => { waiting = 0; show(); }); };
addEventListener("scroll", later, { passive: true });
addEventListener("resize", later);
onTheme(() => {
  scene.recolour();
  if (pictures[0].src) hang();
});
show();
