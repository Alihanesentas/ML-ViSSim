// Gradient descent, step by step, in a wide window: the picture stands still, and how far the page is scrolled decides what it shows, so it also goes backwards.
import { element, short } from "../core/format.js";
import { calm } from "../core/page.js";
import { onTheme } from "../core/theme.js";
import { Scene } from "../surface/scene.js";
import { BEST, costOf, gridOf } from "./learn.js";
import { all, fitOf, ONE, PARTS, pictureOf, START, STEPS, topics, weightsAt } from "./parts.js";

const $ = (id) => document.getElementById(id), SHELF = PARTS.findIndex(({ big }) => big === "shelf");

const scene = new Scene($("surface"), $("labels"), { bold: 1.3 });
scene.setSurface(gridOf([-3, 4], [-2.2, 4]), { places: [BEST], cost: costOf(BEST) }, null, true);

// ---- The line on the data

const drawFit = fitOf($("fit"));

// ---- All simulations. The list is that of the menu, so it is never out of date.

const pictures = all.map(() => element("img", { alt: "", width: 640, height: 400 }));
$("shelf").append(...pictures);
/** The pictures are fetched when somebody comes near them. */
function hang() { pictures.forEach((one, k) => { one.src = pictureOf(all[k]); }); }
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
  const run = (part.runs ?? ONE)[0], step = Math.floor(time);
  drawFit(weightsAt(run, time));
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
